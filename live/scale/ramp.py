"""Run one capacity ramp: `python -m live.scale.ramp --mode headless --out <dir> ...`.

Wires the orchestrator (live/scale/orchestrator.py) to a mode (live/scale/modes.py)
and writes, under the (confined) output directory:

    baseline.json        MemAvailable, load, limits, KSM and THP state before the first start
    events.jsonl         the orchestrator's event log
    steps.csv            one totals row per ramp step (live/scale/analysis.py CSV_FIELDS)
    per-instance.csv     one row per instance per step
    summary.json         how the ramp ended
    logs/                each bot's JSON-lines stdout and stderr, the shared server's log

Run it inside a memory-capped scope (live/scale/run_scoped.sh); it refuses to run
with no cgroup memory limit unless told so, and the policy's RAM guard is always on.
"""

from __future__ import annotations

import argparse
import json
import os
import resource
import sys
import time
from collections.abc import Callable
from pathlib import Path
from typing import Any

from factorio_bot.safepath import SCRATCH_ROOT, confined
from live import xdisplay
from live.scale import analysis, modes, procstat
from live.scale.orchestrator import EventLog, Orchestrator, RampConfig, SubprocessLauncher
from live.scale.policy import GB_KB, Config
from live.scale.rows import INSTANCE_FIELDS, instance_row, step_row

DEFAULT_STEPS = "1,2,4,8,12,16,20,24,28,30,32,36,40,44,48,56,64"
PROC_ROOT = "/proc"
MEMORY_MAX = "memory.max"


def parse_steps(text: str) -> tuple[int, ...]:
    steps = tuple(int(p) for p in text.split(",") if p.strip())
    if not steps or any(b <= a for a, b in zip(steps, steps[1:], strict=False)) or steps[0] < 1:
        raise ValueError(f"steps must be increasing positive integers: {text!r}")
    return steps


def cgroup_limits(proc_root: str = PROC_ROOT, cg_root: str = "/sys/fs/cgroup") -> dict[str, str]:
    """memory.max, memory.swap.max and pids.max of this process's cgroup ('max' = no limit)."""
    out: dict[str, str] = {}
    try:
        line = Path(proc_root, "self", "cgroup").read_text().strip().splitlines()[0]
    except (OSError, IndexError):
        return out
    rel = line.split(":", 2)[-1].lstrip("/")
    for name in (MEMORY_MAX, "memory.swap.max", "pids.max"):
        try:
            out[name] = Path(cg_root, rel, name).read_text().strip()
        except OSError:
            continue
    return out


def cgroup_headroom(proc_root: str = PROC_ROOT, cg_root: str = "/sys/fs/cgroup") -> int | None:
    """kB left under this scope's memory.max (None when it has no limit or cannot be read)."""
    try:
        line = Path(proc_root, "self", "cgroup").read_text().strip().splitlines()[0]
        rel = line.split(":", 2)[-1].lstrip("/")
        limit = Path(cg_root, rel, MEMORY_MAX).read_text().strip()
        current = Path(cg_root, rel, "memory.current").read_text().strip()
        return (int(limit) - int(current)) // 1024
    except (OSError, IndexError, ValueError):
        return None


def memory_capped(limits: dict[str, str]) -> bool:
    return limits.get(MEMORY_MAX, "max") not in ("max", "")


def read_text(path: str) -> str | None:
    try:
        return Path(path).read_text().strip()
    except OSError:
        return None


def baseline_facts(
    sys_: procstat.SysSample, proc_root: str = PROC_ROOT, sys_root: str = "/sys"
) -> dict[str, Any]:
    """Everything worth knowing about the machine before the first instance starts."""
    return {
        "mem_available_kb": sys_.mem_available_kb,
        "mem_total_kb": sys_.mem_total_kb,
        "swap_used_kb": sys_.swap_used_kb,
        "load": [sys_.load1, sys_.load5, sys_.load15],
        "running_tasks": sys_.running,
        "ncpu": os.cpu_count(),
        "ksm": procstat.read_ksm(sys_root),
        "thp": procstat.read_thp(sys_root),
        "cgroup": cgroup_limits(proc_root),
        "threads_max": read_text(f"{proc_root}/sys/kernel/threads-max"),
        "pid_max": read_text(f"{proc_root}/sys/kernel/pid_max"),
        "ptrace_scope": read_text(f"{proc_root}/sys/kernel/yama/ptrace_scope"),
        "rlimit_nofile": resource.getrlimit(resource.RLIMIT_NOFILE),
        "rlimit_nproc": resource.getrlimit(resource.RLIMIT_NPROC),
        "x_displays": sorted(xdisplay.displays_in_use()),
        "time": time.time(),
    }


class Hog:
    """Stands in for another job eating memory, so the guard can be seen working.

    Grows by `chunk_mb` per call while MemAvailable stays above `stop_kb` (a hard
    safety margin well over the OOM line), and frees everything on `release`.
    """

    def __init__(
        self, stop_kb: int, chunk_mb: int = 256, alloc: Callable[[int], Any] | None = None
    ):
        self.stop_kb = stop_kb
        self.chunk = chunk_mb * 1024 * 1024
        self.alloc = alloc or (lambda n: bytearray(b"\x01") * n)
        self.chunks: list[Any] = []

    @property
    def held_kb(self) -> int:
        return len(self.chunks) * self.chunk // 1024

    def grow(self, avail_kb: int, target_kb: int) -> bool:
        """Allocate one more chunk if the target is not reached and memory allows."""
        if avail_kb - self.chunk // 1024 < self.stop_kb or avail_kb <= target_kb:
            return False
        self.chunks.append(self.alloc(self.chunk))
        return True

    def release(self) -> None:
        self.chunks.clear()


class Recorder:
    """Collects the CSV rows of a ramp and rewrites the files after every step."""

    def __init__(self, mode: str, out: Path, extra: Callable[[], list[procstat.ProcSample]]):
        self.mode = mode
        self.out = out
        self.extra = extra
        self.rows: list[dict[str, Any]] = []
        self.inst_rows: list[dict[str, Any]] = []
        self.cpu = procstat.CpuMeter()
        self.cpu_cores: float | None = None
        self._cpu_at = float("-inf")

    def on_tick(self, orch: Orchestrator) -> None:
        now = orch.clock()
        if now - self._cpu_at < 5.0:
            return
        self._cpu_at = now
        samples = [s for i in orch.instances.values() for s in i.samples] + self.extra()
        self.cpu_cores = self.cpu.update(samples)

    def on_step(self, rec: dict[str, Any]) -> None:
        self.rows.append(step_row(self.mode, rec, self.cpu_cores, self.extra(), rec["note"]))
        self.inst_rows += [instance_row(self.mode, rec["n"], i) for i in rec["instances"]]
        analysis.write_rows(self.out / "steps.csv", self.rows)
        write_instance_csv(self.out / "per-instance.csv", self.inst_rows)


def write_instance_csv(path: Path, rows: list[dict[str, Any]]) -> None:
    import csv

    with path.open("w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=INSTANCE_FIELDS, restval="")
        w.writeheader()
        for r in rows:
            w.writerow({k: ("" if v is None else v) for k, v in r.items()})


def build_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(description=(__doc__ or "").splitlines()[0])
    ap.add_argument("--mode", choices=(*modes.MODES, "selftest"), required=True)
    ap.add_argument("--out", required=True, help="output directory (under the scratch tree)")
    ap.add_argument("--steps", default=DEFAULT_STEPS)
    ap.add_argument("--settle", type=float, default=60.0, help="seconds of steady state per step")
    ap.add_argument("--add-floor-gb", type=float, default=14.0)
    ap.add_argument("--close-floor-gb", type=float, default=10.0)
    ap.add_argument("--resume-margin-gb", type=float, default=2.0)
    ap.add_argument("--est-gb", type=float, default=1.0, help="price of the first instance")
    ap.add_argument("--victim", choices=("newest", "highest_pss"), default="newest")
    ap.add_argument("--pss-cap-mb", type=float, default=None)
    ap.add_argument("--ksm", action="store_true", help="launch the games through the KSM wrapper")
    ap.add_argument("--size", default="960x540", help="X11 window size")
    ap.add_argument("--max-seconds", type=float, default=7200.0)
    ap.add_argument("--start-timeout", type=float, default=240.0)
    ap.add_argument("--stop-file", default=None)
    ap.add_argument("--hog-gb", type=float, default=0.0, help="demo: eat memory after --hog-at")
    ap.add_argument("--hog-at", type=int, default=0, help="step count after which the hog starts")
    ap.add_argument("--fake-mb", type=int, default=8, help="selftest: MB held per fake bot")
    ap.add_argument("--no-probe-close", action="store_true", help="skip timing a lone close")
    ap.add_argument("--allow-unlimited-cgroup", action="store_true")
    return ap


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    out = confined(args.out, SCRATCH_ROOT)
    if args.mode == "x11":
        from live.driver import ensure_private_dir

        ensure_private_dir(out)
    else:
        out.mkdir(parents=True, exist_ok=True)
    (out / "logs").mkdir(exist_ok=True)
    stop_file = confined(args.stop_file, SCRATCH_ROOT) if args.stop_file else out / "STOP"
    steps = parse_steps(args.steps)
    ops_sys = procstat.read_sys()
    facts = baseline_facts(ops_sys)
    (out / "baseline.json").write_text(json.dumps(facts, indent=1, default=str))
    if not memory_capped(facts["cgroup"]) and not args.allow_unlimited_cgroup:
        print("refusing to run without a cgroup memory limit: use live/scale/run_scoped.sh")
        return 2
    policy = Config(
        add_floor_kb=round(args.add_floor_gb * GB_KB),
        close_floor_kb=round(args.close_floor_gb * GB_KB),
        resume_margin_kb=round(args.resume_margin_gb * GB_KB),
        est_new_pss_kb=round(args.est_gb * GB_KB),
        victim=args.victim,
        pss_cap_kb=None if args.pss_cap_mb is None else round(args.pss_cap_mb * 1024),
    )
    ramp = RampConfig(
        steps=steps,
        settle_s=args.settle,
        start_timeout_s=args.start_timeout,
        max_seconds=args.max_seconds,
        probe_close=not args.no_probe_close,
    )
    extra: list[procstat.ProcSample] = []
    closers: list[Callable[[], None]] = []
    argv_for = prepare_mode(args, out, extra_pids=closers, base_extra=extra)
    launcher = SubprocessLauncher(argv_for, out / "logs", env=bot_env())
    rec = Recorder(args.mode, out, lambda: current_extra(extra))
    hog = (
        Hog(stop_kb=round(args.close_floor_gb * GB_KB * 0.9), chunk_mb=128) if args.hog_gb else None
    )
    events = EventLog(out / "events.jsonl")
    orch = Orchestrator(
        launcher,
        policy,
        ramp,
        events=events,
        stop_file=stop_file,
        on_step=rec.on_step,
        on_tick=hog_tick(rec, hog, args) if hog else rec.on_tick,
        id_prefix=f"{args.mode[0]}",
        headroom=cgroup_headroom,
    )
    # the baseline is the machine before ANY of our processes (the shared server included)
    orch.baseline_avail_kb = facts["mem_available_kb"]
    try:
        summary = orch.run()
    finally:
        if hog:
            hog.release()
        for close in closers:
            close()
        events.close()
    (out / "summary.json").write_text(json.dumps(summary, indent=1))
    print(json.dumps(summary))
    return 0


def bot_env() -> dict[str, str]:
    """The environment of every bot: ours, with the checkout importable (`python -m live...`)."""
    from factorio_bot.safepath import REPO_ROOT

    env = dict(os.environ)
    env["PYTHONPATH"] = os.pathsep.join(p for p in (REPO_ROOT, env.get("PYTHONPATH")) if p)
    return env


def current_extra(pids: list[procstat.ProcSample]) -> list[procstat.ProcSample]:
    """Fresh samples of the non-instance processes (the shared server), by recorded identity."""
    out = []
    for old in pids:
        now = procstat.read_proc(old.pid)
        if now is not None and now.starttime == old.starttime:
            out.append(now)
    return out


def hog_tick(rec: Recorder, hog: Hog, args: argparse.Namespace) -> Callable[[Orchestrator], None]:
    """on_tick: the Recorder's CPU meter plus, once step `--hog-at` was recorded, the hog."""
    target_kb = round(args.close_floor_gb * GB_KB * 0.95)

    def tick(orch: Orchestrator) -> None:
        rec.on_tick(orch)
        started = bool(rec.rows) and rec.rows[-1]["n"] >= args.hog_at
        growing = started and not orch.state.tripped and not orch.done
        if growing and hog.held_kb < args.hog_gb * GB_KB:
            # the orchestrator's own view of memory: system MemAvailable and the cgroup budget
            hog.grow(orch._mem().avail_kb, target_kb)

    return tick


def prepare_mode(
    args: argparse.Namespace,
    out: Path,
    extra_pids: list[Callable[[], None]],
    base_extra: list[procstat.ProcSample],
) -> Callable[[str, int], list[str]]:
    """The argv factory of the mode; starts the shared server for `shared`."""
    if args.mode == "selftest":
        return lambda name, i: [
            sys.executable,
            "-m",
            "live.scale.fakebot",
            "--mb",
            str(args.fake_mb),
        ]
    from live.netserver import PristineServer, ensure_template

    root = out / "games"
    if args.mode == "x11":
        from live.driver import ensure_private_dir

        ensure_private_dir(root)
    template = ensure_template(root)
    if args.mode == "headless":
        return lambda name, i: modes.argv_headless(
            name, modes.pick_port(i), root, template, args.ksm
        )
    if args.mode == "x11":
        used = xdisplay.displays_in_use()
        return lambda name, i: modes.argv_x11(
            name,
            modes.pick_display(i, used | xdisplay.displays_in_use()),
            root,
            template,
            args.size,
            args.ksm,
        )
    port = modes.pick_port(0)
    server = PristineServer(root=root, name="shared", port=port)
    server.start()
    extra_pids.append(server.stop)
    first = procstat.read_proc(server.pid)
    if first is not None:
        base_extra.append(first)
    return lambda name, i: modes.argv_client(name, port)


if __name__ == "__main__":
    sys.exit(main())
