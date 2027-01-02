"""Play one live episode and record it as a trace: the unit of work of the collection pool.

    python -m az.traces.collect --kind compiler  --seed S --root LAN --workdir W --trace-dir T \
        --port P --oracle-port O
    python -m az.traces.collect --kind scripted  ...      (az/guide.py's reference macro plan)
    python -m az.traces.collect --kind perturbed --perturb-seed N ...

Pristine always (no console command ever reaches the server; the audit is in the final report).
The bot's own code runs unchanged: the LAN compiler run reports to a TapObserver, the macro
episode runs under the taps of az/traces/hook.py. A trace is written even
when the episode fails: a seed the bot cannot play is data. The exit code is 0 whenever a trace
was written, and ``result.json`` (what the pool reads) says whether the episode itself succeeded.
"""

from __future__ import annotations

import argparse
import json
import os
import signal
import subprocess
import sys
import time
from pathlib import Path

from az.traces import format as fmt
from az.traces import plans
from az.traces.hook import Tap, TapObserver, readers_for, taps
from az.traces.record import UNAVAILABLE, Recorder, RecorderConfig, host_load
from factorio_bot.safepath import SCRATCH_ROOT, confined

GAME = {"name": "factorio-space-age", "version": "2.0.77", "build": 84539}


def _interrupt(signum, frame):
    raise KeyboardInterrupt


def code_info() -> dict:
    """The git sha of the tree this process runs from, and whether it has local changes."""
    here = Path(__file__).resolve().parent.parent.parent

    def git(*args: str) -> str | None:
        try:
            out = subprocess.run(
                ["git", "-C", str(here), *args], capture_output=True, text=True, timeout=10
            )
        except (OSError, subprocess.SubprocessError):
            return None
        return out.stdout.strip() if out.returncode == 0 else None

    return {"git_sha": git("rev-parse", "HEAD"), "dirty": bool(git("status", "--porcelain"))}


def count_factorio() -> int:
    n = 0
    for p in Path("/proc").iterdir():
        if p.name.isdigit():
            try:
                if b".factorio-wrapped" in (p / "cmdline").read_bytes():
                    n += 1
            except OSError:
                continue
    return n


def make_header(args, plan: dict, pristine: bool, speed: float | None, crc: bool) -> dict:
    return {
        "trace_id": args.trace_id,
        "seed": args.seed,
        "map_gen": {
            "seed": args.seed,
            "settings": "default (factorio --create)",
            "oracle_radius": 300,
        },
        "game": GAME,
        "pristine": pristine,
        "speed": speed or 1.0,
        "plan": plan,
        "code": {**code_info(), "base": args.code_note},
        "host": host_load(count_factorio()),
        "recorder": {
            "name": "az.traces.record",
            "pos_every_ticks": RecorderConfig().pos_every_ticks,
            "radius": RecorderConfig().radius,
            "capabilities": {"crc": crc, "echo": True, "snapshots": True, "positions": True},
            "unavailable": UNAVAILABLE,
        },
        "role": args.role,
        "epoch": args.epoch,
        "started_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
    }


def sanitised_report(report: dict) -> dict:
    """The supervisor's report without its per-step list (the trace has the steps)."""
    keep = {k: v for k, v in report.items() if k not in ("steps",)}
    keep.pop("workdir", None)
    return keep


def run_compiler(args, log) -> dict:
    from live import lan

    workdir = confined(args.workdir, SCRATCH_ROOT) / "run"
    trace_dir = confined(args.trace_dir, SCRATCH_ROOT)
    through = args.through

    def make_recorder(backend) -> Recorder:
        mission = json.loads((workdir / "mission.json").read_text())
        plan = {
            "id": f"compiler-{args.seed}",
            "kind": "compiler",
            "name": mission.get("name"),
            "through": through,
            "n_steps": len(mission.get("steps", [])),
            "perturbation": None,
        }
        header = make_header(args, plan, True, None, tap.crc_supported)
        return Recorder(fmt.TraceWriter(trace_dir, header), readers_for(backend))

    tap = Tap(make_recorder, log=log)
    argv = [
        "run",
        "--through",
        through,
        "--bind",
        "127.0.0.1",
        "--port",
        str(args.port),
        "--oracle-port",
        str(args.oracle_port),
        "--seed",
        str(args.seed),
        "--workdir",
        str(workdir),
        "--fresh",
        "--checkpoints",
        str(args.checkpoints or workdir.parent / "checkpoints"),
    ]
    code = 1
    try:
        code = lan.main(argv, observer=TapObserver(tap))
    finally:
        report = {}
        rp = workdir / "report.json"
        if rp.exists():
            report = json.loads(rp.read_text())
        final = {
            "kind": "compiler",
            "exit_code": code,
            "complete": bool(report.get("complete")),
            "outcome": "complete" if report.get("complete") else "incomplete",
            "milestone_ticks": report.get("milestone_ticks") or {},
            "milestones_reached": report.get("milestones_reached") or [],
            "pristine": report.get("pristine"),
            "report": sanitised_report(report),
        }
        tap.finish(final)
    ticks = final["milestone_ticks"]
    return {
        "ok": bool(final["complete"]),
        "milestones": final["milestones_reached"],
        "milestone_ticks": ticks,
        "goal_time_s": (max(ticks.values()) / 60.0) if ticks and final["complete"] else None,
        "exit_code": code,
        "recorded": tap.recorder is not None,
        "recorder_failed": tap.failed,
    }


def run_macro(args, log) -> dict:
    from az import guide, macro, sites
    from az.real.env import EnvConfig, RealEnv
    from az.real.episode import PlanAgent, run_episode
    from az.real.rig import GameRig, RigConfig
    from live import lan
    from live import oracle as oracle_mod
    from live.simworld import SimMap

    root = confined(args.root, SCRATCH_ROOT)
    workdir = confined(args.workdir, SCRATCH_ROOT) / "run"
    trace_dir = confined(args.trace_dir, SCRATCH_ROOT)
    workdir.mkdir(parents=True, exist_ok=True)
    oracle_mod.PORT = args.oracle_port  # a map not yet extracted is read on our own port
    db = lan.oracle_map(root, args.seed, log)
    site_plan = sites.plan_sites(SimMap.from_oracle(db))
    actions = guide.reference_actions()
    edits: list[dict] | None = None
    if args.kind == "perturbed":
        actions, edits = plans.perturb(actions, args.perturb_seed)
    plan = {
        "id": f"{args.kind}-{args.seed}" + (f"-p{args.perturb_seed}" if edits is not None else ""),
        "kind": args.kind,
        "name": "az/guide.py reference plan",
        "through": "goal",
        "n_steps": len(actions),
        "perturbation": None if edits is None else {"seed": args.perturb_seed, "edits": edits},
        "macro_actions": [int(a) for a in actions],
    }

    def make_recorder(backend) -> Recorder:
        header = make_header(args, plan, True, None, tap.crc_supported)
        return Recorder(fmt.TraceWriter(trace_dir, header), readers_for(backend))

    tap = Tap(make_recorder, log=log)

    class TracingEnv(RealEnv):
        """RealEnv that also writes the macro-world vector before every macro action."""

        def step(self, action):
            before = macro.features(self.macro, self.mask)
            mask = self.mask.copy()
            label = macro.ACTIONS[action].label()
            tap.macro_meta = {"index": len(self.trace), "action": int(action), "label": label}
            out = super().step(action)
            tap.macro_meta = None
            if tap.recorder is not None:
                info = out.info
                tap.recorder.writer.macro_step(
                    {
                        "features": before,
                        "mask": mask,
                        "action": int(action),
                        "label": label,
                        "t0": info.get("t0", 0.0),
                        "t1": info.get("t1", 0.0),
                        "ok": bool(info.get("ok", False)),
                    }
                )
            return out

    cfg = EnvConfig(
        RigConfig(
            workdir=workdir,
            port=args.port,
            oracle_port=args.oracle_port,
            root=root,
            seed=args.seed,
            log=log,
        )
    )
    cfg.max_game_s = args.max_game_s
    env = TracingEnv(cfg, site_plan, rig_factory=GameRig)
    result: dict = {}
    error = None
    try:
        with taps(tap):
            result = run_episode(env, PlanAgent(actions), log=log, name=plan["id"])
    except Exception as exc:  # a failed episode still has a trace
        error = f"{type(exc).__name__}: {exc}"
        log(f"[collect] episode raised {error}")
    finally:
        final = {
            "kind": args.kind,
            "outcome": "complete" if result.get("ok") else "incomplete",
            "complete": bool(result.get("ok")),
            "goal_time_s": result.get("goal_time_s"),
            "failure": result.get("failure") or error,
            "recoveries": result.get("recoveries"),
            "moves": result.get("moves"),
            "bracket": result.get("bracket"),
            "audit": result.get("audit"),
            "milestone_ticks": (
                {"goal": int(result["goal_time_s"] * 60)}
                if result.get("ok") and result.get("goal_time_s")
                else {}
            ),
            "macro_trace": result.get("trace"),
            "game_s_end": result.get("game_s_end"),
        }
        tap.finish(final)
    return {
        "ok": bool(result.get("ok")),
        "goal_time_s": result.get("goal_time_s"),
        "failure": result.get("failure") or error,
        "recorded": tap.recorder is not None,
        "recorder_failed": tap.failed,
    }


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=(__doc__ or "").splitlines()[0])
    ap.add_argument("--kind", choices=plans_kinds(), required=True)
    ap.add_argument("--seed", type=int, required=True)
    ap.add_argument("--root", type=Path, required=True, help="the LAN root: base/, map/")
    ap.add_argument(
        "--workdir", type=Path, required=True, help="job directory (the game runs in run/)"
    )
    ap.add_argument("--trace-dir", type=Path, required=True)
    ap.add_argument("--trace-id", required=True)
    ap.add_argument("--port", type=int, required=True)
    ap.add_argument("--oracle-port", type=int, required=True)
    ap.add_argument("--rcon-port", type=int, help="accepted and ignored (pool placeholder)")
    ap.add_argument("--through", default="M3")
    ap.add_argument("--perturb-seed", type=int, default=0)
    ap.add_argument("--role", default="train", choices=("train", "heldout", "feasibility"))
    ap.add_argument("--epoch", type=int)
    ap.add_argument("--max-game-s", type=float, default=3600.0)
    ap.add_argument("--checkpoints", type=Path)
    ap.add_argument("--code-note", default="", help="free text: what the code tree is built on")
    args = ap.parse_args(argv)
    signal.signal(signal.SIGTERM, _interrupt)
    root = confined(args.root, SCRATCH_ROOT)
    os.environ["FBOT_LAN_ROOT"] = str(root)
    os.environ["FBOT_PROTOCOL_ROOT"] = str(root)
    workdir = confined(args.workdir, SCRATCH_ROOT)
    workdir.mkdir(parents=True, exist_ok=True)
    logfile = workdir / "collect.log"

    def log(msg: str) -> None:
        line = f"{time.strftime('%H:%M:%S')} {msg}"
        print(line, flush=True)
        with logfile.open("a") as fh:
            fh.write(line + "\n")

    # This job may be a second attempt (interrupted, preempted, retried). The game starts over,
    # so the trace does too: nothing of the attempt before may be read as this one's.
    trace_dir = confined(args.trace_dir, SCRATCH_ROOT)
    stale = fmt.clear_trace(trace_dir)
    for name in ("result.json", "error.json"):
        (workdir / name).unlink(missing_ok=True)
    if stale:
        log(f"[collect] removed an earlier attempt's trace ({len(stale)} files)")
    wall0 = time.time()
    try:
        result = run_compiler(args, log) if args.kind == "compiler" else run_macro(args, log)
    except KeyboardInterrupt:
        log("[collect] interrupted")
        return 130
    except Exception as exc:
        log(f"[collect] failed: {type(exc).__name__}: {exc}")
        (workdir / "error.json").write_text(json.dumps({"error": f"{type(exc).__name__}: {exc}"}))
        return 1
    has_trace = (trace_dir / fmt.HEADER).exists()
    problems = fmt.validate(trace_dir) if has_trace else ["no trace"]
    result.update(
        {
            "trace_dir": trace_dir.name,
            "trace_id": args.trace_id,
            "seed": args.seed,
            "kind": args.kind,
            "wall_s": round(time.time() - wall0, 1),
            "bytes": fmt.Trace.open(trace_dir).size_bytes() if has_trace else 0,
            "validation": problems,
        }
    )
    (workdir / "result.json").write_text(json.dumps(result, indent=1))
    log(f"[collect] done ok={result['ok']} bytes={result['bytes']} problems={len(problems)}")
    return 0 if result["recorded"] else 1


def plans_kinds() -> tuple[str, ...]:
    return fmt.PLAN_KINDS


if __name__ == "__main__":
    sys.exit(main())
