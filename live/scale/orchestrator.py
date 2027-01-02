"""A RAM-guarded orchestrator for many concurrent Factorio instances.

It starts instances one at a time on a ramp schedule, watches system memory and
the PSS of every instance, and closes instances itself when memory runs short.
The decisions are `live.scale.policy.decide` (pure); this module only does what
the policy says:

- **Starting** goes through a :class:`Launcher`, so the tests need no game. An
  instance is a leader process the orchestrator spawned (a bot) and whatever the
  leader spawns in turn (a headless server, Xvfb and the game); the descendants
  are discovered from /proc each tick.
- **Signalling is by identity, not by number.** Every process of an instance is
  recorded with its /proc start time; a signal is sent only after the pid's
  current start time is compared with the recorded one, so a recycled pid is
  never hit (:meth:`ProcOps.signal`).
- **Closing** is graceful first (SIGTERM to the leader, which closes the game it
  started), then SIGKILL of every recorded process after the policy's grace period.
- **A global stop file** closes everything. Every decision and every close is one
  line in a JSON-lines event log.

The orchestrator never touches a process it did not start: it only ever holds
pids it spawned or found below one it spawned.
"""

from __future__ import annotations

import json
import os
import signal
import subprocess
import time
from collections.abc import Callable, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Protocol

from live.scale import procstat
from live.scale.policy import (
    CLOSING,
    RUNNING,
    STARTING,
    Close,
    Config,
    Inst,
    Kill,
    Memory,
    Start,
    State,
    decide,
)

#: memory of the cgroup budget kept free before the policy sees "no memory left"
CGROUP_RESERVE_KB = 1024 * 1024


@dataclass(frozen=True)
class ProcRef:
    """A process of ours, by identity: the pid plus its /proc start time."""

    pid: int
    starttime: int
    role: str


class ProcOps(Protocol):
    """Everything the orchestrator asks of the operating system."""

    def starttime(self, pid: int) -> int | None:
        """The process start time of `pid` (clock ticks since boot), None when it is gone."""

    def sample(self, pid: int) -> procstat.ProcSample | None:
        """CPU and memory of `pid` now, None when it is gone."""

    def descendants(self, pid: int) -> list[int]:
        """The pids below `pid` in the process tree."""

    def send(self, pid: int, sig: int) -> None:
        """Send signal `sig` to `pid`."""

    def read_sys(self) -> procstat.SysSample:
        """The whole system's CPU and memory now."""


class RealOps:
    """/proc and os.kill."""

    def starttime(self, pid: int) -> int | None:
        return procstat.read_starttime(pid)

    def sample(self, pid: int) -> procstat.ProcSample | None:
        return procstat.read_proc(pid)

    def descendants(self, pid: int) -> list[int]:
        return procstat.descendants(pid)

    def send(self, pid: int, sig: int) -> None:
        os.kill(pid, sig)

    def read_sys(self) -> procstat.SysSample:
        return procstat.read_sys()


def signal_ref(ops: ProcOps, ref: ProcRef, sig: int) -> bool:
    """Send `sig` to `ref` only if that pid is still the process we recorded.

    False (nothing sent) when the pid is gone or now belongs to a younger process.
    """
    if ops.starttime(ref.pid) != ref.starttime:
        return False
    try:
        ops.send(ref.pid, sig)
    except (ProcessLookupError, PermissionError):
        return False
    return True


class Handle(Protocol):
    """One launched instance: its leader process and what the leader reports."""

    leader_pid: int

    def poll(self) -> int | None:
        """The leader's exit code, None while it runs."""

    def ready(self) -> bool:
        """True once the leader reports that the instance is up."""

    def reported_pids(self) -> dict[str, int]:
        """The pids the leader reports, by role."""

    def ups(self) -> float | None:
        """The instance's updates per second, None before the first report."""

    def hint(self) -> str:
        """A line or two of why it failed (log tail), for the event log."""


class Launcher(Protocol):
    def start(self, inst_id: str, index: int) -> Handle:
        """Launch instance `inst_id` (the `index`-th) and return its handle."""


@dataclass
class Instance:
    id: str
    index: int
    handle: Handle
    started: float
    wall_started: float
    procs: dict[int, ProcRef] = field(default_factory=dict)
    state: str = STARTING
    ready_at: float | None = None
    closing_since: float | None = None
    close_reason: str | None = None
    killed: bool = False
    pss_kb: int = 0
    avail_at_close_kb: int | None = None
    pss_at_close_kb: int = 0
    samples: list[procstat.ProcSample] = field(default_factory=list)  # last PSS pass

    def as_inst(self) -> Inst:
        return Inst(self.id, self.started, self.pss_kb, self.state, self.closing_since)


@dataclass(frozen=True)
class RampConfig:
    """The ramp: the counts to hold, how long to settle at each, and the limits."""

    steps: tuple[int, ...] = (1, 2, 4, 8, 12, 16, 20, 24, 28, 30, 32, 36, 40)
    settle_s: float = 60.0
    start_timeout_s: float = 180.0
    max_start_failures: int = 3
    pss_interval_s: float = 2.0
    tick_s: float = 0.5
    max_seconds: float = 7200.0
    drain_timeout_s: float = 120.0
    probe_close: bool = False  # close ONE instance alone before the drain, to time it


class EventLog:
    """JSON lines, flushed per event, and kept in memory for the summary."""

    def __init__(self, path: Path | None, wall: Callable[[], float] = time.time):
        self.path = path
        self.wall = wall
        self.events: list[dict[str, Any]] = []
        self._fh = path.open("a", encoding="utf-8") if path is not None else None

    def log(self, kind: str, **fields: Any) -> dict[str, Any]:
        ev = {"t": round(self.wall(), 3), "event": kind, **fields}
        self.events.append(ev)
        if self._fh is not None:
            self._fh.write(json.dumps(ev, default=str) + "\n")
            self._fh.flush()
        return ev

    def close(self) -> None:
        if self._fh is not None:
            self._fh.close()
            self._fh = None


class Orchestrator:
    def __init__(
        self,
        launcher: Launcher,
        policy: Config,
        ramp: RampConfig | None = None,
        *,
        ops: ProcOps | None = None,
        events: EventLog | None = None,
        stop_file: Path | None = None,
        on_step: Callable[[dict[str, Any]], None] | None = None,
        on_tick: Callable[[Orchestrator], None] | None = None,
        clock: Callable[[], float] = time.monotonic,
        sleep: Callable[[float], None] = time.sleep,
        id_prefix: str = "i",
        headroom: Callable[[], int | None] | None = None,
    ):
        self.launcher = launcher
        self.cfg = policy
        self.ramp = ramp or RampConfig()
        self.ops: ProcOps = ops or RealOps()
        self.events = events or EventLog(None)
        self.stop_file = stop_file
        self.on_step = on_step
        self.on_tick = on_tick
        self.clock = clock
        self.sleep = sleep
        self.id_prefix = id_prefix
        self.headroom = headroom
        self.instances: dict[str, Instance] = {}
        self.state = State()
        self.step_idx = 0
        self.next_index = 0
        self.start_failures = 0
        self.done: str | None = None
        self.stopping = False
        self.baseline_avail_kb: int | None = None
        self._last_pss = float("-inf")
        self._start_times: list[float] = []
        self._announced_stop = False
        self._changed_at = 0.0

    # -- helpers ----------------------------------------------------------

    @property
    def target(self) -> int:
        return self.ramp.steps[min(self.step_idx, len(self.ramp.steps) - 1)]

    def live(self) -> list[Instance]:
        return [i for i in self.instances.values() if i.state != CLOSING]

    def _mem(self) -> Memory:
        s = self.ops.read_sys()
        avail = s.mem_available_kb
        room = self.headroom() if self.headroom is not None else None
        if room is not None:
            # the cgroup budget is a second guard: its headroom (less a 1 GB reserve) stands in
            # for MemAvailable above the close floor, so the same policy sheds before the
            # kernel would OOM-kill inside the scope
            avail = min(avail, self.cfg.close_floor_kb + room - CGROUP_RESERVE_KB)
        return Memory(avail, s.swap_used_kb)

    def _stop_requested(self) -> bool:
        return self.stop_file is not None and self.stop_file.exists()

    # -- process bookkeeping ----------------------------------------------

    def _adopt(self, inst: Instance, pid: int, role: str) -> None:
        if pid in inst.procs:
            return
        st = self.ops.starttime(pid)
        if st is not None:
            inst.procs[pid] = ProcRef(pid, st, role)

    def _discover(self, inst: Instance) -> None:
        self._adopt(inst, inst.handle.leader_pid, "leader")
        for role, pid in inst.handle.reported_pids().items():
            if pid != inst.handle.leader_pid:
                self._adopt(inst, pid, role)
        for pid in self.ops.descendants(inst.handle.leader_pid):
            self._adopt(inst, pid, "child")

    def _alive_refs(self, inst: Instance) -> list[ProcRef]:
        return [r for r in inst.procs.values() if self.ops.starttime(r.pid) == r.starttime]

    def _sample_pss(self, inst: Instance) -> list[procstat.ProcSample]:
        out = []
        for ref in self._alive_refs(inst):
            s = self.ops.sample(ref.pid)
            if s is not None and s.starttime == ref.starttime:
                out.append(s)
        return out

    # -- actions ----------------------------------------------------------

    def _start(self, now: float) -> None:
        idx = self.next_index
        self.next_index += 1
        inst_id = f"{self.id_prefix}{idx:03d}"
        try:
            handle = self.launcher.start(inst_id, idx)
        except OSError as e:
            self._start_failed(inst_id, f"launch error: {e}", None)
            return
        inst = Instance(inst_id, idx, handle, now, time.time())
        self.instances[inst_id] = inst
        self._discover(inst)
        self.events.log("start", id=inst_id, leader=handle.leader_pid, live=len(self.live()))

    def _start_failed(self, inst_id: str, why: str, hint: str | None) -> None:
        self.start_failures += 1
        self.events.log("start-failed", id=inst_id, why=why, hint=hint, n=self.start_failures)

    def _close(self, inst: Instance, reason: str, now: float) -> None:
        inst.state = CLOSING
        inst.closing_since = now
        inst.close_reason = reason
        inst.avail_at_close_kb = self._mem().avail_kb
        inst.pss_at_close_kb = inst.pss_kb
        leader = inst.procs.get(inst.handle.leader_pid)
        sent = leader is not None and signal_ref(self.ops, leader, signal.SIGTERM)
        self.events.log(
            "close",
            id=inst.id,
            reason=reason,
            pss_kb=inst.pss_kb,
            sigterm=sent,
            live=len(self.live()),
        )

    def _kill(self, inst: Instance, reason: str) -> None:
        inst.killed = True
        sent = [r.pid for r in self._alive_refs(inst) if signal_ref(self.ops, r, signal.SIGKILL)]
        self.events.log("kill", id=inst.id, reason=reason, pids=sent)

    # -- the tick ---------------------------------------------------------

    def _refresh(self, now: float) -> None:
        sample_pss = now - self._last_pss >= self.ramp.pss_interval_s
        if sample_pss:
            self._last_pss = now
        for inst in tuple(self.instances.values()):
            self._discover(inst)
            if sample_pss:
                inst.samples = self._sample_pss(inst)
                inst.pss_kb = sum(s.pss_kb for s in inst.samples)
            self._update_state(inst, now)

    def _update_state(self, inst: Instance, now: float) -> None:
        code = inst.handle.poll()
        if inst.state == STARTING:
            if code is not None:
                self._remove(inst, now, died=True, code=code)
            elif inst.handle.ready():
                inst.state = RUNNING
                inst.ready_at = now
                self._changed_at = now
                self._start_times.append(now - inst.started)
                self.start_failures = 0
                self.events.log("ready", id=inst.id, start_s=round(now - inst.started, 2))
            elif now - inst.started > self.ramp.start_timeout_s:
                self.events.log("start-timeout", id=inst.id, hint=inst.handle.hint())
                self._start_failed(inst.id, "start-timeout", inst.handle.hint())
                self._close(inst, "start-timeout", now)
        elif inst.state == RUNNING:
            if code is not None:
                self._remove(inst, now, died=True, code=code)
        elif not self._alive_refs(inst) and code is not None:
            self._remove(inst, now, died=False, code=code)

    def _remove(self, inst: Instance, now: float, *, died: bool, code: int | None) -> None:
        stragglers = self._alive_refs(inst)
        was_starting = inst.state == STARTING
        if died and stragglers:
            # the leader is gone but its children still run: close them as part of the instance
            inst.state = CLOSING
            inst.closing_since = now
            inst.close_reason = "leader-died"
            self.events.log("died", id=inst.id, code=code, orphans=[r.pid for r in stragglers])
            if was_starting:
                self._start_failed(inst.id, f"exited with {code} before ready", inst.handle.hint())
            return
        if died:
            hint = inst.handle.hint()
            self.events.log("died", id=inst.id, code=code, hint=hint)
            if was_starting:
                self._start_failed(inst.id, f"exited with {code} before ready", hint)
        else:
            mem = self._mem()
            self.events.log(
                "closed",
                id=inst.id,
                reason=inst.close_reason,
                close_s=round(now - (inst.closing_since or now), 2),
                killed=inst.killed,
                code=code,
                pss_kb=inst.pss_at_close_kb,
                avail_before_kb=inst.avail_at_close_kb,
                avail_after_kb=mem.avail_kb,
                returned_kb=mem.avail_kb - (inst.avail_at_close_kb or mem.avail_kb),
            )
        self._changed_at = now
        del self.instances[inst.id]

    def tick(self) -> None:
        now = self.clock()
        self._refresh(now)
        mem = self._mem()
        if self.baseline_avail_kb is None:
            self.baseline_avail_kb = mem.avail_kb
        stop = self.stopping or self._stop_requested()
        if stop and not self._announced_stop:
            self._announced_stop = True
            self.stopping = True
            self.events.log("stop", via="stop-file" if self._stop_requested() else "request")
        cfg = self.cfg
        if self.start_failures >= self.ramp.max_start_failures and not stop:
            self.done = self.done or "start-failures"
            stop = self.stopping = True
        target = 0 if self.done else self.target
        before = self.state
        d = decide(
            now, mem, [i.as_inst() for i in self.instances.values()], target, cfg, self.state, stop
        )
        self.state = d.state
        if d.state.tripped and not before.tripped:
            self.events.log(
                "guard-trip",
                avail_kb=mem.avail_kb,
                swap_used_kb=mem.swap_used_kb,
                live=len(self.live()),
            )
        for act in d.actions:
            self._apply(act, now)
        self._advance(now, mem)
        if self.on_tick is not None:
            self.on_tick(self)

    def _apply(self, act: Any, now: float) -> None:
        if isinstance(act, Start):
            self._start(now)
        elif isinstance(act, Close):
            inst = self.instances.get(act.id)
            if inst is not None:
                self._close(inst, act.reason, now)
        elif isinstance(act, Kill):
            inst = self.instances.get(act.id)
            if inst is not None:
                self._kill(inst, act.reason)

    # -- the ramp ---------------------------------------------------------

    def _step_record(self, now: float, note: str) -> dict[str, Any]:
        sys_ = self.ops.read_sys()
        rows = []
        for inst in self.instances.values():
            if inst.state != RUNNING:
                continue
            procs = self._sample_pss(inst)
            rows.append(
                {"id": inst.id, "procs": procs, "ups": inst.handle.ups(), "ready_at": inst.ready_at}
            )
        return {
            "n": len(rows),
            "target": self.target,
            "note": note,
            "t": now,
            "sys": sys_,
            "baseline_avail_kb": self.baseline_avail_kb,
            "instances": rows,
            "start_s": list(self._start_times),
        }

    def _advance(self, now: float, mem: Memory) -> None:
        if self.done or self.stopping:
            return
        live = self.live()
        settled = (
            bool(live)
            and not any(i.state != RUNNING for i in self.instances.values())
            and now - self._changed_at >= self.ramp.settle_s
        )
        if self.state.tripped and not self.cfg.retry_after_trip:
            if settled and mem.avail_kb >= self.cfg.close_floor_kb:
                self._finish_step(now, "post-guard")
                self.done = "guard"
            return
        if self.state.blocked:
            if settled:
                self._finish_step(now, "add-floor")
                self.done = "add-floor"
            return
        if settled and len(live) == self.target:
            self._finish_step(now, "steady")
            self.step_idx += 1
            if self.step_idx >= len(self.ramp.steps):
                self.done = "ramp-complete"

    def _finish_step(self, now: float, note: str) -> None:
        rec = self._step_record(now, note)
        self.events.log(
            "step",
            n=rec["n"],
            target=rec["target"],
            note=note,
            avail_kb=rec["sys"].mem_available_kb,
        )
        if self.on_step is not None:
            self.on_step(rec)

    # -- running ----------------------------------------------------------

    def run(self) -> dict[str, Any]:
        t0 = self.clock()
        self.events.log("begin", steps=list(self.ramp.steps), policy=self.cfg.__dict__)
        while not self.done and self.clock() - t0 < self.ramp.max_seconds:
            if self._stop_requested():
                self.done = "stop-file"
                break
            self.tick()
            self.sleep(self.ramp.tick_s)
        if self.done is None:
            self.done = "max-seconds"
        if self.ramp.probe_close and not self.state.tripped:
            self.probe_close()
        self.drain()
        summary = {
            "done": self.done,
            "tripped": self.state.tripped,
            "steps_completed": self.step_idx,
            "baseline_avail_kb": self.baseline_avail_kb,
        }
        self.events.log("end", **summary)
        return summary

    def probe_close(self) -> None:
        """Close the newest instance on its own and wait: what one graceful close costs."""
        running = [i for i in self.instances.values() if i.state == RUNNING]
        if not running:
            return
        victim = max(running, key=lambda i: i.started)
        t0 = self.clock()
        self._refresh(t0)
        self._close(victim, "probe", t0)
        while victim.id in self.instances and self.clock() - t0 < self.ramp.drain_timeout_s:
            self.sleep(self.ramp.tick_s)
            now = self.clock()
            self._refresh(now)
            if (
                victim.id in self.instances
                and now - t0 >= self.cfg.kill_after_s
                and not victim.killed
            ):
                self._kill(victim, "close-timeout")

    def drain(self) -> None:
        """Close everything that is left, newest first, and wait for it to be gone."""
        self.stopping = True
        t0 = self.clock()
        while self.instances and self.clock() - t0 < self.ramp.drain_timeout_s:
            self.tick()
            self.sleep(self.ramp.tick_s)
        for inst in self.instances.values():
            self._kill(inst, "drain-timeout")
        self.instances.clear()


# -- a Launcher for subprocesses that print JSON lines --------------------------


class SubprocessHandle:
    """A leader subprocess whose stdout is a JSON-lines file (see live/scale/bot.py)."""

    def __init__(
        self, proc: subprocess.Popen, log_path: Path, clock: Callable[[], float] = time.time
    ):
        self.proc = proc
        self.leader_pid = proc.pid
        self.log_path = log_path
        self.clock = clock
        self._offset = 0
        self._pids: dict[str, int] = {}
        self._ready = False
        self._ticks: list[tuple[float, float]] = []  # (wall, game progress in ticks)
        self._log_ups: float | None = None  # from the GUI game's autosave log lines

    def _pump(self) -> None:
        try:
            with self.log_path.open("rb") as fh:
                fh.seek(self._offset)
                chunk = fh.read()
        except FileNotFoundError:
            return
        end = chunk.rfind(b"\n")
        if end < 0:
            return
        self._offset += end + 1
        for line in chunk[: end + 1].splitlines():
            try:
                ev = json.loads(line)
            except ValueError:
                continue
            if isinstance(ev, dict):
                self._on_event(ev)

    def _on_event(self, ev: dict[str, Any]) -> None:
        kind = ev.get("event")
        if kind == "ready":
            self._ready = True
            self._pids = {k: int(v) for k, v in (ev.get("pids") or {}).items() if v}
        elif kind == "tick":
            self._log_ups = self._ups_from_autosaves(ev) or self._log_ups
            progress = ev.get("tick")
            if progress is None and ev.get("autosaves") is not None:
                progress = ev["autosaves"] * 3600
            if progress is not None and ev.get("wall") is not None:
                self._ticks.append((float(ev["wall"]), float(progress)))
                del self._ticks[:-24]

    @staticmethod
    def _ups_from_autosaves(ev: dict[str, Any]) -> float | None:
        """UPS from a GUI game's autosave log times (seconds since the game started).

        An autosave comes every `ticks_per_autosave` game ticks, so the gap between the
        last ones is that many ticks of wall time. A game that has gone longer than
        that gap without one is bounded by the time since the last.
        """
        times, per = ev.get("autosave_s") or [], ev.get("ticks_per_autosave")
        if len(times) < 2 or not per or times[-1] <= times[0]:
            return None
        ups = (len(times) - 1) * per / (times[-1] - times[0])
        since = (ev.get("log_s") or times[-1]) - times[-1]
        if since > per / ups:
            ups = min(ups, per / since)
        return ups

    def poll(self) -> int | None:
        return self.proc.poll()

    def ready(self) -> bool:
        self._pump()
        return self._ready

    def reported_pids(self) -> dict[str, int]:
        self._pump()
        return dict(self._pids)

    def ups(self) -> float | None:
        """Game ticks per wall second over the last minute of reports."""
        self._pump()
        if self._log_ups is not None:
            return self._log_ups
        pts = [p for p in self._ticks if p[0] >= (self._ticks[-1][0] - 60.0)] if self._ticks else []
        if len(pts) < 2 or pts[-1][0] <= pts[0][0]:
            return None
        return (pts[-1][1] - pts[0][1]) / (pts[-1][0] - pts[0][0])

    def hint(self) -> str:
        try:
            lines = self.log_path.read_text(errors="replace").strip().splitlines()
        except FileNotFoundError:
            return ""
        return " | ".join(lines[-3:])[-400:]


class SubprocessLauncher:
    """Spawns `argv_for(inst_id, index)` as a new session with stdout to <logdir>/<id>.jsonl."""

    def __init__(
        self,
        argv_for: Callable[[str, int], Sequence[str]],
        log_dir: Path,
        env: dict[str, str] | None = None,
        popen: Callable[..., subprocess.Popen] = subprocess.Popen,
    ):
        self.argv_for = argv_for
        self.log_dir = log_dir
        self.env = env
        self.popen = popen

    def start(self, inst_id: str, index: int) -> SubprocessHandle:
        self.log_dir.mkdir(parents=True, exist_ok=True)
        path = self.log_dir / f"{inst_id}.jsonl"
        err = self.log_dir / f"{inst_id}.err"
        with path.open("wb") as out, err.open("wb") as errf:
            proc = self.popen(
                list(self.argv_for(inst_id, index)),
                stdin=subprocess.DEVNULL,
                stdout=out,
                stderr=errf,
                env=self.env,
                start_new_session=True,
            )
        return SubprocessHandle(proc, path)
