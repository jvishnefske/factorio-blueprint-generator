"""In-process fakes for the orchestrator tests: a virtual clock and a FakeRunner.

A fake job is a ``rollout`` spec with ``"entry": "fake:job"`` and ``"args"``:

    ticks            T, the job is done at this tick
    rate             ticks per virtual second
    checkpoint_every K, a periodic checkpoint at every multiple of K (0: none)
    milestones       [tick, ...]: a milestone checkpoint + event at each
    stop_latency     seconds from SIG_CHECKPOINT_STOP / SIG_CANCEL to the exit
    fail             exit 'failed' at the first poll
    vanish_at        the worker disappears at this tick without an exit record
                     (in attempt ``vanish_attempt``, default 1): a crash -> LOST

A fake worker writes the real protocol files (events.jsonl, exit.json) into its
run directory and real checkpoint directories (ckpt.write, a tiny valid zip as
the save) under ``<job_dir>/checkpoints``, so the daemon's recovery path reads
exactly what a real worker would leave behind. It only advances when it is
looked at (polled, signalled, or :meth:`FakeRunner.advance_all`), always to the
virtual clock's current time, so everything is deterministic.
"""

from __future__ import annotations

import zipfile
from pathlib import Path

from live.orch import ckpt
from live.orch import protocol as P
from live.orch.runner import LOST, SIG_CANCEL, SIG_CHECKPOINT_STOP


class Clock:
    def __init__(self, t: float = 1000.0):
        self.t = float(t)

    def __call__(self) -> float:
        return self.t

    def advance(self, dt: float) -> float:
        self.t += dt
        return self.t


def fake_spec(ticks=1000, rate=10, checkpoint_every=100, priority=5, **args) -> dict:
    return {
        "kind": "rollout",
        "entry": "fake:job",
        "priority": priority,
        "args": {"ticks": ticks, "rate": rate, "checkpoint_every": checkpoint_every, **args},
    }


class FakeProc:
    """One fake worker process (a run)."""

    def __init__(self, runner: FakeRunner, run_json: dict, pid: int):
        self.runner = runner
        self.run_json = run_json
        self.run_id = int(run_json["run_id"])
        self.job_id = int(run_json["job_id"])
        self.attempt = int(run_json["attempt"])
        self.run_dir = Path(run_json["run_dir"])
        self.job_dir = Path(run_json["job_dir"])
        self.pid = pid
        args = run_json["spec"].get("args", {})
        self.T = int(args.get("ticks", 1000))
        self.rate = float(args.get("rate", 10))
        self.every = int(args.get("checkpoint_every", 0))
        self.milestones = sorted(int(t) for t in args.get("milestones", []))
        self.latency = float(args.get("stop_latency", 0))
        self.fail = bool(args.get("fail", False))
        vanish_at = args.get("vanish_at")
        vanish_attempt = int(args.get("vanish_attempt", 1))
        self.vanish_at = (
            int(vanish_at) if vanish_at is not None and self.attempt == vanish_attempt else None
        )
        self.resume = run_json.get("resume")
        self.start_tick = int(ckpt.load(Path(self.resume))["tick"]) if self.resume else 0
        self.start_t = runner.clock()
        self.tick = self.start_tick
        self.last_ck = self.start_tick
        self.stop_at: float | None = None
        self.cancel_at: float | None = None
        self.started = False
        self.exited: str | None = None
        self.vanished = False
        self.checkpoints: list[tuple[int, str]] = []
        self.run_dir.mkdir(parents=True, exist_ok=True)

    # -- protocol output -----------------------------------------------------

    def _event(self, ev: str, **fields) -> None:
        P.append_event(self.run_dir, ev, **fields)

    def _exit(self, outcome: str, **fields) -> None:
        record = {
            "outcome": outcome,
            "tick": self.tick,
            "result": None,
            "error": None,
            "checkpoint": None,
        }
        record.update(fields)
        P.write_json_atomic(self.run_dir / P.EXIT, record)
        self.exited = outcome

    def _checkpoint(self, tick: int, reason: str, milestone: str | None = None) -> str:
        path, sha = ckpt.write(
            self.job_dir / "checkpoints",
            tick=tick,
            reason=reason,
            save=self.runner.save_zip(),
            journal=None,
            mission=None,
            backend={"tick": tick},
            meta={"job_id": self.job_id, "milestone": milestone},
            run_id=self.run_id,
        )
        self.checkpoints.append((tick, reason))
        self.last_ck = tick
        self._event(
            "checkpoint",
            path=str(path),
            tick=tick,
            reason=reason,
            milestone=milestone,
            steps_verified=None,
            manifest_sha256=sha,
        )
        return str(path)

    # -- simulation ----------------------------------------------------------

    def _tick_at(self, t: float) -> int:
        return min(self.T, self.start_tick + int(self.rate * (t - self.start_t)))

    def _run_to(self, target: int) -> None:
        """Advance the game to `target`, writing the checkpoints on the way."""
        marks = []
        if self.every > 0:
            k = (self.tick // self.every + 1) * self.every
            while k <= target:
                marks.append((k, "periodic", None))
                k += self.every
        marks += [(m, "milestone", f"ms{m}") for m in self.milestones if self.tick < m <= target]
        for tick, reason, ms in sorted(marks, key=lambda m: (m[0], m[1] != "milestone")):
            if tick >= self.T:
                continue  # the last tick ends the job instead
            self.tick = tick
            if ms is not None:
                self._event("milestone", milestone=ms, tick=tick)
            self._checkpoint(tick, reason, ms)
        if target != self.tick:
            self.tick = target
            self._event("progress", tick=target, ticks_per_s=self.rate * 60, step=f"t{target}")

    def advance(self) -> None:
        if self.exited or self.vanished:
            return
        now = self.runner.clock()
        if not self.started:
            self.started = True
            self._event("started", pid=self.pid, server_pid=None, tick=self.start_tick)
            if self.fail:
                self._exit(P.OUT_FAILED, error="fake failure")
                return
        if self.cancel_at is not None and now >= self.cancel_at:
            self._run_to(self._tick_at(self.cancel_at))
            self._exit(P.OUT_CANCELLED)
            return
        horizon = now if self.stop_at is None else min(now, self.stop_at)
        target = self._tick_at(horizon)
        if self.vanish_at is not None and target >= self.vanish_at:
            self._run_to(self.vanish_at)
            self.vanished = True
            return
        self._run_to(target)
        if self.tick >= self.T:
            self._exit(P.OUT_DONE, result={"ticks": self.T})
            return
        if self.stop_at is not None and now >= self.stop_at:
            path = self._checkpoint(self.tick, "preempt")
            self._exit(P.OUT_PREEMPTED, checkpoint=path)

    @property
    def end_tick(self) -> int:
        return self.tick


class FakeHandle:
    def __init__(self, proc: FakeProc, offset: int = 0):
        self.proc = proc
        self.run_id = proc.run_id
        self.pid = proc.pid
        self.reader = P.EventReader(proc.run_dir / P.EVENTS, offset)
        self.signals: list[str] = []

    def poll_events(self) -> list[dict]:
        self.proc.advance()
        return self.reader.read()

    def signal(self, what: str) -> None:
        self.signals.append(what)
        self.proc.runner.signals.append((self.run_id, what))
        proc = self.proc
        proc.advance()
        if proc.exited or proc.vanished:
            return
        now = proc.runner.clock()
        if what == SIG_CHECKPOINT_STOP:
            if proc.stop_at is None:
                proc.stop_at = now + proc.latency
        elif what == SIG_CANCEL:
            if proc.cancel_at is None:
                proc.cancel_at = now + proc.latency
        else:
            raise ValueError(what)
        proc.advance()

    def exit_record(self) -> dict | None:
        self.proc.advance()
        if self.proc.vanished:
            return dict(LOST)
        if self.proc.exited:
            return P.read_exit(self.proc.run_dir)
        return None


class FakeRunner:
    """The Runner protocol, in process, on a virtual clock."""

    def __init__(self, clock: Clock, fail_start: bool = False):
        self.clock = clock
        self.procs: dict[int, FakeProc] = {}  # run id -> proc
        self.signals: list[tuple[int, str]] = []
        self.adopted: list[int] = []
        self.fail_start = fail_start
        self._save: Path | None = None
        self._next_pid = 4_000_000

    def save_zip(self) -> Path:
        if self._save is None:
            raise RuntimeError("no job dir yet")
        return self._save

    def _ensure_save(self, job_dir: Path) -> None:
        if self._save is None or not self._save.exists():
            job_dir.mkdir(parents=True, exist_ok=True)
            self._save = job_dir / ".fake-save.zip"
            with zipfile.ZipFile(self._save, "w") as zf:
                zf.writestr("level.dat", b"fake factorio save")

    def start(self, run_json: dict) -> FakeHandle:
        if self.fail_start:
            raise OSError("no such worker")
        self._ensure_save(Path(run_json["job_dir"]))
        self._next_pid += 1
        proc = FakeProc(self, run_json, self._next_pid)
        self.procs[proc.run_id] = proc
        return FakeHandle(proc)

    def adopt(self, run_json: dict, pid: int | None, events_offset: int = 0) -> FakeHandle | None:
        proc = self.procs.get(int(run_json["run_id"]))
        if proc is None or proc.vanished or proc.exited or proc.pid != pid:
            return None
        self.adopted.append(proc.run_id)
        return FakeHandle(proc, events_offset)

    def advance_all(self) -> None:
        """Let every fake worker run up to now (as real processes would, unobserved)."""
        for proc in self.procs.values():
            proc.advance()

    # -- introspection -------------------------------------------------------

    def runs_of(self, job_id: int) -> list[FakeProc]:
        return sorted(
            (p for p in self.procs.values() if p.job_id == job_id), key=lambda p: p.run_id
        )

    def start_ticks(self, job_id: int) -> list[int]:
        return [p.start_tick for p in self.runs_of(job_id)]

    def ticks_done(self, job_id: int) -> int:
        return sum(p.end_tick - p.start_tick for p in self.runs_of(job_id))
