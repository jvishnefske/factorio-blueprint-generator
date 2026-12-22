"""One orchestrator job attempt: boot (or resume) a headless game and play the job.

``python -m live.orch.worker RUN_DIR`` - started by the daemon (live/orch/daemon.py)
with ``RUN_DIR/run.json`` describing the job; speaks the file protocol of
live/orch/protocol.py. What it does per kind:

``mission`` / ``trace``
    The job's mission (``<job_dir>/mission.json``: the given file, or compiled at
    the first attempt, sliced to the asked milestones) runs through the
    unmodified Engine on the headless backend, journal in
    ``<job_dir>/journal.jsonl``. ``trace`` also records one row per simulated
    tick into ``<job_dir>/trace.jsonl`` (HeadlessBackend.trace_on; main's
    live/tracer.py is the GUI's memory-poll watchpoint and does not apply to a
    headless game, so this is the hook).
``rollout``
    ``module:function`` is called as ``function(backend, budget)`` (see
    :class:`Budget`); it must call ``budget.point()`` between actions - the only
    places it can be checkpointed, preempted or stopped by its budget.

Checkpoints (live/orch/ckpt.py) are taken only at step boundaries, where the game
is paused and the engine is between steps: before a step when a stop was asked
(SIGUSR1/SIGTERM -> ``preempt``), when the last milestone was completed
(``milestone``), when ``checkpoint_every_ticks`` passed since the last one
(``periodic``), and once at the end (``final``). A checkpoint taken before step S
records ``next_step = S``; the resume boots a new server on its save and runs
``Engine.run(resume=True, start_at=S)`` with the journal as it was at the save.
"""

from __future__ import annotations

import fcntl
import importlib
import json
import shutil
import signal
import sys
import time
import traceback
from contextlib import contextmanager
from pathlib import Path

from live.orch import ckpt
from live.orch import protocol as P
from live.orch.runner import PIDFILE

JOB_LOCK = ".worker.lock"
EXIT_CODES = {P.OUT_DONE: 0, P.OUT_PREEMPTED: 0, P.OUT_CANCELLED: 0, P.OUT_FAILED: 1}
#: Seconds between progress events (at most one per step otherwise).
PROGRESS_EVERY = 1.0
#: Oracle dump settings that let the compiler find a steam-plant shore (HEADLESSBACKEND.md).
ORACLE_RADIUS, ORACLE_WATER_CAP = 300, 20000


class Stop(Exception):
    """Unwinds the Engine at a step boundary. `why`: preempt, cancel or budget."""

    def __init__(self, why: str):
        super().__init__(why)
        self.why = why


@contextmanager
def file_lock(path: Path):
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w") as fh:
        fcntl.flock(fh, fcntl.LOCK_EX)
        try:
            yield
        finally:
            fcntl.flock(fh, fcntl.LOCK_UN)


def journal_outcome(journal: Path) -> dict[str, dict]:
    """The last journal entry per step id (a crash's half line skipped)."""
    out: dict[str, dict] = {}
    if not journal.exists():
        return out
    for line in journal.read_text().splitlines():
        try:
            entry = json.loads(line)
        except json.JSONDecodeError:
            continue
        if entry.get("step"):
            out[entry["step"]] = entry
    return out


class Budget:
    """What a rollout gets besides the backend: limits, its args, and its saved state.

    ``state`` is the rollout's own dict; it is written into every checkpoint and
    handed back on resume, so a deterministic rollout continues exactly.
    """

    def __init__(self, worker: Worker, args: dict, state: dict):
        self._worker = worker
        self.args = args
        self.state = state

    @property
    def ticks_left(self) -> int | None:
        return self._worker.ticks_left()

    def point(self) -> None:
        """A safe point: checkpoint / stop here if asked (raises Stop to unwind)."""
        self._worker.boundary(next_step=None)

    def run_ticks(self, n: int, chunk: int = 600) -> int:
        """Advance `n` ticks in chunks, with a safe point before each chunk."""
        done = 0
        while done < n:
            self.point()
            left = self.ticks_left
            step = min(chunk, n - done, left if left is not None else chunk)
            if step <= 0:
                raise Stop("budget")
            done += self._worker.backend.console.run_ticks(step)
        return done


class Worker:
    def __init__(self, run: dict, log=None, clock=time.time, boot=None):
        self.run = run
        self.run_dir = Path(run["run_dir"])
        self.job_dir = Path(run["job_dir"])
        self.spec: dict = run["spec"]
        self.kind: str = run["kind"]
        self.cfg: dict = run.get("config") or {}
        self.root = Path(run.get("headless_root") or self.job_dir.parent.parent)
        self.clock = clock
        self._log = log
        self._boot = boot  # tests: (save, state) -> backend
        self.backend = None
        self.stop_request: str | None = None
        self.mission = None
        self.mission_path = self.job_dir / "mission.json"
        self.journal = self.job_dir / "journal.jsonl"
        self.trace_path = self.job_dir / "trace.jsonl"
        self.job_start_tick = 0
        self.wall_before = 0.0  # wall seconds earlier attempts spent
        self.t_started = clock()
        self.last_ckpt_tick: int | None = None
        self.pending_milestone: str | None = None
        self.last_milestone: str | None = None
        self.played: list[str] = []
        self.rollout_state: dict = {}
        self._progress_at = 0.0
        self._progress_tick = 0
        self.last_checkpoint: str | None = None
        #: The result of a job resumed from its own final checkpoint (nothing to play).
        self.completed: dict | None = None
        self.final_result: dict | None = None
        self._lock = None

    # -- plumbing -------------------------------------------------------------

    def log(self, msg: str) -> None:
        if self._log is not None:
            self._log(msg)
        else:
            print(msg, flush=True)

    def event(self, ev: str, **fields) -> None:
        P.append_event(self.run_dir, ev, **fields)

    def install_signals(self) -> None:
        def ask(why):
            def handler(signum, frame):
                # cancel wins over a checkpoint-stop; never downgrade it
                if self.stop_request != "cancel":
                    self.stop_request = why
                self.log(f"[worker] signal {signum}: {why} at the next step boundary")

            return handler

        signal.signal(signal.SIGUSR1, ask("preempt"))
        signal.signal(signal.SIGTERM, ask("preempt"))
        signal.signal(signal.SIGINT, ask("cancel"))

    @property
    def tick(self) -> int:
        return int(self.backend.console.tick)

    def wall_used(self) -> float:
        return self.wall_before + (self.clock() - self.t_started)

    def ticks_left(self) -> int | None:
        limit = (self.spec.get("budget") or {}).get("ticks")
        if not limit:
            return None
        return max(0, int(limit) - (self.tick - self.job_start_tick))

    def budget_spent(self) -> bool:
        budget = self.spec.get("budget") or {}
        left = self.ticks_left()
        if left is not None and left <= 0:
            return True
        wall = budget.get("wall")
        return bool(wall) and self.wall_used() >= float(wall)

    # -- the mission ------------------------------------------------------------

    def prepare_mission(self):
        from live.mission import Mission

        if not self.mission_path.exists():
            if self.spec.get("mission"):
                mission = Mission.load(self.spec["mission"])
            else:
                mission = self.compile()
            mission = self.sliced(mission)
            mission.validate()
            tmp = self.mission_path.with_suffix(".tmp")
            mission.save(tmp)
            tmp.replace(self.mission_path)
        self.mission = Mission.load(self.mission_path)
        return self.mission

    def sliced(self, mission):
        from live.mission import Mission

        tags = self.spec.get("milestones")
        through = self.spec.get("through")
        if through:
            order = mission.milestones()
            if through not in order:
                raise ValueError(f"{through} is not a milestone of {mission.name} ({order})")
            tags = order[: order.index(through) + 1]
        if not tags:
            return mission
        steps = [s for s in mission.steps if s.milestone in tags]
        if not steps:
            raise ValueError(f"no steps in milestones {tags}")
        return Mission(name=f"{mission.name}:{'+'.join(tags)}", steps=steps, meta=mission.meta)

    def compile(self):
        """``spec.compile`` -> a mission, through live/speedrun.py's own compile command."""
        from live import speedrun
        from live.mission import Mission

        comp = dict(self.spec["compile"])
        if comp.get("oracle") == "auto":
            comp["oracle"] = str(self.auto_oracle())
        out = self.job_dir / "compiled.json"
        argv = ["compile", "--out", str(out)]
        for key, val in comp.items():
            flag = "--" + key.replace("_", "-")
            if val is True:
                argv.append(flag)
            elif val not in (False, None):
                argv += [flag, str(val)]
        self.log(f"[worker] compiling: {' '.join(argv)}")
        if speedrun.main(argv) != 0:
            raise RuntimeError(f"compile failed: {argv}")
        return Mission.load(out)

    def auto_oracle(self) -> Path:
        """The seed's map as the compiler wants it, dumped once per root and seed."""
        from live import headless_server as hs
        from live import oracle

        seed = int(self.spec.get("seed", hs.SEED))
        path = self.root / "base" / f"map-{seed}.json"
        with file_lock(self.root / "base" / ".lock"):
            if not path.exists():
                save = hs.ensure_base_save(self.root, seed)
                dump = oracle.dump_map(
                    save,
                    self.root / "base" / f"oracle-work-{seed}",
                    radius=ORACLE_RADIUS,
                    water_cap=ORACLE_WATER_CAP,
                )
                path.write_text(json.dumps(dump))
        return path

    # -- booting ------------------------------------------------------------------

    def boot(self, save: Path, state: dict | None):
        if self._boot is not None:
            return self._boot(save, state)
        from live.headless_backend import HeadlessBackend

        return HeadlessBackend.boot(
            self.run_dir / "game", save, self.root, log=self.log, state=state
        )

    def base_save(self) -> Path:
        from live import headless_server as hs

        with file_lock(self.root / "base" / ".lock"):
            return hs.ensure_base_save(self.root, int(self.spec.get("seed", hs.SEED)))

    def start_game(self) -> str | None:
        """Boot the game (fresh, or on a checkpoint); returns the resume step id."""
        # The daemon passes a job's own newest checkpoint, or on its first run
        # spec.start_from (any job's checkpoint); the manifest says whose it is.
        resume = self.run.get("resume") or self.spec.get("start_from")
        if not resume:
            self.backend = self.boot(self.base_save(), None)
            self.job_start_tick = self.tick
            self.journal.unlink(missing_ok=True)
            self.trace_path.unlink(missing_ok=True)
            return None
        manifest = ckpt.load(Path(resume))
        cdir = Path(resume)
        # job ids restart at 1 in every orchestrator root; the job directory is unique
        if "job_dir" in manifest:
            from_other = manifest["job_dir"] != str(self.job_dir)
        else:  # an older manifest
            from_other = manifest.get("job_id") != self.run.get("job_id")
        state = json.loads((cdir / ckpt.BACKEND).read_text())
        rollout = state.pop("rollout", None)
        same_plan = True
        if self.kind in ("mission", "trace"):
            ours = ckpt.sha256_file(self.mission_path)
            same_plan = manifest.get("mission_sha256") == ours
            if not from_other and not same_plan:
                raise RuntimeError(
                    f"{cdir}: its mission hash {manifest.get('mission_sha256')} is not "
                    f"this job's {ours}; refusing to resume a different plan"
                )
        self.backend = self.boot(cdir / ckpt.SAVE, state)
        self.log(f"[worker] resumed from {cdir} at tick {self.tick}")
        if from_other:
            # A new job on another job's game: its own clock and records start here.
            self.job_start_tick = self.tick
            self.journal.unlink(missing_ok=True)
            self.trace_path.unlink(missing_ok=True)
            if same_plan and self.kind in ("mission", "trace"):
                shutil.copyfile(cdir / ckpt.JOURNAL, self.journal)
                self.played = list(manifest.get("steps_played") or [])
                return manifest.get("next_step")
            return None
        if manifest.get("reason") == "final" and manifest.get("result") is not None:
            self.completed = manifest["result"]
        self.job_start_tick = int(manifest.get("job_start_tick", self.tick))
        self.wall_before = float(manifest.get("wall_used", 0.0))
        self.last_ckpt_tick = int(manifest["tick"])
        self.last_milestone = manifest.get("milestone")
        self.played = list(manifest.get("steps_played") or [])
        self.rollout_state = rollout or {}
        shutil.copyfile(cdir / ckpt.JOURNAL, self.journal)
        offset = int(manifest.get("trace_offset") or 0)
        if self.trace_path.exists():
            with self.trace_path.open("r+b") as fh:
                fh.truncate(offset)
        return manifest.get("next_step")

    # -- checkpoints ----------------------------------------------------------------

    def drain_trace(self) -> None:
        if self.kind != "trace":
            return
        rows = self.backend.trace_drain()
        if rows:
            with self.trace_path.open("a") as fh:
                for row in rows:
                    fh.write(json.dumps(row) + "\n")

    def checkpoint(self, reason: str, next_step: str | None) -> Path:
        self.drain_trace()
        tick = self.tick
        save = self.backend.console.save_game(f"ck-{tick}-{reason}")
        verified = sorted(
            s for s, e in journal_outcome(self.journal).items() if e.get("status") == "verified"
        )
        backend_state = dict(self.backend.state())
        if self.kind == "rollout":
            backend_state["rollout"] = self.rollout_state
        from live.perf import provenance

        meta = {
            "job_id": self.run.get("job_id"),
            "job_dir": str(self.job_dir),
            "kind": self.kind,
            "seed": self.spec.get("seed"),
            "next_step": next_step,
            "steps_played": list(self.played),
            "steps_verified": verified,
            "milestone": self.last_milestone,
            "job_start_tick": self.job_start_tick,
            "wall_used": round(self.wall_used(), 3),
            "trace_offset": self.trace_path.stat().st_size if self.trace_path.exists() else 0,
            "compile": self.spec.get("compile")
            or (self.mission.meta.get("config") if self.mission else None),
            "mission_source": self.spec.get("mission"),
            "provenance": provenance(),
        }
        if reason == "final":
            meta["result"] = self.final_result
        path, digest = ckpt.write(
            self.job_dir / "checkpoints",
            tick=tick,
            reason=reason,
            save=save,
            journal=self.journal if self.journal.exists() else None,
            mission=self.mission_path if self.mission_path.exists() else None,
            backend=backend_state,
            meta=meta,
            run_id=self.run.get("run_id"),
        )
        save.unlink(missing_ok=True)
        self.last_ckpt_tick = tick
        self.last_checkpoint = str(path)
        self.event(
            "checkpoint",
            path=str(path),
            tick=tick,
            reason=reason,
            milestone=self.last_milestone,
            steps_verified=len(verified),
            manifest_sha256=digest,
        )
        self.log(f"[worker] checkpoint {reason} at tick {tick}: {path.name}")
        return path

    def progress(self, step: str | None, force: bool = False) -> None:
        now = self.clock()
        every = float(self.cfg.get("progress_seconds", PROGRESS_EVERY))
        if not force and now - self._progress_at < every:
            return
        tick = self.tick
        dt = now - self._progress_at if self._progress_at else now - self.t_started
        rate = (tick - self._progress_tick) / dt if dt > 0 and self._progress_tick else 0.0
        self._progress_at, self._progress_tick = now, tick
        self.event(
            "progress",
            tick=tick,
            ticks_per_s=round(rate, 1),
            step=step,
            milestone=self.last_milestone,
        )

    def boundary(self, next_step: str | None) -> None:
        """Between two steps: checkpoint and/or stop as asked. Raises Stop to unwind."""
        self.progress(next_step)
        if self.stop_request == "cancel":
            raise Stop("cancel")
        if self.stop_request == "preempt":
            # At a milestone boundary the stop's checkpoint is that milestone's
            # (rotation keeps milestone checkpoints; a resume would not write it).
            reason = "milestone" if self.pending_milestone else "preempt"
            self.pending_milestone = None
            self.checkpoint(reason, next_step)
            raise Stop("preempt")
        if self.budget_spent():
            raise Stop("budget")
        if self.pending_milestone and self.cfg.get("checkpoint_milestones", True):
            self.pending_milestone = None
            self.checkpoint("milestone", next_step)
            return
        every = self.spec.get("checkpoint_every_ticks") or self.cfg.get("checkpoint_every_ticks")
        if every and self.last_ckpt_tick is not None and self.tick - self.last_ckpt_tick >= every:
            self.checkpoint("periodic", next_step)

    # -- kinds ------------------------------------------------------------------------

    def run_mission(self, start_at: str | None) -> dict:
        from live.checkpoint import milestones_done

        mission = self.mission
        last_of: dict[str, str] = {}
        for step in mission.steps:
            last_of[step.milestone] = step.id
        if self.kind == "trace":
            self.backend.trace_on()
        engine = self.backend.engine(journal=self.journal, log=self.log)

        def before_step(step) -> None:
            self.boundary(step.id)

        def on_step(step, result) -> None:
            self.played.append(step.id)
            self.drain_trace()
            if last_of.get(step.milestone) == step.id:
                verified = {
                    s
                    for s, e in journal_outcome(self.journal).items()
                    if e.get("status") == "verified"
                }
                if step.milestone in milestones_done(mission, verified):
                    self.last_milestone = step.milestone
                    self.pending_milestone = step.milestone
                    self.event("milestone", milestone=step.milestone, tick=self.tick)

        budget_hit = False
        aborted = None
        try:
            report = engine.run(
                mission, resume=True, on_step=on_step, before_step=before_step, start_at=start_at
            )
            aborted = report.aborted_at
        except Stop as stop:
            if stop.why != "budget":
                raise
            budget_hit = True
        outcome = journal_outcome(self.journal)
        verified = {s for s, e in outcome.items() if e.get("status") == "verified"}
        counts: dict[str, int] = {}
        for entry in outcome.values():
            counts[entry["status"]] = counts.get(entry["status"], 0) + 1
        return {
            "ok": not budget_hit and aborted is None and len(verified) == len(mission.steps),
            "mission": mission.name,
            "steps": counts,
            "steps_total": len(mission.steps),
            "milestones": milestones_done(mission, verified),
            "aborted_at": aborted,
            "budget_exhausted": budget_hit,
        }

    def run_rollout(self) -> dict:
        module, _, func = self.spec["entry"].partition(":")
        fn = getattr(importlib.import_module(module), func)
        budget = Budget(self, dict(self.spec.get("args") or {}), self.rollout_state)
        self.rollout_state = budget.state
        try:
            value = fn(self.backend, budget)
            budget_hit = False
        except Stop as stop:
            if stop.why != "budget":
                raise
            value, budget_hit = None, True
        return {"ok": True, "rollout": value, "budget_exhausted": budget_hit}

    # -- the attempt ------------------------------------------------------------------

    def finish(self, outcome: str, result: dict | None = None, error: str | None = None) -> int:
        tick = None
        if self.backend is not None:
            try:
                tick = self.tick
            except Exception:  # the game is gone; the exit record still goes out
                tick = None
        P.write_json_atomic(
            self.run_dir / P.EXIT,
            {
                "outcome": outcome,
                "tick": tick,
                "result": result,
                "error": error,
                "checkpoint": self.last_checkpoint,
            },
        )
        return EXIT_CODES[outcome]

    def claim(self) -> bool:
        """Record this process's PID and take the job's lock (False: someone has it).

        The PID file lets a restarted daemon adopt a worker its predecessor
        started but died before recording. The lock makes sure two workers never
        play one job (its journal, trace and checkpoints) at once, whatever a
        crash left behind.
        """
        self.run_dir.mkdir(parents=True, exist_ok=True)
        (self.run_dir / PIDFILE).write_text(str(_pid()))
        self.job_dir.mkdir(parents=True, exist_ok=True)
        self._lock = (self.job_dir / JOB_LOCK).open("w")
        try:
            fcntl.flock(self._lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            self._lock.close()
            self._lock = None
            return False
        return True

    def release(self) -> None:
        if self._lock is not None:
            fcntl.flock(self._lock, fcntl.LOCK_UN)
            self._lock.close()
            self._lock = None

    def main(self) -> int:
        if not self.claim():
            # Not a failure of the job: it goes back to the queue and tries again.
            return self.finish(P.OUT_PREEMPTED, error="another worker holds this job")
        try:
            if self.kind in ("mission", "trace"):
                self.prepare_mission()
            start_at = self.start_game()
            if self.last_ckpt_tick is None:
                self.last_ckpt_tick = self.tick
            server_pid = getattr(self.backend.console, "pid", None)
            self.event("started", pid=_pid(), server_pid=server_pid, tick=self.tick)
            self._progress_tick = self.tick
            if self.completed is not None:
                # resumed from this job's own final checkpoint: it already finished
                self.log("[worker] the checkpoint is the job's final one: nothing left to play")
                return self.finish(P.OUT_DONE, self.completed)
            if self.kind in ("mission", "trace"):
                result = self.run_mission(start_at)
            else:
                result = self.run_rollout()
            self.played_out(result)
            self.final_result = result
            self.checkpoint("final", None)
            self.progress(None, force=True)
            return self.finish(P.OUT_DONE, result)
        except Stop as stop:
            if stop.why == "preempt":
                return self.finish(P.OUT_PREEMPTED)
            return self.finish(P.OUT_CANCELLED)
        except Exception as exc:
            self.log(traceback.format_exc())
            return self.finish(P.OUT_FAILED, error=f"{type(exc).__name__}: {exc}")
        finally:
            if self.backend is not None:
                try:
                    self.backend.close()
                except Exception as exc:  # the process exits anyway
                    self.log(f"[worker] closing the game raised {exc!r}")
            self.release()

    def played_out(self, result: dict) -> None:
        """Stamp the result with clock, ticks, wall and provenance; write final.json."""
        from live.perf import provenance

        tick = self.tick
        wall = self.wall_used()
        game_ticks = tick - self.job_start_tick
        final = self.backend.observe().as_dict()
        (self.job_dir / "final.json").write_text(json.dumps(final, indent=1, sort_keys=True))
        result.update(
            tick=tick,
            game_ticks=game_ticks,
            wall_seconds=round(wall, 3),
            ticks_per_s=round(game_ticks / wall, 1) if wall > 0 else None,
            final=str(self.job_dir / "final.json"),
            journal=str(self.journal) if self.journal.exists() else None,
            trace=str(self.trace_path) if self.trace_path.exists() else None,
            provenance=provenance(),
        )


def _pid() -> int:
    import os

    return os.getpid()


def main(argv: list[str] | None = None) -> int:
    import tempfile

    from factorio_bot.safepath import SCRATCH_ROOT, confined

    argv = sys.argv[1:] if argv is None else argv
    if len(argv) != 1:
        print("usage: python -m live.orch.worker RUN_DIR", file=sys.stderr)
        return 2
    run_dir = confined(argv[0], SCRATCH_ROOT, tempfile.gettempdir())
    run = json.loads((run_dir / P.RUN_JSON).read_text())
    worker = Worker(run)
    worker.install_signals()
    return worker.main()


if __name__ == "__main__":
    sys.exit(main())
