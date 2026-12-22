"""The orchestrator daemon: carries out CLI requests, watches workers, schedules.

One loop iteration (:meth:`Daemon.step`) is deterministic given the clock and
the runner, which is what the tests drive (tests/test_orch_daemon.py, with the
in-process FakeRunner on a virtual clock). :meth:`Daemon.run_forever` is the
real loop around it; :func:`run_daemon` the entry point the CLI calls.

Job state machine (``db`` states)::

    queued/preempted --start--> running
    running --preempt--> preempting --exit preempted--> preempted (requeued)
    running --pause--> pausing --exit preempted--> paused --resume--> preempted|queued
    running|preempting|pausing --cancel--> cancelling --exit--> cancelled
    queued|preempted --pause--> paused;  queued|preempted|paused --cancel--> cancelled
    any active --exit done/failed/cancelled--> done/failed/cancelled
    any active --worker vanished (lost)--> queued (recoveries+1)
    drain: running --> preempting (not counted as a preemption) --> preempted

Crash safety: everything the daemon knows is in the DB or in the run
directories (run.json, events.jsonl, exit.json, checkpoints). A restarted
daemon's :meth:`Daemon.recover` re-adopts live workers, processes exit records
written while it was down, requeues jobs whose worker vanished, and registers
checkpoints that reached the disk but not the DB.
"""

from __future__ import annotations

import contextlib
import fcntl
import importlib
import json
import os
import signal
import threading
import time
from pathlib import Path

from live.orch import ckpt, scheduler
from live.orch import protocol as P
from live.orch.db import (
    ACTIVE,
    CANCELLED,
    CANCELLING,
    DONE,
    FAILED,
    PAUSED,
    PAUSING,
    PREEMPTED,
    PREEMPTING,
    QUEUED,
    RUN_EXITED,
    RUN_LOST,
    RUN_RUNNING,
    RUNNABLE,
    RUNNING,
    TERMINAL,
    open_db,
)
from live.orch.runner import (
    LOST,
    SIG_CANCEL,
    SIG_CHECKPOINT_STOP,
    find_worker_pid,
    kill_owned,
)

LOCK = "daemon.lock"


class DaemonLocked(RuntimeError):
    """Another daemon holds <root>/daemon.lock."""


def _sleep(seconds: float) -> None:
    time.sleep(seconds)


def _steps_verified(value) -> int | None:
    if isinstance(value, list):
        return len(value)
    if isinstance(value, int) and not isinstance(value, bool):
        return value
    return None


class Daemon:
    def __init__(self, root, cfg, runner, clock=time.time, db=None, log=print, sleep=None):
        self.root = Path(root)
        self.root.mkdir(parents=True, exist_ok=True)
        self.cfg = cfg
        self.runner = runner
        self.clock = clock
        self.db = db if db is not None else open_db(self.root, clock=clock)
        self.log = log
        self.sleep = sleep if sleep is not None else _sleep
        #: run id -> Handle of every worker this daemon watches.
        self.handles: dict = {}
        self.draining = False
        #: job id -> (transitional state, since) for the slow-stop warning.
        self._since: dict[int, tuple[str, float]] = {}
        self._warned: set[tuple[int, str]] = set()
        self._lock_fh = None
        self.draining_requested = False

    # -- helpers -------------------------------------------------------------

    def _now(self) -> float:
        return float(self.clock())

    def _run_of(self, job_id: int):
        runs = self.db.runs(job_id=job_id, state=RUN_RUNNING)
        return runs[-1] if runs else None

    def _signal_job(self, job_id: int, what: str) -> None:
        run = self._run_of(job_id)
        handle = self.handles.get(run.id) if run is not None else None
        if handle is not None:
            handle.signal(what)

    def _has_checkpoint(self, job_id: int) -> bool:
        return self.db.newest_checkpoint(job_id) is not None

    def request_drain(self) -> None:
        """Stop starting jobs; checkpoint and stop the running ones (they stay resumable)."""
        if not self.draining:
            self.draining = True
            self.log("orch: draining")
            self.db.event("drain")

    # -- recovery ------------------------------------------------------------

    def recover(self) -> None:
        """Re-attach to (or clean up after) whatever a previous daemon left running."""
        now = self._now()
        for run in self.db.runs(state=RUN_RUNNING):
            run_dir = Path(run.run_dir)
            try:
                run_json = json.loads((run_dir / P.RUN_JSON).read_text())
            except (OSError, json.JSONDecodeError):
                run_json = None
            # The PID may be unrecorded: the old daemon died between starting
            # the worker and writing its PID. The worker's own PID file (or a
            # /proc search for its run directory) finds it, so it is adopted and
            # never doubled by a second attempt.
            pid = run.pid if run.pid else find_worker_pid(run_dir)
            handle = self.runner.adopt(run_json, pid) if run_json is not None else None
            if handle is not None and pid != run.pid:
                self.db.set_run(run.id, pid=pid)
            if handle is not None:
                self.handles[run.id] = handle
                self.db.event("recovered", run.job_id, run.id, adopted=True, pid=run.pid)
                continue
            # The worker is gone: take in what it wrote, then close the run.
            self._apply_events(run, P.EventReader(run_dir / P.EVENTS).read())
            record = P.read_exit(run_dir)
            self._finish(self.db.run(run.id), record or dict(LOST), recovered=True)
        live_jobs = {r.job_id for r in self.db.runs(state=RUN_RUNNING)}
        for job in self.db.jobs(ACTIVE):
            if job.id not in live_jobs:
                with self.db.tx() as c:
                    self.db.set_job(job.id, conn=c, state=QUEUED, enqueued=now)
                    self.db.event("recovered", job.id, conn=c, was=job.state)
        for job in self.db.jobs():
            if job.state in TERMINAL:
                continue
            self._register_disk_checkpoints(job)
            self._rotate(job.id)

    def _register_disk_checkpoints(self, job) -> None:
        known = {cp.path for cp in self.db.checkpoints(job.id, include_deleted=True)}
        for manifest in ckpt.scan(Path(job.job_dir)):
            path = manifest["path"]
            if path in known:
                continue
            run_id = manifest.get("run_id")
            if run_id not in {r.id for r in self.db.runs(job_id=job.id)}:
                run_id = None  # not a run of this job (or none): keep the FK honest
            with self.db.tx() as c:
                self.db.add_checkpoint(
                    job.id,
                    run_id,
                    int(manifest["tick"]),
                    str(manifest.get("reason", "manual")),
                    path,
                    manifest["manifest_sha256"],
                    milestone=manifest.get("milestone"),
                    steps_verified=_steps_verified(manifest.get("steps_verified")),
                    conn=c,
                )
                self.db.event(
                    "checkpoint",
                    job.id,
                    run_id,
                    conn=c,
                    path=path,
                    tick=manifest["tick"],
                    disk=True,
                )

    # -- one iteration -------------------------------------------------------

    def step(self) -> None:
        if not self.draining and self.db.get("drain") == "1":
            self.request_drain()
        self._handle_requests()
        if self.draining:
            self._drain_running()
        for run_id in list(self.handles):
            self._poll(run_id)
        if not self.draining:
            self._schedule()
        self._warn_slow()
        self.db.put("heartbeat", repr(self._now()))

    # a. CLI requests ----------------------------------------------------------

    def _handle_requests(self) -> None:
        rows = self.db.conn.execute("SELECT id FROM jobs WHERE request IS NOT NULL ORDER BY id")
        for (job_id,) in rows.fetchall():
            self._handle_request(job_id)

    def _handle_request(self, job_id: int) -> None:
        now = self._now()
        with self.db.tx() as c:
            row = c.execute("SELECT state, request FROM jobs WHERE id = ?", (job_id,)).fetchone()
            state, what = row["state"], row["request"]
            c.execute("UPDATE jobs SET request = NULL WHERE id = ?", (job_id,))
            if what == "cancel":
                if state in RUNNABLE or state == PAUSED:
                    self.db.set_job(job_id, conn=c, state=CANCELLED, finished=now)
                    self.db.event("cancelled", job_id, conn=c, was=state)
                elif state in ACTIVE and state != CANCELLING:
                    self._signal_job(job_id, SIG_CANCEL)
                    self.db.set_job(job_id, conn=c, state=CANCELLING)
                    self.db.event("cancel", job_id, conn=c, was=state)
            elif what == "pause":
                if state in RUNNABLE:
                    self.db.set_job(job_id, conn=c, state=PAUSED)
                    self.db.event("paused", job_id, conn=c, was=state)
                elif state == RUNNING:
                    self._signal_job(job_id, SIG_CHECKPOINT_STOP)
                    self.db.set_job(job_id, conn=c, state=PAUSING)
                    self.db.event("pause", job_id, conn=c)
                elif state == PREEMPTING:
                    # already checkpointing and stopping: hold it instead of requeueing
                    self.db.set_job(job_id, conn=c, state=PAUSING)
                    self.db.event("pause", job_id, conn=c, was=state)
            elif what == "resume":
                if state == PAUSED:
                    new = PREEMPTED if self._has_checkpoint(job_id) else QUEUED
                    self.db.set_job(job_id, conn=c, state=new, enqueued=now)
                    self.db.event("resumed", job_id, conn=c, state=new)
                elif state == PAUSING:
                    # still stopping: requeue it when it exits instead of holding it
                    self.db.set_job(job_id, conn=c, state=PREEMPTING)
                    self.db.event("resumed", job_id, conn=c, state=PREEMPTING)

    def _drain_running(self) -> None:
        for job in self.db.jobs((RUNNING,)):
            self._signal_job(job.id, SIG_CHECKPOINT_STOP)
            with self.db.tx() as c:
                self.db.set_job(job.id, conn=c, state=PREEMPTING)
                self.db.event("drain", job.id, conn=c)

    # b. events, c. exits ------------------------------------------------------

    def _poll(self, run_id: int) -> None:
        handle = self.handles[run_id]
        run = self.db.run(run_id)
        self._apply_events(run, handle.poll_events())
        record = handle.exit_record()
        if record is None:
            return
        # anything written between the poll and the exit
        self._apply_events(run, handle.poll_events())
        self._finish(self.db.run(run_id), record)

    def _apply_events(self, run, events: list[dict]) -> None:
        now = self._now()
        for ev in events:
            kind = ev.get("ev")
            if kind == "started":
                self.db.set_run(
                    run.id,
                    pid=ev.get("pid") or run.pid,
                    server_pid=ev.get("server_pid") or run.server_pid,
                    start_tick=ev.get("tick"),
                    updated=now,
                )
            elif kind == "progress":
                with self.db.tx() as c:
                    self.db.set_run(
                        run.id,
                        conn=c,
                        tick=ev.get("tick"),
                        ticks_per_s=ev.get("ticks_per_s"),
                        step=ev.get("step"),
                        updated=now,
                    )
                    if ev.get("tick") is not None:
                        self.db.set_job(run.job_id, conn=c, tick=ev["tick"])
            elif kind == "checkpoint":
                self._add_checkpoint(run, ev)
            elif kind == "milestone":
                seen = self.db.conn.execute(
                    "SELECT 1 FROM events WHERE kind = 'milestone' AND run_id = ?"
                    " AND json_extract(detail, '$.milestone') IS ?",
                    (run.id, ev.get("milestone")),
                ).fetchone()
                if seen is None:
                    self.db.event(
                        "milestone",
                        run.job_id,
                        run.id,
                        milestone=ev.get("milestone"),
                        tick=ev.get("tick"),
                    )

    def _add_checkpoint(self, run, ev: dict) -> None:
        path = ev.get("path")
        if not path or ev.get("tick") is None or not ev.get("manifest_sha256"):
            self.db.event("warn", run.job_id, run.id, msg="malformed checkpoint event", ev=ev)
            return
        row = self.db.conn.execute("SELECT id FROM checkpoints WHERE path = ?", (path,)).fetchone()
        if row is not None:
            return
        with self.db.tx() as c:
            self.db.add_checkpoint(
                run.job_id,
                run.id,
                int(ev["tick"]),
                str(ev.get("reason") or "manual"),
                path,
                ev["manifest_sha256"],
                milestone=ev.get("milestone"),
                steps_verified=_steps_verified(ev.get("steps_verified")),
                conn=c,
            )
            self.db.event(
                "checkpoint",
                run.job_id,
                run.id,
                conn=c,
                path=path,
                tick=int(ev["tick"]),
                reason=ev.get("reason"),
            )
        self._rotate(run.job_id)

    def _protected(self) -> set[str]:
        """Checkpoints a waiting or running job starts from (spec.start_from)."""
        return {
            str(Path(j.spec["start_from"]).resolve())
            for j in self.db.jobs()
            if j.state not in TERMINAL and j.spec.get("start_from")
        }

    def _rotate(self, job_id: int) -> None:
        cps = self.db.checkpoints(job_id)
        if not cps:
            return
        newest = cps[-1]
        protected = self._protected()
        for cp in ckpt.select_for_deletion(cps, self.cfg.keep_checkpoints):
            if cp.id == newest.id or str(Path(cp.path).resolve()) in protected:
                continue
            ckpt.delete(Path(cp.path))
            self.db.mark_checkpoint_deleted(cp.id)

    def _finish(self, run, record: dict, recovered: bool = False) -> None:
        """Close `run` with its exit `record` (or LOST) and move its job on."""
        now = self._now()
        outcome = record.get("outcome")
        job = self.db.job(run.job_id)
        if outcome == P.OUT_PREEMPTED and record.get("checkpoint"):
            self._register_exit_checkpoint(run, record["checkpoint"])
        fields: dict = {}
        if outcome == P.OUT_DONE:
            fields = dict(state=DONE, result=record.get("result"), finished=now)
        elif outcome == P.OUT_FAILED:
            fields = dict(state=FAILED, error=record.get("error") or "failed", finished=now)
        elif outcome == P.OUT_CANCELLED:
            fields = dict(state=CANCELLED, finished=now)
        elif outcome == P.OUT_PREEMPTED:
            if job.state == PAUSING:
                fields = dict(state=PAUSED)
            elif job.state == CANCELLING:
                fields = dict(state=CANCELLED, finished=now)
            else:
                fields = dict(state=PREEMPTED, enqueued=now)
        else:  # lost
            if job.state == CANCELLING:
                fields = dict(state=CANCELLED, finished=now)
            elif job.state == PAUSING:
                fields = dict(state=PAUSED, recoveries=job.recoveries + 1)
            else:
                fields = dict(state=QUEUED, enqueued=now, recoveries=job.recoveries + 1)
        if record.get("tick") is not None:
            fields["tick"] = record["tick"]
        if fields["state"] in TERMINAL:
            fields["request"] = None  # a terminal outcome wins over a pending ask
        lost = outcome not in P.OUTCOMES
        if lost:
            kind = "recovered" if recovered else "lost"
        else:
            kind = {PAUSED: "paused", PREEMPTED: "preempted"}.get(fields["state"], fields["state"])
        with self.db.tx() as c:
            self.db.set_run(
                run.id,
                conn=c,
                state=RUN_LOST if lost else RUN_EXITED,
                ended=now,
                outcome="lost" if lost else outcome,
                exit=None if lost else record,
            )
            self.db.set_job(job.id, conn=c, **fields)
            detail = {"outcome": outcome, "was": job.state}
            if record.get("error"):
                detail["error"] = record["error"]
            self.db.event(kind, job.id, run.id, conn=c, **detail)
        self.handles.pop(run.id, None)
        if lost and run.server_pid:
            # the game server of a crashed worker would hold its CPU forever
            kill_owned(run.server_pid, run.run_dir)
        self.log(f"orch: job {job.id} run {run.id} {outcome} -> {fields['state']}")

    def _register_exit_checkpoint(self, run, path: str) -> None:
        if self.db.conn.execute("SELECT 1 FROM checkpoints WHERE path = ?", (path,)).fetchone():
            return
        try:
            manifest = ckpt.load(Path(path), verify=False)
        except (ckpt.CheckpointError, OSError, json.JSONDecodeError) as exc:
            self.db.event("warn", run.job_id, run.id, msg=f"exit checkpoint unusable: {exc}")
            return
        self._add_checkpoint(
            run,
            {
                "path": manifest["path"],
                "tick": manifest["tick"],
                "reason": manifest.get("reason"),
                "milestone": manifest.get("milestone"),
                "steps_verified": manifest.get("steps_verified"),
                "manifest_sha256": manifest["manifest_sha256"],
            },
        )

    # d. scheduling ------------------------------------------------------------

    def _schedule(self) -> None:
        now = self._now()
        jobs = {j.id: j for j in self.db.jobs(RUNNABLE | ACTIVE)}
        runnable = [j for j in jobs.values() if j.state in RUNNABLE]
        active = [j for j in jobs.values() if j.state in ACTIVE]
        p = scheduler.plan(runnable, active, self.cfg.slots, now, self.cfg)
        for victim, for_job in p.preempt:
            self._preempt(jobs[victim], for_job)
        for job_id in p.starts:
            self._start(jobs[job_id])

    def _preempt(self, victim, for_job: int) -> None:
        self._signal_job(victim.id, SIG_CHECKPOINT_STOP)
        with self.db.tx() as c:
            self.db.set_job(victim.id, conn=c, state=PREEMPTING, preemptions=victim.preemptions + 1)
            self.db.event("preempt", victim.id, conn=c, by=for_job)
        self.log(f"orch: preempting job {victim.id} for job {for_job}")

    def _resume_point(self, job):
        """(checkpoint id, path) to resume `job` from: its newest checkpoint that verifies."""
        for cp in reversed(self.db.checkpoints(job.id)):
            try:
                ckpt.load(Path(cp.path))
            except (ckpt.CheckpointError, OSError, json.JSONDecodeError) as exc:
                self._retire(job.id, cp, exc)
                continue
            return cp.id, cp.path
        return None, job.spec.get("start_from")

    def _retire(self, job_id: int, cp, exc: Exception) -> None:
        """Take a checkpoint that fails verification out of use (kept aside, not deleted):
        it would otherwise stay "newest" and push good ones out of the rotation."""
        path = Path(cp.path)
        aside = path.with_name(f".corrupt-{path.name}")
        with contextlib.suppress(OSError):
            path.rename(aside)
        self.db.mark_checkpoint_deleted(cp.id)
        self.db.event("warn", job_id, msg=f"checkpoint {cp.path} unusable: {exc}", moved=str(aside))

    def _start(self, job) -> None:
        # a checkpoint a just-crashed worker wrote but never reported is on disk only
        self._register_disk_checkpoints(job)
        now = self._now()
        used = {r.slot for r in self.db.runs(state=RUN_RUNNING)}
        slot = next(s for s in range(self.cfg.slots + len(used)) if s not in used)
        cp_id, resume = self._resume_point(job)
        with self.db.tx() as c:
            attempt = int(
                c.execute(
                    "SELECT COALESCE(MAX(attempt), 0) + 1 FROM runs WHERE job_id = ?", (job.id,)
                ).fetchone()[0]
            )
            run_dir = Path(job.job_dir) / "runs" / f"{attempt:03d}"
            run_id = self.db.start_run(job.id, slot, str(run_dir), cp_id, conn=c)
            self.db.set_job(job.id, conn=c, state=RUNNING, started=now)
            self.db.event(
                "started", job.id, run_id, conn=c, attempt=attempt, slot=slot, resume=resume
            )
        run_json = {
            "job_id": job.id,
            "run_id": run_id,
            "attempt": attempt,
            "kind": job.kind,
            "spec": job.spec,
            "job_dir": job.job_dir,
            "run_dir": str(run_dir),
            "resume": resume,
            "config": self.cfg.as_dict(),
            "headless_root": self.cfg.headless_root or str(self.root),
        }
        try:
            run_dir.mkdir(parents=True, exist_ok=True)
            P.write_json_atomic(run_dir / P.RUN_JSON, run_json)
            handle = self.runner.start(run_json)
        except Exception as exc:  # the job cannot run; the daemon must
            err = f"start failed: {type(exc).__name__}: {exc}"
            with self.db.tx() as c:
                self.db.set_run(run_id, conn=c, state=RUN_LOST, ended=now, outcome="lost")
                self.db.set_job(job.id, conn=c, state=FAILED, error=err, finished=now)
                self.db.event("failed", job.id, run_id, conn=c, error=err)
            self.log(f"orch: job {job.id}: {err}")
            return
        self.handles[run_id] = handle
        self.db.set_run(run_id, pid=handle.pid)
        self.log(f"orch: started job {job.id} run {run_id} slot {slot} resume={resume}")

    # e. slow stops ------------------------------------------------------------

    def _warn_slow(self) -> None:
        now = self._now()
        seen = set()
        for job in self.db.jobs(scheduler.FREEING):
            seen.add(job.id)
            state, since = self._since.get(job.id, (None, now))
            if state != job.state:
                self._since[job.id] = (job.state, now)
                continue
            if now - since > self.cfg.preempt_warn_seconds and (job.id, state) not in self._warned:
                self._warned.add((job.id, state))
                self.db.event("warn", job.id, msg=f"{state} for {now - since:.0f}s", state=state)
                self.log(f"orch: job {job.id} has been {state} for {now - since:.0f}s")
        for job_id in set(self._since) - seen:
            del self._since[job_id]

    # -- the real loop ---------------------------------------------------------

    def _acquire_lock(self) -> None:
        fh = (self.root / LOCK).open("a+")
        try:
            fcntl.flock(fh, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except OSError as exc:
            fh.close()
            raise DaemonLocked(f"another daemon holds {self.root / LOCK}") from exc
        self._lock_fh = fh

    def _release_lock(self) -> None:
        if self._lock_fh is not None:
            fcntl.flock(self._lock_fh, fcntl.LOCK_UN)
            self._lock_fh.close()
            self._lock_fh = None

    def active_count(self) -> int:
        return len(self.handles) + len(self.db.jobs(ACTIVE))

    def run_forever(self) -> int:
        """Recover, then step every poll_seconds until drained. 0, or 1 if locked."""
        try:
            self._acquire_lock()
        except DaemonLocked as exc:
            self.log(f"orch: {exc}")
            return 1
        old = {}

        def on_signal(signum, frame):
            self.draining_requested = True

        main = threading.current_thread() is threading.main_thread()
        if main:
            for sig in (signal.SIGTERM, signal.SIGINT):
                old[sig] = signal.signal(sig, on_signal)
        try:
            # A starting daemon is wanted running: a drain flag left by a daemon
            # that was killed mid-drain must not stop this one at once.
            self.db.put("drain", None)
            self.db.put("daemon_pid", str(os.getpid()))
            self.db.put("slots", str(self.cfg.slots))
            self.recover()
            while True:
                if self.draining_requested:
                    self.request_drain()
                self.step()
                if self.draining and self.active_count() == 0:
                    break
                self.sleep(self.cfg.poll_seconds)
            self.log("orch: drained, exiting")
            return 0
        finally:
            for sig, handler in old.items():
                signal.signal(sig, handler)
            with contextlib.suppress(Exception):
                self.db.put("daemon_pid", None)
                self.db.put("drain", None)
            self._release_lock()


def _start_http(root, port: int, lan: bool, log) -> threading.Thread | None:
    try:
        # import_module consults sys.modules first (no package-attribute shortcut)
        orch_http = importlib.import_module("live.orch.http")
    except ImportError as exc:
        log(f"orch: warning: no HTTP status page ({exc})")
        return None
    t = threading.Thread(
        target=orch_http.serve, args=(root, port, lan), name="orch-http", daemon=True
    )
    t.start()
    return t


def run_daemon(root, cfg, runner=None, http_port=None, lan=False, log=print) -> int:
    """Entry point: run the daemon rooted at `root` until it is drained."""
    if runner is None:
        from live.orch.runner import ProcessRunner

        runner = ProcessRunner()
    if http_port is not None:
        _start_http(root, http_port, lan, log)
    daemon = Daemon(root, cfg, runner, log=log)
    try:
        return daemon.run_forever()
    finally:
        daemon.db.close()
