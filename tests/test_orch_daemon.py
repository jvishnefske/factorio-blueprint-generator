"""The orchestrator daemon (live/orch/daemon.py) on a virtual clock with the FakeRunner."""

from __future__ import annotations

import fcntl
import os
import signal
import subprocess
import sys
import time
import types
import zipfile
from pathlib import Path

import pytest

from live.orch import ckpt
from live.orch import daemon as D
from live.orch import db as DB
from live.orch import protocol as P
from live.orch.runner import SIG_CANCEL, SIG_CHECKPOINT_STOP
from live.orch.spec import Config, validate
from tests.orch_fakes import Clock, FakeRunner, fake_spec

_OPEN: list[DB.DB] = []


@pytest.fixture(autouse=True)
def _close_dbs():
    yield
    while _OPEN:
        _OPEN.pop().close()


class Env:
    """A daemon on a virtual clock over a FakeRunner, rooted in a tmp dir.

    A crash is simulated by building a new daemon (and DB connection) without
    touching the old one; every connection is closed at the end of the test.
    """

    def __init__(self, tmp_path: Path, slots=4, clock=None, **cfg):
        self.root = tmp_path / "orch"
        base = dict(
            slots=slots,
            aging_seconds=0,
            min_run_seconds=0,
            keep_checkpoints=3,
            preempt_warn_seconds=300,
            poll_seconds=1,
        )
        base.update(cfg)
        self.cfg = Config(**base)
        self.clock = clock or Clock()
        self.logs: list[str] = []
        self.new_daemon(FakeRunner(self.clock))

    def new_daemon(self, runner):
        self.runner = runner
        self.db = DB.open_db(self.root, clock=self.clock)
        _OPEN.append(self.db)
        self.daemon = D.Daemon(
            self.root, self.cfg, runner, clock=self.clock, db=self.db, log=self.logs.append
        )
        return self.daemon

    def submit(self, priority=5, name="job", max_preemptions=1000, **args) -> int:
        spec = validate(fake_spec(priority=priority, max_preemptions=max_preemptions, **args))
        return self.db.submit(name, "rollout", spec, priority, max_preemptions, self.root / "jobs")

    def step(self, n=1, dt=1.0):
        for _ in range(n):
            self.clock.advance(dt)
            self.daemon.step()

    def until(self, pred, limit=5000, dt=1.0):
        for _ in range(limit):
            if pred():
                return
            self.step(dt=dt)
        raise AssertionError("condition never held")

    def state(self, job_id) -> str:
        return self.db.job(job_id).state

    def job(self, job_id):
        return self.db.job(job_id)

    def kinds(self, job_id) -> list[str]:
        return [e["kind"] for e in self.db.events(job_id)]

    def all_terminal(self) -> bool:
        return all(j.state in DB.TERMINAL for j in self.db.jobs())


@pytest.fixture
def env(tmp_path):
    return Env(tmp_path)


def test_high_priority_preempts_exactly_one_and_victim_resumes(env):
    T = 1000
    low = [env.submit(priority=1, name=f"low{i}", ticks=T, stop_latency=2) for i in range(4)]
    env.step()
    assert [env.state(j) for j in low] == [DB.RUNNING] * 4
    assert sorted(r.slot for r in env.db.runs(state=DB.RUN_RUNNING)) == [0, 1, 2, 3]
    env.step(25)
    high = env.submit(priority=8, name="high", ticks=200)
    env.step()
    preempting = [j for j in low if env.state(j) == DB.PREEMPTING]
    assert len(preempting) == 1
    victim = preempting[0]
    assert victim == low[-1]  # all p1, started together: highest id is the newest
    assert env.job(victim).preemptions == 1
    assert env.state(high) == DB.QUEUED
    assert env.runner.signals == [(env.db.runs(job_id=victim)[0].id, SIG_CHECKPOINT_STOP)]
    pre = [e for e in env.db.events(victim) if e["kind"] == "preempt"]
    assert pre[0]["detail"] == {"by": high}
    env.until(lambda: env.state(victim) == DB.PREEMPTED)
    stop_tick = env.runner.runs_of(victim)[0].end_tick
    newest = env.db.newest_checkpoint(victim)
    assert newest.reason == "preempt" and newest.tick == stop_tick
    env.until(lambda: env.state(high) == DB.RUNNING)
    assert len(env.db.runs(state=DB.RUN_RUNNING)) == 4
    env.until(env.all_terminal)
    for j in [*low, high]:
        assert env.state(j) == DB.DONE
    assert env.job(victim).result == {"ticks": T}
    # the victim resumed exactly where it stopped: nothing lost, nothing repeated
    assert env.runner.start_ticks(victim) == [0, stop_tick]
    assert env.runner.ticks_done(victim) == T
    second = env.db.runs(job_id=victim)[1]
    assert second.from_checkpoint == newest.id and second.attempt == 2
    assert second.run_dir.endswith("runs/002")
    assert "preempted" in env.kinds(victim) and "done" in env.kinds(victim)
    assert all(env.runner.ticks_done(j) == T for j in low)


def test_pause_resume_cancel_queued(env):
    env.cfg.slots = 1
    a = env.submit(ticks=10_000)
    b = env.submit()
    c = env.submit()
    env.step()
    env.db.request(b, "pause")
    env.db.request(c, "cancel")
    env.step()
    assert env.state(b) == DB.PAUSED and env.job(b).request is None
    assert env.state(c) == DB.CANCELLED and env.job(c).finished is not None
    env.db.request(b, "resume")
    env.step()
    assert env.state(b) == DB.QUEUED  # no checkpoint: back to the queue fresh
    env.db.request(b, "pause")
    env.step()
    env.db.request(b, "cancel")
    env.step()
    assert env.state(b) == DB.CANCELLED
    assert env.state(a) == DB.RUNNING


def test_pause_running_then_resume_from_checkpoint(env):
    T = 600
    j = env.submit(ticks=T, stop_latency=3)
    env.step(12)
    env.db.request(j, "pause")
    env.step()
    assert env.state(j) == DB.PAUSING
    assert env.job(j).preemptions == 0
    env.until(lambda: env.state(j) == DB.PAUSED)
    assert env.db.runs(state=DB.RUN_RUNNING) == []
    env.step(50)
    assert env.state(j) == DB.PAUSED  # held, not rescheduled
    env.db.request(j, "resume")
    env.step()
    assert env.state(j) in (DB.PREEMPTED, DB.RUNNING)
    env.until(env.all_terminal)
    assert env.state(j) == DB.DONE
    assert env.runner.ticks_done(j) == T
    assert len(env.runner.start_ticks(j)) == 2 and env.runner.start_ticks(j)[1] > 0
    assert {"pause", "paused", "resumed", "done"} <= set(env.kinds(j))


def test_cancel_running(env):
    j = env.submit(ticks=10_000, stop_latency=2)
    env.step(5)
    env.db.request(j, "cancel")
    env.step()
    assert env.state(j) == DB.CANCELLING
    env.db.request(j, "cancel")  # a second ask changes nothing
    env.step()
    env.until(lambda: env.state(j) == DB.CANCELLED)
    assert env.db.runs(job_id=j)[0].outcome == "cancelled"
    assert [w for _, w in env.runner.signals] == [SIG_CANCEL]


def test_requests_on_stopping_jobs(env):
    # pause while preempting -> paused; resume while pausing -> preempted (requeued);
    # cancel while preempting -> cancelled even though the worker exits 'preempted'
    env.cfg.slots = 3
    jobs = [env.submit(priority=1, ticks=10_000, stop_latency=5) for _ in range(3)]
    env.step(3)
    for j in jobs:
        env.daemon._preempt(env.job(j), for_job=0)
    env.db.request(jobs[0], "pause")
    env.db.request(jobs[1], "pause")
    env.db.request(jobs[2], "cancel")
    env.step()
    assert env.state(jobs[0]) == DB.PAUSING
    assert env.state(jobs[2]) == DB.CANCELLING
    env.db.request(jobs[1], "resume")
    env.step()
    assert env.state(jobs[1]) == DB.PREEMPTING
    env.daemon.request_drain()  # keep the requeued one from starting again
    env.until(lambda: all(env.state(j) not in DB.ACTIVE for j in jobs))
    assert env.state(jobs[0]) == DB.PAUSED
    assert env.state(jobs[1]) == DB.PREEMPTED
    assert env.state(jobs[2]) == DB.CANCELLED


def test_ignored_requests(env):
    j = env.submit(ticks=10_000, stop_latency=5)
    env.db.request(j, "resume")  # not paused: nothing to resume
    env.step()
    assert env.state(j) == DB.RUNNING
    env.db.request(j, "pause")
    env.step()
    env.db.request(j, "pause")  # already pausing
    env.step()
    assert env.state(j) == DB.PAUSING


def test_terminal_outcome_wins_over_pending_request(env):
    j = env.submit(ticks=50, rate=10)
    env.step()
    run = env.db.runs(job_id=j)[0]
    env.clock.advance(10)  # the job is done by now
    env.db.request(j, "pause")  # arrives after this step's request pass
    env.daemon._poll(run.id)
    assert env.state(j) == DB.DONE
    assert env.job(j).request is None
    assert env.db.run(run.id).state == DB.RUN_EXITED


def test_pause_request_on_job_that_finishes_meanwhile(env):
    j = env.submit(ticks=50, rate=10)
    env.step()
    env.clock.advance(10)
    env.db.request(j, "pause")
    env.daemon.step()
    assert env.state(j) == DB.DONE


def test_reprioritise_lets_a_job_preempt(env):
    env.cfg.slots = 2
    running = [env.submit(priority=5, ticks=10_000) for _ in range(2)]
    w = env.submit(priority=1, ticks=100)
    env.step(5)
    assert env.state(w) == DB.QUEUED
    assert all(env.state(j) == DB.RUNNING for j in running)
    env.db.reprioritise(w, 9)
    env.step()
    assert sum(env.state(j) == DB.PREEMPTING for j in running) == 1
    env.until(lambda: env.state(w) == DB.DONE)


def test_drain_checkpoints_everything_without_counting_preemptions(env):
    jobs = [env.submit(priority=3, ticks=5000, stop_latency=2) for _ in range(4)]
    env.step(10)
    env.db.put("drain", "1")
    waiting = env.submit(priority=9, ticks=100)
    env.step()
    assert env.daemon.draining
    assert all(env.state(j) == DB.PREEMPTING for j in jobs)
    env.until(lambda: all(env.state(j) == DB.PREEMPTED for j in jobs))
    assert env.state(waiting) == DB.QUEUED  # nothing started while draining
    env.step(5)
    assert env.state(waiting) == DB.QUEUED
    assert env.daemon.active_count() == 0
    for j in jobs:
        assert env.job(j).preemptions == 0
        assert "drain" in env.kinds(j)
        assert env.db.newest_checkpoint(j).reason == "preempt"
    # the next daemon resumes every one of them from its checkpoint
    env.db.put("drain", None)
    env.new_daemon(FakeRunner(env.clock))
    env.daemon.recover()
    env.until(env.all_terminal)
    for j in jobs:
        assert env.state(j) == DB.DONE
        assert env.runner.start_ticks(j)[0] > 0
    assert env.state(waiting) == DB.DONE


def test_max_preemptions_protects_a_victim(env):
    env.cfg.slots = 1
    low = env.submit(priority=1, ticks=2000, max_preemptions=1, stop_latency=1)
    env.step(5)
    h1 = env.submit(priority=9, ticks=50)
    env.until(lambda: env.state(h1) == DB.DONE)
    env.until(lambda: env.state(low) == DB.RUNNING)
    assert env.job(low).preemptions == 1
    env.step(5)
    h2 = env.submit(priority=9, ticks=50)
    env.step(20)
    assert env.state(low) == DB.RUNNING  # protected now
    assert env.state(h2) == DB.QUEUED
    env.until(env.all_terminal)
    assert env.runner.ticks_done(low) == 2000


def test_min_run_seconds_delays_preemption(tmp_path):
    env = Env(tmp_path, slots=1, min_run_seconds=30)
    low = env.submit(priority=1, ticks=10_000)
    env.step()
    env.submit(priority=9)
    env.step(10)
    assert env.state(low) == DB.RUNNING
    env.until(lambda: env.state(low) == DB.PREEMPTING)
    assert env.clock() - env.job(low).started >= 30


def test_aging_lets_a_starved_job_preempt(tmp_path):
    env = Env(tmp_path, slots=1, aging_seconds=100)
    hog = env.submit(priority=5, ticks=1_000_000)
    env.step()
    starved = env.submit(priority=2, ticks=100)
    t0 = env.clock()
    env.until(lambda: env.state(hog) == DB.PREEMPTING)
    waited = env.clock() - t0
    assert 400 <= waited <= 402  # effective 6 > 5 after four aging periods
    env.until(lambda: env.state(starved) == DB.DONE)
    assert env.state(hog) == DB.RUNNING


def test_checkpoint_rotation_keeps_newest_and_milestones(tmp_path):
    env = Env(tmp_path, slots=1, keep_checkpoints=2)
    j = env.submit(ticks=1000, checkpoint_every=100, milestones=[150, 350])
    env.until(env.all_terminal)
    cps = env.db.checkpoints(j, include_deleted=True)
    live = [c for c in cps if c.deleted is None]
    assert sorted(c.tick for c in live if c.reason == "periodic") == [800, 900]
    assert sorted(c.tick for c in live if c.reason == "milestone") == [150, 350]
    gone = [c for c in cps if c.deleted is not None]
    assert len(gone) == 7  # periodic 100..700
    for c in gone:
        assert not Path(c.path).exists()
    for c in live:
        assert (Path(c.path) / ckpt.MANIFEST).exists()
    on_disk = {m["path"] for m in ckpt.scan(Path(env.job(j).job_dir))}
    assert on_disk == {c.path for c in live}
    ms = [e["detail"]["milestone"] for e in env.db.events(j) if e["kind"] == "milestone"]
    assert ms == ["ms150", "ms350"]


def test_rotation_never_deletes_the_newest(tmp_path):
    env = Env(tmp_path, slots=1, keep_checkpoints=0)
    j = env.submit(ticks=10_000, checkpoint_every=100)
    env.step(35)
    live = env.db.checkpoints(j)
    assert len(live) == 1 and Path(live[0].path).exists()


def test_crash_recovery_resumes_from_newest_checkpoint_including_disk_only(env):
    env.cfg.slots = 2
    T = 1000
    a = env.submit(ticks=T)
    b = env.submit(ticks=T)
    q = env.submit(ticks=100)
    env.step(25)  # ticks ~250, checkpoints 100 and 200 recorded
    assert {c.tick for c in env.db.checkpoints(a)} == {100, 200}
    # the workers write one more checkpoint the daemon never sees, then the
    # daemon and its children are killed -9 (no cleanup at all)
    env.clock.advance(6)
    env.runner.advance_all()
    assert {m["tick"] for m in ckpt.scan(Path(env.job(a).job_dir))} == {100, 200, 300}
    old_runs = {j: env.db.runs(job_id=j)[0].id for j in (a, b)}
    env.new_daemon(FakeRunner(env.clock))  # the old workers are gone with it
    env.daemon.recover()
    for j in (a, b):
        job = env.job(j)
        assert job.state == DB.QUEUED and job.recoveries == 1
        assert "recovered" in env.kinds(j)
        assert env.db.run(old_runs[j]).state == DB.RUN_LOST
        assert env.db.newest_checkpoint(j).tick == 300
        disk_cp = env.db.newest_checkpoint(j)
        assert disk_cp.run_id == old_runs[j] and disk_cp.manifest_sha256
    assert env.state(q) == DB.QUEUED
    env.step()
    assert env.runner.start_ticks(a) == [300] and env.runner.start_ticks(b) == [300]
    env.until(env.all_terminal)
    for j in (a, b):
        assert env.state(j) == DB.DONE
        assert env.runner.ticks_done(j) == T - 300


def test_restart_adopts_live_workers_idempotently(env):
    j = env.submit(ticks=600, milestones=[150])
    env.step(20)
    n_cp = len(env.db.checkpoints(j, include_deleted=True))
    n_ms = env.kinds(j).count("milestone")
    runner = env.runner
    env.new_daemon(runner)  # daemon restarted; the worker survived
    env.daemon.recover()
    assert runner.adopted == [env.db.runs(job_id=j)[0].id]
    env.step()  # re-reads the events file from the start
    assert len(env.db.checkpoints(j, include_deleted=True)) == n_cp + 1  # tick 300 only
    assert env.kinds(j).count("milestone") == n_ms
    env.until(env.all_terminal)
    assert env.state(j) == DB.DONE
    assert len(env.db.runs(job_id=j)) == 1


def test_vanished_worker_is_requeued(env):
    T = 500
    j = env.submit(ticks=T, vanish_at=250, checkpoint_every=100)
    env.until(lambda: "lost" in env.kinds(j))
    job = env.job(j)
    assert job.recoveries == 1
    assert env.db.runs(job_id=j)[0].state == DB.RUN_LOST
    env.until(env.all_terminal)
    assert env.state(j) == DB.DONE
    assert env.runner.start_ticks(j) == [0, 200]
    assert env.runner.ticks_done(j) == T + 50  # the 50 ticks after the checkpoint, twice


#: Says it is running, then waits for a stdin that never comes (EOF if the test dies).
_STAND_IN_SERVER = "import sys; sys.stdout.write('r'); sys.stdout.flush(); sys.stdin.read()"


def test_lost_worker_orphaned_server_is_reaped(env):
    j = env.submit(ticks=1000, vanish_at=100)
    env.step(2)  # started, and its 'started' event read
    run = env.db.runs(job_id=j)[0]
    # a stand-in game server whose command line names the run dir (as the real one does)
    # It blocks on stdin, so it never exits on its own and cannot outlive the test.
    server = subprocess.Popen(
        [sys.executable, "-c", _STAND_IN_SERVER, run.run_dir],
        stdin=subprocess.PIPE,
        stdout=subprocess.PIPE,
    )
    assert server.stdin is not None and server.stdout is not None
    try:
        # Popen returns once the first exec is done, but sys.executable may be a
        # wrapper that execs the interpreter, and /proc/<pid>/cmdline reads empty
        # while an exec is in flight: the daemon would then (rightly) refuse to
        # kill a process it cannot prove is its own. The byte comes from the
        # final process image, so its command line is settled once it arrives.
        assert server.stdout.read(1) == b"r"
        env.db.set_run(run.id, server_pid=server.pid)
        env.until(lambda: "lost" in env.kinds(j))
        # a bound on a failing run only: the signal is already sent when until() returns
        assert server.wait(timeout=60) == -signal.SIGKILL
    finally:
        if server.poll() is None:
            server.kill()
            server.wait()
        server.stdin.close()
        server.stdout.close()


def test_exit_checkpoint_missing_from_events_is_registered(env):
    j = env.submit(ticks=10_000, checkpoint_every=0, stop_latency=0)
    env.step(3)
    env.daemon._signal_job(j, SIG_CHECKPOINT_STOP)
    run = env.db.runs(job_id=j)[0]
    events = Path(run.run_dir) / P.EVENTS
    # the worker's checkpoint event line never made it to the file
    kept = [ln for ln in events.read_text().splitlines() if '"checkpoint"' not in ln]
    events.write_text("".join(ln + "\n" for ln in kept))
    env.new_daemon(FakeRunner(env.clock))
    env.daemon.recover()
    assert env.state(j) == DB.PREEMPTED
    cp = env.db.newest_checkpoint(j)
    assert cp.reason == "preempt" and cp.run_id == run.id


def test_steps_verified_normalisation():
    assert D._steps_verified([1, 2]) == 2
    assert D._steps_verified(5) == 5
    assert D._steps_verified(True) is None
    assert D._steps_verified("x") is None


def test_lost_while_pausing_or_cancelling(env):
    p = env.submit(ticks=1000, vanish_at=100, checkpoint_every=0, stop_latency=50)
    c = env.submit(ticks=1000, vanish_at=100, checkpoint_every=0, stop_latency=50)
    env.step(2)
    env.db.request(p, "pause")
    env.db.request(c, "cancel")
    env.until(lambda: env.state(p) == DB.PAUSED and env.state(c) == DB.CANCELLED)
    assert env.job(p).recoveries == 1


def test_recovery_processes_an_exit_record_written_while_down(env):
    j = env.submit(ticks=100, rate=10)
    k = env.submit(ticks=10_000, stop_latency=0)
    env.step()
    env.daemon._signal_job(k, SIG_CHECKPOINT_STOP)  # a stray SIGUSR1 (or SIGTERM)
    env.clock.advance(20)
    env.runner.advance_all()
    run = env.db.runs(job_id=j)[0]
    assert (Path(run.run_dir) / P.EXIT).exists()
    env.new_daemon(FakeRunner(env.clock))
    env.daemon.recover()
    assert env.state(j) == DB.DONE
    assert env.job(j).result == {"ticks": 100}
    assert env.db.run(run.id).outcome == "done"
    assert env.job(j).tick == 100
    # the worker that stopped on its own is requeued, its checkpoint registered
    assert env.state(k) == DB.PREEMPTED
    assert env.db.newest_checkpoint(k).reason == "preempt"
    assert env.job(k).preemptions == 0


def test_recovery_without_run_json_and_orphan_active_job(env):
    j = env.submit(ticks=1000)
    o = env.submit(ticks=1000)
    env.step(2)
    run = env.db.runs(job_id=j)[0]
    (Path(run.run_dir) / P.RUN_JSON).unlink()
    # a job left active with no run at all (e.g. a crash between two writes)
    env.db.set_run(env.db.runs(job_id=o)[0].id, state=DB.RUN_LOST)
    env.new_daemon(FakeRunner(env.clock))
    env.daemon.recover()
    assert env.state(j) == DB.QUEUED and env.db.run(run.id).state == DB.RUN_LOST
    assert env.state(o) == DB.QUEUED
    assert env.db.events(o)[-1]["detail"] == {"was": DB.RUNNING}


def test_disk_checkpoint_of_unknown_run_is_registered_without_run(env, tmp_path):
    j = env.submit(ticks=1000)
    job = env.job(j)
    save = tmp_path / "s.zip"
    with zipfile.ZipFile(save, "w") as zf:
        zf.writestr("x", b"y")
    ckpt.write(
        Path(job.job_dir) / "checkpoints",
        tick=400,
        reason="manual",
        save=save,
        journal=None,
        mission=None,
        backend={},
        meta={"steps_verified": [1, 2, 3]},
        run_id=77,
    )
    env.daemon.recover()
    cp = env.db.newest_checkpoint(j)
    assert cp.tick == 400 and cp.run_id is None and cp.steps_verified == 3
    env.step()
    assert env.runner.start_ticks(j) == [400]


def test_corrupt_checkpoint_is_skipped_on_resume(env):
    j = env.submit(ticks=1000, stop_latency=0)
    env.step(25)
    env.db.request(j, "pause")
    env.until(lambda: env.state(j) == DB.PAUSED)
    newest = env.db.newest_checkpoint(j)
    (Path(newest.path) / ckpt.SAVE).write_bytes(b"garbage")
    env.db.request(j, "resume")
    env.step()
    prev = env.db.checkpoints(j, include_deleted=True)[-2]
    assert env.runner.start_ticks(j)[-1] == prev.tick
    assert any("unusable" in e["detail"].get("msg", "") for e in env.db.events(j))
    # retired: out of the rotation (deleted), and set aside on disk, not destroyed
    bad = env.db.checkpoint(newest.id)
    assert bad.deleted is not None and not Path(newest.path).exists()
    aside = Path(newest.path).with_name(f".corrupt-{Path(newest.path).name}")
    assert aside.is_dir() and not any(
        m["path"] == newest.path for m in ckpt.scan(Path(aside).parent.parent)
    )


def test_start_from_spec(env, tmp_path):
    src = env.submit(ticks=1000)
    env.step(25)
    cp = env.db.newest_checkpoint(src)
    spec = validate({**fake_spec(ticks=1000), "start_from": cp.path})
    j = env.db.submit("from", "rollout", spec, 9, 10, env.root / "jobs")
    env.step()
    assert env.runner.start_ticks(j) == [cp.tick]


def test_worker_failure_and_start_failure(env, tmp_path):
    f = env.submit(fail=True)
    env.until(lambda: env.state(f) == DB.FAILED)
    assert env.job(f).error == "fake failure"
    env2 = Env(tmp_path / "b")
    env2.new_daemon(FakeRunner(env2.clock, fail_start=True))
    g = env2.submit()
    env2.step()
    assert env2.state(g) == DB.FAILED
    assert "start failed" in env2.job(g).error
    assert env2.db.runs(job_id=g)[0].state == DB.RUN_LOST


def test_malformed_and_unusable_events(env):
    j = env.submit(ticks=10_000)
    env.step()
    run = env.db.runs(job_id=j)[0]
    env.daemon._apply_events(run, [{"ev": "checkpoint", "path": None}, {"ev": "log", "msg": "x"}])
    assert env.kinds(j)[-1] == "warn"
    env.daemon._register_exit_checkpoint(run, "/nonexistent/cp")
    assert "exit checkpoint unusable" in env.db.events(j)[-1]["detail"]["msg"]


def test_slow_stop_warns_once_and_never_kills(tmp_path):
    env = Env(tmp_path, slots=1, preempt_warn_seconds=30)
    j = env.submit(ticks=100_000, stop_latency=100)
    env.step(2)
    env.db.request(j, "pause")
    env.step(60)
    assert env.kinds(j).count("warn") == 1
    assert env.state(j) == DB.PAUSING
    env.until(lambda: env.state(j) == DB.PAUSED)
    assert env.kinds(j).count("warn") == 1
    assert env.daemon._since == {}


def test_heartbeat(env):
    env.step()
    assert float(env.db.get("heartbeat")) == env.clock()


# -- the real loop -------------------------------------------------------------


def test_run_forever_drains_on_sigterm(env):
    j = env.submit(ticks=100_000, stop_latency=2)
    calls = []

    def sleep(dt):
        calls.append(dt)
        env.clock.advance(dt)
        if len(calls) == 5:
            os.kill(os.getpid(), signal.SIGTERM)

    env.daemon.sleep = sleep
    env.db.put("drain", "1")  # stale, from a daemon killed mid-drain: ignored
    before = signal.getsignal(signal.SIGTERM)
    assert env.daemon.run_forever() == 0
    assert signal.getsignal(signal.SIGTERM) is before
    assert len(calls) >= 5
    assert env.state(j) == DB.PREEMPTED and env.job(j).preemptions == 0
    assert env.db.get("daemon_pid") is None and env.db.get("drain") is None
    assert env.db.get("heartbeat") is not None
    # the lock is released: another daemon may start
    with (env.root / D.LOCK).open("a+") as fh:
        fcntl.flock(fh, fcntl.LOCK_EX | fcntl.LOCK_NB)


def test_run_forever_refuses_when_locked(env):
    with (env.root / D.LOCK).open("a+") as fh:
        fcntl.flock(fh, fcntl.LOCK_EX | fcntl.LOCK_NB)
        assert env.daemon.run_forever() == 1
    assert any("another daemon" in m for m in env.logs)


def test_run_daemon_entry_point(tmp_path, monkeypatch):
    served = []
    fake_http = types.ModuleType("live.orch.http")
    fake_http.serve = lambda root, port, lan: served.append((root, port, lan))
    monkeypatch.setitem(sys.modules, "live.orch.http", fake_http)
    monkeypatch.setattr(D, "_sleep", lambda dt: os.kill(os.getpid(), signal.SIGTERM))
    logs = []
    cfg = Config(slots=1, poll_seconds=0.01)
    assert D.run_daemon(tmp_path / "o", cfg, http_port=8123, lan=True, log=logs.append) == 0
    for _ in range(100):
        if served:
            break
        time.sleep(0.01)
    assert served == [(tmp_path / "o", 8123, True)]
    assert any("drained" in m for m in logs)


def test_run_daemon_without_http_module(tmp_path, monkeypatch):
    monkeypatch.setitem(sys.modules, "live.orch.http", None)
    monkeypatch.setattr(D, "_sleep", lambda dt: os.kill(os.getpid(), signal.SIGTERM))
    logs = []
    runner = FakeRunner(Clock())
    cfg = Config(slots=1, poll_seconds=0.01)
    assert D.run_daemon(tmp_path / "o", cfg, runner=runner, http_port=1, log=logs.append) == 0
    assert any("no HTTP status page" in m for m in logs)


def test_default_sleep_sleeps():
    D._sleep(0)


def test_a_lost_worker_resumes_from_a_checkpoint_it_wrote_but_never_reported(env, tmp_path):
    """The worker renamed a checkpoint into place and died before its event: the
    daemon (still alive) must not resume from an older one."""
    j = env.submit(ticks=1000, vanish_at=270, checkpoint_every=100)
    env.until(lambda: (env.db.job(j).tick or 0) >= 200)
    assert env.db.job(j).recoveries == 0 and env.db.newest_checkpoint(j).tick == 200
    save = tmp_path / "s.zip"
    with zipfile.ZipFile(save, "w") as zf:
        zf.writestr("level.dat", b"x")
    ckpt.write(
        Path(env.db.job(j).job_dir) / "checkpoints",
        tick=240,
        reason="periodic",
        save=save,
        journal=None,
        mission=None,
        backend={},
        meta={},
        run_id=None,
    )
    env.until(lambda: env.db.job(j).recoveries == 1)
    env.step()
    assert env.runner.start_ticks(j)[-1] == 240


def test_rotation_keeps_a_checkpoint_another_job_starts_from(env):
    a = env.submit(ticks=2000, checkpoint_every=100, name="a")
    env.until(lambda: len(env.db.checkpoints(a)) >= 1)
    first = env.db.checkpoints(a)[0]
    spec = validate({**fake_spec(ticks=100), "start_from": first.path})
    b = env.db.submit("b", "rollout", spec, 5, 1000, env.root / "jobs")
    env.db.request(b, "pause")
    env.step()
    env.until(lambda: env.state(a) == DB.DONE)
    assert env.state(b) == DB.PAUSED
    kept = {c.path for c in env.db.checkpoints(a)}
    assert first.path in kept and Path(first.path).exists()
