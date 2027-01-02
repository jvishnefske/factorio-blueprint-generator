"""ProcessRunner with a trivial real child that speaks the worker protocol."""

from __future__ import annotations

import json
import os
import signal
import subprocess
import sys
import time
from pathlib import Path

import pytest

from live.orch import protocol as P
from live.orch import runner as R

CHILD = """#!{python}
import json, os, signal, sys, time
from pathlib import Path

run_dir = Path(sys.argv[-1])
mode = json.loads((run_dir / "run.json").read_text())["spec"]["mode"]


def ev(**fields):
    with open(run_dir / "events.jsonl", "a") as fh:
        fh.write(json.dumps({{"t": time.time(), **fields}}) + "\\n")


def finish(outcome):
    rec = {{"outcome": outcome, "tick": 5, "result": None, "error": None, "checkpoint": None}}
    tmp = run_dir / ".exit.tmp"
    tmp.write_text(json.dumps(rec))
    os.replace(tmp, run_dir / "exit.json")
    sys.exit(0)


signal.signal(signal.SIGUSR1, lambda *a: finish("preempted"))
signal.signal(signal.SIGINT, lambda *a: finish("cancelled"))
ev(ev="started", pid=os.getpid(), server_pid=None, tick=0)
if mode == "done":
    finish("done")
if mode == "crash":
    os._exit(3)
while True:
    time.sleep(0.02)
"""


def wait_for(pred, timeout=15.0):
    end = time.monotonic() + timeout
    while time.monotonic() < end:
        value = pred()
        if value:
            return value
        time.sleep(0.02)
    raise AssertionError("timed out")


def wait_started(run_dir) -> None:
    """Block until the worker of `run_dir` has written its whole 'started' line.

    Until then nothing about the child is settled: Popen returns once the first
    exec is done, but the script's interpreter may be a wrapper that execs the
    real one, and /proc/<pid>/cmdline reads empty while an exec is in flight, so
    `owned` says no and a signal is (rightly) not sent. The line is written after
    the signal handlers are installed, by the final process image.
    """
    events = Path(run_dir) / P.EVENTS

    def written():
        try:
            return events.read_bytes().endswith(b"\n")
        except OSError:
            return False

    wait_for(written)


@pytest.fixture
def runner(tmp_path):
    script = tmp_path / "fake_worker.py"
    script.write_text(CHILD.format(python=sys.executable))
    script.chmod(0o755)
    env = dict(os.environ, PYTHONPATH="/nonexistent")
    return R.ProcessRunner(python=str(script), env=env)


def run_json(tmp_path, mode, run_id=1) -> dict:
    run_dir = tmp_path / f"run{run_id}"
    return {
        "job_id": 1,
        "run_id": run_id,
        "attempt": 1,
        "kind": "rollout",
        "spec": {"mode": mode},
        "job_dir": str(tmp_path),
        "run_dir": str(run_dir),
        "resume": None,
    }


def test_done_child(runner, tmp_path):
    rj = run_json(tmp_path, "done")
    h = runner.start(rj)
    rec = wait_for(h.exit_record)
    assert rec["outcome"] == "done" and rec["tick"] == 5
    evs = h.poll_events()
    assert evs[0]["ev"] == "started" and evs[0]["pid"] == h.pid
    assert h.events_offset > 0
    assert json.loads((Path(rj["run_dir"]) / P.RUN_JSON).read_text())["run_id"] == 1
    assert h.run_id == 1
    h.signal(R.SIG_CANCEL)  # already gone: a no-op


def test_signal_and_adopt(runner, tmp_path):
    rj = run_json(tmp_path, "wait")
    h = runner.start(rj)
    try:
        wait_started(rj["run_dir"])
        assert h.exit_record() is None
        assert R.owned(h.pid, rj["run_dir"])
        assert rj["run_dir"] in R.proc_cmdline(h.pid)
        # a restarted daemon re-attaches by PID and re-reads the events
        a = runner.adopt(rj, h.pid)
        assert a is not None and a.proc is None
        assert [e["ev"] for e in a.poll_events()] == ["started"]
        assert a.exit_record() is None
        a.signal(R.SIG_CHECKPOINT_STOP)
        assert wait_for(h.exit_record)["outcome"] == "preempted"
        assert a.exit_record()["outcome"] == "preempted"
        assert runner.adopt(rj, h.pid) is None  # gone now
    finally:
        h.proc.kill()
        h.proc.wait()


def test_cancel_child(runner, tmp_path):
    rj = run_json(tmp_path, "wait", run_id=2)
    h = runner.start(rj)
    try:
        wait_for(lambda: h.poll_events())
        h.signal(R.SIG_CANCEL)
        assert wait_for(h.exit_record)["outcome"] == "cancelled"
    finally:
        h.proc.kill()
        h.proc.wait()


def test_crashed_child_is_lost(runner, tmp_path):
    h = runner.start(run_json(tmp_path, "crash", run_id=3))
    assert wait_for(h.exit_record) == R.LOST


#: Says it is running, then waits for a stdin that never comes (EOF if the test dies).
_STAND_IN = "import sys; sys.stdout.write('r'); sys.stdout.flush(); sys.stdin.read()"


def test_kill_owned_refuses_a_pid_without_the_marker(tmp_path):
    # The child blocks on stdin, so it never exits on its own and cannot outlive the test.
    child = subprocess.Popen(
        [sys.executable, "-c", _STAND_IN, "the-marker"],
        stdin=subprocess.PIPE,
        stdout=subprocess.PIPE,
    )
    assert child.stdin is not None and child.stdout is not None
    try:
        # Popen returns once the first exec is done, but sys.executable may be a
        # wrapper that execs the interpreter, and /proc/<pid>/cmdline reads empty
        # while an exec is in flight: kill_owned would then (rightly) refuse a
        # process it cannot prove is its own. The byte comes from the final
        # process image, so its command line is settled once it arrives.
        assert child.stdout.read(1) == b"r"
        assert R.pid_alive(child.pid)
        assert not R.owned(child.pid, str(tmp_path / "some-run"))
        assert not R.kill_owned(child.pid, str(tmp_path / "some-run"))
        assert child.poll() is None  # untouched
        assert R.kill_owned(child.pid, "the-marker")
        # a bound on a failing run only: the signal is already sent
        assert child.wait(timeout=60) == -signal.SIGKILL
    finally:
        if child.poll() is None:
            child.kill()
            child.wait()
        child.stdin.close()
        child.stdout.close()
    assert not R.kill_owned(None, "x")
    assert not R.pid_alive(None)
    assert not R.pid_alive(child.pid)
    assert R.proc_cmdline(child.pid) == ""


def test_zombie_is_not_alive():
    child = subprocess.Popen([sys.executable, "-c", "pass"])

    def is_zombie():
        try:
            return Path(f"/proc/{child.pid}/stat").read_text().rsplit(")", 1)[1].split()[0] == "Z"
        except OSError:
            return False

    wait_for(is_zombie)
    assert not R.pid_alive(child.pid)
    child.wait()


def test_pid_alive_permission_error(monkeypatch):
    def deny(pid, sig):
        raise PermissionError

    monkeypatch.setattr(R.os, "kill", deny)
    assert R.pid_alive(12345)


def test_pid_alive_unreadable_stat(monkeypatch):
    monkeypatch.setattr(R.os, "kill", lambda pid, sig: None)
    assert R.pid_alive(2**22 + 12345)  # no /proc entry: trust the kill(0)


def test_kill_owned_races_an_exit(monkeypatch):
    monkeypatch.setattr(R, "owned", lambda pid, marker: True)

    def gone(pid, sig):
        raise ProcessLookupError

    monkeypatch.setattr(R.os, "kill", gone)
    assert not R.kill_owned(123, "x")


def test_default_runner_command(tmp_path, monkeypatch):
    calls = {}

    class Popen:
        def __init__(self, cmd, **kw):
            calls["cmd"], calls["kw"] = cmd, kw
            self.pid = 99

    monkeypatch.setattr(R.subprocess, "Popen", Popen)
    monkeypatch.delenv("PYTHONPATH", raising=False)
    h = R.ProcessRunner().start(run_json(tmp_path, "x"))
    assert calls["cmd"][1:3] == ["-m", "live.orch.worker"]
    assert calls["kw"]["env"]["PYTHONPATH"] == str(R.REPO)
    assert calls["kw"]["start_new_session"] is True
    assert h.pid == 99


def test_daemon_drives_real_processes(runner, tmp_path):
    """The daemon over ProcessRunner: start, drain (SIGUSR1), exit preempted; then done."""
    from live.orch import db as D
    from live.orch.daemon import Daemon
    from live.orch.spec import Config

    root = tmp_path / "orch"
    cfg = Config(slots=2, poll_seconds=0.02)
    db = D.open_db(root)
    daemon = Daemon(root, cfg, runner, db=db, log=lambda m: None)
    try:
        wait_job = db.submit("w", "rollout", {"mode": "wait"}, 5, 10, root / "jobs")
        done_job = db.submit("d", "rollout", {"mode": "done"}, 5, 10, root / "jobs")
        daemon.recover()
        daemon.step()
        assert {j.state for j in db.jobs()} == {D.RUNNING}
        wait_for(lambda: daemon.step() or db.job(done_job).state == D.DONE)
        run = db.runs(job_id=wait_job)[0]
        wait_for(lambda: daemon.step() or db.run(run.id).start_tick == 0)  # 'started' read
        assert db.run(run.id).pid and db.run(run.id).server_pid is None
        daemon.request_drain()
        wait_for(lambda: daemon.step() or db.job(wait_job).state == D.PREEMPTED)
        assert db.run(run.id).outcome == "preempted"
        assert db.job(wait_job).preemptions == 0
        assert daemon.active_count() == 0
    finally:
        for handle in daemon.handles.values():
            handle.proc.kill()  # never leave a worker behind, whatever failed above
            handle.proc.wait()
        db.close()


def test_find_worker_pid_by_its_pidfile_or_by_its_command_line(runner, tmp_path):
    rj = run_json(tmp_path, "wait")
    h = runner.start(rj)
    run_dir = Path(rj["run_dir"])
    try:
        wait_started(run_dir)
        # no PID file yet: found by a /proc search for the run directory
        assert R.find_worker_pid(run_dir) == h.pid
        (run_dir / R.PIDFILE).write_text(str(h.pid))
        assert R.find_worker_pid(run_dir) == h.pid
        (run_dir / R.PIDFILE).write_text("1")  # stale: not ours, search again
        assert R.find_worker_pid(run_dir) == h.pid
        h.signal(R.SIG_CANCEL)
        assert wait_for(h.exit_record)["outcome"] == "cancelled"
    finally:
        h.proc.kill()  # never leave a worker behind, whatever failed above
        h.proc.wait()
    (run_dir / R.PIDFILE).write_text("garbage")
    assert R.find_worker_pid(run_dir) is None


def test_a_restarted_daemon_adopts_a_worker_whose_pid_was_never_recorded(runner, tmp_path):
    """kill -9 between starting a worker and recording its PID: the next daemon must
    adopt that worker, not start a second one on the same job."""
    from live.orch import db as D
    from live.orch.daemon import Daemon
    from live.orch.spec import Config

    root = tmp_path / "orch"
    cfg = Config(slots=2, poll_seconds=0.02)
    db = D.open_db(root)
    first = None
    try:
        job = db.submit("w", "rollout", {"mode": "wait"}, 5, 10, root / "jobs")
        daemon = Daemon(root, cfg, runner, db=db, log=lambda m: None)
        daemon.recover()
        daemon.step()
        run = db.runs(job_id=job)[0]
        first = daemon.handles[run.id]
        wait_started(run.run_dir)  # findable by its command line from here on
        db.set_run(run.id, pid=None)  # the PID never made it into the state file
        again = Daemon(root, cfg, runner, db=db, log=lambda m: None)
        again.recover()
        assert db.run(run.id).pid == first.pid and run.id in again.handles
        again.step()
        assert len(db.runs(job_id=job)) == 1 and db.job(job).state == D.RUNNING
        # its signal handlers are up once it said 'started'
        wait_for(lambda: again.step() or db.run(run.id).start_tick == 0)
        again.request_drain()
        wait_for(lambda: again.step() or db.job(job).state == D.PREEMPTED)
    finally:
        if first is not None:
            first.proc.kill()  # never leave a worker behind, whatever failed above
            first.proc.wait()
        db.close()
