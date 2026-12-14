"""How the daemon starts, watches and signals workers.

The daemon only talks to the :class:`Runner` / :class:`Handle` interface, so its
scheduling logic is tested with an in-process fake (tests/orch_fakes.py) on a
virtual clock, and runs for real with :class:`ProcessRunner`.

Backend kinds and their runners: ``mission``, ``trace`` and ``rollout`` jobs run
on the headless backend through ProcessRunner (one game per slot, any number at
once). A future ``live`` kind (the GUI bot on an Xvfb display) would be a second
Runner that refuses a second concurrent job and whose ``preempt`` is the GUI's
C1 milestone checkpoint (live/checkpoint.py); see ORCHESTRATOR.md.

Process safety: the daemon only ever signals a PID it recorded, and only after
checking that the process's command line still names the run directory (a
recycled PID belongs to someone else). Never ``pkill -f``.
"""

from __future__ import annotations

import os
import signal
import subprocess
import sys
from pathlib import Path
from typing import Protocol

from live.orch import protocol as P

REPO = Path(__file__).resolve().parents[2]

#: What the daemon can ask of a worker.
SIG_CHECKPOINT_STOP = "checkpoint_stop"  # preempt / pause / drain
SIG_CANCEL = "cancel"
_SIGNALS = {SIG_CHECKPOINT_STOP: signal.SIGUSR1, SIG_CANCEL: signal.SIGINT}

#: exit_record() of a worker that vanished without writing exit.json.
LOST = {"outcome": "lost"}


class Handle(Protocol):
    run_id: int
    pid: int | None

    def poll_events(self) -> list[dict]:
        """Events the worker wrote since the last call (see protocol.py)."""

    def signal(self, what: str) -> None:
        """SIG_CHECKPOINT_STOP or SIG_CANCEL."""

    def exit_record(self) -> dict | None:
        """None while the worker runs; its exit.json once it is gone, or LOST."""


class Runner(Protocol):
    def start(self, run_json: dict) -> Handle:
        """Start a worker for the run described by `run_json` (protocol.RUN_JSON)."""

    def adopt(self, run_json: dict, pid: int | None, events_offset: int = 0) -> Handle | None:
        """Re-attach to a worker a previous daemon started (None if it is gone)."""


def proc_cmdline(pid: int) -> str:
    try:
        raw = Path(f"/proc/{pid}/cmdline").read_bytes()
        return raw.replace(b"\0", b" ").decode(errors="replace")
    except OSError:
        return ""


def pid_alive(pid: int | None) -> bool:
    if not pid:
        return False
    try:
        os.kill(pid, 0)
    except ProcessLookupError:
        return False
    except PermissionError:
        return True
    # a zombie is not alive for our purposes
    try:
        stat = Path(f"/proc/{pid}/stat").read_text()
        return stat.rsplit(")", 1)[1].split()[0] != "Z"
    except (OSError, IndexError):
        return True


def owned(pid: int | None, marker: str) -> bool:
    """True if `pid` is alive and its command line contains `marker` (our run dir)."""
    return pid_alive(pid) and marker in proc_cmdline(pid)


def kill_owned(pid: int | None, marker: str, sig: int = signal.SIGKILL) -> bool:
    """Signal `pid` only if it is provably ours (see :func:`owned`)."""
    if not owned(pid, marker):
        return False
    try:
        os.kill(pid, sig)
    except ProcessLookupError:
        return False
    return True


#: The worker writes its PID here first thing (live/orch/worker.py).
PIDFILE = "worker.pid"


def find_worker_pid(run_dir: Path | str) -> int | None:
    """The live worker of `run_dir`: its PID file, else a /proc search for a process
    whose command line names the run directory (None if there is none)."""
    marker = str(run_dir)
    try:
        pid = int((Path(run_dir) / PIDFILE).read_text().strip())
    except (OSError, ValueError):
        pid = None
    if owned(pid, marker):
        return pid
    for entry in Path("/proc").iterdir():
        if entry.name.isdigit() and owned(int(entry.name), marker):
            return int(entry.name)
    return None


class ProcessHandle:
    def __init__(self, run_json: dict, pid: int, proc: subprocess.Popen | None, offset: int = 0):
        self.run_id = int(run_json["run_id"])
        self.run_dir = Path(run_json["run_dir"])
        self.pid = pid
        self.proc = proc
        self.reader = P.EventReader(self.run_dir / P.EVENTS, offset)

    @property
    def events_offset(self) -> int:
        return self.reader.offset

    def poll_events(self) -> list[dict]:
        return self.reader.read()

    def signal(self, what: str) -> None:
        if self.proc is not None and self.proc.poll() is not None:
            return
        kill_owned(self.pid, str(self.run_dir), _SIGNALS[what])

    def _gone(self) -> bool:
        if self.proc is not None:
            return self.proc.poll() is not None
        return not owned(self.pid, str(self.run_dir))

    def exit_record(self) -> dict | None:
        if not self._gone():
            return None
        return P.read_exit(self.run_dir) or dict(LOST)


class ProcessRunner:
    """Workers as child processes: ``python -m live.orch.worker RUN_DIR``."""

    def __init__(self, python: str = sys.executable, env: dict | None = None):
        self.python = python
        self.env = env

    def start(self, run_json: dict) -> ProcessHandle:
        run_dir = Path(run_json["run_dir"])
        run_dir.mkdir(parents=True, exist_ok=True)
        P.write_json_atomic(run_dir / P.RUN_JSON, run_json)
        env = dict(os.environ if self.env is None else self.env)
        env["PYTHONPATH"] = str(REPO) + (
            os.pathsep + env["PYTHONPATH"] if env.get("PYTHONPATH") else ""
        )
        with (run_dir / P.LOG).open("ab") as log:
            proc = subprocess.Popen(
                [self.python, "-m", "live.orch.worker", str(run_dir)],
                cwd=str(REPO),
                env=env,
                stdin=subprocess.DEVNULL,
                stdout=log,
                stderr=subprocess.STDOUT,
                start_new_session=True,  # a ^C at the daemon's terminal is not a cancel
            )
        return ProcessHandle(run_json, proc.pid, proc)

    def adopt(
        self, run_json: dict, pid: int | None, events_offset: int = 0
    ) -> ProcessHandle | None:
        if not owned(pid, str(run_json["run_dir"])):
            return None
        return ProcessHandle(run_json, int(pid), None, events_offset)
