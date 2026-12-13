"""Unit tests for the tracer-side cleanup in live/hwwatch.py (no ptrace needed)."""

import os
import signal
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from live import hwwatch  # noqa: E402


class Clock:
    def __init__(self):
        self.now = 0.0

    def __call__(self):
        return self.now

    def sleep(self, seconds):
        self.now += seconds


def test_stop_thread_signals_the_one_thread_and_reaps_it():
    sent = []
    polls = iter([(0, 0), (0, 0), (42, 0x137F)])
    clock = Clock()
    ok = hwwatch.stop_thread(
        7,
        42,
        send=lambda pid, tid, sig: sent.append((pid, tid, sig)),
        waitpid=lambda tid, flags: next(polls),
        clock=clock,
        sleep=clock.sleep,
    )
    assert ok is True
    # thread-directed: the process id AND the thread id, never kill(tid)
    assert sent == [(7, 42, signal.SIGSTOP)]


def test_stop_thread_never_blocks_on_a_thread_that_does_not_report():
    """The live hang: the named thread never stops, and the wait must end."""
    flags_seen = []
    clock = Clock()

    def waitpid(tid, flags):
        flags_seen.append(flags)
        return (0, 0)

    ok = hwwatch.stop_thread(
        7, 42, timeout_s=0.01, send=lambda *a: None, waitpid=waitpid, clock=clock, sleep=clock.sleep
    )
    assert ok is False
    assert all(f & os.WNOHANG for f in flags_seen)
    assert all(f & hwwatch.WALL for f in flags_seen)
    assert clock.now >= 0.01


def test_stop_thread_on_a_thread_that_is_gone():
    def send(pid, tid, sig):
        raise ProcessLookupError(3, "No such process")

    assert hwwatch.stop_thread(7, 42, send=send) is False

    def waitpid(tid, flags):
        raise ChildProcessError(10, "No child processes")

    assert hwwatch.stop_thread(7, 42, send=lambda *a: None, waitpid=waitpid) is False


def test_release_threads_counts_what_it_could_not_stop_and_always_continues(monkeypatch):
    calls = []
    monkeypatch.setattr(hwwatch, "stop_thread", lambda pid, tid: tid != 2)
    monkeypatch.setattr(hwwatch, "_ptrace", lambda req, tid, *a: calls.append((req, tid)))
    monkeypatch.setattr(os, "kill", lambda pid, sig: calls.append(("kill", pid, sig)))
    logs = []
    stuck = hwwatch.release_threads(7, [1, 2, 3], log=logs.append)
    assert stuck == 1
    assert (hwwatch.PTRACE_DETACH, 1) in calls and (hwwatch.PTRACE_DETACH, 3) in calls
    assert (hwwatch.PTRACE_DETACH, 2) not in calls
    assert calls[-1] == ("kill", 7, signal.SIGCONT)
    assert "1 of 3" in logs[0]
