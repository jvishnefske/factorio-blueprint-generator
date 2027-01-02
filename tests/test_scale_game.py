"""One real headless bot instance and one real X11 instance, started as the orchestrator does.

Each test launches the bot as a subprocess, reads its JSON event lines, lets it run,
sends SIGTERM and checks that everything it started is gone. Ports and displays come
from the ranges reserved for the scale tests (UDP 35800-35899, X :290-:299).
"""

from __future__ import annotations

import json
import os
import queue
import signal
import socket
import subprocess
import sys
import threading
import time
from pathlib import Path

import pytest

from factorio_bot.safepath import SCRATCH_ROOT
from live.netserver import ensure_template

REPO = Path(__file__).resolve().parent.parent
SCRATCH = Path(SCRATCH_ROOT) / "fbot-scale" / "pytest-game"

pytestmark = pytest.mark.game


def _udp_bindable(port: int) -> bool:
    with socket.socket(socket.AF_INET, socket.SOCK_DGRAM) as sock:
        try:
            sock.bind(("127.0.0.1", port))
        except OSError:
            return False
    return True


def free_port() -> int:
    port = next((p for p in range(35800, 35900) if _udp_bindable(p)), None)
    if port is None:
        pytest.skip("no free UDP port in 35800-35899")
    return port


def free_display() -> str:
    n = next((n for n in range(290, 300) if not Path(f"/tmp/.X11-unix/X{n}").exists()), None)
    if n is None:
        pytest.skip("no free X display in :290-:299")
    return f":{n}"


def gone(pid: int) -> bool:
    return not Path(f"/proc/{pid}").exists()


class Bot:
    """A bot subprocess whose stdout JSON lines are collected on a thread."""

    def __init__(self, argv: list[str]):
        self.proc = subprocess.Popen(
            [sys.executable, "-m", *argv],
            cwd=REPO,
            stdout=subprocess.PIPE,
            stderr=subprocess.DEVNULL,
            text=True,
        )
        self.events: list[dict] = []
        self._q: queue.Queue = queue.Queue()
        threading.Thread(target=self._pump, daemon=True).start()

    def _pump(self) -> None:
        for line in self.proc.stdout:
            ev = json.loads(line)
            self.events.append(ev)
            self._q.put(ev)

    def wait_event(self, name: str, timeout: float) -> dict:
        deadline = time.monotonic() + timeout
        while time.monotonic() < deadline:
            try:
                ev = self._q.get(timeout=1.0)
            except queue.Empty:
                continue
            if ev["event"] == name:
                return ev
        raise AssertionError(f"no {name!r} event in {timeout}s; got {self.events}")

    def terminate(self) -> float:
        """SIGTERM, wait for exit; the seconds it took."""
        t0 = time.monotonic()
        self.proc.send_signal(signal.SIGTERM)
        self.proc.wait(timeout=30)
        return time.monotonic() - t0

    def kill(self) -> None:
        if self.proc.poll() is None:
            self.proc.kill()
            self.proc.wait(timeout=10)


@pytest.fixture(scope="module")
def template() -> Path:
    return ensure_template(SCRATCH / "base-root")


def test_headless_instance_runs_and_closes(template):
    port = free_port()
    bot = Bot(
        [
            "live.scale.bot",
            "--mode",
            "headless",
            "--root",
            str(SCRATCH / "headless"),
            "--name",
            "tgame",
            "--port",
            str(port),
            "--template",
            str(template),
        ]
    )
    try:
        ready = bot.wait_event("ready", 90)
        assert ready["port"] == port
        assert ready["pids"]["bot"] == bot.proc.pid
        server_pid = ready["pids"]["server"]
        assert not gone(server_pid)
        time.sleep(40)
        ticks = [e for e in bot.events if e["event"] == "tick"]
        assert len(ticks) >= 5
        values = [e["tick"] for e in ticks]
        assert values == sorted(values)
        assert values[-1] > values[0] + 600
        close_s = bot.terminate()
        assert close_s < 30
        assert bot.proc.returncode == 0
        assert bot.events[-1]["event"] == "exit"
        assert gone(server_pid)
        assert gone(bot.proc.pid)
        print(f"headless: close {close_s:.2f}s, ticks {values[0]}..{values[-1]}")
    finally:
        bot.kill()


def test_x11_instance_runs_and_closes(template):
    display = free_display()
    bot = Bot(
        [
            "live.scale.xbot",
            "--display",
            display,
            "--root",
            str(SCRATCH / "x11"),
            "--name",
            "tx",
            "--save",
            str(template),
        ]
    )
    t0 = time.monotonic()
    try:
        ready = bot.wait_event("ready", 150)
        pids = ready["pids"]
        assert set(pids) == {"xvfb", "game", "bot"}
        assert not gone(pids["game"])
        time.sleep(max(0.0, 90 - (time.monotonic() - t0)))
        ticks = [e for e in bot.events if e["event"] == "tick"]
        assert ticks
        assert ticks[-1]["autosaves"] >= 1
        close_s = bot.terminate()
        assert close_s < 30
        assert bot.proc.returncode == 0
        assert bot.events[-1]["event"] == "exit"
        assert all(gone(p) for p in pids.values())
        assert not Path(f"/tmp/.X11-unix/X{display[1:]}").exists()
        print(f"x11: close {close_s:.2f}s, autosaves {ticks[-1]['autosaves']}")
    finally:
        bot.kill()
        # the bot kills its own children on SIGTERM; only a failed test gets here with any left
        if os.path.exists(f"/tmp/.X11-unix/X{display[1:]}") and bot.events:
            ready_pids = next((e["pids"] for e in bot.events if e["event"] == "ready"), {})
            for name in ("game", "xvfb"):
                pid = ready_pids.get(name)
                if pid and not gone(pid):
                    os.kill(pid, signal.SIGKILL)
