"""Unit tests for Step 3 boot readiness waits (fake clocks, fake procs, no game)."""

from __future__ import annotations

import os
import socket
import struct
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from live import driver, rig, xdisplay  # noqa: E402
from live.awaiting import WAIT_LOG  # noqa: E402


class FakeClock:
    def __init__(self, start: float = 0.0) -> None:
        self.now = float(start)
        self.sleeps: list[float] = []

    def __call__(self) -> float:
        return self.now

    def sleep(self, seconds: float) -> None:
        self.sleeps.append(seconds)
        self.now += seconds


class FakeProc:
    def __init__(self, exit_at: float | None = None, clock: FakeClock | None = None, code: int = 1):
        self.exit_at = exit_at
        self.clock = clock
        self.code = code
        self.pid = 4242

    def poll(self) -> int | None:
        if self.exit_at is None:
            return None
        if self.clock is None or self.clock.now >= self.exit_at:
            return self.code
        return None


@pytest.fixture(autouse=True)
def _reset_wait_log():
    WAIT_LOG.clear()
    yield
    WAIT_LOG.clear()


# -- 1. driver.start Xvfb readiness -------------------------------------------


def _patch_driver_start(monkeypatch, clock: FakeClock, xvfb_proc: FakeProc, game_proc: FakeProc):
    procs = [xvfb_proc, game_proc]

    def fake_popen(cmd, **kw):
        return procs.pop(0)

    monkeypatch.setattr(driver.time, "monotonic", clock)
    monkeypatch.setattr(driver.time, "sleep", clock.sleep)
    monkeypatch.setattr(driver.subprocess, "Popen", fake_popen)
    monkeypatch.setattr(driver, "tool", lambda name: f"/fake/{name}")


def test_xvfb_ready_early_returns_before_old_constant(tmp_path, monkeypatch):
    clock = FakeClock()
    _patch_driver_start(monkeypatch, clock, FakeProc(), FakeProc())
    sess = driver.GameSession(workdir=tmp_path, display=":197")
    monkeypatch.setattr(driver, "_x_listening", lambda d: False)  # nobody on :197 yet
    monkeypatch.setattr(
        sess,
        "_x_ready",
        lambda: True if clock.now >= 0.1 else (_ for _ in ()).throw(FileNotFoundError("not yet")),
    )
    monkeypatch.setattr(sess, "_xdotool", lambda *a, **k: "12345\n")

    sess.start()
    assert clock.now == pytest.approx(0.1)
    assert sum(clock.sleeps) == pytest.approx(0.1)
    assert sess.boot_timings["xvfb"] == pytest.approx(0.1)
    assert WAIT_LOG.summary()["driver.start.xvfb"]["outcomes"]["ok"] == 1


def test_xvfb_never_ready_sleeps_exact_old_constant(tmp_path, monkeypatch):
    clock = FakeClock()
    _patch_driver_start(monkeypatch, clock, FakeProc(), FakeProc())
    sess = driver.GameSession(workdir=tmp_path, display=":197")
    monkeypatch.setattr(driver, "_x_listening", lambda d: False)  # nobody on :197 yet
    monkeypatch.setattr(sess, "_x_ready", lambda: False)
    monkeypatch.setattr(sess, "_xdotool", lambda *a, **k: "12345\n")

    sess.start()
    assert clock.now == pytest.approx(driver.XVFB_READY_TIMEOUT_S)
    assert sum(clock.sleeps) == pytest.approx(1.5)
    assert WAIT_LOG.summary()["driver.start.xvfb"]["outcomes"]["fallback"] == 1


def test_xvfb_dead_process_raises_immediately(tmp_path, monkeypatch):
    clock = FakeClock()
    xvfb = FakeProc(exit_at=0.04, clock=clock, code=1)
    _patch_driver_start(monkeypatch, clock, xvfb, FakeProc())
    sess = driver.GameSession(workdir=tmp_path, display=":197")
    monkeypatch.setattr(driver, "_x_listening", lambda d: False)  # nobody on :197 yet
    monkeypatch.setattr(sess, "_x_ready", lambda: False)

    with pytest.raises(RuntimeError, match="Xvfb could not bind"):
        sess.start()
    assert clock.now < 0.2  # failed right away, did not wait out 1.5 s


def test_xvfb_preexisting_server_is_not_mistaken_for_ready(tmp_path, monkeypatch):
    clock = FakeClock()
    xvfb = FakeProc(exit_at=0.1, clock=clock, code=1)
    _patch_driver_start(monkeypatch, clock, xvfb, FakeProc())
    sess = driver.GameSession(workdir=tmp_path, display=":197")
    # Another X server already listens on :197 before ours starts.
    monkeypatch.setattr(driver, "_x_listening", lambda d: True)
    # Even if _x_ready() would return True against the stale server, it must not be trusted.
    monkeypatch.setattr(sess, "_x_ready", lambda: True)

    with pytest.raises(RuntimeError, match="Xvfb could not bind"):
        sess.start()
    assert clock.now == pytest.approx(0.1)


NET_UNIX = """\
Num       RefCount Protocol Flags    Type St Inode Path
0000000000000000: 00000002 00000000 00010000 0001 01 20211 /tmp/.X11-unix/X95
0000000000000000: 00000002 00000000 00010000 0001 01 20210 @/tmp/.X11-unix/X96
0000000000000000: 00000003 00000000 00000000 0001 03 20213 /tmp/.X11-unix/X97
0000000000000000: 00000002 00000000 00010000 0001 01 20214 /run/user/1000/bus
0000000000000000: 00000003 00000000 00000000 0001 03 20215
garbage line
0000000000000000: 00000002 00000000 zzzzzzzz 0001 01 20216 /tmp/.X11-unix/X98
"""


def test_listening_displays_reads_the_kernel_socket_table():
    # :95 (socket file) and :96 (abstract) listen; :97 is a connected client
    # socket, not a server; the rest are not X sockets or not parseable.
    assert xdisplay.listening_displays(NET_UNIX) == {95, 96}
    assert xdisplay.listening_displays("") == set()
    assert xdisplay.display_number(":99.0") == 99
    assert xdisplay.display_number("invalid") is None


def test_free_display_skips_every_listening_server():
    assert rig.free_display(95, 100, in_use={95, 96}) == ":97"
    with pytest.raises(RuntimeError, match="no free X display"):
        rig.free_display(95, 97, in_use={95, 96})


def test_x_listening_sees_a_real_listening_socket(monkeypatch):
    assert driver._x_listening("invalid") is False
    # An abstract-namespace socket named like an X server's shows up in the
    # real /proc/net/unix while it listens, and is gone once closed.
    srv = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
    try:
        srv.bind(f"\0fbot-test-{os.getpid()}/.X11-unix/X198")
        assert 198 not in xdisplay.displays_in_use()
        srv.listen(1)
        assert driver._x_listening(":198") is True
        assert rig.free_display(198, 200) != ":198"
    finally:
        srv.close()
    assert driver._x_listening(":198.0") is False


# -- 2. driver.wait_loaded margin ---------------------------------------------


@pytest.mark.parametrize(
    "marker",
    [
        b"  40.225 Checksum for script __level__/control.lua: 2722821277\n",
        (
            b"  12.000 Info ServerMultiplayerManager.cpp: "
            b"changing state from(CreatingGame) to(InGame)\n"
        ),
    ],
)
def test_wait_loaded_returns_early_when_marker_appears(tmp_path, monkeypatch, marker):
    clock = FakeClock()
    log = tmp_path / "game.log"
    log.write_bytes(b"  40.222 Loading script.dat: 1222 bytes.\n")

    orig_sleep = clock.sleep

    def sleep_and_write(s):
        orig_sleep(s)
        if clock.now >= 0.25 and marker not in log.read_bytes():
            log.write_bytes(log.read_bytes() + marker)

    monkeypatch.setattr(driver.time, "monotonic", clock)
    monkeypatch.setattr(driver.time, "sleep", sleep_and_write)

    sess = driver.GameSession(workdir=tmp_path)
    sess.game = FakeProc()
    sess.wait_loaded(extra=8.0)

    # The marker is seen at 0.3 s, but a marker alone is no readiness signal
    # (it is logged milliseconds after the script load): the floor stays.
    assert clock.now == pytest.approx(driver.LOADED_MARGIN_FLOOR_S)
    assert sum(clock.sleeps) == pytest.approx(driver.LOADED_MARGIN_FLOOR_S)
    assert WAIT_LOG.summary()["driver.wait_loaded.margin"]["outcomes"]["ok"] == 1
    assert WAIT_LOG.summary()["driver.wait_loaded.floor"]["count"] == 1


def test_wait_loaded_without_marker_sleeps_exact_old_constant(tmp_path, monkeypatch):
    clock = FakeClock()
    log = tmp_path / "game.log"
    log.write_bytes(b"  40.222 Loading script.dat: 1222 bytes.\n")

    monkeypatch.setattr(driver.time, "monotonic", clock)
    monkeypatch.setattr(driver.time, "sleep", clock.sleep)

    sess = driver.GameSession(workdir=tmp_path)
    sess.game = FakeProc()
    sess.wait_loaded(extra=8.0)

    assert clock.now == pytest.approx(8.0)
    assert sum(clock.sleeps) == pytest.approx(8.0)
    assert WAIT_LOG.summary()["driver.wait_loaded.margin"]["outcomes"]["fallback"] == 1


def test_wait_loaded_dead_game_raises_during_load_and_during_margin(tmp_path, monkeypatch):
    # Dead before Loading script.dat appears
    clock1 = FakeClock()
    monkeypatch.setattr(driver.time, "monotonic", clock1)
    monkeypatch.setattr(driver.time, "sleep", clock1.sleep)
    sess1 = driver.GameSession(workdir=tmp_path)
    sess1.game = FakeProc(exit_at=0.0, clock=clock1, code=1)
    with pytest.raises(RuntimeError, match="factorio exited early"):
        sess1.wait_loaded(extra=8.0)
    assert clock1.now == 0.0

    # Dead during the post-script-load margin
    clock2 = FakeClock()
    (tmp_path / "game.log").write_bytes(b"Loading script.dat: 1222 bytes.\n")
    monkeypatch.setattr(driver.time, "monotonic", clock2)
    monkeypatch.setattr(driver.time, "sleep", clock2.sleep)
    sess2 = driver.GameSession(workdir=tmp_path)
    sess2.game = FakeProc(exit_at=0.25, clock=clock2, code=139)
    with pytest.raises(RuntimeError, match="factorio exited early"):
        sess2.wait_loaded(extra=8.0)
    assert clock2.now == pytest.approx(0.3)


# -- 3. rig.wait_tick_steady (replaces rig.boot 8 s post-boot sleep) ----------


class PieceWiseTick:
    """Tick counter with a scheduled UPS curve: list of (until_t, ups)."""

    def __init__(self, clock: FakeClock, schedule: list[tuple[float, float]]):
        self.clock = clock
        self.schedule = schedule

    def read(self) -> int:
        t = self.clock.now
        ticks = 1000.0
        prev = 0.0
        for until, ups in self.schedule:
            if t <= prev:
                break
            dt = min(t, until) - prev
            ticks += dt * ups
            prev = until
        return int(ticks)


def test_wait_tick_steady_returns_early_when_healthy():
    clock = FakeClock()
    tick = PieceWiseTick(clock, [(100.0, 60.0)])
    rate = rig.wait_tick_steady(tick, alive=lambda: True, clock=clock, sleep=clock.sleep)
    assert rate == pytest.approx(60.0)
    assert clock.now == pytest.approx(0.5)
    assert WAIT_LOG.summary()["rig.boot.settle"]["outcomes"]["ok"] == 1


def test_wait_tick_steady_waits_out_bursty_start_then_returns_early():
    clock = FakeClock()
    # Bursty 10 UPS for first 1.0 s, then steady 60 UPS
    tick = PieceWiseTick(clock, [(1.0, 10.0), (100.0, 60.0)])
    rate = rig.wait_tick_steady(tick, alive=lambda: True, clock=clock, sleep=clock.sleep)
    assert rate is not None
    assert rate >= 48.0
    assert 1.0 < clock.now < 2.5
    assert WAIT_LOG.summary()["rig.boot.settle"]["outcomes"]["ok"] == 1


def test_wait_tick_steady_accepts_fast_mode_resumed_save():
    clock = FakeClock()
    tick = PieceWiseTick(clock, [(100.0, 480.0)])
    rate = rig.wait_tick_steady(tick, speed=8, alive=lambda: True, clock=clock, sleep=clock.sleep)
    assert rate == pytest.approx(480.0)
    assert clock.now == pytest.approx(0.5)


@pytest.mark.parametrize("mode", ["frozen", "slow", "oserror", "structerror", "none"])
def test_wait_tick_steady_never_ready_sleeps_exact_old_constant(mode):
    clock = FakeClock()
    if mode == "frozen":
        tick = PieceWiseTick(clock, [(100.0, 0.0)])
    elif mode == "slow":
        tick = PieceWiseTick(clock, [(100.0, 20.0)])  # < 0.8 * 60 = 48 UPS
    elif mode == "oserror":
        tick = type(
            "Bad", (), {"read": staticmethod(lambda: (_ for _ in ()).throw(OSError("e")))}
        )()
    elif mode == "structerror":
        tick = type(
            "Bad", (), {"read": staticmethod(lambda: (_ for _ in ()).throw(struct.error("short")))}
        )()
    else:
        tick = None

    logs: list[str] = []
    res = rig.wait_tick_steady(
        tick, alive=lambda: True, clock=clock, sleep=clock.sleep, log=logs.append
    )
    assert res is None
    assert clock.now == pytest.approx(8.0)
    assert sum(clock.sleeps) == pytest.approx(8.0)
    assert WAIT_LOG.summary()["rig.boot.settle"]["outcomes"]["fallback"] == 1
    assert any("fallback" in line for line in logs)


def test_wait_tick_steady_dead_process_raises_immediately():
    clock = FakeClock()
    tick = PieceWiseTick(clock, [(100.0, 0.0)])
    with pytest.raises(RuntimeError, match="factorio exited"):
        rig.wait_tick_steady(tick, alive=lambda: clock.now < 0.6, clock=clock, sleep=clock.sleep)
    assert clock.now < 1.5


# -- GameSession.screenshot ---------------------------------------------------


def test_screenshot_keeps_the_path_off_the_command_line(tmp_path, monkeypatch):
    commands = []

    def fake_run(cmd, **kw):
        commands.append(cmd)
        assert kw["check"]
        assert kw["capture_output"]
        return driver.subprocess.CompletedProcess(cmd, 0, stdout=b"png bytes", stderr=b"")

    monkeypatch.setattr(driver.subprocess, "run", fake_run)
    monkeypatch.setattr(driver, "tool", lambda name: f"/fake/{name}")
    sess = driver.GameSession(workdir=tmp_path, display=":197")

    target = tmp_path / "msl:odd|name.png"
    assert sess.screenshot(str(target)) == target

    assert target.read_bytes() == b"png bytes"
    assert commands == [["/fake/import", "-window", "root", "png:-"]]
