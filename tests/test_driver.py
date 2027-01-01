"""Unit tests for GameSession lifecycle, X11 input wrappers, and sensing in live/driver.py."""

from __future__ import annotations

import subprocess
from pathlib import Path
from types import SimpleNamespace

import pytest

from live import driver
from live.awaiting import WAIT_LOG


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
    def __init__(
        self,
        *,
        pid: int = 1234,
        returncode: int | None = None,
        timeout_on_wait: bool = False,
    ) -> None:
        self.pid = pid
        self.returncode = returncode
        self.timeout_on_wait = timeout_on_wait
        self.terminated = False
        self.killed = False
        self.wait_timeouts: list[float | None] = []

    def poll(self) -> int | None:
        return self.returncode

    def terminate(self) -> None:
        self.terminated = True

    def wait(self, timeout: float | None = None) -> int:
        self.wait_timeouts.append(timeout)
        if self.timeout_on_wait:
            raise subprocess.TimeoutExpired(cmd="fake", timeout=timeout or 0)
        self.returncode = 0
        return 0

    def kill(self) -> None:
        self.killed = True
        self.returncode = -9


@pytest.fixture(autouse=True)
def _reset_wait_log():
    WAIT_LOG.clear()
    yield
    WAIT_LOG.clear()


# -- lifecycle: _x_ready, start, wait_loaded, stop, context manager -----------


def test_x_ready_delegates_to_x_listening(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    seen: list[str] = []

    def fake_listening(display: str) -> bool:
        seen.append(display)
        return display == ":77"

    monkeypatch.setattr(driver, "_x_listening", fake_listening)
    assert driver.GameSession(tmp_path, display=":77")._x_ready() is True
    assert driver.GameSession(tmp_path, display=":78")._x_ready() is False
    assert seen == [":77", ":78"]


def test_start_passes_fbdir_save_and_launcher_prefix_and_polls_for_window(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    clock = FakeClock()
    monkeypatch.setattr(driver.time, "monotonic", clock)
    monkeypatch.setattr(driver.time, "sleep", clock.sleep)
    monkeypatch.setattr(driver, "tool", lambda name: f"/tool/{name}")

    # No server before start, then listening once Xvfb starts.
    listening_calls = 0

    def fake_listening(_display: str) -> bool:
        nonlocal listening_calls
        listening_calls += 1
        return listening_calls >= 2

    monkeypatch.setattr(driver, "_x_listening", fake_listening)

    popen_calls: list[tuple[list[str], dict]] = []
    procs = [FakeProc(pid=101), FakeProc(pid=202)]

    def fake_popen(cmd, **kw):
        popen_calls.append((list(cmd), kw))
        return procs.pop(0)

    monkeypatch.setattr(driver.subprocess, "Popen", fake_popen)

    fbdir = tmp_path / "fb"
    save = tmp_path / "start.zip"
    sess = driver.GameSession(workdir=tmp_path / "work", save=save, display=":142", fbdir=fbdir)

    xdotool_calls: list[tuple[tuple[str, ...], bool]] = []
    search_responses = ["", "98765\n11111\n"]

    def fake_xdotool(*args: str, check: bool = True) -> str:
        xdotool_calls.append((args, check))
        if args[0] == "search":
            return search_responses.pop(0)
        return ""

    monkeypatch.setattr(sess, "_xdotool", fake_xdotool)

    sess.start(timeout=10.0, launcher_prefix=["nice", "-n", "5"])

    assert fbdir.is_dir()
    xvfb_cmd, _ = popen_calls[0]
    assert xvfb_cmd == ["/tool/Xvfb", ":142", "-screen", "0", "1280x720x24", "-fbdir", str(fbdir)]
    game_cmd, game_kw = popen_calls[1]
    assert game_cmd[:2] == ["nice", "-n"]
    assert game_cmd[2] == "5"
    assert game_cmd[3] == str(driver.FACTORIO)
    assert "--load-game" in game_cmd
    assert game_cmd[game_cmd.index("--load-game") + 1] == str(save)
    assert game_kw["env"]["DISPLAY"] == ":142"
    assert sess.window == "98765"
    assert sess.pid == 202
    assert xdotool_calls[-1] == (("windowfocus", "--sync", "98765"), False)
    assert WAIT_LOG.summary()["driver.start.window_poll"]["count"] == 1
    assert "window" in sess.boot_timings


def test_start_raises_when_game_exits_before_window(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    clock = FakeClock()
    monkeypatch.setattr(driver.time, "monotonic", clock)
    monkeypatch.setattr(driver.time, "sleep", clock.sleep)
    monkeypatch.setattr(driver, "tool", lambda name: f"/tool/{name}")
    monkeypatch.setattr(driver, "_x_listening", lambda _d: False)

    procs = [FakeProc(pid=101), FakeProc(pid=202, returncode=1)]
    monkeypatch.setattr(driver.subprocess, "Popen", lambda cmd, **kw: procs.pop(0))

    sess = driver.GameSession(workdir=tmp_path, display=":143")
    monkeypatch.setattr(sess, "_x_ready", lambda: True)

    with pytest.raises(RuntimeError, match="factorio exited early"):
        sess.start(timeout=5.0)


def test_start_times_out_when_no_window_appears(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    clock = FakeClock()
    monkeypatch.setattr(driver.time, "monotonic", clock)
    monkeypatch.setattr(driver.time, "sleep", clock.sleep)
    monkeypatch.setattr(driver, "tool", lambda name: f"/tool/{name}")
    monkeypatch.setattr(driver, "_x_listening", lambda _d: False)

    procs = [FakeProc(pid=101), FakeProc(pid=202)]
    monkeypatch.setattr(driver.subprocess, "Popen", lambda cmd, **kw: procs.pop(0))

    sess = driver.GameSession(workdir=tmp_path, display=":144")
    monkeypatch.setattr(sess, "_x_ready", lambda: True)
    monkeypatch.setattr(sess, "_xdotool", lambda *a, **k: "")

    with pytest.raises(TimeoutError, match="no Factorio window appeared"):
        sess.start(timeout=2.5)
    assert WAIT_LOG.summary()["driver.start.window_poll"]["count"] == 3


def test_wait_loaded_polls_then_skips_margin_when_extra_zero(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    clock = FakeClock()
    log = tmp_path / "game.log"

    def sleep_and_write(s: float) -> None:
        clock.sleep(s)
        if clock.now >= 2.0 and not log.exists():
            log.write_bytes(b"Loading script.dat\n")

    monkeypatch.setattr(driver.time, "monotonic", clock)
    monkeypatch.setattr(driver.time, "sleep", sleep_and_write)

    sess = driver.GameSession(workdir=tmp_path)
    sess.game = FakeProc()
    sess.wait_loaded(extra=0.0)

    assert clock.now == pytest.approx(2.0)
    assert WAIT_LOG.summary()["driver.wait_loaded.poll"]["count"] == 2
    assert "driver.wait_loaded.margin" not in WAIT_LOG.summary()
    assert sess.boot_timings["loaded"] == pytest.approx(2.0)


def test_wait_loaded_margin_tolerates_missing_log_until_created(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    clock = FakeClock()
    log = tmp_path / "missing.log"

    def sleep_and_create(s: float) -> None:
        clock.sleep(s)
        if clock.now >= 0.2 and not log.exists():
            log.write_bytes(b"Checksum for script __level__/control.lua\n")

    monkeypatch.setattr(driver.time, "monotonic", clock)
    monkeypatch.setattr(driver.time, "sleep", sleep_and_create)

    sess = driver.GameSession(workdir=tmp_path)
    sess.game = FakeProc()
    sess._wait_loaded_margin(log, extra=1.0)

    assert clock.now == pytest.approx(1.0)
    assert WAIT_LOG.summary()["driver.wait_loaded.margin"]["outcomes"]["ok"] == 1


def test_wait_loaded_times_out_if_script_never_loads(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    clock = FakeClock()
    monkeypatch.setattr(driver.time, "monotonic", clock)
    monkeypatch.setattr(driver.time, "sleep", clock.sleep)

    sess = driver.GameSession(workdir=tmp_path)
    sess.game = FakeProc()
    with pytest.raises(TimeoutError, match="map never finished loading"):
        sess.wait_loaded()
    assert clock.now == pytest.approx(180.0)


def test_stop_terminates_kills_on_timeout_and_skips_exited(tmp_path: Path) -> None:
    sess = driver.GameSession(workdir=tmp_path)
    game = FakeProc(pid=10, timeout_on_wait=True)
    xvfb = FakeProc(pid=11, timeout_on_wait=False)
    sess.game = game
    sess.xvfb = xvfb

    sess.stop()
    assert game.terminated is True
    assert game.killed is True
    assert game.wait_timeouts == [15]
    assert xvfb.terminated is True
    assert xvfb.killed is False
    assert xvfb.wait_timeouts == [15]

    # Already-exited and None processes are left untouched.
    already_dead = FakeProc(pid=12, returncode=0)
    sess.game = already_dead
    sess.xvfb = None
    sess.stop()
    assert already_dead.terminated is False
    assert already_dead.killed is False


def test_context_manager_starts_and_stops_even_on_error(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    events: list[str] = []
    sess = driver.GameSession(workdir=tmp_path)
    monkeypatch.setattr(sess, "start", lambda: events.append("start"))
    monkeypatch.setattr(sess, "stop", lambda: events.append("stop"))

    with sess as entered:
        assert entered is sess
        events.append("body")
    assert events == ["start", "body", "stop"]

    events.clear()
    with pytest.raises(ValueError, match="boom"), sess:
        raise ValueError("boom")
    assert events == ["start", "stop"]


def test_pid_requires_running_game(tmp_path: Path) -> None:
    sess = driver.GameSession(workdir=tmp_path)
    with pytest.raises(AssertionError):
        _ = sess.pid
    sess.game = FakeProc(pid=9001)
    assert sess.pid == 9001


# -- input wrappers & geometry ------------------------------------------------


def test_xdotool_runs_with_display_and_handles_check_flag(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(driver, "tool", lambda name: f"/tool/{name}")
    calls: list[tuple[list[str], dict]] = []

    def fake_run(cmd, **kw):
        calls.append((list(cmd), kw))
        if "fail" in cmd:
            return SimpleNamespace(returncode=1, stdout="partial\n", stderr=" bad window \n")
        return SimpleNamespace(returncode=0, stdout="ok\n", stderr="")

    monkeypatch.setattr(driver.subprocess, "run", fake_run)
    sess = driver.GameSession(workdir=tmp_path, display=":88")

    assert sess._xdotool("getactivewindow") == "ok\n"
    assert calls[-1][0] == ["/tool/xdotool", "getactivewindow"]
    assert calls[-1][1]["env"]["DISPLAY"] == ":88"

    with pytest.raises(RuntimeError, match=r"xdotool fail arg: bad window"):
        sess._xdotool("fail", "arg")

    assert sess._xdotool("fail", "arg", check=False) == "partial\n"


def test_input_wrappers_and_geometry(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    sess = driver.GameSession(workdir=tmp_path)
    sess.window = "555"
    sent: list[tuple[tuple[str, ...], bool]] = []

    def fake_xdotool(*args: str, check: bool = True) -> str:
        sent.append((args, check))
        if args[0] == "getwindowgeometry":
            return "WINDOW=555\nX=10\nY=20\nWIDTH=1280\nHEIGHT=720\nSCREEN=0\n"
        return ""

    monkeypatch.setattr(sess, "_xdotool", fake_xdotool)

    sess.focus()
    sess.key("Escape")
    sess.key_down("w")
    sess.key_up("w")
    sess.mouse_up(1)
    sess.type_text("iron")
    geom = sess.geometry()

    assert geom == (10, 20, 1280, 720)
    assert sent == [
        (("windowfocus", "--sync", "555"), False),
        (("key", "--clearmodifiers", "Escape"), True),
        (("keydown", "w"), True),
        (("keyup", "w"), True),
        (("mouseup", "1"), True),
        (("type", "--delay", "30", "iron"), True),
        (("getwindowgeometry", "--shell", "555"), True),
    ]


# -- sensing: gui_state, slot_filled, close_guis, ensure_ingame ---------------


def test_gui_state_queries_gui_probes(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    sess = driver.GameSession(workdir=tmp_path)
    asked: list[list[tuple[int, int]]] = []
    # All-dark non-frame pixels classify as "world".
    world_pixels = [(20, 25, 10)] * len(driver.GUI_PROBES)

    def fake_pixels(coords, shot=None):
        asked.append(list(coords))
        return world_pixels

    monkeypatch.setattr(sess, "pixels", fake_pixels)
    assert sess.gui_state() == "world"
    assert asked == [list(driver.GUI_PROBES)]


def test_slot_filled_samples_four_points(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    sess = driver.GameSession(workdir=tmp_path)
    asked: list[list[tuple[int, int]]] = []
    responses = [
        [(36, 35, 36), (36, 35, 36), (36, 35, 36), (36, 35, 36)],  # empty flat slot
        [(36, 35, 36), (36, 35, 36), (36, 35, 36), (110, 110, 110)],  # bright sample (>95)
        [(36, 35, 36), (70, 30, 30), (36, 35, 36), (36, 35, 36)],  # colourful sample (spread >25)
    ]

    def fake_pixels(coords, shot=None):
        asked.append(list(coords))
        return responses.pop(0)

    monkeypatch.setattr(sess, "pixels", fake_pixels)
    assert sess.slot_filled(100, 200) is False
    assert sess.slot_filled(100, 200) is True
    assert sess.slot_filled(100, 200) is True
    assert asked[0] == [(100, 200), (106, 206), (94, 194), (106, 194)]


def test_close_guis_raises_after_exhausting_tries(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    clock = FakeClock()
    monkeypatch.setattr(driver.time, "sleep", clock.sleep)
    sess = driver.GameSession(workdir=tmp_path)
    keys: list[str] = []
    monkeypatch.setattr(sess, "gui_state", lambda: "menu")
    monkeypatch.setattr(sess, "key", keys.append)

    with pytest.raises(RuntimeError, match="could not get back to the world view"):
        sess.close_guis(tries=2)
    assert keys == ["Escape", "Escape"]
    assert clock.sleeps == [1.2, 1.2]


def test_ensure_ingame_dismisses_loading_and_intro_dialog_then_succeeds(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    clock = FakeClock()
    monkeypatch.setattr(driver.time, "monotonic", clock)
    monkeypatch.setattr(driver.time, "sleep", clock.sleep)

    sess = driver.GameSession(workdir=tmp_path)
    actions: list[str] = []
    monkeypatch.setattr(sess, "focus", lambda: actions.append("focus"))
    monkeypatch.setattr(sess, "key", lambda k: actions.append(f"key:{k}"))

    # 1) black loading screen (no HUD -> 2.5s sleep)
    # 2) HUD present + grey intro dialog (HUD ok -> 1.5s sleep)
    # 3) HUD present + world terrain behind dismissed dialog -> done
    frames = [
        [(0, 0, 0), (0, 0, 0), (0, 0, 0)],
        [(60, 60, 60), (49, 48, 49), (64, 63, 64)],
        [(60, 60, 60), (34, 37, 9), (49, 53, 14)],
    ]
    monkeypatch.setattr(sess, "pixels", lambda coords, shot=None: frames.pop(0))

    sess.ensure_ingame(timeout=20.0)
    assert actions == ["focus", "key:Tab", "focus", "key:Tab"]
    assert clock.sleeps == [2.5, 1.5]
    assert sess.boot_timings["ingame"] == pytest.approx(4.0)


def test_ensure_ingame_times_out_if_dialog_never_clears(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    clock = FakeClock()
    monkeypatch.setattr(driver.time, "monotonic", clock)
    monkeypatch.setattr(driver.time, "sleep", clock.sleep)

    sess = driver.GameSession(workdir=tmp_path)
    monkeypatch.setattr(sess, "focus", lambda: None)
    monkeypatch.setattr(sess, "key", lambda _k: None)
    monkeypatch.setattr(
        sess, "pixels", lambda coords, shot=None: [(60, 60, 60), (50, 50, 50), (50, 50, 50)]
    )

    with pytest.raises(TimeoutError, match="dismissed-dialog in-game state"):
        sess.ensure_ingame(timeout=3.0)
    assert clock.sleeps == [1.5, 1.5]
