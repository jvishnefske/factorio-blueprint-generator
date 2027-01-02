"""Tests for timed_sleep instrumentation, run-report waits hook, and [boot] phase logs."""

from __future__ import annotations

import json
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from live import driver, fastmode, gui, rig, speedrun  # noqa: E402
from live.awaiting import WAIT_LOG  # noqa: E402


@pytest.fixture(autouse=True)
def _clean_wait_log():
    WAIT_LOG.clear()
    yield
    WAIT_LOG.clear()


def test_fastmode_and_gui_and_driver_record_stable_site_names(monkeypatch):
    # fastmode
    class FakeTick:
        def __init__(self):
            self.n = 0

        def read(self):
            self.n += 60
            return self.n

    class FakeSession:
        def key(self, k):
            pass

        def type_text(self, t):
            pass

    t = [0.0]

    def fake_sleep(s):
        t[0] += s

    fastmode.measure_ups(FakeTick(), seconds=2.0, wall=lambda: t[0], sleep=fake_sleep)
    fastmode.console_command(FakeSession(), "/c game.speed=2", sleep=fake_sleep)

    # gui
    class FakeGuiEnv:
        def __init__(self):
            self.t = 0.0
            self.reads = 0

        def gui_type(self):
            self.reads += 1
            return 3 if self.reads >= 2 else 0

        def gui_class(self):
            return "ControllerGui"

        def tick_alive(self):
            return True

        def key(self, k):
            pass

        def gui_state(self):
            return "world"

        def sleep(self, s):
            self.t += s

        def clock(self):
            return self.t

    env = FakeGuiEnv()
    mg = gui.MemoryGui(
        env, env, env.tick_alive, sleep=env.sleep, clock=env.clock, log=lambda *_: None
    )
    mg.wait("window", timeout=1.0)

    # driver
    monkeypatch.setattr(driver.time, "sleep", fake_sleep)
    sess = driver.GameSession(workdir=Path("/tmp/fbot-unused"))
    monkeypatch.setattr(sess, "_xdotool", lambda *a, **k: "")
    sess.click(10, 20, dwell=0.15)
    sess.mouse_down(1, dwell=0.15)
    sess.hold("w", 0.25)

    summary = WAIT_LOG.summary()
    for site in (
        "fastmode.measure_ups",
        "fastmode.console.open",
        "fastmode.console.type",
        "fastmode.console.settle",
        "gui.wait.poll",
        "driver.click.dwell",
        "driver.mouse_down.dwell",
        "driver.hold",
    ):
        assert site in summary, f"missing site {site} in {sorted(summary)}"
        entry = summary[site]
        assert set(entry) == {"count", "total", "max", "mean", "outcomes"}
        assert entry["count"] >= 1
        assert entry["total"] >= 0.0
        assert entry["max"] >= entry["mean"] >= 0.0


def test_speedrun_report_includes_waits_summary_shape(tmp_path):
    WAIT_LOG.record("rig.boot.settle", 8.0, "ok")
    WAIT_LOG.record("driver.wait_loaded.margin", 8.0, "ok")
    report_path = tmp_path / "sim-report.json"
    assert speedrun.main(["sim", "--through", "M1", "--report", str(report_path)]) == 0
    data = json.loads(report_path.read_text())
    assert "waits" in data
    waits = data["waits"]
    assert waits["rig.boot.settle"] == {
        "count": 1,
        "total": 8.0,
        "max": 8.0,
        "mean": 8.0,
        "outcomes": {"ok": 1, "fallback": 0, "timeout": 0},
    }
    assert waits["driver.wait_loaded.margin"]["total"] == 8.0


def test_rig_boot_logs_all_boot_phases(tmp_path, monkeypatch):
    """LiveRig.boot logs a [boot] wall-time line for every boot phase."""
    import live.actions as actions_mod
    import live.fastinput as fastinput_mod
    import live.gui as gui_mod
    import live.livenav as livenav_mod
    import live.state as state_mod
    import live.tickmover as tickmover_mod

    now = [100.0]

    def fake_monotonic():
        return now[0]

    def fake_sleep(s):
        now[0] += s

    class FakeGameSession:
        def __init__(self, workdir, save, display, fbdir):
            self.workdir = workdir
            self.save = save
            self.display = display
            self.fbdir = fbdir
            self.boot_timings = {}
            self.game = type("FakeProc", (), {"poll": staticmethod(lambda: None)})()

        def start(self):
            now[0] += 0.4
            self.boot_timings["xvfb"] = 0.4
            now[0] += 3.1
            self.boot_timings["window"] = 3.1

        def wait_loaded(self):
            now[0] += 12.0

        def ensure_ingame(self):
            now[0] += 2.0

        def close_guis(self):
            pass

        def key(self, k):
            pass

    class FakeState:
        controller = 0x1000
        pose = None
        tick = None

        @staticmethod
        def _read(addr, size):
            return b"\x00" * size

        @classmethod
        def attach(cls, session, **kw):
            now[0] += 1.5
            return cls()

    class FakePose:
        @classmethod
        def from_state(cls, state):
            return cls()

        def read(self):
            return (0.0, 0.0)

    class FakeTick:
        addr = 0x5000
        mirrors = [0x5000]
        ups = 60.0

        def read(self):
            return 1000 + int(now[0] * 60)

    class FakeSuite:
        def __init__(self, *a, **kw):
            pass

        def promote_mirror(self):
            now[0] += 0.3
            return True

        def tick_alive(self):
            return True

        def precheck(self):
            return True

        def ensure(self):
            return True

    def fake_acquire_tick(*a, **kw):
        now[0] += 6.0
        return FakeTick()

    monkeypatch.setattr(rig.time, "monotonic", fake_monotonic)
    monkeypatch.setattr(rig.time, "sleep", fake_sleep)
    monkeypatch.setattr(driver, "GameSession", FakeGameSession)
    monkeypatch.setattr(fastinput_mod, "XInput", lambda display: object())
    monkeypatch.setattr(state_mod, "State", FakeState)
    monkeypatch.setattr(rig, "CharacterPose", FakePose)
    monkeypatch.setattr(rig, "acquire_tick", fake_acquire_tick)
    monkeypatch.setattr(rig, "SensorSuite", FakeSuite)
    monkeypatch.setattr(tickmover_mod, "TickMover", lambda *a, **kw: object())
    nav_kw: dict = {}
    monkeypatch.setattr(livenav_mod, "LiveNav", lambda *a, **kw: nav_kw.update(kw) or object())
    monkeypatch.setattr(actions_mod, "LiveBackend", lambda *a, **kw: object())
    monkeypatch.setattr(
        gui_mod, "selftest", lambda g, s, log=print: now.__setitem__(0, now[0] + 0.2) or True
    )

    logs: list[str] = []
    lr = rig.LiveRig(tmp_path, display=":199", research=False, log=logs.append)
    save = tmp_path / "save.zip"
    save.write_bytes(b"PK")
    lr.boot(save)

    # The walker's obstacle grid gets footprints for buildings only: a tree
    # sized by the game data's (1, 1) blocks whole tiles (live m5-0895).
    assert nav_kw["size_of"]("stone-furnace") == (2, 2)
    assert nav_kw["size_of"]("tree-03") is None

    boot_lines = [line for line in logs if line.startswith("[boot] ")]
    for phase in (
        "xvfb",
        "window",
        "loaded",
        "ingame",
        "settle",
        "state attach",
        "tick acquire",
        "mirror settle",
        "apply_speed",
        "gui self-test",
        "total",
    ):
        assert any(line.startswith(f"[boot] {phase}: ") for line in boot_lines), (
            f"missing [boot] phase {phase!r} in {boot_lines}"
        )
        assert phase in lr.boot_timings

    # The post-boot settle stays a fixed sleep before the tick scan (a reactive one
    # after the scan let it lock a wrong counter in a live boot).
    assert WAIT_LOG.summary()["rig.boot.settle"]["total"] == pytest.approx(8.0)
    assert WAIT_LOG.summary()["rig.boot.mirror_settle"]["total"] == pytest.approx(2.0)
