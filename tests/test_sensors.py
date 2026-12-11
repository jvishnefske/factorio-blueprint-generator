"""Unit tests for live/sensors.py: the deterministic pose and the lock supervisor."""

import struct
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from live import sensors  # noqa: E402


class FakeMemory:
    """Sparse address -> bytes store standing in for /proc/<pid>/mem."""

    def __init__(self):
        self.cells: dict[int, bytes] = {}

    def put(self, addr: int, data: bytes) -> None:
        self.cells[addr] = data

    def read(self, addr: int, size: int) -> bytes:
        data = self.cells.get(addr)
        if data is None:
            raise OSError(f"unmapped {addr:#x}")
        return data[:size]


def character_memory(x_raw: int, y_raw: int, controller=0x1000, character=0x9000) -> FakeMemory:
    mem = FakeMemory()
    mem.put(controller + sensors.CONTROLLER_CHARACTER_OFF, struct.pack("<Q", character))
    mem.put(character + sensors.ENT_POS_OFF, struct.pack("<ii", x_raw, y_raw))
    return mem


# -- CharacterPose --------------------------------------------------------------


def test_character_pose_decodes_fixed_point_position():
    mem = character_memory(256 * 12 + 128, -256 * 3)
    pose = sensors.CharacterPose(mem.read, 0x1000)
    assert pose.read() == (12.5, -3.0)


def test_character_pose_follows_a_reallocated_character():
    """The Character* is re-read every time, so a respawn cannot strand it."""
    mem = character_memory(0, 0)
    pose = sensors.CharacterPose(mem.read, 0x1000)
    assert pose.read() == (0.0, 0.0)
    mem.put(0x1000 + sensors.CONTROLLER_CHARACTER_OFF, struct.pack("<Q", 0xA000))
    mem.put(0xA000 + sensors.ENT_POS_OFF, struct.pack("<ii", 512, 768))
    assert pose.read() == (2.0, 3.0)


def test_character_pose_without_a_character_is_a_sensor_error():
    mem = FakeMemory()
    mem.put(0x1000 + sensors.CONTROLLER_CHARACTER_OFF, struct.pack("<Q", 0))
    pose = sensors.CharacterPose(mem.read, 0x1000)
    with pytest.raises(sensors.SensorError, match="no character"):
        pose.read()


def test_character_pose_turns_a_bad_read_into_a_sensor_error():
    pose = sensors.CharacterPose(FakeMemory().read, 0x1000)
    with pytest.raises(sensors.SensorError):
        pose.read()


# -- tick health ----------------------------------------------------------------


class FakeClock:
    def __init__(self):
        self.now = 0.0

    def __call__(self) -> float:
        return self.now

    def sleep(self, seconds: float) -> None:
        self.now += seconds


class FakeTick:
    """A tick counter that advances `ups` ticks per fake second (0 = frozen)."""

    def __init__(self, clock: FakeClock, ups: float = 60.0, start: int = 1000):
        self.clock = clock
        self.rate = ups
        self.start = start
        self.ups = ups
        self.addr = 0x5000
        self.mirrors = [0x5000]
        self.closed = False

    #: addr -> rate, for tests that move a sensor onto another address
    by_addr: dict[int, float] = {}

    def read(self) -> int:
        rate = self.by_addr.get(self.addr, self.rate)
        return self.start + int(self.clock.now * rate)

    def close(self) -> None:
        self.closed = True


def test_tick_rate_measures_ticks_per_second():
    clock = FakeClock()
    tick = FakeTick(clock, ups=60.0)
    assert sensors.tick_rate(tick, 0.5, sleep=clock.sleep, clock=clock) == pytest.approx(60.0)


@pytest.mark.parametrize(("ups", "ok"), [(60.0, True), (20.0, True), (0.0, False), (400.0, False)])
def test_tick_healthy_wants_a_plausible_rate(ups, ok):
    clock = FakeClock()
    tick = FakeTick(clock, ups=ups)
    assert sensors.tick_healthy(tick, sleep=clock.sleep, clock=clock) is ok


def test_tick_healthy_is_false_when_the_read_faults():
    clock = FakeClock()

    class Dead:
        def read(self):
            raise OSError("gone")

    assert sensors.tick_healthy(Dead(), sleep=clock.sleep, clock=clock) is False


# -- acquire_tick -----------------------------------------------------------------


def test_acquire_tick_retries_a_failed_scan_and_prepares_each_attempt():
    clock = FakeClock()
    prepared = []
    outcomes = [RuntimeError("no candidate froze on pause"), RuntimeError("lost all"), None]

    def find(session):
        outcome = outcomes.pop(0)
        if outcome is not None:
            raise outcome
        return FakeTick(clock)

    tick = sensors.acquire_tick(
        "session",
        find=find,
        prepare=lambda: prepared.append(1),
        sleep=clock.sleep,
        clock=clock,
        log=lambda *_: None,
    )
    assert isinstance(tick, FakeTick)
    assert len(prepared) == 3


def test_acquire_tick_rejects_a_lock_that_does_not_advance():
    """A scan can lock a cell that then sits still; that is not a tick sensor."""
    clock = FakeClock()
    found = [FakeTick(clock, ups=0.0), FakeTick(clock, ups=60.0)]
    seen = list(found)

    tick = sensors.acquire_tick(
        "session",
        find=lambda session: found.pop(0),
        sleep=clock.sleep,
        clock=clock,
        log=lambda *_: None,
    )
    assert tick is seen[1]
    assert seen[0].closed


def test_acquire_tick_gives_up_with_a_sensor_error():
    clock = FakeClock()

    def find(session):
        raise RuntimeError("tick scan lost all candidates")

    with pytest.raises(sensors.SensorError, match="4 attempts"):
        sensors.acquire_tick(
            "session", find=find, attempts=4, sleep=clock.sleep, clock=clock, log=lambda *_: None
        )


# -- SensorSuite ------------------------------------------------------------------


class FakeGuiSession:
    def __init__(self):
        self.closed_guis = 0
        self.released = []

    def close_guis(self):
        self.closed_guis += 1

    def key_up(self, key):
        self.released.append(key)


class FakeState:
    def __init__(self, inventory_ok=True):
        self.inventory_ok = inventory_ok
        self.tick = None
        self.pose = None

    def read_inventory(self):
        if not self.inventory_ok:
            raise RuntimeError("implausible inventory slot count 0")
        return {"wood": 1}


def make_suite(clock, tick, pose_ok=True, inventory_ok=True, finds=None):
    mem = character_memory(256, 256) if pose_ok else FakeMemory()
    finds = finds if finds is not None else []
    suite = sensors.SensorSuite(
        session=FakeGuiSession(),
        tick=tick,
        pose=sensors.CharacterPose(mem.read, 0x1000),
        state=FakeState(inventory_ok),
        find_tick=lambda session: finds.pop(0),
        sleep=clock.sleep,
        clock=clock,
        log=lambda *_: None,
    )
    return suite


def test_suite_health_reports_every_broken_sensor():
    clock = FakeClock()
    assert make_suite(clock, FakeTick(clock)).health() == []
    problems = make_suite(clock, FakeTick(clock, ups=0.0), pose_ok=False, inventory_ok=False)
    assert [p.split(":")[0] for p in problems.health()] == ["tick", "pose", "inventory"]


def test_suite_ensure_is_a_no_op_when_healthy():
    clock = FakeClock()
    suite = make_suite(clock, FakeTick(clock))
    assert suite.ensure() is True
    assert suite.session.closed_guis == 0
    assert suite.relocks == 0


def test_suite_ensure_unpauses_before_rescanning():
    """A frozen tick is usually a menu left open; closing it is the whole fix."""
    clock = FakeClock()
    tick = FakeTick(clock, ups=0.0)
    suite = make_suite(clock, tick)

    def close_guis():
        suite.session.closed_guis += 1
        tick.rate = 60.0

    suite.session.close_guis = close_guis
    assert suite.ensure() is True
    assert suite.session.closed_guis == 1
    assert suite.relocks == 0


def test_suite_ensure_relocks_the_tick_in_place(monkeypatch):
    """The mover and the state reader hold the sensor object, so a re-lock
    must move that object to the new address, not replace it."""
    clock = FakeClock()
    tick = FakeTick(clock, ups=0.0)
    fresh = FakeTick(clock, ups=60.0)
    fresh.addr, fresh.mirrors = 0x7000, [0x7000, 0x7008]
    monkeypatch.setattr(FakeTick, "by_addr", {0x7000: 60.0})
    suite = make_suite(clock, tick, finds=[fresh])
    assert suite.ensure() is True
    assert suite.tick is tick
    assert tick.addr == 0x7000 and tick.mirrors == [0x7000, 0x7008]
    assert suite.relocks == 1


def test_suite_ensure_is_false_when_the_pose_cannot_be_read():
    clock = FakeClock()
    suite = make_suite(clock, FakeTick(clock), pose_ok=False)
    assert suite.ensure() is False


def test_suite_release_keys_lets_go_of_every_movement_key():
    clock = FakeClock()
    suite = make_suite(clock, FakeTick(clock))
    suite.release_keys()
    assert sorted(suite.session.released) == ["a", "ctrl", "d", "s", "shift", "w"]
