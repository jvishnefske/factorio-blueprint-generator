"""Unit tests for live/sensors.py: the deterministic pose and the lock supervisor."""

import struct
import sys
import time
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from live import sensors, ticksensor  # noqa: E402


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


def test_a_dead_character_is_told_apart_from_a_bad_read():
    """run-20270101-103430, m5-0718: a biter killed the character and the
    controller's Character* became 0xbadc0de; the read through it failed with
    EIO and the run crashed on "pose read failed: [Errno 5]"."""
    from live.engine import FatalError

    mem = character_memory(256 * -164, 256 * 137)
    pose = sensors.CharacterPose(mem.read, 0x1000)
    assert pose.read() == (-164.0, 137.0) and pose.last == (-164.0, 137.0)
    mem.put(
        0x1000 + sensors.CONTROLLER_CHARACTER_OFF, struct.pack("<Q", sensors.DEAD_CHARACTER_PTR)
    )
    with pytest.raises(sensors.CharacterDead, match=r"dead near \(-164.0, 137.0\).*0xbadc0de"):
        pose.read()
    assert issubclass(sensors.CharacterDead, sensors.SensorError)
    assert issubclass(sensors.CharacterDead, FatalError)


def test_a_character_that_was_never_read_dies_without_a_place():
    mem = FakeMemory()
    mem.put(0x1000 + sensors.CONTROLLER_CHARACTER_OFF, struct.pack("<Q", 0))
    with pytest.raises(sensors.CharacterDead, match="the character is dead: the controller"):
        sensors.CharacterPose(mem.read, 0x1000).read()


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


class MirrorMemory:
    """addr -> ticks/second; a dead cell reads 0 forever."""

    def __init__(self, clock, rates):
        self.clock = clock
        self.rates = rates

    def read_at(self, addr):
        rate = self.rates.get(addr)
        if rate is None:
            return None
        return int(5000 + self.clock.now * rate) if rate else 0


def mirror_suite(clock, rates, mirrors):
    tick = FakeTick(clock, ups=0.0)
    tick.addr = mirrors[0]
    tick.mirrors = list(mirrors)
    mem = MirrorMemory(clock, rates)
    suite = sensors.SensorSuite(
        session=FakeGuiSession(),
        tick=tick,
        pose=sensors.CharacterPose(character_memory(0, 0).read, 0x1000),
        state=FakeState(),
        find_tick=lambda session: (_ for _ in ()).throw(AssertionError("no rescan expected")),
        sleep=clock.sleep,
        clock=clock,
        log=lambda *_: None,
        read_at=mem.read_at,
    )
    return suite, tick


def test_promote_mirror_moves_to_the_largest_group_still_counting(monkeypatch):
    """The live failure: the first mirror was freed and read 0; the rest ran on."""
    clock = FakeClock()
    rates = {0x10: 0.0, 0x20: 60.0, 0x30: 60.0, 0x40: 60.0, 0x50: 30.0, 0x60: None}
    suite, tick = mirror_suite(clock, rates, [0x10, 0x20, 0x30, 0x40, 0x50, 0x60])
    assert suite.promote_mirror() is True
    assert tick.addr == 0x20
    assert tick.mirrors == [0x20, 0x30, 0x40]
    assert suite.promotions == 1


def test_promote_mirror_keeps_a_sensor_that_is_already_with_the_quorum():
    clock = FakeClock()
    rates = {0x10: 60.0, 0x20: 60.0, 0x30: 60.0, 0x40: 0.0}
    suite, tick = mirror_suite(clock, rates, [0x10, 0x20, 0x30, 0x40])
    assert suite.promote_mirror() is True
    assert tick.addr == 0x10 and suite.promotions == 0
    assert tick.mirrors == [0x10, 0x20, 0x30]  # the dead cell is dropped


def test_promote_mirror_refuses_a_lone_counter():
    """Live: with the simulation stalled for a moment, one unrelated cell was
    the only thing counting. Taking it made the mover overshoot by 5 tiles."""
    clock = FakeClock()
    rates = {a: 0.0 for a in range(0x10, 0x100, 0x10)}
    rates[0x50] = 40.0  # a frame counter, not the tick
    suite, tick = mirror_suite(clock, rates, sorted(rates))
    assert suite.promote_mirror() is False
    assert tick.addr == 0x10 and suite.promotions == 0


def test_promote_mirror_fails_when_nothing_counts():
    clock = FakeClock()
    suite, tick = mirror_suite(clock, {0x10: 0.0, 0x20: 0.0, 0x30: 0.0}, [0x10, 0x20, 0x30])
    assert suite.promote_mirror() is False
    assert tick.addr == 0x10
    suite.tick.mirrors = [0x10]
    assert suite.promote_mirror() is False  # no other mirror to ask


def test_ensure_prefers_a_live_mirror_over_a_rescan(monkeypatch):
    clock = FakeClock()
    rates = {0x10: 0.0, 0x20: 60.0, 0x30: 60.0, 0x40: 60.0}
    suite, tick = mirror_suite(clock, rates, [0x10, 0x20, 0x30, 0x40])
    monkeypatch.setattr(FakeTick, "by_addr", {0x20: 60.0})
    assert suite.ensure() is True
    assert tick.addr == 0x20
    assert suite.relocks == 0 and suite.promotions == 1


def test_precheck_is_cheap_when_the_tick_moves_and_repairs_when_it_does_not(monkeypatch):
    clock = FakeClock()
    healthy = make_suite(clock, FakeTick(clock, ups=60.0))
    assert healthy.precheck() is True
    assert clock.now < 0.1  # one short sample, no full health pass
    rates = {0x10: 0.0, 0x20: 60.0, 0x30: 60.0, 0x40: 60.0}
    suite, tick = mirror_suite(clock, rates, [0x10, 0x20, 0x30, 0x40])
    monkeypatch.setattr(FakeTick, "by_addr", {0x20: 60.0})
    assert suite.precheck() is True
    assert tick.addr == 0x20


def test_tick_alive_is_false_when_the_read_faults():
    clock = FakeClock()
    suite = make_suite(clock, FakeTick(clock))

    def boom():
        raise OSError("gone")

    suite.tick.read = boom
    assert suite.tick_alive() is False


def test_default_mirror_read_uses_the_tick_sensors_memory_handle(tmp_path):
    clock = FakeClock()
    suite = make_suite(clock, FakeTick(clock))
    blob = tmp_path / "mem"
    blob.write_bytes(struct.pack("<II", 7, 1234))
    import os

    suite.tick.mem_fd = os.open(blob, os.O_RDONLY)
    try:
        assert suite._read_tick_at(4) == 1234
        assert suite._read_tick_at(4096) is None  # short read past the end
    finally:
        os.close(suite.tick.mem_fd)


def test_suite_ensure_is_false_when_the_pose_cannot_be_read():
    clock = FakeClock()
    suite = make_suite(clock, FakeTick(clock), pose_ok=False)
    assert suite.ensure() is False


def test_suite_release_keys_lets_go_of_every_movement_key():
    clock = FakeClock()
    suite = make_suite(clock, FakeTick(clock))
    suite.release_keys()
    assert sorted(suite.session.released) == ["a", "ctrl", "d", "s", "shift", "w"]


# -- the scan's own filters (live/ticksensor.py) ---------------------------------


def test_scan_accepts_a_bursty_tick_that_a_rate_band_would_reject():
    """A loaded host: 0.25 s with 2 ticks, then a catch-up. Over the scan's
    window the counter still simply moved - which is all the scan asks."""
    import numpy as np

    from live import ticksensor as ts

    prev = np.array([1000.0, 1000.0, 1000.0, 1000.0])
    cur = np.array([1002.0, 1060.0, 1000.0, 1900.0])  # crawl, normal, frozen, absurd
    assert ts.advanced_mask(prev, cur, 1.0).tolist() == [True, True, False, False]
    # the old 15-90/s band would have dropped the crawling (real) mirror
    assert not (ts.RATE_LO_HZ <= (1002.0 - 1000.0) / 1.0 <= ts.RATE_HI_HZ)


def test_scan_pause_filter_wants_frozen_then_counting():
    import numpy as np

    from live import ticksensor as ts

    p0 = np.array([500.0, 500.0, 500.0, np.nan])
    p1 = np.array([500.0, 507.0, 500.0, 500.0])  # tick, frame counter, dead cell, garbage
    run = np.array([530.0, 540.0, 500.0, 530.0])
    assert ts.pause_mask(p0, p1, run).tolist() == [True, False, False, False]


def test_tick_cluster_is_the_largest_agreeing_group():
    import numpy as np

    from live import ticksensor as ts

    addrs = np.array([10, 20, 30, 40, 50, 60], dtype=np.int64)
    vals = np.array([7000.0, 7000.0, 7000.0, 14000.0, 14000.0, np.nan])
    cluster, value = ts.tick_cluster(addrs, vals)
    assert cluster.tolist() == [10, 20, 30] and value == 7000.0
    lone, value = ts.tick_cluster(addrs[:2], np.array([1.0, 2.0]))
    assert len(lone) == 0 and value is None
    none, value = ts.tick_cluster(addrs[:1], np.array([np.nan]))
    assert len(none) == 0 and value is None


# -- fast mode: the plausible tick rate scales with game.speed --------------------


def test_rate_band_scales_its_top_with_the_speed_but_never_below_normal():
    assert sensors.rate_band() == (sensors.RATE_LO_HZ, sensors.RATE_HI_HZ)
    assert sensors.rate_band(8) == (sensors.RATE_LO_HZ, sensors.RATE_HI_HZ * 8)
    assert sensors.rate_band(0.5) == (sensors.RATE_LO_HZ, sensors.RATE_HI_HZ)


@pytest.mark.parametrize(("speed", "ok"), [(1, False), (8, True)])
def test_tick_healthy_accepts_480_per_second_only_at_speed_eight(speed, ok):
    clock = FakeClock()
    tick = FakeTick(clock, ups=480.0)
    assert sensors.tick_healthy(tick, sleep=clock.sleep, clock=clock, speed=speed) is ok


def test_tick_healthy_at_speed_eight_still_rejects_a_frozen_or_absurd_counter():
    clock = FakeClock()
    for ups in (0.0, 5000.0):
        tick = FakeTick(clock, ups=ups)
        assert sensors.tick_healthy(tick, sleep=clock.sleep, clock=clock, speed=8) is False


def test_suite_health_uses_the_band_of_its_speed():
    clock = FakeClock()
    slow = make_suite(clock, FakeTick(clock, ups=480.0))
    assert [p.split(":")[0] for p in slow.health()] == ["tick"]
    fast = make_suite(clock, FakeTick(clock, ups=480.0))
    fast.speed = 8
    assert fast.health() == []
    assert sensors.SensorSuite("s", None, None, None, speed=8).speed == 8


def test_promote_mirror_takes_a_fast_quorum_only_at_its_speed():
    clock = FakeClock()
    rates = {0x10: 0.0, 0x20: 480.0, 0x30: 480.0, 0x40: 480.0}
    suite, tick = mirror_suite(clock, rates, [0x10, 0x20, 0x30, 0x40])
    assert suite.promote_mirror() is False  # speed 1: 480/s is not a tick
    assert tick.addr == 0x10
    suite.speed = 8
    assert suite.promote_mirror() is True
    assert tick.addr == 0x20 and tick.mirrors == [0x20, 0x30, 0x40]


def test_acquire_tick_checks_health_at_the_speed_it_is_given():
    clock = FakeClock()
    kw = {"sleep": clock.sleep, "clock": clock, "log": lambda *_: None, "attempts": 2}
    tick = sensors.acquire_tick("s", find=lambda s: FakeTick(clock, ups=480.0), speed=8, **kw)
    assert tick.rate == 480.0
    with pytest.raises(sensors.SensorError, match="does not advance like a tick"):
        sensors.acquire_tick("s", find=lambda s: FakeTick(clock, ups=480.0), **kw)


def test_acquire_tick_hands_the_speed_to_the_real_scan_only_when_fast(monkeypatch):
    from live import ticksensor

    clock = FakeClock()
    seen = []

    def find(session, **kw):
        seen.append(kw)
        return FakeTick(clock, ups=60.0 * kw.get("speed", 1))

    monkeypatch.setattr(ticksensor.TickSensor, "find", staticmethod(find))
    kw = {"sleep": clock.sleep, "clock": clock, "log": lambda *_: None}
    sensors.acquire_tick("s", **kw)
    sensors.acquire_tick("s", speed=8, **kw)
    assert seen == [{}, {"speed": 8}]


def test_relock_at_speed_eight_accepts_a_fast_counter(monkeypatch):
    clock = FakeClock()
    tick = FakeTick(clock, ups=0.0)
    fresh = FakeTick(clock, ups=480.0)
    fresh.addr, fresh.mirrors = 0x7000, [0x7000, 0x7008]
    monkeypatch.setattr(FakeTick, "by_addr", {0x7000: 480.0})
    suite = make_suite(clock, tick, finds=[fresh])
    suite.speed = 8
    assert suite.ensure() is True
    assert tick.addr == 0x7000 and suite.relocks == 1


class _FakeTickMemory(ticksensor.TickSensor):
    """A TickSensor over fake cells: `live` count at `ups` from t0, the rest
    stay where they were (a freed mirror, or every one while paused)."""

    def __init__(self, live, frozen, ups=600.0, start=496_863):
        cells = [*frozen, *live]
        super().__init__(pid=0, addr=cells[0], mem_fd=-1, mirrors=cells, ups=ups)
        self.live, self.start, self.t0 = set(live), start, time.monotonic()

    def read_at(self, addr):
        if addr in self.live:
            return self.start + int((time.monotonic() - self.t0) * self.ups)
        return self.start


def test_a_wait_on_a_dead_tick_mirror_moves_to_the_mirrors_still_counting():
    """Live m5-0224 (run-20261214-043846): the mirror read froze at 496863
    while the game ran on at x10; wait() spun out its 30 s timeout with the
    walk key held and the character ended 34 tiles off in a forest."""
    tick = _FakeTickMemory(live=[0x2000, 0x3000, 0x4000], frozen=[0x1000])
    t0 = time.monotonic()
    got = tick.wait(496_863 + 30, timeout=2.0)
    assert got >= 496_863 + 30
    assert time.monotonic() - t0 < 0.5
    assert tick.addr in {0x2000, 0x3000, 0x4000}
    assert tick.info["switches"][0][0] == 0x1000


def test_a_paused_game_freezes_every_mirror_and_the_wait_stays_put():
    tick = _FakeTickMemory(live=[], frozen=[0x1000, 0x2000, 0x3000])
    with pytest.raises(TimeoutError):
        tick.wait(496_863 + 30, timeout=0.2)
    assert tick.addr == 0x1000 and "switches" not in tick.info


def test_one_stray_counting_cell_is_not_a_quorum():
    tick = _FakeTickMemory(live=[0x2000], frozen=[0x1000, 0x3000])
    with pytest.raises(TimeoutError):
        tick.wait(496_863 + 30, timeout=0.2)
    assert tick.addr == 0x1000


def test_a_dead_character_is_not_something_the_suite_repairs():
    """No Escape, no re-scan: the respawn dialog is the evidence, and the next
    step's look at the world ends the run with the reason."""
    clock = FakeClock()
    logs = []
    suite = make_suite(clock, FakeTick(clock, ups=0.0), finds=[])
    suite.log = logs.append
    suite.pose = sensors.CharacterPose(character_memory(0, 0, character=0xBADC0DE).read, 0x1000)
    assert suite.dead() is True
    assert suite.ensure() is False
    assert suite.session.closed_guis == 0 and suite.unpauses == 0 and suite.relocks == 0
    assert logs == ["[sensors] the character is dead; nothing to repair"]
    # a pose that merely cannot be read is not a death
    assert make_suite(clock, FakeTick(clock), pose_ok=False).dead() is False
    assert make_suite(clock, FakeTick(clock)).dead() is False
