"""Unit tests for live/gameclock.py: game-time clocks on a fake tick counter.

The fake world owns a wall clock and a tick counter; `wall_sleep` advances
both (the counter at `ups` ticks per wall second), so a sleep on the clock
takes exactly as much fake wall time as the game would need. No real sleeps.
"""

import random
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from live import gameclock  # noqa: E402
from live.gameclock import FREEZE_S, GameClock  # noqa: E402


class World:
    """A fake wall clock and a game tick that runs at `ups` while time passes."""

    def __init__(self, ups: float = 60.0, start_tick: int = 1000):
        self.now = 0.0
        self.ups = ups
        self.ticks = float(start_tick)
        self.override = None  # a value (or an exception) the next reads return

    def wall(self) -> float:
        return self.now

    def advance(self, seconds: float) -> None:
        self.now += seconds
        self.ticks += self.ups * seconds

    def read_tick(self) -> int:
        if isinstance(self.override, BaseException):
            raise self.override
        if self.override is not None:
            return self.override
        return int(self.ticks + 1e-6)  # float steps must not lose a whole tick

    def clock(self, speed: float = 1.0, **kw) -> GameClock:
        return GameClock(self.read_tick, speed=speed, wall=self.wall, wall_sleep=self.advance, **kw)


def run_for(world: World, clock: GameClock, seconds: float, step: float = 0.01) -> None:
    """Let `seconds` of wall time pass, looking at the clock every `step`."""
    for _ in range(round(seconds / step)):
        world.advance(step)
        clock.game()


# -- construction --------------------------------------------------------------


@pytest.mark.parametrize("speed", [0, -1, -0.5])
def test_a_speed_that_is_not_positive_is_refused(speed):
    with pytest.raises(ValueError, match="positive"):
        GameClock(lambda: 0, speed=speed)


def test_a_new_clock_starts_at_zero_and_reads_the_tick_once():
    reads = []
    world = World()

    def read():
        reads.append(1)
        return world.read_tick()

    clock = GameClock(read, speed=2, wall=world.wall, wall_sleep=world.advance)
    assert len(reads) == 1
    assert clock.speed == 2.0 and isinstance(clock.speed, float)
    assert clock.game() == 0.0 and clock.realtime() == 0.0
    assert clock.describe() == {"speed": 2.0, "game_s": 0.0, "frozen_s": 0.0}


def test_the_defaults_are_the_real_clock_speed_one_and_the_freeze_threshold():
    clock = GameClock(lambda: 7)
    assert clock.speed == 1.0 and clock.freeze_s == FREEZE_S
    assert clock.game() >= 0.0  # real monotonic wall, no sleep


# -- the clocks at target UPS --------------------------------------------------


def test_speed_one_at_sixty_ups_runs_at_wall_speed():
    world = World(ups=60.0)
    clock = world.clock()
    run_for(world, clock, 5.0)
    assert clock.game() == pytest.approx(5.0, abs=1 / 60)
    assert clock.realtime() == pytest.approx(5.0, abs=1 / 60)
    assert clock.frozen_s == 0.0


def test_speed_eight_at_480_ups_runs_game_time_eight_times_wall():
    world = World(ups=480.0)
    clock = world.clock(speed=8)
    run_for(world, clock, 2.0)
    assert clock.game() == pytest.approx(16.0, abs=1 / 60)
    assert clock.realtime() == pytest.approx(2.0, abs=1 / 60)


def test_a_slow_game_stretches_both_clocks():
    """30 UPS at speed 1: the game does one second of work in two wall seconds."""
    world = World(ups=30.0)
    clock = world.clock()
    run_for(world, clock, 4.0)
    assert clock.game() == pytest.approx(2.0, abs=1 / 60)


# -- sleeps ----------------------------------------------------------------------


def test_sleep_game_at_target_ups_takes_that_many_wall_seconds():
    world = World(ups=60.0)
    clock = world.clock()
    clock.sleep_game(3.0)
    assert world.now == pytest.approx(3.0, abs=0.03)
    assert clock.game() >= 3.0


def test_at_speed_eight_a_realtime_sleep_is_wall_time_and_a_game_sleep_is_an_eighth():
    world = World(ups=480.0)
    clock = world.clock(speed=8)
    clock.sleep(1.0)
    assert world.now == pytest.approx(1.0, abs=0.03)
    assert clock.game() == pytest.approx(8.0, abs=0.05)
    start = world.now
    clock.sleep_game(8.0)
    assert world.now - start == pytest.approx(1.0, abs=0.03)


def test_sleep_is_sleep_game_scaled_by_the_speed():
    world = World(ups=480.0)
    clock = world.clock(speed=8)
    g0 = clock.game()
    clock.sleep(1.5)
    assert clock.game() - g0 == pytest.approx(12.0, abs=0.02)
    assert world.now == pytest.approx(1.5, abs=0.01)
    before = world.now
    clock.sleep(0.0)
    clock.sleep(-3.0)  # a negative pause is no pause
    assert world.now == before


def test_a_speed_change_neither_jumps_nor_reverses_the_realtime_clock():
    world = World(ups=480.0)
    clock = world.clock(speed=8)
    run_for(world, clock, 2.0)
    r0, g0 = clock.realtime(), clock.game()
    assert r0 == pytest.approx(2.0, abs=0.02) and g0 == pytest.approx(16.0, abs=0.1)
    clock.set_speed(1)  # fast mode slows down for an exact-count input
    world.ups = 60.0
    assert clock.realtime() == pytest.approx(r0, abs=0.01)
    run_for(world, clock, 1.0)
    assert clock.realtime() == pytest.approx(r0 + 1.0, abs=0.02)
    assert clock.game() == pytest.approx(g0 + 1.0, abs=0.05)
    clock.set_speed(8)  # and back
    world.ups = 480.0
    r1 = clock.realtime()
    run_for(world, clock, 0.5)
    assert clock.realtime() == pytest.approx(r1 + 0.5, abs=0.02)
    assert clock.describe()["speed"] == 8.0


def test_set_speed_refuses_a_speed_that_is_not_positive():
    clock = World().clock()
    with pytest.raises(ValueError):
        clock.set_speed(0)
    assert clock.speed == 1.0


def test_a_slow_game_makes_a_one_second_sleep_take_two_wall_seconds():
    world = World(ups=30.0)
    clock = world.clock()
    clock.sleep(1.0)
    assert world.now == pytest.approx(2.0, abs=0.05)


def test_a_negative_or_zero_game_sleep_returns_at_once():
    world = World()
    clock = world.clock()
    clock.sleep_game(0.0)
    clock.sleep_game(-5.0)
    assert world.now == 0.0


def test_sleep_chunks_stay_within_bounds():
    world = World(ups=60.0)
    chunks = []

    def wall_sleep(seconds):
        chunks.append(seconds)
        world.advance(seconds)

    clock = GameClock(world.read_tick, wall=world.wall, wall_sleep=wall_sleep)
    clock.sleep_game(2.0)
    assert chunks and max(chunks) <= gameclock.SLEEP_CHUNK_MAX
    assert min(chunks) >= gameclock.SLEEP_CHUNK_MIN


# -- a frozen game -----------------------------------------------------------------


def test_a_paused_game_still_lets_a_sleep_return_on_wall_time():
    """The menu pauses the game: no tick moves, yet the wait must end."""
    world = World(ups=0.0)
    clock = world.clock()
    clock.sleep(1.0)
    assert world.now == pytest.approx(1.0 + FREEZE_S, abs=0.06)
    assert clock.frozen_s == pytest.approx(1.0, abs=0.06)
    assert clock.game() >= 1.0


def test_a_freeze_counts_only_past_the_threshold_and_at_the_nominal_rate():
    world = World(ups=0.0)
    clock = world.clock(speed=4)
    world.advance(0.4)
    assert clock.game() == 0.0  # a gap shorter than FREEZE_S is a burst, not a freeze
    world.advance(0.6)
    # 1.0 s without a tick: the last 0.5 s count, at 4 game seconds per wall second
    assert clock.game() == pytest.approx(2.0)
    assert clock.realtime() == pytest.approx(0.5)
    assert clock.frozen_s == pytest.approx(0.5)
    assert clock.describe() == {"speed": 4.0, "game_s": 2.0, "frozen_s": pytest.approx(0.5)}


def test_a_game_that_resumes_counts_ticks_again():
    world = World(ups=0.0)
    clock = world.clock()
    world.advance(2.0)
    frozen = clock.game()
    assert frozen == pytest.approx(1.5)
    world.ups = 60.0
    run_for(world, clock, 1.0)
    assert clock.game() == pytest.approx(frozen + 1.0, abs=1 / 30)
    # (the read just after the freeze, before the first tick moved, may add a poll)
    assert clock.frozen_s == pytest.approx(1.5, abs=0.02)


def test_a_custom_freeze_threshold_is_honoured():
    world = World(ups=0.0)
    clock = world.clock(freeze_s=2.0)
    world.advance(1.9)
    assert clock.game() == 0.0
    world.advance(1.1)
    assert clock.game() == pytest.approx(1.0)


# -- reads that are not believed -----------------------------------------------------


def test_a_jump_beyond_what_the_game_could_run_counts_as_wall_time():
    world = World(ups=60.0)
    clock = world.clock(speed=2)
    world.advance(1.0)
    assert clock.game() == pytest.approx(1.0, abs=1 / 60)  # 60 real ticks
    world.now += 0.5
    world.ticks += 10**7  # a torn read / a freed mirror
    assert clock.game() == pytest.approx(1.0 + 0.5 * 2, abs=1 / 60)
    world.advance(1.0)  # counting goes on from the new value
    assert clock.game() == pytest.approx(3.0, abs=1 / 30)


def test_the_jump_threshold_is_four_times_nominal_plus_slack():
    limit = int(1.0 * 60 * gameclock.JUMP_FACTOR + gameclock.JUMP_SLACK_TICKS)
    world = World(ups=0.0)
    clock = world.clock()
    world.now += 1.0
    world.ticks += limit  # the most the game could believably have run
    assert clock.game() == pytest.approx(limit / 60)
    world.now += 1.0
    world.ticks += limit + 1  # one tick more is not believed: one wall second counts
    assert clock.game() == pytest.approx(limit / 60 + 1.0)


def test_a_counter_that_goes_backwards_never_runs_the_clock_backwards():
    world = World(ups=60.0)
    clock = world.clock()
    run_for(world, clock, 1.0)
    before = clock.game()
    world.ticks = 10.0  # a reloaded save
    world.now += 0.1
    # never negative: the interval with the reset in it counts as wall time
    assert clock.game() == pytest.approx(before + 0.1)
    # the new counter's freeze timer starts afresh: 0.4 s still is a burst
    world.now += 0.4
    assert clock.game() == pytest.approx(before + 0.1)
    world.advance(1.0)  # and its ticks count from its own base
    assert clock.game() == pytest.approx(before + 1.1, abs=1 / 30)


def test_a_counter_that_stays_backwards_counts_wall_time_after_the_threshold():
    world = World(ups=0.0, start_tick=5000)
    clock = world.clock()
    world.ticks = 100.0
    world.now += 0.1
    assert clock.game() == pytest.approx(0.1)  # the reset interval: wall time
    world.now += 1.0  # 1.0 s since the reset, nothing moved: 0.5 s frozen
    assert clock.game() == pytest.approx(0.6)


@pytest.mark.parametrize(
    "fault",
    [OSError("gone"), ValueError("torn"), TypeError("x"), OverflowError("x"), AttributeError("x")],
)
def test_an_unreadable_counter_counts_as_frozen(fault):
    world = World(ups=60.0)
    clock = world.clock()
    run_for(world, clock, 1.0)
    before = clock.game()
    world.override = fault
    world.advance(0.3)
    assert clock.game() == pytest.approx(before)  # within the threshold: nothing
    world.advance(1.0)
    # 1.3 s dark, 0.8 s beyond the threshold (counted from the last tick seen)
    assert clock.game() == pytest.approx(before + 0.8, abs=0.02)
    world.override = None
    world.advance(0.01)
    after_dark = clock.game()
    # the 1.31 s of ticks the game ran while unreadable were already stood in
    # for by wall time: they are not counted a second time
    assert after_dark == pytest.approx(before + 0.81, abs=0.02)
    world.advance(1.0)
    assert clock.game() == pytest.approx(after_dark + 1.0, abs=1 / 30)


def test_a_tick_that_reads_none_counts_as_frozen():
    world = World()
    clock = GameClock(lambda: None, wall=world.wall, wall_sleep=world.advance)
    world.advance(1.5)
    assert clock.game() == pytest.approx(1.0)


def test_a_sensor_that_appears_later_is_picked_up():
    """The rig makes its clock before the first boot has a tick sensor."""
    world = World(ups=60.0)
    world.override = OSError("no tick sensor yet")
    clock = world.clock()
    world.advance(2.0)
    assert clock.game() == pytest.approx(1.5)
    world.override = None
    world.advance(0.1)
    clock.game()
    start = clock.game()
    world.advance(1.0)
    assert clock.game() == pytest.approx(start + 1.0, abs=1 / 30)


def test_both_clocks_are_monotonic_under_any_mix_of_reads():
    rng = random.Random(1234)
    world = World(ups=60.0)
    clock = world.clock(speed=3)
    last_game = last_real = 0.0
    for _ in range(3000):
        event = rng.random()
        if event < 0.05:
            world.override = OSError("dark")
        elif event < 0.10:
            world.override = None
        elif event < 0.13:
            world.ticks = rng.uniform(0, 1e6)  # backwards or a jump
        elif event < 0.16:
            world.ups = rng.choice([0.0, 30.0, 60.0, 180.0, 900.0])
        world.advance(rng.uniform(0.0, 0.3))
        game, real = clock.game(), clock.realtime()
        assert game >= last_game and real >= last_real
        last_game, last_real = game, real
    assert last_game > 0.0
