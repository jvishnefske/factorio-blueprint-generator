"""Unit tests for the pure logic in live/tickmover.py and live/nav.py astar."""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from live.nav import astar  # noqa: E402
from live.octile import DIRECTIONS, Leg, plan_legs  # noqa: E402
from live.tickmover import measured_model, schedule  # noqa: E402

EAST = frozenset("d")
SOUTH_EAST = frozenset("ds")


class TestMeasuredModel:
    def test_cardinal_steps_exact(self):
        m = measured_model()
        assert m.step(EAST) == (38 / 256, 0.0)
        assert m.step(frozenset("w")) == (0.0, -38 / 256)

    def test_diagonal_steps_exact(self):
        m = measured_model()
        assert m.step(SOUTH_EAST) == (27 / 256, 27 / 256)
        assert m.step(frozenset("aw")) == (-27 / 256, -27 / 256)

    def test_all_eight_directions_present(self):
        assert set(measured_model().steps) == set(DIRECTIONS)

    def test_open_loop_exactness(self):
        # N ticks of a cardinal hold predict an exactly representable pose
        m = measured_model()
        legs = plan_legs(38 / 256 * 25, 0.0, m)
        assert legs == [Leg(EAST, 25)]


class TestSchedule:
    def test_boundaries_accumulate(self):
        legs = [Leg(SOUTH_EAST, 10), Leg(EAST, 7)]
        assert schedule(legs, 100) == [
            (100, SOUTH_EAST),
            (110, EAST),
            (117, frozenset()),
        ]

    def test_empty_releases_immediately(self):
        assert schedule([], 5) == [(5, frozenset())]


class TestAstar:
    def test_straight_line(self):
        path = astar((0, 0), (3, 0), set())
        assert path[0] == (0, 0) and path[-1] == (3, 0) and len(path) == 4

    def test_routes_around_wall(self):
        blocked = {(1, y) for y in range(-2, 3)}
        path = astar((0, 0), (2, 0), blocked)
        assert path is not None
        assert not set(path) & blocked

    def test_no_corner_cutting(self):
        blocked = {(1, 0), (0, 1)}
        path = astar((0, 0), (2, 2), blocked)
        assert path is not None
        for a, b in zip(path, path[1:], strict=False):
            dx, dy = b[0] - a[0], b[1] - a[1]
            if dx and dy:
                assert (a[0] + dx, a[1]) not in blocked
                assert (a[0], a[1] + dy) not in blocked

    def test_blocked_goal_nudged(self):
        blocked = {(5, 5)}
        path = astar((0, 5), (5, 5), blocked)
        assert path is not None and path[-1] != (5, 5)
        assert abs(path[-1][0] - 5) <= 3 and abs(path[-1][1] - 5) <= 3

    def test_unreachable_returns_none(self):
        ring = [(dx, dy) for dx in range(-2, 3) for dy in range(-2, 3)]
        blocked = {(dx, dy) for dx, dy in ring if abs(dx) == 2 or abs(dy) == 2}
        assert astar((0, 0), (10, 10), blocked) is None


import pytest  # noqa: E402


@pytest.mark.game
def test_tickmover_live_selftest():
    from live.tickmover_selftest import main

    main()


class TestNearestFree:
    def _mover(self, blocked):
        from live.tickmover import TickMover

        return TickMover(xi=None, tick=None, pose=None, blocked=blocked)

    def test_free_cell_is_identity(self):
        m = self._mover({(5, 5)})
        assert m._nearest_free((0, 0)) == (0, 0)

    def test_blocked_cell_snaps_to_neighbor(self):
        m = self._mover({(0, 0)})
        c = m._nearest_free((0, 0))
        assert c != (0, 0)
        assert max(abs(c[0]), abs(c[1])) == 1

    def test_fully_enclosed_returns_input(self):
        blocked = {(x, y) for x in range(-5, 6) for y in range(-5, 6)}
        m = self._mover(blocked)
        assert m._nearest_free((0, 0)) == (0, 0)


def test_leg_timeout_scales_with_the_leg_and_never_waits_half_a_minute_for_a_tap():
    from live.tickmover import leg_timeout

    assert leg_timeout(1) < 4.0
    assert leg_timeout(600) == 600 / 15.0 + 3.0
    assert leg_timeout(-5) == 3.0  # a boundary already passed


# -- fast mode: an input edge lands up to `speed` ticks late ------------------------


def test_frame_ticks_is_frames_at_speed_one_and_scales_with_the_speed():
    from live.tickmover import frame_ticks

    assert frame_ticks(2, 1) == 2
    assert frame_ticks(3, 1) == 3
    assert frame_ticks(2, 8) == 16
    assert frame_ticks(3, 8) == 24
    assert frame_ticks(2, 2.5) == 5  # rounded up: never short of a frame
    assert frame_ticks(2, 0.5) == 2  # never fewer ticks than frames


def test_frame_quantum_is_no_jitter_at_speed_one_and_n_minus_one_steps_at_n():
    from live.tickmover import CARDINAL_RAW, frame_quantum

    assert frame_quantum(1) == 0.0
    assert frame_quantum(0.5) == 0.0
    assert frame_quantum(8) == 7 * CARDINAL_RAW / 256.0


def test_tick_mover_at_speed_one_keeps_the_measured_constants():
    from live.tickmover import TickMover

    m = TickMover(xi=None, tick=None, pose=None)
    assert m.speed == 1.0
    assert (m.settle_ticks, m.burst_lag_ticks, m.replan_shortfall) == (2, 3, 1.0)


def test_tick_mover_at_speed_eight_widens_settle_lag_and_replan_thresholds():
    from live.tickmover import CARDINAL_RAW, TickMover

    m = TickMover(xi=None, tick=None, pose=None, speed=8)
    assert m.speed == 8.0
    assert m.settle_ticks == 16
    assert m.burst_lag_ticks == 24
    assert m.replan_shortfall == 1.0 + 7 * CARDINAL_RAW / 256.0
