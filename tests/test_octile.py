"""Unit tests for live/octile.py: octile tick planning, routing, LOS, smoothing."""

import math
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from live.octile import (  # noqa: E402
    DIRECTIONS,
    Leg,
    StepModel,
    los_free,
    plan_legs,
    plan_route,
    smooth,
    ticks_lower_bound,
)

N = frozenset({"w"})
S = frozenset({"s"})
W = frozenset({"a"})
E = frozenset({"d"})
NE = frozenset({"w", "d"})
NW = frozenset({"w", "a"})
SE = frozenset({"s", "d"})
SW = frozenset({"s", "a"})

EXACT = StepModel.nominal(0.15, quantize=False)  # ideal real-valued speeds
NOMINAL = StepModel.nominal()  # 1/256-quantized, the realistic default


def predicted_total(legs: list[Leg], model: StepModel) -> tuple[float, float]:
    x = y = 0.0
    for leg in legs:
        sx, sy = leg.predicted(model)
        x, y = x + sx, y + sy
    return x, y


def plan_error(dx: float, dy: float, model: StepModel) -> float:
    px, py = predicted_total(plan_legs(dx, dy, model), model)
    return math.hypot(dx - px, dy - py)


def error_bound(model: StepModel) -> float:
    """Half a diagonal-tick plus half a straight-tick step magnitude.

    plan_legs always considers (d, s) with d the nearest integer to the ideal
    diagonal ticks and s the best integer for that d, so the residual is at
    most |d - d_ideal|*|g| + |s - s_ideal'|*|h| <= 0.5*|g| + 0.5*|h|.
    """
    g = math.hypot(*model.step(SE))
    h = math.hypot(*model.step(E))
    return 0.5 * g + 0.5 * h + 1e-9


class TestDirections:
    def test_eight_keysets_unit_vectors(self):
        assert len(DIRECTIONS) == 8
        assert DIRECTIONS[N] == (0, -1)
        assert DIRECTIONS[S] == (0, 1)
        assert DIRECTIONS[W] == (-1, 0)
        assert DIRECTIONS[E] == (1, 0)
        assert DIRECTIONS[NE] == (1, -1)
        assert DIRECTIONS[NW] == (-1, -1)
        assert DIRECTIONS[SE] == (1, 1)
        assert DIRECTIONS[SW] == (-1, 1)
        assert {d for d in DIRECTIONS.values()} == {
            (ux, uy) for ux in (-1, 0, 1) for uy in (-1, 0, 1) if (ux, uy) != (0, 0)
        }


class TestStepModelNominal:
    def test_cardinal_quantized_to_256ths(self):
        sx, sy = NOMINAL.step(E)
        assert sx == 38 / 256  # round(0.15 * 256) = 38
        assert sy == 0.0
        assert NOMINAL.step(N) == (0.0, -38 / 256)
        assert NOMINAL.step(W) == (-38 / 256, 0.0)
        assert NOMINAL.step(S) == (0.0, 38 / 256)

    def test_diagonal_quantized_to_256ths(self):
        # 0.15 / sqrt(2) = 0.106066... -> round(27.153) = 27 steps of 1/256.
        d = 27 / 256
        assert NOMINAL.step(SE) == (d, d)
        assert NOMINAL.step(NW) == (-d, -d)
        assert NOMINAL.step(NE) == (d, -d)
        assert NOMINAL.step(SW) == (-d, d)

    def test_unquantized_model_keeps_exact_speeds(self):
        assert EXACT.step(E) == (0.15, 0.0)
        gx, gy = EXACT.step(SE)
        assert math.isclose(gx, 0.15 / math.sqrt(2))
        assert gx == gy

    def test_step_accepts_any_setlike(self):
        assert NOMINAL.step(frozenset("wd")) == NOMINAL.step(NE)


class TestLegPredicted:
    def test_predicted_scales_step(self):
        leg = Leg(E, 10)
        assert leg.predicted(EXACT) == (1.5, 0.0)
        leg = Leg(NW, 4)
        gx, gy = EXACT.step(NW)
        assert leg.predicted(EXACT) == (4 * gx, 4 * gy)


class TestPlanLegsExact:
    def test_pure_east_exact(self):
        legs = plan_legs(3.0, 0.0, EXACT)
        assert legs == [Leg(E, 20)]
        assert plan_error(3.0, 0.0, EXACT) < 1e-9

    def test_pure_north_exact(self):
        legs = plan_legs(0.0, -1.5, EXACT)
        assert legs == [Leg(N, 10)]
        assert plan_error(0.0, -1.5, EXACT) < 1e-9

    def test_pure_diagonal_exact(self):
        gx, gy = EXACT.step(SE)
        legs = plan_legs(30 * gx, 30 * gy, EXACT)
        assert legs == [Leg(SE, 30)]
        assert plan_error(30 * gx, 30 * gy, EXACT) < 1e-9

    def test_mixed_exact(self):
        gx, gy = NOMINAL.step(NE)
        hx, _ = NOMINAL.step(E)
        dx, dy = 12 * gx + 7 * hx, 12 * gy
        legs = plan_legs(dx, dy, NOMINAL)
        assert legs == [Leg(NE, 12), Leg(E, 7)]
        assert plan_error(dx, dy, NOMINAL) < 1e-9


class TestPlanLegsQuadrants:
    def test_all_four_quadrants(self):
        cases = {
            (5.0, 3.0): (SE, E),
            (-5.0, 3.0): (SW, W),
            (5.0, -3.0): (NE, E),
            (-5.0, -3.0): (NW, W),
        }
        for (dx, dy), (diag, straight) in cases.items():
            legs = plan_legs(dx, dy, NOMINAL)
            assert [leg.keys for leg in legs] == [diag, straight], (dx, dy)
            assert plan_error(dx, dy, NOMINAL) <= error_bound(NOMINAL)

    def test_y_dominant_straight_leg(self):
        legs = plan_legs(2.0, -9.0, NOMINAL)
        assert [leg.keys for leg in legs] == [NE, N]
        assert plan_error(2.0, -9.0, NOMINAL) <= error_bound(NOMINAL)


class TestPlanLegsTiny:
    def test_zero_displacement(self):
        assert plan_legs(0.0, 0.0, NOMINAL) == []

    def test_below_half_tick_returns_empty(self):
        # One east tick is 38/256 = 0.1484 tiles; anything closer to zero
        # than to one tick must stay put.
        assert plan_legs(0.07, 0.0, NOMINAL) == []
        assert plan_legs(-0.07, 0.0, NOMINAL) == []
        assert plan_legs(0.0, 0.05, NOMINAL) == []

    def test_above_half_tick_moves_one_tick(self):
        assert plan_legs(0.08, 0.0, NOMINAL) == [Leg(E, 1)]
        assert plan_legs(0.0, -0.08, NOMINAL) == [Leg(N, 1)]

    def test_never_worse_than_staying_put(self):
        for dx, dy in [(0.07, 0.0), (0.05, 0.05), (0.0, 0.0), (0.1, 0.02)]:
            assert plan_error(dx, dy, NOMINAL) <= math.hypot(dx, dy) + 1e-12


class TestPlanLegsErrorBound:
    def test_random_displacements_meet_bound(self):
        rng = np.random.default_rng(42)
        bound = error_bound(NOMINAL)
        for _ in range(500):
            dx, dy = rng.uniform(-60.0, 60.0, size=2)
            legs = plan_legs(float(dx), float(dy), NOMINAL)
            assert len(legs) <= 2
            if len(legs) == 2:  # diagonal first
                assert len(legs[0].keys) == 2 and len(legs[1].keys) == 1
            assert all(leg.ticks > 0 for leg in legs)
            assert plan_error(float(dx), float(dy), NOMINAL) <= bound

    def test_random_displacements_exact_model(self):
        rng = np.random.default_rng(7)
        bound = error_bound(EXACT)
        for _ in range(200):
            dx, dy = rng.uniform(-60.0, 60.0, size=2)
            assert plan_error(float(dx), float(dy), EXACT) <= bound


class TestPlanRoute:
    def test_error_does_not_accumulate(self):
        # Each 3.0385-tile east hop alone rounds down by ~0.07 tiles; three
        # hops planned naively from the true waypoints accumulate ~0.21,
        # beyond the single-hop bound. Carrying the predicted position keeps
        # the final error within the single-hop bound.
        hop = 3.0385
        points = [(0.0, 0.0), (hop, 0.0), (2 * hop, 0.0), (3 * hop, 0.0)]
        naive = 0.0
        for _ in range(3):
            naive += sum(leg.predicted(NOMINAL)[0] for leg in plan_legs(hop, 0.0, NOMINAL))
        assert abs(3 * hop - naive) > error_bound(NOMINAL)  # naive planning fails
        legs = plan_route(points, NOMINAL)
        px, py = predicted_total(legs, NOMINAL)
        assert math.hypot(3 * hop - px, py) <= error_bound(NOMINAL)

    def test_multi_waypoint_final_error_bounded(self):
        rng = np.random.default_rng(3)
        pts = [(0.0, 0.0)]
        for _ in range(8):
            dx, dy = rng.uniform(-20.0, 20.0, size=2)
            pts.append((pts[-1][0] + float(dx), pts[-1][1] + float(dy)))
        legs = plan_route(pts, NOMINAL)
        px, py = predicted_total(legs, NOMINAL)
        err = math.hypot(pts[-1][0] - px, pts[-1][1] - py)
        assert err <= error_bound(NOMINAL)

    def test_empty_and_single_point(self):
        assert plan_route([], NOMINAL) == []
        assert plan_route([(4.0, 2.0)], NOMINAL) == []


class TestTicksLowerBound:
    def test_pure_east(self):
        assert ticks_lower_bound(9.0, 0.0, EXACT) == 60.0

    def test_zero(self):
        assert ticks_lower_bound(0.0, 0.0, NOMINAL) == 0.0

    def test_mixed_matches_components(self):
        gx, gy = NOMINAL.step(SE)
        hx, _ = NOMINAL.step(E)
        dx, dy = 10 * gx + 5 * hx, 10 * gy
        assert math.isclose(ticks_lower_bound(dx, dy, NOMINAL), 15.0)

    def test_never_above_planned_ticks(self):
        rng = np.random.default_rng(11)
        for _ in range(100):
            dx, dy = (float(v) for v in rng.uniform(-60.0, 60.0, size=2))
            total = sum(leg.ticks for leg in plan_legs(dx, dy, NOMINAL))
            assert ticks_lower_bound(dx, dy, NOMINAL) <= total + 1.0


class TestLosFree:
    def test_straight_line(self):
        a, b = (0.5, 0.5), (5.5, 0.5)
        assert los_free(a, b, set())
        assert los_free(a, b, {(3, 1)})  # off the line
        assert not los_free(a, b, {(3, 0)})

    def test_vertical_line(self):
        a, b = (2.5, 0.5), (2.5, 4.5)
        assert los_free(a, b, {(1, 2), (3, 2)})
        assert not los_free(a, b, {(2, 2)})

    def test_diagonal_blocked_corner(self):
        # Center-to-center diagonal passes exactly through corner (1, 1):
        # the supercover must include both side cells.
        a, b = (0.5, 0.5), (1.5, 1.5)
        assert los_free(a, b, set())
        assert not los_free(a, b, {(1, 0)})
        assert not los_free(a, b, {(0, 1)})
        assert not los_free(a, b, {(1, 1)})

    def test_shallow_diagonal_supercover(self):
        a, b = (0.5, 0.5), (4.5, 1.5)
        for cell in [(1, 0), (2, 0), (2, 1), (3, 1)]:
            assert not los_free(a, b, {cell}), cell
        assert los_free(a, b, {(0, 1), (4, 0)})

    def test_degenerate_point(self):
        assert los_free((1.5, 1.5), (1.5, 1.5), {(0, 0)})
        assert not los_free((1.5, 1.5), (1.5, 1.5), {(1, 1)})

    def test_clearance_inflates_corridor(self):
        a, b = (0.5, 0.5), (4.5, 0.5)
        assert los_free(a, b, {(2, 1)}, clearance=0.0)
        assert not los_free(a, b, {(2, 1)}, clearance=1.0)
        assert not los_free(a, b, {(2, -1)}, clearance=0.5)
        assert los_free(a, b, {(2, 2)}, clearance=1.0)


class TestSmooth:
    def test_straight_run_collapses_to_two_points(self):
        path = [(0, 0), (1, 0), (2, 0), (3, 0), (4, 0)]
        assert smooth(path, set()) == [(0.5, 0.5), (4.5, 0.5)]

    def test_open_staircase_collapses_to_two_points(self):
        path = [(0, 0), (0, 1), (1, 1), (1, 2), (2, 2), (2, 3), (3, 3)]
        assert smooth(path, set()) == [(0.5, 0.5), (3.5, 3.5)]

    def test_never_cuts_blocked_corner(self):
        path = [(0, 0), (0, 1), (1, 1), (1, 2), (2, 2), (2, 3), (3, 3)]
        blocked = {(1, 0), (2, 1), (3, 2)}  # the cells a straight cut would graze
        out = smooth(path, blocked)
        assert out[0] == (0.5, 0.5) and out[-1] == (3.5, 3.5)
        assert len(out) > 2  # could not collapse fully
        for a, b in zip(out, out[1:], strict=False):
            assert los_free(a, b, blocked)

    def test_empty_and_singleton(self):
        assert smooth([], set()) == []
        assert smooth([(2, 3)], set()) == [(2.5, 3.5)]

    def test_clearance_forwarded(self):
        # L-shaped detour around a single obstacle; the path itself stays
        # well clear of it, so clearance only constrains the cuts.
        path = [(x, 0) for x in range(7)] + [(6, y) for y in range(1, 7)]
        blocked = {(3, 3)}
        out0 = smooth(path, blocked, clearance=0.0)
        out1 = smooth(path, blocked, clearance=1.0)
        assert out0 == [(0.5, 0.5), (6.5, 4.5), (6.5, 6.5)]  # grazes the obstacle
        assert out1 == [(0.5, 0.5), (6.5, 1.5), (6.5, 6.5)]  # keeps 1 tile clear
        for a, b in zip(out1, out1[1:], strict=False):
            assert los_free(a, b, blocked, clearance=1.0)
