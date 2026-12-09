"""Unit tests for the pure stats/picking logic in live/bench_mover.py."""

import math
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from live.bench_mover import percentiles, pick_targets, summarize  # noqa: E402


class TestPercentiles:
    def test_known_values(self):
        s = percentiles([1.0, 2.0, 3.0, 4.0])
        assert s["n"] == 4
        assert s["p50"] == 2.5
        assert s["max"] == 4.0

    def test_empty(self):
        assert percentiles([]) == {"n": 0}


class TestPickTargets:
    def test_open_targets_have_clear_corridor(self):
        rng = np.random.default_rng(7)
        blocked = {(x, 5) for x in range(-50, 51)} - {(0, 5)}  # wall with a gap
        targets = pick_targets(rng, (0.0, 0.0), blocked, 10, 5, 20, want_obstacles=False)
        assert len(targets) == 10
        cur = (0.0, 0.0)
        from live.octile import los_free

        for t in targets:
            assert los_free(cur, t, blocked, clearance=1.0)
            cur = t

    def test_obstacle_targets_have_blocked_los(self):
        rng = np.random.default_rng(7)
        blocked = {(x, 5) for x in range(-60, 61)} - {(0, 5), (0, 6), (0, 4)}
        targets = pick_targets(rng, (0.0, 0.0), blocked, 5, 8, 20, want_obstacles=True)
        from live.octile import los_free

        cur = (0.0, 0.0)
        for t in targets:
            assert not los_free(cur, t, blocked, clearance=1.0)
            assert (int(math.floor(t[0])), int(math.floor(t[1]))) not in blocked
            cur = t

    def test_distance_band(self):
        rng = np.random.default_rng(3)
        targets = pick_targets(rng, (0.0, 0.0), set(), 20, 5, 60, want_obstacles=False)
        cur = (0.0, 0.0)
        for t in targets:
            d = math.hypot(t[0] - cur[0], t[1] - cur[1])
            assert 5.0 <= d <= 60.0
            cur = t


class TestSummarize:
    def _row(self, err, eff, dist=30.0):
        return {
            "error": err,
            "efficiency": eff,
            "dist": dist,
            "cpu_share": 0.1,
            "wall_s": 1.0,
        }

    def test_shapes_and_hold_stats(self):
        rows = [self._row(0.05, 0.9), self._row(0.10, 0.95, dist=10.0)]
        holds = [
            {"achieved": 40, "achieved_disp": 40, "commanded": 40, "disp": [5.9, 0.0]},
            {"achieved": 41, "achieved_disp": 41, "commanded": 40, "disp": [6.0, 0.0]},
            {"achieved": 45, "achieved_disp": 45, "commanded": 40, "disp": [6.6, 0.0]},
        ]
        s = summarize(rows, [], rows, holds, px_per_tile=None)
        assert s["mover_open"]["error_tiles"]["n"] == 2
        assert s["mover_open"]["efficiency_long"]["n"] == 1
        assert abs(s["hold_tick_error"]["within_1_tick"] - 2 / 3) < 1e-9
        assert s["vision"] == {}

    def test_vision_agreement(self):
        holds = [
            {
                "achieved": 40,
                "achieved_disp": 40,
                "commanded": 40,
                "disp": [1.0, 0.0],
                "vision_scroll_px": [-47.0, 0.0],
                "vision_valid": True,
            }
        ]
        s = summarize([], [], [], holds, px_per_tile=47.0)
        assert s["vision"]["holds_checked"] == 1
        assert s["vision"]["rms_tiles"] < 1e-9


class TestDispTicks:
    def test_cardinal_exact(self):
        from live.bench_mover import disp_ticks

        assert disp_ticks("d", (40 * 38 / 256.0, 0.0)) == 40

    def test_diagonal_uses_per_axis_step(self):
        from live.bench_mover import disp_ticks

        assert disp_ticks("sd", (33 * 27 / 256.0, 33 * 27 / 256.0)) == 33

    def test_zero_displacement(self):
        from live.bench_mover import disp_ticks

        assert disp_ticks("w", (0.0, 0.0)) == 0
