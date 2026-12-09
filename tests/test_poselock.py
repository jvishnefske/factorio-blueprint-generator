"""Unit tests for the pure logic in live/poselock.py."""

import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from live.poselock import NOMINAL_STEP_RAW, exactness_filter  # noqa: E402


class TestExactnessFilter:
    def test_exact_match_kept(self):
        # 24 ticks at 38 raw/tick
        v1 = np.array([1000.0, 1000.0, 1000.0])
        v2 = v1 + np.array([24 * 38.0, 24 * 38.0 + 2.0, 24 * 38.0 + 3.0])
        mask = exactness_filter(v1, v2, 24, 38.0)
        assert mask.tolist() == [True, True, False]

    def test_rounding_sequence_tolerated(self):
        # a 38.4 raw/tick walker accumulates ±1 around the real-valued product
        v1 = np.array([0.0])
        v2 = np.array([round(20 * 38.4) + 1.0])
        assert exactness_filter(v1, v2, 20, 38.4).tolist() == [True]

    def test_frame_rate_mirror_rejected(self):
        # a 30 fps mirror advances by 2 steps every other tick: same average,
        # but a snapshot mid-frame is one whole step off
        v1 = np.array([0.0])
        v2 = np.array([24 * 38.0 - 38.0])
        assert exactness_filter(v1, v2, 24, 38.0).tolist() == [False]

    def test_nan_rejected(self):
        v1 = np.array([np.nan, 0.0])
        v2 = np.array([100.0, np.nan])
        assert exactness_filter(v1, v2, 10, 38.0).tolist() == [False, False]

    def test_nominal_constant(self):
        assert NOMINAL_STEP_RAW == 0.15 * 256.0
