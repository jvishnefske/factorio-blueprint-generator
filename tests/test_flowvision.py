"""Tests for live/flowvision.py: phase-correlation scroll ground-truthing.

Synthetic-frame tests render 1280x720 views cropped out of one big textured
world image at known offsets, so the true world scroll is known exactly.
cv2-needing tests live in classes that use the `cv2` fixture; the calibration
and mask tests are pure numpy and run under the plain repo venv too.
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from live.flowvision import (  # noqa: E402
    ScrollTracker,
    calibrate_px_per_tile,
    estimate_scroll,
    gui_mask_default,
)

H, W = 720, 1280
OX, OY = 500, 600  # base crop corner of the reference view inside the world


@pytest.fixture(scope="session")
def cv2():
    # cv2 comes from the nix-shell env (see the flowvision module docstring for
    # the exact command), not the repo venv — skipping without it is an
    # environment dependency, not gate-gaming.
    cv2 = pytest.importorskip("cv2")
    return cv2


@pytest.fixture(scope="session")
def world(cv2):
    """2000x2000 textured world: smoothed noise plus tile-like 32 px grid."""
    rng = np.random.default_rng(42)
    img = rng.uniform(0.0, 1.0, (2000, 2000)).astype(np.float32)
    img = cv2.GaussianBlur(img, (0, 0), 1.5)
    img[::32, :] *= 0.6  # darker grid lines every 32 px, mimicking tiles
    img[:, ::32] *= 0.6
    return img


def view(world: np.ndarray, shift: tuple[int, int] = (0, 0)) -> np.ndarray:
    """1280x720 view in which the world content has moved by `shift` px.

    Cropping further left/up makes the content appear further right/down, so a
    world shift of (+sx, +sy) is the crop at (OX - sx, OY - sy).
    """
    sx, sy = shift
    return world[OY - sy : OY - sy + H, OX - sx : OX - sx + W].copy()


class TestSignConvention:
    def test_world_moves_right_down_gives_positive_dx_dy(self, world):
        # CANONICAL SIGN-CONVENTION DEFINITION (the module docstring defers
        # here): the world content moves right by +5 px and down by +4 px from
        # prev to cur, and estimate_scroll must report dx=+5, dy=+4. Screen
        # axes: x grows right, y grows down. The character walking east makes
        # the world scroll LEFT (negative dx) — that mapping is covered by the
        # calibration sign test below.
        prev = view(world)
        cur = view(world, (5, 4))
        est = estimate_scroll(prev, cur)
        assert est.valid
        assert est.dx == pytest.approx(5.0, abs=0.05)
        assert est.dy == pytest.approx(4.0, abs=0.05)


class TestEstimateScroll:
    def test_integer_shift(self, world):
        est = estimate_scroll(view(world), view(world, (7, -3)))
        assert est.valid
        assert est.n_used >= 2
        assert est.response > 0.5
        assert est.dx == pytest.approx(7.0, abs=0.05)
        assert est.dy == pytest.approx(-3.0, abs=0.05)

    def test_subpixel_shift(self, cv2, world):
        # Translate the whole world by (2.25, -0.75) px, then crop the same
        # window: content moves right 2.25 px and up 0.75 px.
        m = np.float32([[1, 0, 2.25], [0, 1, -0.75]])
        warped = cv2.warpAffine(world, m, (world.shape[1], world.shape[0]))
        est = estimate_scroll(view(world), view(warped))
        assert est.valid
        assert est.dx == pytest.approx(2.25, abs=0.1)
        assert est.dy == pytest.approx(-0.75, abs=0.1)

    def test_static_character_at_center(self, world):
        # An 80x80 character sprite sits at screen center in BOTH frames and
        # does NOT move with the world; the scroll must still be recovered.
        rng = np.random.default_rng(7)
        blob = rng.uniform(0.0, 1.0, (80, 80)).astype(np.float32)
        prev, cur = view(world), view(world, (7, -3))
        for frame in (prev, cur):
            frame[H // 2 - 40 : H // 2 + 40, W // 2 - 40 : W // 2 + 40] = blob
        est = estimate_scroll(prev, cur)
        assert est.valid
        assert est.dx == pytest.approx(7.0, abs=0.15)
        assert est.dy == pytest.approx(-3.0, abs=0.15)

    def test_static_gui_rectangles(self, world):
        # GUI widgets stay put on screen (and the minimap even redraws), so
        # paint DIFFERENT content into the GUI regions of each frame.
        rng = np.random.default_rng(11)
        prev, cur = view(world), view(world, (-6, 2))
        for frame in (prev, cur):
            frame[0:260, W - 260 : W] = rng.uniform(0, 1, (260, 260))  # minimap
            frame[H - 120 : H, W // 2 - 280 : W // 2 + 280] = 0.5  # hotbar
            frame[0:90, 0:220] = rng.uniform(0, 1, (90, 220))  # info text
        est = estimate_scroll(prev, cur)
        assert est.valid
        assert est.dx == pytest.approx(-6.0, abs=0.1)
        assert est.dy == pytest.approx(2.0, abs=0.1)

    def test_shape_mismatch_rejected(self, world):
        with pytest.raises(ValueError):
            estimate_scroll(view(world), view(world)[:-1])


class TestScrollTracker:
    def test_accumulates_over_five_frames(self, world):
        steps = [(3, 2), (5, -1), (-2, 4), (7, 0), (-4, -3)]
        tracker = ScrollTracker()
        assert tracker.update(view(world)) is None
        pos = (0, 0)
        for sx, sy in steps:
            pos = (pos[0] + sx, pos[1] + sy)
            est = tracker.update(view(world, pos))
            assert est is not None and est.valid
        total = (sum(s[0] for s in steps), sum(s[1] for s in steps))
        assert tracker.total_px[0] == pytest.approx(total[0], abs=0.3)
        assert tracker.total_px[1] == pytest.approx(total[1], abs=0.3)
        tracker.reset()
        assert tracker.total_px == (0.0, 0.0)
        assert tracker.update(view(world)) is None


class TestCalibration:
    """Pure numpy; runs without cv2 (plain repo venv)."""

    def test_recovers_k_with_noise(self):
        rng = np.random.default_rng(3)
        deltas = [tuple(v) for v in rng.uniform(-3.0, 3.0, (40, 2))]
        scrolls = [
            (-32.0 * dx + rng.normal(0, 0.3), -32.0 * dy + rng.normal(0, 0.3)) for dx, dy in deltas
        ]
        k = calibrate_px_per_tile(scrolls, deltas)
        assert k == pytest.approx(32.0, abs=0.1)
        assert k > 0  # correct sign despite scroll opposing motion

    def test_sign_character_east_world_scrolls_left(self):
        # Character walks +1 tile east -> world content scrolls LEFT by k px
        # (scroll_px = -k * delta_tiles). k must come out positive.
        k = calibrate_px_per_tile([(-32.0, 0.0)], [(1.0, 0.0)])
        assert k == pytest.approx(32.0, abs=1e-9)

    def test_rejects_degenerate_input(self):
        with pytest.raises(ValueError):
            calibrate_px_per_tile([], [])
        with pytest.raises(ValueError):
            calibrate_px_per_tile([(1.0, 0.0)], [(0.0, 0.0)])


class TestGuiMask:
    """Pure numpy; runs without cv2 (plain repo venv)."""

    def test_default_720p_regions(self):
        mask = gui_mask_default((H, W))
        assert mask.shape == (H, W) and mask.dtype == bool
        assert not mask[0, 0]  # top-left info
        assert not mask[0, W - 1]  # top-right minimap
        assert not mask[H - 1, W // 2]  # bottom-center hotbar
        assert mask[H // 2, W // 2]  # world at center usable
        assert mask[H - 1, 0] and mask[H - 1, W - 1]  # bottom corners usable
