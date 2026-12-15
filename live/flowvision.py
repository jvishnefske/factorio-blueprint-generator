"""Ground-truth the character's on-screen motion with phase correlation.

The camera keeps the character at screen center, so when the character walks,
the whole WORLD scrolls across the screen while the character sprite (and the
GUI) stay put. Measuring that scroll from consecutive screenshots gives a
position estimate that is completely independent of memory reads — a cross
check for memscan.PoseSensor.

cv2.phaseCorrelate has no mask support, so a consensus-of-subwindows scheme is
used instead: four square patches around (but excluding) the screen center are
phase-correlated independently and robustly combined. Patch placement is
computed from the frame shape so that no patch touches the central character
sprite, the GUI regions (minimap top-right, hotbar bottom-center, info
top-left) or the frame edges.

Sign conventions (empirically verified in tests/test_flowvision.py — the test
there is the canonical definition):

  * Screen axes: x grows right, y grows down.
  * estimate_scroll(prev, cur) returns the shift of the WORLD content from
    prev to cur: if the world image moves right by +p px and down by +q px,
    the result is dx=+p, dy=+q. (cv2.phaseCorrelate(prev, cur, window)
    returns exactly this shift; no sign flip is needed — measured, not
    trusted from the docs.)
  * The camera follows the character, so the world scrolls OPPOSITE the
    character's motion: scroll_px ~= -k * delta_tiles with k > 0 px/tile
    (~32 at default zoom; measure with calibrate_px_per_tile, do not assume).

Accuracy note: cv2.phaseCorrelate pads non-optimal DFT sizes internally, and
odd padded sizes carry a systematic ~+0.5 px bias on both axes (measured with
patch sides 224 -> padded 225). Patch windows are therefore shrunk to the
largest EVEN optimal DFT size <= the requested side (224 -> 216), which
measures integer shifts to ~0.02 px on textured frames.

cv2 is imported lazily so that calibrate_px_per_tile, gui_mask_default and the
dataclasses stay importable from the plain repo venv (which has no OpenCV).
Run the tests from the nix-shell environment that provides cv2:

  cd /home/j/src/factorio-bot && nix-shell \
    -p "python3.withPackages(p:[p.opencv4 p.numpy p.scipy p.xlib p.pytest])" \
    --run 'python -m pytest tests/test_flowvision.py -q'
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field

import numpy as np

# Patches must stay this far from the frame edges (phase correlation hates
# border effects) …
EDGE_MARGIN = 16
# … drop a patch whose correlation peak response is below this …
MIN_RESPONSE = 0.03
# … and drop a patch deviating more than this (px, Euclidean) from the median.
MAX_MEDIAN_DEV = 1.5
# Default GUI footprints (width, height) in px, from a 1280x720 default-UI
# layout with a little margin: top-right minimap, bottom-center hotbar,
# top-left info text.
GUI_TOP_RIGHT = (260, 260)
GUI_BOTTOM_CENTER = (560, 120)
GUI_TOP_LEFT = (220, 90)
# Two patches may overlap each other by at most this fraction of their area
# (small corner overlaps are fine; a patch sitting on top of another adds no
# independent evidence to the consensus).
MAX_MUTUAL_OVERLAP = 0.125


def _cv2():
    """Import cv2 on demand (it lives in the nix-shell env, not the venv)."""
    import cv2

    return cv2


# --------------------------------------------------------------------------
# GUI mask and patch placement (pure geometry)
# --------------------------------------------------------------------------


def _gui_rects(shape: tuple[int, int]) -> list[tuple[int, int, int, int]]:
    """Default GUI rectangles as (x0, y0, x1, y1), clamped to the frame."""
    h, w = shape
    cx = w // 2
    half = GUI_BOTTOM_CENTER[0] // 2
    return [
        (0, 0, min(w, GUI_TOP_LEFT[0]), min(h, GUI_TOP_LEFT[1])),
        (max(0, w - GUI_TOP_RIGHT[0]), 0, w, min(h, GUI_TOP_RIGHT[1])),
        (max(0, cx - half), max(0, h - GUI_BOTTOM_CENTER[1]), min(w, cx + half), h),
    ]


def gui_mask_default(shape: tuple[int, int]) -> np.ndarray:
    """Boolean mask of usable world pixels (True = usable, False = GUI).

    Masks the top-right minimap, bottom-center hotbar and top-left info areas.
    Exported so callers can pick custom patch placements against it later.
    """
    mask = np.ones(shape, dtype=bool)
    for x0, y0, x1, y1 in _gui_rects(shape):
        mask[y0:y1, x0:x1] = False
    return mask


def _intersects(a: tuple[int, int, int, int], b: tuple[int, int, int, int]) -> bool:
    return a[0] < b[2] and a[2] > b[0] and a[1] < b[3] and a[3] > b[1]


def _overlap_area(a: tuple[int, int, int, int], b: tuple[int, int, int, int]) -> int:
    w = min(a[2], b[2]) - max(a[0], b[0])
    h = min(a[3], b[3]) - max(a[1], b[1])
    return max(0, w) * max(0, h)


def _optimal_patch_side(patch: int) -> int:
    """Largest even optimal-DFT side <= patch (see accuracy note on top)."""
    cv2 = _cv2()
    for s in range(patch, 15, -1):
        if s % 2 == 0 and cv2.getOptimalDFTSize(s) == s:
            return s
    raise ValueError(f"no usable DFT size below patch={patch}")


def _place_patches(
    shape: tuple[int, int], exclude_center: int, side: int, offset: int
) -> list[tuple[int, int]]:
    """Top-left (x, y) corners of four side*side patches around the center.

    Patches start centered at (cx -/+ offset, cy) and (cx, cy -/+ offset) and
    are nudged (perpendicular first, then along their axis) until each avoids
    the central exclude square, every default GUI rectangle, the frame-edge
    margin, and excessive overlap with already-placed patches. Everything is
    computed from `shape`, so non-720p frames work too.
    """
    h, w = shape
    cy, cx = h // 2, w // 2
    half_ex = exclude_center // 2
    center_rect = (cx - half_ex, cy - half_ex, cx + half_ex, cy + half_ex)
    forbidden = [center_rect, *_gui_rects(shape)]
    max_overlap = int(MAX_MUTUAL_OVERLAP * side * side)

    def valid(rect: tuple[int, int, int, int], placed: list[tuple[int, int, int, int]]) -> bool:
        x0, y0, x1, y1 = rect
        if x0 < EDGE_MARGIN or y0 < EDGE_MARGIN or x1 > w - EDGE_MARGIN or y1 > h - EDGE_MARGIN:
            return False
        if any(_intersects(rect, f) for f in forbidden):
            return False
        return all(_overlap_area(rect, p) <= max_overlap for p in placed)

    def shifts(limit: int) -> list[int]:
        out = [0]
        for m in range(4, limit + 1, 4):
            out += [-m, m]
        return out

    placed: list[tuple[int, int, int, int]] = []
    corners: list[tuple[int, int]] = []
    for axis, sign in ((0, -1), (0, +1), (1, -1), (1, +1)):  # left, right, top, bottom
        ox = sign * offset if axis == 0 else 0
        oy = sign * offset if axis == 1 else 0
        found = None
        for perp in shifts(max(h, w)):
            for along in shifts(max(h, w)):
                dx, dy = (along * sign, perp) if axis == 0 else (perp, along * sign)
                x0 = cx + ox + dx - side // 2
                y0 = cy + oy + dy - side // 2
                rect = (x0, y0, x0 + side, y0 + side)
                if valid(rect, placed):
                    found = rect
                    break
            if found:
                break
        if found is None:
            raise ValueError(f"cannot place a {side}px patch in a {w}x{h} frame")
        placed.append(found)
        corners.append((found[0], found[1]))
    return corners


# --------------------------------------------------------------------------
# scroll estimation
# --------------------------------------------------------------------------


@dataclass(frozen=True)
class ScrollEstimate:
    """World shift (px) from prev to cur. See module docstring for signs."""

    dx: float
    dy: float
    response: float  # mean phase-correlation response of the surviving patches
    n_used: int  # patches that survived the robust combination
    candidates: list[tuple[float, float, float]]  # per-patch (dx, dy, response)
    valid: bool = True  # False when fewer than 2 patches agreed


def estimate_scroll(
    prev: np.ndarray,
    cur: np.ndarray,
    exclude_center: int = 96,
    patch: int = 224,
    offset: int = 160,
) -> ScrollEstimate:
    """Phase-correlation consensus of 4 sub-windows around the screen center.

    prev/cur are 2-D grayscale frames of equal shape (any numeric dtype;
    converted to float32 internally). Returns the shift of the WORLD content
    from prev to cur in px: world moves right/down -> positive dx/dy.

    Candidates with response < MIN_RESPONSE or more than MAX_MEDIAN_DEV px
    (Euclidean) from the candidate median are dropped; the mean of the
    survivors is returned. With fewer than 2 survivors the estimate falls
    back to the median and is flagged valid=False.
    """
    if prev.ndim != 2 or prev.shape != cur.shape:
        raise ValueError(f"need equal 2-D frames, got {prev.shape} vs {cur.shape}")
    cv2 = _cv2()
    prev32 = np.ascontiguousarray(prev, dtype=np.float32)
    cur32 = np.ascontiguousarray(cur, dtype=np.float32)

    side = _optimal_patch_side(patch)
    corners = _place_patches(prev32.shape, exclude_center, side, offset)
    mask = gui_mask_default(prev32.shape)
    for x0, y0 in corners:
        assert mask[y0 : y0 + side, x0 : x0 + side].all(), "patch overlaps a GUI region"

    window = cv2.createHanningWindow((side, side), cv2.CV_32F)
    candidates: list[tuple[float, float, float]] = []
    for x0, y0 in corners:
        p = np.ascontiguousarray(prev32[y0 : y0 + side, x0 : x0 + side])
        c = np.ascontiguousarray(cur32[y0 : y0 + side, x0 : x0 + side])
        (dx, dy), response = cv2.phaseCorrelate(p, c, window)
        candidates.append((float(dx), float(dy), float(response)))

    good = [c for c in candidates if c[2] >= MIN_RESPONSE]
    pool = good if good else candidates
    med_dx = float(np.median([c[0] for c in pool]))
    med_dy = float(np.median([c[1] for c in pool]))
    survivors = [c for c in good if math.hypot(c[0] - med_dx, c[1] - med_dy) <= MAX_MEDIAN_DEV]
    if len(survivors) >= 2:
        return ScrollEstimate(
            dx=float(np.mean([c[0] for c in survivors])),
            dy=float(np.mean([c[1] for c in survivors])),
            response=float(np.mean([c[2] for c in survivors])),
            n_used=len(survivors),
            candidates=candidates,
        )
    return ScrollEstimate(
        dx=med_dx,
        dy=med_dy,
        response=float(np.mean([c[2] for c in pool])),
        n_used=len(survivors),
        candidates=candidates,
        valid=False,
    )


@dataclass
class ScrollTracker:
    """Accumulates world scroll over a frame sequence.

    update() returns None on the first frame (nothing to compare against) and
    a ScrollEstimate afterwards; total_px holds the running (sum_dx, sum_dy).
    """

    exclude_center: int = 96
    patch: int = 224
    offset: int = 160
    total_px: tuple[float, float] = (0.0, 0.0)
    _prev: np.ndarray | None = field(default=None, repr=False)

    def update(self, gray: np.ndarray) -> ScrollEstimate | None:
        frame = np.ascontiguousarray(gray, dtype=np.float32)
        if self._prev is None:
            self._prev = frame
            return None
        est = estimate_scroll(
            self._prev,
            frame,
            exclude_center=self.exclude_center,
            patch=self.patch,
            offset=self.offset,
        )
        self._prev = frame
        self.total_px = (self.total_px[0] + est.dx, self.total_px[1] + est.dy)
        return est

    def reset(self) -> None:
        self._prev = None
        self.total_px = (0.0, 0.0)


# --------------------------------------------------------------------------
# calibration (pure numpy, importable without cv2)
# --------------------------------------------------------------------------


def calibrate_px_per_tile(
    scrolls_px: list[tuple[float, float]],
    deltas_tiles: list[tuple[float, float]],
) -> float:
    """Least-squares px-per-tile scale k from paired scroll/motion samples.

    The camera follows the character, so world content on screen scrolls
    OPPOSITE the character's motion in tiles: scroll_px ~= -k * delta_tiles
    with k > 0 (~32 px/tile at default zoom). Minimizes
    sum ||scroll_px + k * delta_tiles||^2 over the scalar k, treating x and y
    components of every sample as independent observations.
    """
    s = np.asarray(scrolls_px, dtype=np.float64).reshape(-1)
    d = np.asarray(deltas_tiles, dtype=np.float64).reshape(-1)
    if s.shape != d.shape or s.size == 0:
        raise ValueError(f"need matching non-empty sample lists, got {s.size} vs {d.size}")
    if not np.any(d):  # exact: every delta is zero, so k is unconstrained
        raise ValueError("deltas_tiles are all zero; cannot calibrate")
    return -float(s @ d) / float(d @ d)
