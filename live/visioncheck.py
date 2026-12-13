"""Optional OpenCV ground truth for what the memory sensors say.

The bot decides and verifies from memory (live/state.py, live/sensors.py).
This module is the independent second opinion: it looks at the screen and
says whether it shows the same fact. It never drives anything. Every check
ends in one of three ways:

  * agree     - the screen shows what memory says;
  * disagree  - the screen clearly shows something else. That is evidence of
                a sensor bug, so the frame is saved (annotated) and one line
                ``[vision] DISAGREE <fact>: memory says ..., screen shows ...``
                is logged;
  * unknown   - vision cannot tell. Counted separately and never a guess:
                every check has a band between "clearly yes" and "clearly
                no", and everything in that band is unknown.

A check never raises into the caller: an exception becomes an unknown with
the exception text in ``Check.detail``.

OpenCV is optional. Importing this module needs numpy only; cv2 is imported
inside the functions that use it. ``available()`` says whether it imports,
and ``make_checker`` hands back a ``NullChecker`` when it does not (or when
the mode is off), so callers never branch on it.

What each check looks at, and the measurements behind its thresholds (all on
the 1280x720 llvmpipe window, real frames from lab sessions and live runs):

``check_gui``
    Area, not probes. ``live/driver.classify_gui`` reads eleven fixed pixels;
    this counts every frame-grey (49, 48, 49) pixel between the HUD panels
    and takes the largest connected blob of them. A window is a blob at least
    200x120 px and 3000 px whose bounding box has a straight frame-grey top
    or bottom and a straight frame-grey left or right. Measured on 55 real
    stills: the 39 world views hold at most 0.4 % frame grey there and a
    largest blob of 33 px; the 16 windows (character screen x7, game menu
    x3, technology screen x3, remote/map view x2, the defeat dialog) hold at
    least 2.3 % and a blob of 9046 px (the game menu, 261x271). The HUD
    tooltip that the pointer parked on the research panel brings up is a
    darker, warmer grey (37, 35, 29): alone it leaves a world view a world
    view, and over the character screen's corner it leaves the window a
    window. Anything in between (frame grey that is not a framed box) is
    unknown, and so is a screen with no window and no quickbar (loading,
    the intro cutscene). No machine GUI was among the stills; it draws the
    same frame.

``check_entity``
    Pixels that changed between a frame before and a frame after, inside the
    entity's footprint, against a ring around it. The ring is the control: if
    it changed as well, the camera moved, a GUI opened or night fell, and
    nothing can be said. Measured on a real wooden-chest placement (frames
    of a live run's capture): 69 % of the footprint changed, 0.3 % of the
    ring; the same spot 47 s later with nothing done: 2.6 % and 0.0 %. Only
    that one entity was measured: thin sprites (poles, inserters) may land in
    the unknown band, which is the intent. "No change" is the dangerous
    answer (it contradicts a memory that holds the entity), so it is only
    given for a spot that could have shown one: both frames a world view, the
    footprint clear of the HUD and of the parked pointer's tooltip, and the
    scene lit - at night this check can confirm a change but not deny one.

``check_pose``
    The camera follows the character, so a walk scrolls the terrain the other
    way. The scroll is measured by phase correlation over the HUD-free part of
    the screen and then verified by overlaying the two frames at that shift;
    an estimate whose overlay does not match is unknown, not a reading.
    Measured on 16 frame pairs of live/runs/video2 (the memory pose is burned
    into those frames): moves of 0 to 7.4 tiles came out within 0.15 tiles
    of memory, with an overlay match of 0.84 to 0.92.

``check_inventory_slots``
    Occupancy of the visible character-inventory grid. Stack counts are not
    read (no OCR). Measured on 7 real character-screen stills: an empty slot's
    middle differs from the empty colour in 0 % of its pixels, an icon in at
    least 57 %.

The inventory grid really has a 30 px pitch, measured on a real frame: slot 0
spans x 326..355, y 226..255, and the grid ends at x 625, y 465 (10 x 8).
``live/actions.inv_slot_px`` steps by 31 from the centre of slot 0; that still
lands inside the right slot for all 80 (9 px right of centre in the last
column), which is why clicks work, but a patch read needs the true cells and
this module uses them.
"""

from __future__ import annotations

import contextlib
import importlib
import math
import time
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from live import flowvision

FACTS = ("gui", "entity", "pose", "inventory")
FRAME_SHAPE = (720, 1280)  # every pixel constant below is for this window

# -- check_gui ------------------------------------------------------------------

FRAME_GREY = (49, 48, 49)  # GUI frame colour; measured (49..50, 47..49, 48..50)
GREY_TOL = 6  # how far red may sit from 49 ...
GREY_SPREAD = 4  # ... and how far apart the three channels may be
# Where a window can be without being a HUD panel: left of the minimap /
# research column, above the quickbar and weapon bar. (x0, y0, x1, y1).
GUI_AREA = (16, 16, 1050, 600)
WINDOW_MIN_SIZE = (200, 120)  # bounding box of the frame-grey blob, px
WINDOW_MIN_PIXELS = 3000  # smallest real window blob: 9046 (game menu)
WINDOW_SIDE_COVER = 0.7  # of a bounding-box side that must be frame grey
WINDOW_SIDE_DEPTH = 6  # rows/columns inward from the box edge that are tried
FULLSCREEN_SPAN = 0.9  # a window spanning this much of GUI_AREA is called full-screen
WORLD_MAX_GREY = 0.01  # world views measured: <= 0.0040 (windows: >= 0.0231)
WORLD_MAX_BLOB = 300  # world views measured: <= 33 px
QUICKBAR = (446, 616, 846, 688)  # the quickbar panel, bottom centre
# Of the quickbar that is frame grey: 0.55..0.57 in world views (empty, or one
# slot set), 0.00..0.02 on loading screens, in the cutscene and behind the
# menu. An icon takes a slot from 0.78 to 0.43, so a full quickbar is ~0.3.
QUICKBAR_GREY = 0.15
BLACK_SCREEN = 6.0  # mean brightness below this is a loading screen, not a view
GUI_BELIEFS = ("world", "window", "menu", "tech")

# -- check_entity ---------------------------------------------------------------

PIXEL_CHANGED = 24  # per-pixel, largest channel difference that counts as changed
# Sprites are taller than their footprint and cast a shadow to the east, so the
# control ring starts outside a halo around the footprint (tiles: W, N, E, S).
ENTITY_HALO = (0.5, 1.5, 1.0, 0.5)
ENTITY_RING = 1.0  # ring thickness, tiles
ENTITY_CHANGED = 0.25  # of the footprint must have changed to say "changed" (chest: 0.69)
ENTITY_MARGIN = 0.20  # ... and by this much more than the ring
ENTITY_UNCHANGED = 0.08  # of a footprint changed in footprint + halo: "unchanged"
RING_NOISY = 0.10  # the ring changed this much: the scene moved, say nothing (still: 0.006)
# "Unchanged" needs light: a sprite differs from the ground in proportion to it.
# Terrain's median grey level is 45..65 by day and 24..31 at night; the real
# chest, darkened to a fifth, changed 6 % of its footprint instead of 69 %.
ENTITY_MIN_LIGHT = 36.0
ENTITY_AREA = (60, 60, 1030, 590)  # footprints must lie here; = actions.WORLD_RECT
WORLD_ON_SCREEN = (32, 32, 1050, 612)  # what is not black margin, side panel or bottom bars
# The tooltip the pointer parked at actions.HUD_PARK brings up while a research
# is set or done: where it is, and the graph inside it that gives it away.
HUD_TOOLTIP = (704, 70, 1132, 302)
TOOLTIP_GRAPH = (712, 96, 1126, 244)
TOOLTIP_DARK = 0.5  # of the graph dark and neutral: 0.92 with the tooltip, <= 0.09 without

# -- check_pose -----------------------------------------------------------------

# HUD-free rectangle the scroll is measured on: 960x500, both even optimal DFT
# sizes (see the accuracy note in live/flowvision.py), clear of every rectangle
# flowvision.gui_mask_default masks.
POSE_AREA = (60, 90, 1020, 590)
POSE_MAX_FRACTION = 0.4  # of POSE_AREA a scroll may cover: 384 px E-W, 200 px N-S
POSE_CHARACTER = 120  # side of the square around the screen centre left out
POSE_MIN_RESPONSE = 0.03  # phase-correlation peak, as flowvision.MIN_RESPONSE
POSE_MIN_MATCH = 0.75  # the two frames overlaid at the estimate (right: >= 0.84)
POSE_MIN_OVERLAP = 0.2  # of POSE_AREA that must overlap to trust that number
POSE_TOL_TILES = 0.5  # agreement tolerance: this ...
POSE_TOL_REL = 0.05  # ... plus this share of the move
POSE_DISAGREE = 2.0  # errors beyond this many tolerances are a disagreement
POSE_MATCH_MARGIN = 0.15  # ... if vision's shift also overlays this much better

# -- check_inventory_slots ------------------------------------------------------

INV_GRID0 = (326, 226)  # top-left pixel of slot 0 (its light separator line)
INV_CELL = 30  # true slot pitch, px (see the module docstring)
INV_COLUMNS = 10
INV_ROWS = 8  # rows the character screen shows at this size
SLOT_INSET = 6  # the bevel is 5 px; the patch read is the flat middle (18x18)
SLOT_EMPTY = FRAME_GREY  # an empty slot's flat middle
SLOT_PIXEL_OFF = 12  # a pixel this far from SLOT_EMPTY is "not empty slot"
SLOT_FILLED = 0.20  # of the patch not empty-coloured: an icon (measured >= 0.5)
SLOT_CLEAR = 0.02  # of the patch not empty-coloured: empty (measured 0.0)
SLOT_FLAT = 0.9  # of the patch within 6 of its median: a highlight, not an icon
GRID_MIN = 0.9  # of the slots whose top bevel must be where it should be
TOOLTIP_TITLE_RUN = 80  # px of tooltip-title cream in one row: a tooltip is up


def available() -> bool:
    """Does OpenCV import here?"""
    return _cv2_error() is None


def _cv2_error() -> str | None:
    try:
        importlib.import_module("cv2")
    except Exception as exc:  # ImportError, or a loader error from a broken env
        return f"{type(exc).__name__}: {exc}"
    return None


def _cv2():
    import cv2

    return cv2


@dataclass
class Check:
    """One cross-check. ``agree`` is True, False, or None for "vision cannot tell".

    ``believed`` is what memory says, ``seen`` what the screen shows in the
    same terms (None when the check did not get as far as a reading), and
    ``frame_path`` the annotated frame saved for a disagreement.
    """

    fact: str
    believed: object
    seen: object
    agree: bool | None
    detail: str
    frame_path: str | None = None


def to_bgr(frame) -> np.ndarray:
    """A grabbed frame, (h, w, 4) BGRX or (h, w, 3) BGR, as contiguous BGR uint8."""
    arr = np.asarray(frame)
    if arr.dtype != np.uint8 or arr.ndim != 3 or arr.shape[2] not in (3, 4):
        raise ValueError(f"need a uint8 (h, w, 3|4) frame, got {arr.dtype} {arr.shape}")
    return np.ascontiguousarray(arr[:, :, :3])


# -- GUI: is a window over the world? ---------------------------------------------


@dataclass
class GuiView:
    """What the frame-grey area says. ``state`` is "world", "window" or "unknown"."""

    state: str
    why: str
    grey_fraction: float = 0.0
    blob_pixels: int = 0
    box: tuple[int, int, int, int] | None = None  # (x0, y0, x1, y1), screen px


def frame_grey_mask(bgr: np.ndarray) -> np.ndarray:
    """Boolean mask of pixels in the flat GUI frame colour."""
    b = bgr[:, :, 0].astype(np.int16)
    g = bgr[:, :, 1].astype(np.int16)
    r = bgr[:, :, 2].astype(np.int16)
    return (
        (np.abs(r - FRAME_GREY[0]) <= GREY_TOL)
        & (np.abs(r - g) <= GREY_SPREAD)
        & (np.abs(r - b) <= GREY_SPREAD)
    )


def _side_cover(mask: np.ndarray, box: tuple[int, int, int, int]) -> dict[str, float | None]:
    """How much of each side of `box` is a straight frame-grey line.

    `mask` and `box` are in GUI_AREA coordinates. A side lying on the edge of
    the area is None: the window runs on under the HUD and its real edge is not
    in view. For the others, the best of the first few lines inward is taken,
    so a one-pixel highlight along the frame does not matter.
    """
    x0, y0, x1, y1 = box
    h, w = mask.shape
    depth = WINDOW_SIDE_DEPTH
    inside = mask[y0:y1, x0:x1]
    return {
        "top": None if y0 <= 1 else float(inside[:depth].mean(axis=1).max()),
        "bottom": None if y1 >= h - 1 else float(inside[-depth:].mean(axis=1).max()),
        "left": None if x0 <= 1 else float(inside[:, :depth].mean(axis=0).max()),
        "right": None if x1 >= w - 1 else float(inside[:, -depth:].mean(axis=0).max()),
    }


def find_window(bgr: np.ndarray) -> GuiView:
    """Is a GUI window over the world view? Area-based; see the module docstring."""
    cv2 = _cv2()
    if bgr.shape[:2] != FRAME_SHAPE:
        return GuiView("unknown", f"frame is {bgr.shape[1]}x{bgr.shape[0]}, not 1280x720")
    ax0, ay0, ax1, ay1 = GUI_AREA
    area = bgr[ay0:ay1, ax0:ax1]
    if float(area.mean()) < BLACK_SCREEN:
        return GuiView("unknown", "the screen is black")
    mask = frame_grey_mask(area)
    grey = float(mask.mean())
    opened = cv2.morphologyEx(mask.astype(np.uint8), cv2.MORPH_OPEN, np.ones((3, 3), np.uint8))
    count, _labels, stats, _centroids = cv2.connectedComponentsWithStats(opened, connectivity=8)
    if count <= 1:
        blob, box, local = 0, None, None
    else:
        best = 1 + int(np.argmax(stats[1:, cv2.CC_STAT_AREA]))
        bx, by, bw, bh, blob = (int(v) for v in stats[best])
        local = (bx, by, bx + bw, by + bh)
        box = (ax0 + bx, ay0 + by, ax0 + bx + bw, ay0 + by + bh)
    view = GuiView("unknown", "", grey, blob, box)
    numbers = f"frame grey {grey:.1%} of the area, largest blob {blob} px"
    if grey < WORLD_MAX_GREY and blob < WORLD_MAX_BLOB:
        # No window - but "the world view" also needs the game to be drawing one.
        # The quickbar is the witness: loading screens and the intro cutscene
        # have no frame grey at all, and no quickbar either.
        qx0, qy0, qx1, qy1 = QUICKBAR
        quickbar = float(frame_grey_mask(bgr[qy0:qy1, qx0:qx1]).mean())
        if quickbar >= QUICKBAR_GREY:
            view.state, view.why = "world", f"no window: {numbers}"
        else:
            view.why = f"no window, but no quickbar either ({quickbar:.0%} frame grey): {numbers}"
        return view
    if local is None:  # plenty of frame grey, all of it in lines too thin to be a blob
        view.why = f"frame grey without a solid blob: {numbers}"
        return view
    width, height = local[2] - local[0], local[3] - local[1]
    numbers += f" in a {width}x{height} box at ({box[0]}, {box[1]})"
    big = width >= WINDOW_MIN_SIZE[0] and height >= WINDOW_MIN_SIZE[1]
    if not big or blob < WINDOW_MIN_PIXELS:
        view.why = f"frame grey that is not a window-sized frame: {numbers}"
        return view
    full = width >= FULLSCREEN_SPAN * (ax1 - ax0) and height >= FULLSCREEN_SPAN * (ay1 - ay0)
    cover = _side_cover(mask, local)
    seen_sides = [s for s, c in cover.items() if c is not None]
    good = [s for s in seen_sides if cover[s] >= WINDOW_SIDE_COVER]
    # One horizontal and one vertical side is enough: the tooltip that the parked
    # pointer brings up covers the character screen's top right corner, which
    # takes the top and right sides down to 0.60 and 0.57 (measured).
    framed = any(s in good for s in ("top", "bottom")) and any(s in good for s in ("left", "right"))
    sides = ", ".join(f"{s} {cover[s]:.2f}" for s in seen_sides) or "none in view"
    if framed:
        kind = "full-screen window" if full else "window"
        view.state, view.why = "window", f"{kind}: {numbers}; frame sides {sides}"
    else:
        view.why = f"a large frame-grey blob without straight frame sides: {numbers}; {sides}"
    return view


# -- entity: did the footprint change? ----------------------------------------------


@dataclass
class EntityView:
    """Changed-pixel shares around a footprint. ``state``: changed|unchanged|unknown."""

    state: str
    why: str
    rect: tuple[int, int, int, int] | None = None  # footprint, (x0, y0, x1, y1)
    ring: tuple[int, int, int, int] | None = None  # outer edge of the control ring
    inner: float = 0.0  # share of the footprint's pixels that changed
    nearby: float = 0.0  # changed pixels in footprint + halo, in footprints (can pass 1)
    around: float = 0.0  # share of the ring's pixels that changed
    light: float = 0.0  # grey level of footprint + halo, the darker of the two frames


def _size_px(size_tiles, px_per_tile: float) -> tuple[float, float]:
    if isinstance(size_tiles, (int, float)):
        size_tiles = (size_tiles, size_tiles)
    w, h = (float(v) * px_per_tile for v in size_tiles)
    if w <= 0 or h <= 0:
        raise ValueError(f"footprint must be positive, got {size_tiles}")
    return w, h


def footprint_change(
    before: np.ndarray, after: np.ndarray, screen_xy, size_tiles, px_per_tile: float
) -> EntityView:
    """Did the footprint change between two frames, and its surroundings not?

    "unchanged" is only said of a spot that could have shown a change: on the
    world part of the screen, not under the parked pointer's tooltip, and lit
    well enough that a sprite would differ from the ground by more than
    PIXEL_CHANGED. (That a window is not over it is check_entity's to ask.)
    """
    if before.shape != after.shape:
        return EntityView("unknown", f"frames differ in shape: {before.shape} vs {after.shape}")
    if before.shape[:2] != FRAME_SHAPE:
        return EntityView(
            "unknown", f"frames are {before.shape[1]}x{before.shape[0]}, not 1280x720"
        )
    h, w = FRAME_SHAPE
    fw, fh = _size_px(size_tiles, px_per_tile)
    cx, cy = float(screen_xy[0]), float(screen_xy[1])
    rect = (round(cx - fw / 2), round(cy - fh / 2), round(cx + fw / 2), round(cy + fh / 2))
    ax0, ay0, ax1, ay1 = ENTITY_AREA
    if rect[0] < ax0 or rect[1] < ay0 or rect[2] > ax1 or rect[3] > ay1:
        why = f"footprint {rect} is outside the world area (off the screen or under the HUD)"
        return EntityView("unknown", why, rect)
    west, north, east, south = (round(t * px_per_tile) for t in ENTITY_HALO)
    halo = (rect[0] - west, rect[1] - north, rect[2] + east, rect[3] + south)
    thick = round(ENTITY_RING * px_per_tile)
    ring = (halo[0] - thick, halo[1] - thick, halo[2] + thick, halo[3] + thick)

    def clip(r):
        return (max(0, r[0]), max(0, r[1]), min(w, r[2]), min(h, r[3]))

    halo, ring = clip(halo), clip(ring)
    # Where the world shows: flowvision's HUD rectangles, plus the real panels'
    # full extent (its top-right rectangle stops at y 260, the panel at 326).
    usable = flowvision.gui_mask_default((h, w))
    sx0, sy0, sx1, sy1 = WORLD_ON_SCREEN
    on_world = np.zeros((h, w), dtype=bool)
    on_world[sy0:sy1, sx0:sx1] = True
    usable &= on_world
    if tooltip_up(before) or tooltip_up(after):
        tx0, ty0, tx1, ty1 = HUD_TOOLTIP
        usable[ty0:ty1, tx0:tx1] = False

    def select(r, without=None):
        sel = np.zeros((h, w), dtype=bool)
        sel[r[1] : r[3], r[0] : r[2]] = True
        if without is not None:
            sel[without[1] : without[3], without[0] : without[2]] = False
        return sel

    in_rect, in_halo, in_ring = select(rect), select(halo), select(ring, without=halo)
    if not in_rect.any():
        return EntityView("unknown", f"footprint {rect} is empty", rect, ring)
    if not usable[in_rect].all() or usable[in_halo].mean() < 0.9:
        why = f"footprint {rect} or the room above it is under the HUD or a tooltip"
        return EntityView("unknown", why, rect, ring)
    diff = np.abs(before.astype(np.int16) - after.astype(np.int16)).max(axis=2)
    changed = diff > PIXEL_CHANGED
    n_inner, n_ring = int(in_rect.sum()), int((in_ring & usable).sum())
    inner = float(changed[in_rect].mean())
    around = float(changed[in_ring & usable].mean()) if n_ring else 0.0
    # A sprite's size goes with its footprint, not with the halo it may reach
    # into, so what changed in footprint + halo is counted in footprints: a
    # pole's top above an untouched tile must not be diluted to "unchanged".
    nearby = float(changed[in_halo & usable].sum()) / n_inner
    light = min(_brightness(before, in_halo & usable), _brightness(after, in_halo & usable))
    view = EntityView("unknown", "", rect, ring, inner, nearby, around, light)
    numbers = (
        f"changed pixels: footprint {inner:.0%}, footprint and halo "
        f"{nearby:.0%} of a footprint, ring {around:.0%}"
    )
    if n_ring < n_inner:
        view.why = f"too little of the control ring is on the screen ({n_ring} px)"
    elif around > RING_NOISY:
        view.why = f"the surroundings changed too (camera moved or a GUI opened); {numbers}"
    elif inner >= ENTITY_CHANGED and inner - around >= ENTITY_MARGIN:
        view.state, view.why = "changed", numbers
    elif nearby > ENTITY_UNCHANGED:
        view.why = f"neither clearly changed nor clearly unchanged; {numbers}"
    elif light < ENTITY_MIN_LIGHT:
        view.why = f"too dark (brightness {light:.0f}) for no change to mean anything; {numbers}"
    else:
        view.state, view.why = "unchanged", numbers
    return view


def _brightness(bgr: np.ndarray, where: np.ndarray) -> float:
    """Mean grey level (0..255) of the selected pixels."""
    return float((bgr[where].astype(np.float32) @ np.float32([0.114, 0.587, 0.299])).mean())


def tooltip_up(bgr: np.ndarray) -> bool:
    """Is the parked pointer's research tooltip drawn (1280x720 frames)?

    Its graph is flat near-black: 92 % of TOOLTIP_GRAPH is dark and neutral
    when it is up, at most 9 % in any real view without it, day or night.
    """
    x0, y0, x1, y1 = TOOLTIP_GRAPH
    graph = bgr[y0:y1, x0:x1].astype(np.int16)
    high, low = graph.max(axis=2), graph.min(axis=2)
    return float(((high <= 30) & (high - low <= 4)).mean()) >= TOOLTIP_DARK


# -- pose: how far did the terrain scroll? ------------------------------------------


@dataclass
class ScrollView:
    """World shift between two frames, px (signs as in live/flowvision.py)."""

    dx: float
    dy: float
    response: float  # phase-correlation peak
    match: float | None  # correlation of the frames overlaid at (dx, dy); None: no overlap


def _pose_patch(bgr: np.ndarray) -> np.ndarray:
    x0, y0, x1, y1 = POSE_AREA
    return _cv2().cvtColor(bgr[y0:y1, x0:x1], _cv2().COLOR_BGR2GRAY).astype(np.float32)


def _character_mask(shape: tuple[int, int]) -> np.ndarray:
    """True where POSE_AREA shows terrain, False on the character at the centre."""
    x0, y0, _x1, _y1 = POSE_AREA
    cx, cy = FRAME_SHAPE[1] // 2 - x0, FRAME_SHAPE[0] // 2 - y0
    half = POSE_CHARACTER // 2
    mask = np.ones(shape, dtype=bool)
    mask[max(0, cy - half) : cy + half, max(0, cx - half) : cx + half] = False
    return mask


def overlay_match(prev: np.ndarray, cur: np.ndarray, dx: float, dy: float) -> float | None:
    """Correlation of two POSE_AREA patches with `cur` taken as `prev` moved by (dx, dy).

    Zero-mean normalised correlation over the pixels both patches show, the
    character left out of both. None when too little overlaps to mean anything.
    """
    h, w = prev.shape
    sx, sy = round(dx), round(dy)
    if abs(sx) >= w or abs(sy) >= h:
        return None
    # content at prev[y, x] is at cur[y + sy, x + sx]
    px0, px1 = max(0, -sx), min(w, w - sx)
    py0, py1 = max(0, -sy), min(h, h - sy)
    a = prev[py0:py1, px0:px1]
    b = cur[py0 + sy : py1 + sy, px0 + sx : px1 + sx]
    keep = _character_mask((h, w))
    use = keep[py0:py1, px0:px1] & keep[py0 + sy : py1 + sy, px0 + sx : px1 + sx]
    if use.sum() < POSE_MIN_OVERLAP * h * w:
        return None
    a, b = a[use].astype(np.float64), b[use].astype(np.float64)
    a -= a.mean()
    b -= b.mean()
    denom = math.sqrt(float(a @ a) * float(b @ b))
    return float(a @ b) / denom if denom > 0 else None


def measure_scroll(before: np.ndarray, after: np.ndarray) -> ScrollView:
    """Phase-correlate the HUD-free area of two 1280x720 BGR frames."""
    cv2 = _cv2()
    prev, cur = _pose_patch(before), _pose_patch(after)
    window = cv2.createHanningWindow((prev.shape[1], prev.shape[0]), cv2.CV_32F)
    # Copies: with sizes that need no DFT padding, phaseCorrelate multiplies the
    # window into its inputs in place (measured: the overlay match of a correct
    # 162 px estimate read 0.02 on the windowed patches, 0.97 on the originals).
    (dx, dy), response = cv2.phaseCorrelate(prev.copy(), cur.copy(), window)
    # Grass is fine-grained: 2 px off the true shift the overlay match is already
    # down from 0.97 to 0.14 (measured). The overlay works in whole pixels, so
    # both whole-pixel neighbours of the estimate are tried on each axis.
    matches = [
        overlay_match(prev, cur, sx, sy)
        for sx in {math.floor(dx), math.ceil(dx)}
        for sy in {math.floor(dy), math.ceil(dy)}
    ]
    known = [m for m in matches if m is not None]
    return ScrollView(float(dx), float(dy), float(response), max(known) if known else None)


# -- inventory: which slots hold something? -----------------------------------------


@dataclass
class SlotsView:
    """Occupancy of the visible inventory grid as vision reads it."""

    ok: bool  # the grid was found and nothing covers it
    why: str
    filled: set[int]
    empty: set[int]
    unsure: set[int]


def slot_rect(index: int) -> tuple[int, int, int, int]:
    """Screen rectangle (x0, y0, x1, y1) of inventory slot `index`, true 30 px cells."""
    row, col = divmod(index, INV_COLUMNS)
    x0 = INV_GRID0[0] + col * INV_CELL
    y0 = INV_GRID0[1] + row * INV_CELL
    return (x0, y0, x0 + INV_CELL, y0 + INV_CELL)


def _has_bevel(bgr: np.ndarray, index: int) -> bool:
    """Is slot `index`'s top bevel there: a light separator, then a dark line?"""
    x0, y0, x1, _y1 = slot_rect(index)
    rows = bgr[y0 : y0 + 3, x0 + 5 : x1 - 5, 2].astype(np.int16)
    line, dark, below = (float(np.median(r)) for r in rows)
    return line - dark >= 15 and below - dark >= 8


def _tooltip_over(bgr: np.ndarray, count: int) -> bool:
    """Is an item tooltip (cream title bar) lying over the first `count` slots?"""
    rows = -(-count // INV_COLUMNS)
    x0, y0 = INV_GRID0
    grid = bgr[y0 : y0 + rows * INV_CELL, x0 : x0 + INV_COLUMNS * INV_CELL].astype(np.int16)
    b, g, r = grid[:, :, 0], grid[:, :, 1], grid[:, :, 2]
    cream = (r >= 200) & (g >= 180) & (b >= 130) & (r - b >= 25) & (r - b <= 90)
    return bool((cream.sum(axis=1) >= TOOLTIP_TITLE_RUN).any())


def read_slots(bgr: np.ndarray, count: int) -> SlotsView:
    """Which of the first `count` inventory slots show an item icon."""
    none: tuple[set[int], set[int], set[int]] = (set(), set(), set())
    if bgr.shape[:2] != FRAME_SHAPE:
        return SlotsView(False, f"frame is {bgr.shape[1]}x{bgr.shape[0]}, not 1280x720", *none)
    if count <= 0:
        return SlotsView(False, "no visible slots to read", *none)
    bevel = [_has_bevel(bgr, i) for i in range(count)]
    found = f"{sum(bevel)}/{count} slot bevels found"
    if sum(bevel) < GRID_MIN * count:
        why = f"the inventory grid is not on the screen, or something covers it ({found})"
        return SlotsView(False, why, *none)
    if _tooltip_over(bgr, count):
        return SlotsView(False, "a tooltip lies over the inventory grid", *none)
    filled, empty, unsure = set(), set(), set()
    blank = np.array(SLOT_EMPTY[::-1], dtype=np.int16)  # BGR
    for i in range(count):
        if not bevel[i]:  # something is drawn over this slot
            unsure.add(i)
            continue
        x0, y0, x1, y1 = slot_rect(i)
        inset = SLOT_INSET
        patch = bgr[y0 + inset : y1 - inset, x0 + inset : x1 - inset].astype(np.int16)
        off = float((np.abs(patch - blank).max(axis=2) > SLOT_PIXEL_OFF).mean())
        median = np.median(patch.reshape(-1, 3), axis=0)
        flat = float((np.abs(patch - median).max(axis=2) <= 6).mean())
        if off <= SLOT_CLEAR:
            empty.add(i)
        elif off >= SLOT_FILLED and flat < SLOT_FLAT:
            filled.add(i)
        else:  # a few odd pixels, or one flat non-empty colour (a hover highlight)
            unsure.add(i)
    return SlotsView(True, found, filled, empty, unsure)


# -- drawing (only ever called for a disagreement) ----------------------------------

_RED, _YELLOW, _WHITE = (0, 0, 255), (0, 255, 255), (255, 255, 255)


def _caption(img: np.ndarray, lines: list[str]) -> np.ndarray:
    cv2 = _cv2()
    y = 22
    for line in lines:
        cv2.putText(img, line, (8, y), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (0, 0, 0), 4)
        cv2.putText(img, line, (8, y), cv2.FONT_HERSHEY_SIMPLEX, 0.55, _WHITE, 1)
        y += 22
    return img


def _box(img: np.ndarray, rect, colour) -> None:
    if rect is not None:
        _cv2().rectangle(img, (rect[0], rect[1]), (rect[2] - 1, rect[3] - 1), colour, 2)


def _side_by_side(before: np.ndarray, after: np.ndarray) -> np.ndarray:
    return np.ascontiguousarray(np.hstack([before, after]))


@dataclass
class _Verdict:
    """What one check concluded, before it is counted and (maybe) saved."""

    seen: object
    agree: bool | None
    detail: str
    memory: str = ""  # "memory says <this>"
    screen: str = ""  # "screen shows <this>"
    picture: object = None  # () -> annotated BGR image, for a disagreement


def _unknown(detail: str) -> _Verdict:
    return _Verdict(None, None, detail)


def _as(convert, value):
    """`value` through `convert` for the record, or as it came if it will not go."""
    try:
        return convert(value)
    except Exception:
        return value


class VisionChecker:
    """Cross-checks memory-derived facts against the screen and keeps score.

    grab() returns the current screen as uint8 (720, 1280, 4) BGRX or
    (720, 1280, 3) BGR. Disagreement frames go to `out_dir` (created on the
    first one) as ``disagree-NNNN-<fact>.png``. ``seconds`` is the time spent
    inside checks, by `clock`.
    """

    def __init__(self, grab, out_dir, log=print, px_per_tile=48.13, clock=time.time):
        self.grab = grab
        self.out_dir = Path(out_dir)
        self.log = log
        self.px_per_tile = float(px_per_tile)
        self.clock = clock
        self.seconds = 0.0
        self._counts = {f: {"agreements": 0, "disagreements": 0, "unknown": 0} for f in FACTS}
        self._frames: list[str] = []
        self._saved = 0

    def frame(self) -> np.ndarray:
        """The current screen, normalised to BGR."""
        return to_bgr(self.grab())

    # -- bookkeeping ---------------------------------------------------------

    def _save(self, fact: str, picture) -> str | None:
        if picture is None:
            return None
        image = picture()
        self.out_dir.mkdir(parents=True, exist_ok=True)
        number = self._saved + 1
        # never over a frame that is already there (an earlier run, another checker)
        while any(self.out_dir.glob(f"disagree-{number:04d}-*.png")):
            number += 1
        path = self.out_dir / f"disagree-{number:04d}-{fact}.png"
        if not _cv2().imwrite(str(path), image):
            raise OSError(f"could not write {path}")
        self._saved = number
        self._frames.append(str(path))
        return str(path)

    def _run(self, fact: str, believed, work) -> Check:
        """Run one check; count it; save and log a disagreement. Never raises.

        Every step that runs code from outside - the check, the frame write,
        the logger, the clock - is fenced on its own, so one of them failing
        cannot lose the count or the result of the others.
        """
        started = self._now()
        try:
            verdict = work()
        except Exception as exc:  # a broken check is an unknown, not a crash
            verdict = _unknown(f"check failed: {type(exc).__name__}: {exc}")
        agree = None if verdict.agree is None else bool(verdict.agree)
        detail, frame_path = verdict.detail, None
        if agree is False:
            try:
                frame_path = self._save(fact, verdict.picture)
            except Exception as exc:
                detail += f" (frame not saved: {type(exc).__name__}: {exc})"
        key = {True: "agreements", False: "disagreements", None: "unknown"}[agree]
        self._counts[fact][key] += 1
        if agree is False:
            self._say(
                f"[vision] DISAGREE {fact}: memory says {verdict.memory}, "
                f"screen shows {verdict.screen} (frame {frame_path})"
            )
        ended = self._now()
        if started is not None and ended is not None:
            self.seconds += ended - started
        return Check(fact, believed, verdict.seen, agree, detail, frame_path)

    def _now(self) -> float | None:
        try:
            return float(self.clock())
        except Exception:  # a broken clock only costs the timing
            return None

    def _say(self, line: str) -> None:
        with contextlib.suppress(Exception):  # a broken logger must not break the run
            self.log(line)

    # -- the checks ----------------------------------------------------------

    def check_gui(self, believed: str, frame=None) -> Check:
        """Is a GUI window over the world, as the bot believes?

        `believed` is the bot's GUI state: "world", "window", "menu" or
        "tech". Vision only separates "world" from "a window is up" (by the
        area and shape of frame-grey panel pixels, never the driver's probe
        pixels), so agreement is ``(believed == "world") == (no window seen)``.
        """

        def work() -> _Verdict:
            if believed not in GUI_BELIEFS:
                return _unknown(f"not a GUI state: {believed!r}")
            bgr = to_bgr(frame) if frame is not None else self.frame()
            view = find_window(bgr)
            if view.state == "unknown":
                return _Verdict("unknown", None, view.why)

            def picture() -> np.ndarray:
                img = bgr.copy()
                _box(img, GUI_AREA, _YELLOW)
                _box(img, view.box, _RED)
                return _caption(img, [f"gui: memory {believed}, screen {view.state}", view.why])

            agree = (believed == "world") == (view.state == "world")
            shows = "the world view, no window" if view.state == "world" else "a window"
            return _Verdict(view.state, agree, view.why, repr(believed), shows, picture)

        return self._run("gui", believed, work)

    def check_entity(
        self,
        before,
        after,
        screen_xy,
        size_tiles,
        believed_present: bool,
        name: str = "",
        action: str = "place",
    ) -> Check:
        """After a placement or a removal: did the footprint change on screen?

        `before` and `after` are world-view frames from before and after the
        action, taken from the same spot. Neither may have a held item's ghost
        or the selection of another entity over the footprint: a ghost reads
        as the entity (measured: 78 % of the footprint), so clear the hand
        before `after`, and take `before` with the pointer elsewhere. The
        footprint is the rectangle centred on `screen_xy`, `size_tiles` (one
        number or (w, h)) times px_per_tile. `believed_present` is whether
        memory holds the entity there afterwards.

        `action` says what a change means. "place": a changed footprint is the
        entity appearing. "remove": a changed footprint is it disappearing.
        ``Check.seen`` is the presence vision infers (True/False), or None when
        vision cannot tell: the footprint neither clearly changed nor clearly
        stayed the same, the surroundings changed as well, a window or the
        HUD or the parked pointer's tooltip is over the spot, or - for "no
        change" only - the scene is too dark (night) for that to mean anything.
        """

        def work() -> _Verdict:
            if action not in ("place", "remove"):
                return _unknown(f"not an action: {action!r}")
            label = str(name) if name else "entity"
            first, second = to_bgr(before), to_bgr(after)
            view = footprint_change(first, second, screen_xy, size_tiles, self.px_per_tile)
            if view.state == "unknown":
                return _unknown(view.why)
            # A window drawn over the spot in both frames changes nothing either.
            for which, img in (("before", first), ("after", second)):
                gui = find_window(img)
                if gui.state != "world":
                    return _unknown(f"the {which} frame is not a clear world view: {gui.why}")
            changed = view.state == "changed"
            present = changed if action == "place" else not changed
            agree = present == bool(believed_present)
            where = f"at ({screen_xy[0]:.0f}, {screen_xy[1]:.0f})"

            def picture() -> np.ndarray:
                first_img, second_img = first.copy(), second.copy()
                for img in (first_img, second_img):
                    _box(img, view.ring, _YELLOW)
                    _box(img, view.rect, _RED)
                said = "present" if believed_present else "absent"
                lines = [f"{label} after {action}: memory {said}, screen {view.state}", view.why]
                return _caption(_side_by_side(first_img, second_img), lines)

            memory = f"{label} {'present' if believed_present else 'absent'} {where}"
            screen = f"the footprint {view.state} after the {action}"
            return _Verdict(present, agree, view.why, memory, screen, picture)

        return self._run("entity", _as(bool, believed_present), work)

    def check_pose(self, before, after, moved_tiles: tuple[float, float]) -> Check:
        """Did the terrain scroll by what the memory pose says the character moved?

        `moved_tiles` is the memory pose delta (dx, dy) between the two
        frames. The terrain scrolls the other way, by px_per_tile per tile.
        Only moves whose frames still overlap can be checked: up to about 8
        tiles east-west and 4 north-south. Larger ones, frames with a window
        up, and estimates that do not overlay cleanly are unknown.
        ``Check.seen`` is the move vision measured, in tiles.
        """

        def work() -> _Verdict:
            first, second = to_bgr(before), to_bgr(after)
            mx, my = float(moved_tiles[0]), float(moved_tiles[1])
            ppt = self.px_per_tile
            want = (-mx * ppt, -my * ppt)  # the scroll memory implies
            if first.shape != second.shape or first.shape[:2] != FRAME_SHAPE:
                return _unknown(f"need two 1280x720 frames, got {first.shape} and {second.shape}")
            x0, y0, x1, y1 = POSE_AREA
            reach = (POSE_MAX_FRACTION * (x1 - x0), POSE_MAX_FRACTION * (y1 - y0))
            if abs(want[0]) > reach[0] or abs(want[1]) > reach[1]:
                return _unknown(
                    f"a move of ({mx:+.2f}, {my:+.2f}) tiles leaves too little overlap "
                    f"(limit {reach[0] / ppt:.1f} x {reach[1] / ppt:.1f} tiles)"
                )
            for which, img in (("before", first), ("after", second)):
                view = find_window(img)
                if view.state != "world":
                    return _unknown(f"the {which} frame is not a clear world view: {view.why}")
            scroll = measure_scroll(first, second)
            numbers = (
                f"scroll ({scroll.dx:+.1f}, {scroll.dy:+.1f}) px, peak {scroll.response:.2f}, "
                f"overlay match {'none' if scroll.match is None else f'{scroll.match:.2f}'}"
            )
            if (
                scroll.response < POSE_MIN_RESPONSE
                or scroll.match is None
                or scroll.match < POSE_MIN_MATCH
                or abs(scroll.dx) > reach[0]
                or abs(scroll.dy) > reach[1]
            ):
                return _unknown(f"no trustworthy scroll estimate: {numbers}")
            seen = (round(-scroll.dx / ppt, 2), round(-scroll.dy / ppt, 2))
            error = math.hypot(scroll.dx - want[0], scroll.dy - want[1])
            tolerance = POSE_TOL_TILES * ppt + POSE_TOL_REL * math.hypot(*want)
            detail = (
                f"{numbers}; memory implies ({want[0]:+.1f}, {want[1]:+.1f}) px; "
                f"error {error / ppt:.2f} tiles, tolerance {tolerance / ppt:.2f}"
            )
            if error <= tolerance:
                return _Verdict(seen, True, detail)
            if error < POSE_DISAGREE * tolerance:
                return _Verdict(seen, None, f"borderline: {detail}")
            theirs = overlay_match(_pose_patch(first), _pose_patch(second), *want)
            if theirs is not None and scroll.match - theirs < POSE_MATCH_MARGIN:
                why = f"the frames overlay as well at memory's shift ({theirs:.2f})"
                return _Verdict(seen, None, f"{why}: {detail}")

            def picture() -> np.ndarray:
                cv2 = _cv2()
                first_img, second_img = first.copy(), second.copy()
                for img in (first_img, second_img):
                    _box(img, POSE_AREA, _YELLOW)
                centre = (FRAME_SHAPE[1] // 2, FRAME_SHAPE[0] // 2)
                for shift, colour in ((want, _YELLOW), ((scroll.dx, scroll.dy), _RED)):
                    tip = (round(centre[0] + shift[0]), round(centre[1] + shift[1]))
                    cv2.arrowedLine(second_img, centre, tip, colour, 2)
                lines = [
                    f"pose: memory moved ({mx:+.2f}, {my:+.2f}) tiles (yellow scroll), "
                    f"screen ({seen[0]:+.2f}, {seen[1]:+.2f}) (red scroll)",
                    detail,
                ]
                return _caption(_side_by_side(first_img, second_img), lines)

            memory = f"the character moved ({mx:+.2f}, {my:+.2f}) tiles"
            screen = f"the terrain scrolled as for ({seen[0]:+.2f}, {seen[1]:+.2f}) tiles"
            return _Verdict(seen, False, detail, memory, screen, picture)

        return self._run("pose", _as(tuple, moved_tiles), work)

    def check_inventory_slots(self, occupied: set[int], slots: int = 80, frame=None) -> Check:
        """With the character screen open: do the slots memory fills show an icon?

        Occupancy only. Stack counts are NOT read - there is no OCR here - so a
        wrong count in a slot that does hold something passes this check.

        Only the rows on screen are compared: the first 8 rows of 10 (slots
        0..79); `occupied` indices beyond them, or beyond `slots`, are left
        out. The grid must be where the 80-slot character screen draws it
        (each slot's bevel is looked for first) and no tooltip may lie over
        it, else the answer is unknown. The pointer should be parked off the
        grid: a hovered slot is highlighted, reads as neither empty nor an
        icon, and makes the answer unknown unless another slot clearly
        disagrees. A stack on the cursor leaves a hand marker in its slot,
        which reads as filled. ``Check.believed`` and ``Check.seen`` are the
        sorted slot indices memory and vision hold as filled.
        """
        try:
            visible = max(0, min(int(slots), INV_ROWS * INV_COLUMNS))
            believed = sorted(int(i) for i in set(occupied) if 0 <= i < visible)
        except Exception as exc:  # not a set of slot numbers: still an answer, not a crash
            failed = _unknown(f"check failed: {type(exc).__name__}: {exc}")
            return self._run("inventory", occupied, lambda: failed)

        def work() -> _Verdict:
            bgr = to_bgr(frame) if frame is not None else self.frame()
            view = read_slots(bgr, visible)
            if not view.ok:
                return _unknown(view.why)
            want = set(believed)
            missing = sorted(want & view.empty)  # memory: a stack; screen: an empty slot
            extra = sorted(view.filled - want)  # screen: an icon; memory: nothing
            seen = sorted(view.filled)
            detail = (
                f"{len(view.filled)} filled, {len(view.empty)} empty, {len(view.unsure)} unsure "
                f"of {visible} slots; memory fills {len(want)}"
            )
            if not missing and not extra:
                if view.unsure:
                    return _Verdict(seen, None, f"{detail}; cannot read {sorted(view.unsure)}")
                return _Verdict(seen, True, detail)

            def picture() -> np.ndarray:
                img = bgr.copy()
                for i in missing + extra:
                    _box(img, slot_rect(i), _RED)
                for i in sorted(view.unsure):
                    _box(img, slot_rect(i), _YELLOW)
                lines = [f"inventory: memory-only slots {missing}, screen-only slots {extra}"]
                return _caption(img, lines)

            detail += f"; memory-only slots {missing}, screen-only slots {extra}"
            memory = f"stacks in slots {believed}"
            screen = f"icons in slots {seen}"
            return _Verdict(seen, False, detail, memory, screen, picture)

        return self._run("inventory", believed, work)

    # -- the run report ------------------------------------------------------

    def summary(self) -> dict:
        totals = {
            key: sum(counts[key] for counts in self._counts.values())
            for key in ("agreements", "disagreements", "unknown")
        }
        return {
            "enabled": True,
            **totals,
            "by_fact": {fact: dict(counts) for fact, counts in self._counts.items()},
            "disagreement_frames": list(self._frames),
        }


class NullChecker:
    """The same interface with vision off: checks nothing, counts nothing."""

    def __init__(self, reason: str = "vision check is off"):
        self.reason = reason
        self.seconds = 0.0

    def _skip(self, fact: str, believed) -> Check:
        return Check(fact, believed, None, None, self.reason)

    def frame(self):
        return None

    def check_gui(self, believed: str, frame=None) -> Check:
        return self._skip("gui", believed)

    def check_entity(
        self,
        before,
        after,
        screen_xy,
        size_tiles,
        believed_present: bool,
        name: str = "",
        action: str = "place",
    ) -> Check:
        return self._skip("entity", _as(bool, believed_present))

    def check_pose(self, before, after, moved_tiles: tuple[float, float]) -> Check:
        return self._skip("pose", _as(tuple, moved_tiles))

    def check_inventory_slots(self, occupied: set[int], slots: int = 80, frame=None) -> Check:
        return self._skip("inventory", _as(sorted, occupied))

    def summary(self) -> dict:
        return {"enabled": False, "reason": self.reason}


def make_checker(enabled: bool, grab, out_dir, log=print, **options):
    """A VisionChecker when the mode is on and cv2 imports, else a NullChecker.

    `options` go to VisionChecker (px_per_tile, clock).
    """
    if not enabled:
        return NullChecker("vision check is off")
    error = _cv2_error()
    if error is not None:
        return NullChecker(f"OpenCV (cv2) is not importable: {error}")
    return VisionChecker(grab, out_dir, log=log, **options)
