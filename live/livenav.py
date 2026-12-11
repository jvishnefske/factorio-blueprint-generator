"""Walking with an obstacle grid read live from the game's memory.

The tick-exact mover (live/tickmover.py) plans a straight line unless it is
handed a grid of blocked cells, and until now nothing handed it one during a
compiled run: a walk that met a tree found out by falling short. Everything
needed for the grid is already readable, read-only, in milliseconds:

- tiles the character cannot enter (water) from the tile collision table
  (live/walkmem.py ``blocked_window``), ~3 ms for a 300x300 window;
- entities with a collision mask that intersects the character's (trees,
  rocks, cliffs, wrecks, our own buildings) from the entity reader
  (live/state.py), ~50 ms for a 150-tile radius.

The mask test is the game's own rule, so nothing here lists entity names:
ore (a resource entity) and fish do not intersect the character's mask and
never become obstacles; a furnace we placed a minute ago does.

:class:`LiveNav` wraps a mover with the same ``goto(x, y, tol=...)`` shape the
live backend expects, refreshing the grid around each walk.
"""

from __future__ import annotations

import math

# Half-extent in tiles assumed for a colliding entity whose footprint the game
# data does not give us, by engine class. Trees are thin (the character slips
# between two adjacent ones); rocks and cliffs are not.
CLASS_HALF_EXTENT = {
    "Tree": 0.2,
    "SimpleEntity": 1.0,  # rocks: big-rock is ~2x2, huge-rock ~3x3
    "Cliff": 2.0,
}
DEFAULT_HALF_EXTENT = 0.5
EPS = 1e-6


def box_cells(x: float, y: float, half_w: float, half_h: float) -> set[tuple[int, int]]:
    """Grid cells a box centered at (x, y) overlaps (edges touching do not count)."""
    x0 = math.floor(x - half_w + EPS)
    x1 = math.floor(x + half_w - EPS)
    y0 = math.floor(y - half_h + EPS)
    y1 = math.floor(y + half_h - EPS)
    return {(cx, cy) for cx in range(x0, x1 + 1) for cy in range(y0, y1 + 1)}


def half_extent(name: str, cls: str, size_of=None) -> tuple[float, float]:
    """Half the collision footprint of an entity, in tiles.

    `size_of(name) -> (w, h)` is the game-data lookup for buildable entities;
    it may raise KeyError (or return None) for natural ones, which fall back
    to a per-class guess.
    """
    if size_of is not None:
        try:
            size = size_of(name)
        except (KeyError, ValueError):
            size = None
        if size:
            return (size[0] / 2.0, size[1] / 2.0)
    half = CLASS_HALF_EXTENT.get(cls, DEFAULT_HALF_EXTENT)
    return (half, half)


def blocked_from_entities(entities, collides, size_of=None) -> set[tuple[int, int]]:
    """Blocked cells from decoded entities.

    `entities` yields objects with ``name``, ``cls``, ``x``, ``y``;
    `collides(entity) -> bool` is the collision-mask test.
    """
    blocked: set[tuple[int, int]] = set()
    for ent in entities:
        if ent.cls == "Character" or not collides(ent):
            continue
        hw, hh = half_extent(ent.name, ent.cls, size_of)
        blocked |= box_cells(ent.x, ent.y, hw, hh)
    return blocked


def blocked_from_tiles(mask_rows, x0: int, y0: int) -> set[tuple[int, int]]:
    """Blocked cells from a (h, w) boolean window whose origin is (x0, y0)."""
    out: set[tuple[int, int]] = set()
    for j, row in enumerate(mask_rows):
        for i, hit in enumerate(row):
            if hit:
                out.add((x0 + i, y0 + j))
    return out


def nearest_free(
    cell: tuple[int, int], blocked: set[tuple[int, int]], radius: int = 6
) -> tuple[int, int] | None:
    """The unblocked cell closest to `cell` within `radius`, or None."""
    if cell not in blocked:
        return cell
    best, best_d = None, None
    for dx in range(-radius, radius + 1):
        for dy in range(-radius, radius + 1):
            cand = (cell[0] + dx, cell[1] + dy)
            if cand in blocked:
                continue
            d = dx * dx + dy * dy
            if best_d is None or d < best_d:
                best, best_d = cand, d
    return best


def walk_window(
    start: tuple[float, float], goal: tuple[float, float], pad: int
) -> tuple[int, int, int, int]:
    """(x0, y0, w, h) tile window covering both ends of a walk plus `pad`."""
    x0 = math.floor(min(start[0], goal[0])) - pad
    y0 = math.floor(min(start[1], goal[1])) - pad
    x1 = math.floor(max(start[0], goal[0])) + pad
    y1 = math.floor(max(start[1], goal[1])) + pad
    return (x0, y0, x1 - x0 + 1, y1 - y0 + 1)


class LiveNav:
    """A mover that routes around what the game says is in the way."""

    def __init__(self, mover, state, pad: int = 24, size_of=None, log=None):
        self.mover = mover
        self.state = state
        self.pad = pad
        self.size_of = size_of
        self.log = log or (lambda *a, **k: None)
        self._char_mask: int | None = None
        self.last_report = None

    def char_mask(self) -> int:
        """The character's own collision mask, read from its entity once."""
        if self._char_mask is None:
            char = self.state._read_u64(self.state.controller + 0x170)
            self._char_mask = self.state.wm.entity_mask(char)
        return self._char_mask

    def grid(self, start: tuple[float, float], goal: tuple[float, float]) -> set[tuple[int, int]]:
        """Blocked cells in the window around a walk, from live memory."""
        mask = self.char_mask()
        x0, y0, w, h = walk_window(start, goal, self.pad)
        tiles = self.state.wm.blocked_window(mask, x0, y0, w, h)
        blocked = blocked_from_tiles(tiles, x0, y0)
        cx, cy = x0 + w / 2.0, y0 + h / 2.0
        radius = math.hypot(w, h) / 2.0
        wm = self.state.wm

        def collides(ent) -> bool:
            try:
                return bool(wm.entity_mask(ent.ptr) & mask)
            except OSError:
                return False  # the entity went away while we were reading

        blocked |= blocked_from_entities(
            self.state.entities_near(cx, cy, radius), collides, self.size_of
        )
        return blocked

    def goto(self, x: float, y: float, tol: float = 1.0, attempts: int = 3):
        """Walk to (x, y), re-reading the obstacles before each attempt."""
        report = None
        for attempt in range(1, attempts + 1):
            here = self.mover.pose.read()
            if math.hypot(x - here[0], y - here[1]) <= tol:
                break
            blocked = self.grid(here, (x, y))
            # The character stands in a cell an obstacle's box clips; A*
            # needs its own cell free.
            blocked.discard((math.floor(here[0]), math.floor(here[1])))
            gx, gy = x, y
            goal_cell = (math.floor(x), math.floor(y))
            if goal_cell in blocked:
                free = nearest_free(goal_cell, blocked)
                if free is not None:
                    gx, gy = free[0] + 0.5, free[1] + 0.5
                    self.log(f"[nav] ({x:.1f}, {y:.1f}) is blocked; aiming at ({gx}, {gy})")
            self.mover.blocked = blocked
            report = self.mover.goto(gx, gy, tol=min(tol, 0.5))
            self.last_report = report
            here = self.mover.pose.read()
            if math.hypot(x - here[0], y - here[1]) <= tol:
                break
            self.log(
                f"[nav] attempt {attempt}/{attempts}: at ({here[0]:.2f}, {here[1]:.2f}), "
                f"{math.hypot(x - here[0], y - here[1]):.2f} from ({x:.1f}, {y:.1f})"
            )
        return report
