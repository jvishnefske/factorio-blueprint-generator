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


#: Collision boxes of the crash-site wreckage, (x0, y0, x1, y1) about the
#: entity position, from base/prototypes/entity/crash-site.lua (2.0.77). They
#: are not buildings, so the game data has no footprint for them, and the
#: one-tile class guess let a path clip a 2x2 wreck: live (2026-12-12) a walk
#: slid along "wreck-medium-2" for five minutes. The boxes are off-centre,
#: which is why they are kept whole instead of as half-extents.
WRECK_BOXES = {
    "crash-site-spaceship": (-8.7, -3.3, 6.9, 4.5),
    "crash-site-spaceship-wreck-big-1": (-0.9, -0.1, 1.4, 1.2),
    "crash-site-spaceship-wreck-big-2": (-1.6, -1.6, 1.3, 1.3),
    "crash-site-spaceship-wreck-medium-1": (-1.2, -1.0, 1.2, 0.7),
    "crash-site-spaceship-wreck-medium-2": (-1.1, -0.6, 1.0, 1.0),
    "crash-site-spaceship-wreck-medium-3": (-0.8, -1.4, 0.7, 1.4),
    "crash-site-spaceship-wreck-small-1": (-1.0, -1.0, 0.8, 0.8),
    "crash-site-spaceship-wreck-small-2": (-0.7, 0.0, 0.7, 0.8),
    "crash-site-spaceship-wreck-small-3": (-0.7, -0.8, 1.2, 0.6),
    "crash-site-spaceship-wreck-small-4": (-0.9, -0.8, 1.1, 0.6),
    "crash-site-spaceship-wreck-small-5": (-0.8, -0.6, 0.9, 0.2),
    "crash-site-spaceship-wreck-small-6": (-0.4, -0.2, 1.5, 0.8),
}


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


def collision_box(ent, size_of=None) -> tuple[float, float, float, float]:
    """The box an entity blocks, (x0, y0, x1, y1) in map coordinates.

    A building turned a quarter (direction 4 or 12) has its sides swapped: a
    steam engine lying east-west is 5x3, not the 3x5 the game data lists.
    """
    box = WRECK_BOXES.get(ent.name)
    if box is not None:
        return (ent.x + box[0], ent.y + box[1], ent.x + box[2], ent.y + box[3])
    hw, hh = half_extent(ent.name, ent.cls, size_of)
    if getattr(ent, "direction", None) in (4, 12):
        hw, hh = hh, hw
    return (ent.x - hw, ent.y - hh, ent.x + hw, ent.y + hh)


def blocked_from_entities(entities, collides, size_of=None) -> set[tuple[int, int]]:
    """Blocked cells from decoded entities.

    `entities` yields objects with ``name``, ``cls``, ``x``, ``y`` (and
    ``direction`` where the class stores one); `collides(entity) -> bool` is
    the collision-mask test.
    """
    blocked: set[tuple[int, int]] = set()
    for ent in entities:
        if ent.cls == "Character" or not collides(ent):
            continue
        x0, y0, x1, y1 = collision_box(ent, size_of)
        blocked |= box_cells((x0 + x1) / 2.0, (y0 + y1) / 2.0, (x1 - x0) / 2.0, (y1 - y0) / 2.0)
    return blocked


#: What carries a character that stops on it: walked across, never a goal.
MOVING_BELTS = ("transport-belt", "underground-belt", "splitter", "loader")


def belt_cells(entities, size_of=None) -> set[tuple[int, int]]:
    """Cells of the belts, splitters and loaders among `entities`."""
    out: set[tuple[int, int]] = set()
    for ent in entities:
        if not ent.name.endswith(MOVING_BELTS):
            continue
        x0, y0, x1, y1 = collision_box(ent, size_of)
        out |= box_cells((x0 + x1) / 2.0, (y0 + y1) / 2.0, (x1 - x0) / 2.0, (y1 - y0) / 2.0)
    return out


def blocked_from_tiles(mask_rows, x0: int, y0: int) -> set[tuple[int, int]]:
    """Blocked cells from a (h, w) boolean window whose origin is (x0, y0)."""
    out: set[tuple[int, int]] = set()
    for j, row in enumerate(mask_rows):
        for i, hit in enumerate(row):
            if hit:
                out.add((x0 + i, y0 + j))
    return out


CELL_MARGIN = 0.3  # how far inside a free cell to aim, away from its edges


def clamp_into(point: tuple[float, float], cell: tuple[int, int]) -> tuple[float, float]:
    """The spot inside `cell` (with a margin) that is closest to `point`."""
    return (
        min(max(point[0], cell[0] + CELL_MARGIN), cell[0] + 1 - CELL_MARGIN),
        min(max(point[1], cell[1] + CELL_MARGIN), cell[1] + 1 - CELL_MARGIN),
    )


def _is_enclosed_pocket(
    start: tuple[int, int],
    target: tuple[int, int],
    blocked: set[tuple[int, int]],
    cap: int = 256,
) -> tuple[bool, set[tuple[int, int]]]:
    """Bounded 4-connected BFS from `start`.

    Returns ``(False, seen)`` if `target` is reached or `seen` hits `cap` (open space),
    or ``(True, seen)`` if the whole connected component is smaller than `cap` and does
    not contain `target` (an enclosed pocket such as seed 555555's 2-cell tree ring).
    """
    from collections import deque

    seen = {start}
    q = deque([start])
    while q and len(seen) < cap:
        cx, cy = q.popleft()
        if (cx, cy) == target:
            return False, seen
        for dx, dy in ((1, 0), (-1, 0), (0, 1), (0, -1)):
            nb = (cx + dx, cy + dy)
            if nb not in seen and nb not in blocked:
                seen.add(nb)
                q.append(nb)
    return len(seen) < cap and target not in seen, seen


def nearest_free(
    point: tuple[float, float],
    blocked: set[tuple[int, int]],
    radius: int = 6,
    *,
    reachable_from: tuple[int, int] | None = None,
) -> tuple[float, float] | None:
    """Where to stand instead of `point` when its cell is blocked.

    The free cell is chosen by how close one can actually get to `point`
    inside it, not by cell index: the first version picked a cell whose
    center was 1.52 tiles from a target with a 1.5 tolerance while the cell
    on the other side offered 0.4.

    When `reachable_from` is given, enclosed pockets that A* cannot reach
    (seed 555555 m1-0011: a 2-cell tree pocket 1.21 tiles from the target
    while an open cell 1.39 away was reachable) are skipped.
    """
    cell = (math.floor(point[0]), math.floor(point[1]))
    if cell not in blocked:
        return point
    cands: list[tuple[float, tuple[int, int], tuple[float, float]]] = []
    for dx in range(-radius, radius + 1):
        for dy in range(-radius, radius + 1):
            cand = (cell[0] + dx, cell[1] + dy)
            if cand in blocked:
                continue
            spot = clamp_into(point, cand)
            d = (spot[0] - point[0]) ** 2 + (spot[1] - point[1]) ** 2
            cands.append((d, cand, spot))
    if not cands:
        return None
    cands.sort(key=lambda item: item[0])
    if reachable_from is None:
        return cands[0][2]
    from live.nav import astar

    dead: set[tuple[int, int]] = set()
    open_checked = False
    for _d, cand, spot in cands:
        if cand in dead:
            continue
        enclosed, seen = _is_enclosed_pocket(cand, reachable_from, blocked)
        if enclosed:
            dead |= seen
            continue
        if reachable_from in seen:
            return spot
        if not open_checked:
            open_checked = True
            if astar(reachable_from, cand, blocked, limit=25_000) is not None:
                return spot
    return cands[0][2]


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

    def __init__(self, mover, state, pad: int = 24, size_of=None, log=None, precheck=None):
        self.precheck = precheck  # () -> bool: is the tick counter trustworthy?
        self.mover = mover
        self.state = state
        self.pad = pad
        self.size_of = size_of
        self.log = log or (lambda *a, **k: None)
        self._char_mask: int | None = None
        self.last_report = None
        # Belt cells seen by the last grid(): walkable, but not a place to stop.
        self.belts: set[tuple[int, int]] = set()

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

        entities = list(self.state.entities_near(cx, cy, radius))
        blocked |= blocked_from_entities(entities, collides, self.size_of)
        self.belts = belt_cells(entities, self.size_of)
        return blocked

    def goto(self, x: float, y: float, tol: float = 1.0, attempts: int = 3):
        """Walk to (x, y), re-reading the obstacles before each attempt."""
        report = None
        for attempt in range(1, attempts + 1):
            # The mover holds keys until a tick count is reached. With a dead
            # tick sensor that is thirty seconds of walking in a straight line
            # (seen live: 60 tiles off course), so the counter is checked - and
            # repaired - before every attempt.
            if self.precheck is not None and not self.precheck():
                raise RuntimeError("tick sensor is not counting; refusing a timed walk")
            here = self.mover.pose.read()
            if math.hypot(x - here[0], y - here[1]) <= tol:
                break
            blocked = self.grid(here, (x, y))
            # The character stands in a cell an obstacle's box clips; A*
            # needs its own cell free.
            start_cell = (math.floor(here[0]), math.floor(here[1]))
            blocked.discard(start_cell)
            gx, gy = x, y
            # Not a belt either: one carries the character off its goal (live
            # m5-0890-walk: the stand spot read blocked, the nearest free cell
            # was on a west-running belt, and every attempt ended 2.5 tiles
            # downstream).
            avoid = blocked | (self.belts - {start_cell})
            if (math.floor(x), math.floor(y)) in avoid:
                free = nearest_free((x, y), avoid, reachable_from=start_cell)
                if free is not None:
                    gx, gy = free
                    self.log(f"[nav] ({x:.1f}, {y:.1f}) is blocked; aiming at ({gx:.2f}, {gy:.2f})")
            self.mover.blocked = blocked
            # Aiming at a free cell beside a blocked target: stopping "close enough" to the
            # aim point can still be farther from the target than the step allows (live,
            # m5-0848: aim 1.37 from the target, stopped 0.2 short of it, 1.58 > 1.5).
            gap = math.hypot(gx - x, gy - y)
            aim_tol = min(tol, 0.5) if gap == 0 else max(0.1, min(tol, 0.5, tol - gap))
            report = self.mover.goto(gx, gy, tol=aim_tol)
            self.last_report = report
            here = self.mover.pose.read()
            if math.hypot(x - here[0], y - here[1]) <= tol:
                break
            self.log(
                f"[nav] attempt {attempt}/{attempts}: at ({here[0]:.2f}, {here[1]:.2f}), "
                f"{math.hypot(x - here[0], y - here[1]):.2f} from ({x:.1f}, {y:.1f})"
            )
        return report
