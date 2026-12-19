"""Electric power: which pole groups are connected to the generators, and the fewest poles
that join the ones that matter.

The compiled plan places its poles in clusters (the plant, the assembler cell, the drills on a
patch, the furnace column) and relies on a pole chain between them that it never lays (its
``layout_gaps`` say "power"). Read from the server's memory at m5-2211: 58 poles in 12 groups,
5 of them wired to the steam engines, so 25 drills and 50 inserters had no power and the step
waited on plates that could not come. This module is the pure part of the executor's repair
(live/netexec.py ``power_repair``): from pole positions, generator and consumer boxes and an
obstacle test it returns where to put extra poles. No game, no memory, no I/O.

Electricity rules used (prototype data, game-data.json ``poles`` and the data dump):

- two poles are wired when their distance is at most the wire reach (small pole 7.5 tiles);
- a pole supplies every entity whose box touches the square of ``2 * supply_area`` around it
  (small pole: 5 x 5 tiles, i.e. 2.5 either way);
- a generator joins a network the same way: its box touches a pole's supply square.
"""

from __future__ import annotations

import math
from collections import deque
from collections.abc import Callable, Iterable
from dataclasses import dataclass, field

Box = tuple[float, float, float, float]  # x0, y0, x1, y1
Point = tuple[float, float]

#: Poles are placed on tile centres; keep a hair inside the wire reach for fixed-point error.
REACH_MARGIN = 0.05


def boxes_touch(a: Box, b: Box) -> bool:
    """True when the open interiors of two boxes overlap (edges that only touch do not)."""
    return a[0] < b[2] and b[0] < a[2] and a[1] < b[3] and b[1] < a[3]


def supply_box(p: Point, supply: float) -> Box:
    return (p[0] - supply, p[1] - supply, p[0] + supply, p[1] + supply)


def wire_groups(poles: list[Point], reach: float) -> list[list[int]]:
    """Indices of `poles` grouped into the wired components (distance <= reach)."""
    parent = list(range(len(poles)))

    def find(i: int) -> int:
        while parent[i] != i:
            parent[i] = parent[parent[i]]
            i = parent[i]
        return i

    for i, a in enumerate(poles):
        for j in range(i + 1, len(poles)):
            b = poles[j]
            near = abs(a[0] - b[0]) <= reach and abs(a[1] - b[1]) <= reach
            if near and math.hypot(a[0] - b[0], a[1] - b[1]) <= reach:
                parent[find(i)] = find(j)
    comps: dict[int, list[int]] = {}
    for i in range(len(poles)):
        comps.setdefault(find(i), []).append(i)
    return sorted(comps.values(), key=lambda g: g[0])


def covered(poles: Iterable[Point], boxes: Iterable[Box], supply: float) -> list[bool]:
    """For each box: does the supply square of any of `poles` touch it?"""
    squares = [supply_box(p, supply) for p in poles]
    return [any(boxes_touch(s, b) for s in squares) for b in boxes]


def cover_poles(
    poles: list[Point],
    consumers: list[Box],
    supply: float,
    blocked: Callable[[int, int], bool],
    near: Point,
    max_poles: int,
) -> tuple[list[Point], int]:
    """Poles that bring every consumer no pole supplies under some pole's square.

    Greedy set cover: each round takes the free tile whose supply square touches the most
    still-uncovered consumers (ties: the tile nearest `near`, to keep the chains short). Returns
    the new poles and how many consumers stay uncovered (no free tile, or out of poles)."""
    uncovered = [
        b for b, ok in zip(consumers, covered(poles, consumers, supply), strict=True) if not ok
    ]
    taken = {(math.floor(p[0]), math.floor(p[1])) for p in poles}
    chosen: list[Point] = []
    while uncovered and len(chosen) < max_poles:
        tally: dict[tuple[int, int], int] = {}
        for b in uncovered:
            for tx in range(math.floor(b[0] - supply), math.ceil(b[2] + supply)):
                for ty in range(math.floor(b[1] - supply), math.ceil(b[3] + supply)):
                    t = (tx, ty)
                    if t in tally or t in taken or blocked(tx, ty):
                        continue
                    sq = supply_box((tx + 0.5, ty + 0.5), supply)
                    tally[t] = sum(1 for u in uncovered if boxes_touch(sq, u))
        if not tally:
            break
        best = max(
            tally,
            key=lambda t: (
                tally[t],
                -math.hypot(t[0] + 0.5 - near[0], t[1] + 0.5 - near[1]),
            ),
        )
        if tally[best] == 0:
            break
        pole = (best[0] + 0.5, best[1] + 0.5)
        chosen.append(pole)
        taken.add(best)
        sq = supply_box(pole, supply)
        uncovered = [u for u in uncovered if not boxes_touch(sq, u)]
    return chosen, len(uncovered)


@dataclass
class BridgePlan:
    """What to build: `new_poles` in placement order, and what is wrong that it cannot fix."""

    new_poles: list[Point] = field(default_factory=list)
    groups_before: int = 0
    groups_after: int = 0
    #: wired groups touching a generator (the powered network), and consumer-bearing groups
    #: that were not wired to it before and are after the plan.
    joined: int = 0
    #: consumer-bearing groups the plan could not join (no route, or out of poles), each as
    #: ``(nearest pole, how many consumers it serves, reason)``.
    unjoined: list[tuple[Point, int, str]] = field(default_factory=list)
    #: consumers no pole's supply square touches at all (a pole is missing there, not a wire).
    uncovered_consumers: int = 0
    #: of `new_poles`, the first `cover_poles` stand beside consumers nothing supplied; the
    #: rest are wire chains. `uncovered_left` consumers still have no pole in reach after it.
    cover_poles: int = 0
    uncovered_left: int = 0
    reason: str = ""

    @property
    def ok(self) -> bool:
        return not self.unjoined and not self.reason


def tile_centre(x: float, y: float) -> Point:
    return (math.floor(x) + 0.5, math.floor(y) + 0.5)


def _neighbour_offsets(reach: float) -> list[tuple[int, int]]:
    r = int(reach)
    return sorted(
        ((dx, dy) for dx in range(-r, r + 1) for dy in range(-r, r + 1) if (dx or dy)),
        key=lambda d: -(d[0] ** 2 + d[1] ** 2),
    )


def route(
    start: Point,
    goals: list[Point],
    reach: float,
    blocked: Callable[[int, int], bool],
    max_poles: int,
    margin: int = 10,
) -> list[Point] | None:
    """The fewest new poles on free tiles that wire `start` to any pole in `goals`.

    A breadth-first search over tile centres where a step is at most `reach` long: each step
    is one pole. Returns the new poles in order from `start` (none when `start` already
    reaches a goal), or None when no chain of at most `max_poles` exists."""
    if not goals:
        return None
    reach = reach - REACH_MARGIN
    if any(math.hypot(start[0] - g[0], start[1] - g[1]) <= reach for g in goals):
        return []
    xs = [start[0]] + [g[0] for g in goals]
    ys = [start[1]] + [g[1] for g in goals]
    lo_x, hi_x = math.floor(min(xs)) - margin, math.floor(max(xs)) + margin
    lo_y, hi_y = math.floor(min(ys)) - margin, math.floor(max(ys)) + margin
    goal_tiles = goals
    offsets = _neighbour_offsets(reach)
    prev: dict[tuple[int, int], tuple[int, int] | None] = {}
    s_tile = (math.floor(start[0]), math.floor(start[1]))
    # layer 0 is the start pole itself (an existing pole, not a new one)
    frontier = deque([(s_tile, start)])
    seen = {s_tile}
    prev[s_tile] = None
    depth = 0
    while frontier and depth <= max_poles:
        nxt: deque = deque()
        for tile, centre in frontier:
            for dx, dy in offsets:
                t = (tile[0] + dx, tile[1] + dy)
                if t in seen or not (lo_x <= t[0] <= hi_x and lo_y <= t[1] <= hi_y):
                    continue
                c = (t[0] + 0.5, t[1] + 0.5)
                if math.hypot(c[0] - centre[0], c[1] - centre[1]) > reach:
                    continue
                if blocked(t[0], t[1]):
                    continue
                seen.add(t)
                prev[t] = tile
                if any(math.hypot(c[0] - g[0], c[1] - g[1]) <= reach for g in goal_tiles):
                    chain = []
                    cur: tuple[int, int] | None = t
                    while cur is not None and cur != s_tile:
                        chain.append((cur[0] + 0.5, cur[1] + 0.5))
                        cur = prev[cur]
                    chain.reverse()
                    return chain if len(chain) <= max_poles else None
                nxt.append((t, c))
        frontier = nxt
        depth += 1
    return None


def plan_bridges(
    poles: list[Point],
    sources: list[Box],
    consumers: list[Box],
    reach: float,
    supply: float,
    blocked: Callable[[int, int], bool],
    max_poles: int,
) -> BridgePlan:
    """The poles to add so every consumer-bearing group is wired to the generators.

    Greedy over groups (Prim): repeatedly take the unjoined group nearest to the joined
    network, lay the shortest chain between the two nearest poles (`route`), and count the new
    poles as part of the network. `blocked(tx, ty)` says a tile cannot hold a pole. Groups with
    no consumer in their supply squares are not worth joining and are left alone."""
    plan = BridgePlan(groups_before=len(wire_groups(poles, reach)))
    groups = wire_groups(poles, reach)
    source_hit = [
        any(boxes_touch(supply_box(poles[i], supply), s) for s in sources)
        for i in range(len(poles))
    ]
    powered = [g for g in groups if any(source_hit[i] for i in g)]
    if not powered:
        plan.reason = "no pole's supply area touches a generator: nothing to wire to"
        plan.groups_after = plan.groups_before
        return plan
    joined: list[Point] = [poles[i] for g in powered for i in g]
    pending = []
    for g in groups:
        if g in powered:
            continue
        pts = [poles[i] for i in g]
        serves = sum(covered(pts, consumers, supply))
        if serves:
            pending.append((pts, serves))
    plan.uncovered_consumers = sum(1 for c in covered(poles, consumers, supply) if not c)
    all_poles = list(poles)
    budget = max_poles
    # consumers no pole reaches: poles beside them first, then the chains join those groups too
    if plan.uncovered_consumers:
        cx = sum(p[0] for p in joined) / len(joined)
        cy = sum(p[1] for p in joined) / len(joined)
        extra, left = cover_poles(poles, consumers, supply, blocked, (cx, cy), budget)
        plan.new_poles.extend(extra)
        plan.cover_poles = len(extra)
        plan.uncovered_left = left
        all_poles.extend(extra)
        budget -= len(extra)
        groups = wire_groups(all_poles, reach)
        pending = []
        for g in groups:
            pts = [all_poles[i] for i in g]
            if all(any(math.hypot(p[0] - q[0], p[1] - q[1]) < 1e-9 for q in joined) for p in pts):
                continue
            serves = sum(covered(pts, consumers, supply))
            if serves:
                pending.append((pts, serves))
    while pending:
        best = None
        for idx, (pts, _serves) in enumerate(pending):
            for a in joined:
                for b in pts:
                    d = math.hypot(a[0] - b[0], a[1] - b[1])
                    if best is None or d < best[0]:
                        best = (d, idx, a, b)
        _d, idx, a, b = best
        pts, serves = pending.pop(idx)
        # blocked tiles also include poles already there (a tile holds one pole)
        taken = {(math.floor(p[0]), math.floor(p[1])) for p in all_poles}

        def unavailable(tx: int, ty: int, taken=taken) -> bool:
            return (tx, ty) in taken or blocked(tx, ty)

        chain = route(a, pts, reach, unavailable, budget)
        if chain is None:
            plan.unjoined.append(
                (b, serves, f"no chain of at most {budget} poles from {a} (or out of poles)")
            )
            continue
        plan.new_poles.extend(chain)
        all_poles.extend(chain)
        budget -= len(chain)
        joined.extend(chain)
        joined.extend(pts)
        plan.joined += 1
        # a chain may wire other pending groups on the way: they are joined for free
        still = []
        for gp, gs in pending:
            if any(math.hypot(p[0] - q[0], p[1] - q[1]) <= reach for p in gp for q in chain):
                joined.extend(gp)
                plan.joined += 1
            else:
                still.append((gp, gs))
        pending = still
    plan.groups_after = len(wire_groups(all_poles, reach))
    return plan


#: Entity classes that never stop a pole being built (ore under it, fish in water, the player).
NO_COLLISION = frozenset({"ResourceEntity", "Fish", "Character", "ItemOnGround", "Corpse"})
#: Half-sides of a collision box by engine class where the game data has no building footprint:
#: a tree is 0.8 wide (the oracle map), a rock about 2, a cliff 4.
NATURAL_HALF = {"Tree": 0.4, "SimpleEntity": 1.0, "Cliff": 2.0}
POLE_HALF = 0.15  # a small pole's collision box is 0.3 wide


def blocked_tiles(entities, size_of, water=frozenset()) -> set[tuple[int, int]]:
    """Tiles a small pole cannot stand on: where its 0.3-wide box would touch an entity's
    collision box (`size_of(name) -> (w, h)` for buildings, class guesses for natural things)
    or where there is water.

    Conservative on purpose: a building counts as its whole footprint. A tile is *blocked* when
    the pole's box at its centre overlaps one of these boxes."""
    blocked: set[tuple[int, int]] = set(water)
    for e in entities:
        if e.cls in NO_COLLISION or e.name.startswith("crash-site"):
            continue
        size = size_of(e.name) if size_of is not None else None
        if size:
            w, h = size
            if e.direction in (4, 12):
                w, h = h, w
            hw, hh = w / 2.0, h / 2.0
        else:
            hw = hh = NATURAL_HALF.get(e.cls, 0.5)
        x0, x1 = e.x - hw - POLE_HALF, e.x + hw + POLE_HALF
        y0, y1 = e.y - hh - POLE_HALF, e.y + hh + POLE_HALF
        for tx in range(math.floor(x0), math.ceil(x1)):
            for ty in range(math.floor(y0), math.ceil(y1)):
                if x0 < tx + 0.5 < x1 and y0 < ty + 0.5 < y1:
                    blocked.add((tx, ty))
    return blocked


def building_size(gd):
    """`name -> (w, h)` for things the player builds; None for everything else.

    The game data answers (1, 1) for a tree and a rock too, which made every tree block a whole
    tile and a thicket a wall (live, m5-0856: the free cell nearest the target was 1.7 away,
    past the step's 1.5). Natural things fall back to livenav's per-class guess (a tree is
    0.4 wide, a rock 2)."""

    def size_of(name: str):
        info = gd.entities.get(name)
        return gd.entity_size(name) if info is not None and info.item else None

    return size_of
