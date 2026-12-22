"""Route a transport belt between two tiles on a factory grid.

A* over 4-connected tiles. A state is (tile, direction we arrived in, whether
we arrived by an underground hop). Costs are integers in tenths of a tile:

- surface step: 10, plus 1 if it turns (prefer fewer turns);
- underground hop over k tiles: 10 * (k + 1) to travel to the exit (the hop
  covers k + 2 tiles counting the entrance, which was already paid for), plus
  a 30 penalty so surface paths win when similar, plus k so the shortest hop
  wins among otherwise equal ones;
- arriving on the goal not travelling `end_dir`: 1 (it is a turn).

Rules: an underground entrance must be entered travelling the hop direction
(or be the start tile), the tile after an exit is straight ahead of it (that
belt may then turn), an exit cannot immediately be another entrance, a hop
never passes over the start or the goal, the goal is an exit only if the
hop's direction matches `end_dir`, and the goal is never fed from the tile it
faces (head-on belts). With `start_dir` (the direction items already
travel as they arrive on the start tile, from a drill collector or a
module's output lane) the route never leaves the start against that flow:
no surface step back and no underground entrance facing back up it (one
fed from its front takes nothing; fed from the side it side-loads a lane).
Ties break by insertion order, so the result is deterministic.

Not modelled: an unrelated underground of the same tier lying inside a hop's
gap (Factorio would pair with it). The caller's `blocked` should cover that.
"""

from __future__ import annotations

import heapq
import math
from collections.abc import Callable
from dataclasses import dataclass, field

from factorio_bot.blueprint import E, Entity, N, S, W

Tile = tuple[int, int]
State = tuple[Tile, int | None, bool]

STEP = {N: (0, -1), E: (1, 0), S: (0, 1), W: (-1, 0)}
DIRS = (N, E, S, W)

STEP_COST = 10
TURN_COST = 1
HOP_PENALTY = 30
DEFAULT_PAD = 30


class RouteError(Exception):
    """No belt route exists (or the request is invalid)."""


def _opposite(d: int) -> int:
    return (d + 8) % 16


def _dir_between(a: Tile, b: Tile) -> int:
    dx, dy = b[0] - a[0], b[1] - a[1]
    if dx and dy:
        raise AssertionError(f"tiles {a} and {b} not in a line")
    if dx > 0:
        return E
    if dx < 0:
        return W
    return S if dy > 0 else N


def belt_tiles(pieces: list[Entity]) -> set[Tile]:
    """Tiles occupied by the route's pieces."""
    return {(math.floor(p.x), math.floor(p.y)) for p in pieces}


@dataclass
class _RouteContext:
    start: Tile
    goal: Tile
    end_dir: int | None
    bounds: tuple[int, int, int, int]
    blocked: Callable[[Tile], bool]
    underground: str | None
    max_gap: int
    start_dir: int | None = None
    free: dict[Tile, bool] = field(default_factory=dict)

    def inside(self, t: Tile) -> bool:
        x0, y0, x1, y1 = self.bounds
        return x0 <= t[0] <= x1 and y0 <= t[1] <= y1

    def is_free(self, t: Tile) -> bool:
        v = self.free.get(t)
        if v is None:
            v = self.free[t] = self.inside(t) and not self.blocked(t)
        return v

    def h(self, t: Tile) -> int:
        return STEP_COST * (abs(t[0] - self.goal[0]) + abs(t[1] - self.goal[1]))

    def goal_extra(self, d: int) -> int | None:
        """Extra cost of arriving on the goal travelling d (None: not allowed)."""
        if self.end_dir is None or d == self.end_dir:
            return 0
        if d == _opposite(self.end_dir):
            return None
        return TURN_COST


def _validate_endpoints(ctx: _RouteContext) -> None:
    for label, t in (("start", ctx.start), ("goal", ctx.goal)):
        if not ctx.inside(t):
            raise RouteError(f"belt route: {label} {t} is outside bounds {ctx.bounds}")
        if ctx.blocked(t):
            raise RouteError(f"belt route: {label} {t} is blocked")


def _surface_step_cost(ctx: _RouteContext, arr: int | None, d: int, nt: Tile) -> int | None:
    cost = STEP_COST + (TURN_COST if arr is not None and d != arr else 0)
    if nt != ctx.goal:
        return cost
    extra = ctx.goal_extra(d)
    return None if extra is None else cost + extra


def _surface_dir_allowed(arr: int | None, hopped: bool, d: int) -> bool:
    if arr is None:
        return True
    if hopped:
        return d == arr  # an exit outputs straight ahead; the next belt may turn
    return d != _opposite(arr)


def _expand_surface(
    ctx: _RouteContext,
    state: State,
    g: int,
    push: Callable[[State, int, State], None],
) -> None:
    tile, arr, hopped = state
    for d in DIRS:
        if not _surface_dir_allowed(arr, hopped, d):
            continue
        if arr is None and ctx.start_dir is not None and d == _opposite(ctx.start_dir):
            continue  # back against the flow arriving on the start tile
        dx, dy = STEP[d]
        nt = (tile[0] + dx, tile[1] + dy)
        if nt == ctx.start or not ctx.is_free(nt):
            continue
        cost = _surface_step_cost(ctx, arr, d, nt)
        if cost is not None:
            push((nt, d, False), g + cost, state)


def _expand_underground_dir(
    ctx: _RouteContext,
    state: State,
    g: int,
    d: int,
    push: Callable[[State, int, State], None],
) -> None:
    tile = state[0]
    dx, dy = STEP[d]
    for k in range(1, ctx.max_gap + 1):
        gap = (tile[0] + dx * k, tile[1] + dy * k)
        if gap in (ctx.start, ctx.goal) or not ctx.inside(gap):
            break
        nt = (tile[0] + dx * (k + 1), tile[1] + dy * (k + 1))
        if nt == ctx.start or not ctx.is_free(nt):
            continue
        if nt == ctx.goal and ctx.end_dir is not None and ctx.end_dir != d:
            continue
        cost = STEP_COST * (k + 1) + HOP_PENALTY + k
        push((nt, d, True), g + cost, state)


def _expand_underground(
    ctx: _RouteContext,
    state: State,
    g: int,
    push: Callable[[State, int, State], None],
) -> None:
    _, arr, hopped = state
    if ctx.underground is None or hopped:
        return
    if arr is not None:
        dirs: tuple[int, ...] = (arr,)
    elif ctx.start_dir is not None:
        # Fed from behind or side-loaded (one lane), never from its front.
        dirs = tuple(d for d in DIRS if d != _opposite(ctx.start_dir))
    else:
        dirs = DIRS
    for d in dirs:
        _expand_underground_dir(ctx, state, g, d, push)


def _reconstruct_path(
    parent: dict[State, State | None], found: State, start: Tile, goal: Tile
) -> list[State]:
    path: list[State] = []
    cur: State | None = found
    while cur is not None:
        path.append(cur)
        cur = parent[cur]
    path.reverse()
    tiles = [s[0] for s in path]
    if len(set(tiles)) != len(tiles):
        raise RouteError(f"belt route: best route from {start} to {goal} crosses itself")
    return path


def _search_route(ctx: _RouteContext) -> list[State]:
    s0: State = (ctx.start, None, False)
    best: dict[State, int] = {s0: 0}
    parent: dict[State, State | None] = {s0: None}
    heap: list[tuple[int, int, int, State]] = [(ctx.h(ctx.start), ctx.h(ctx.start), 0, s0)]
    seq = 0
    closed: set[State] = set()
    found: State | None = None

    def push(state: State, g: int, prev: State) -> None:
        nonlocal seq
        if g < best.get(state, g + 1):
            best[state] = g
            parent[state] = prev
            seq += 1
            hv = ctx.h(state[0])
            heapq.heappush(heap, (g + hv, hv, seq, state))

    while heap:
        _, _, _, state = heapq.heappop(heap)
        if state in closed:
            continue
        closed.add(state)
        if state[0] == ctx.goal:
            found = state
            break
        g = best[state]
        _expand_surface(ctx, state, g, push)
        _expand_underground(ctx, state, g, push)

    if found is None:
        raise RouteError(
            f"belt route: no route from {ctx.start} to {ctx.goal} within bounds {ctx.bounds}"
            f" (underground={ctx.underground!r}, max_gap={ctx.max_gap})"
        )
    return _reconstruct_path(parent, found, ctx.start, ctx.goal)


def _build_belt_pieces(
    path: list[State], belt: str, underground: str | None, end_dir: int | None
) -> list[Entity]:
    pieces: list[Entity] = []
    for i, (t, prev_dir, hopped) in enumerate(path):
        if i + 1 < len(path):
            d = _dir_between(t, path[i + 1][0])
        else:
            d = end_dir if end_dir is not None else prev_dir
        entrance = i + 1 < len(path) and path[i + 1][2]
        if entrance:
            pieces.append(Entity(underground, t[0] + 0.5, t[1] + 0.5, d, extra={"type": "input"}))
        elif hopped:
            pieces.append(Entity(underground, t[0] + 0.5, t[1] + 0.5, d, extra={"type": "output"}))
        else:
            pieces.append(Entity(belt, t[0] + 0.5, t[1] + 0.5, d))
    return pieces


def route_belt(
    start: Tile,
    goal: Tile,
    blocked: Callable[[Tile], bool],
    *,
    end_dir: int | None = None,
    start_dir: int | None = None,
    belt: str = "transport-belt",
    underground: str | None = "underground-belt",
    max_gap: int = 4,
    bounds: tuple[int, int, int, int] | None = None,
) -> list[Entity]:
    """Belt pieces from start to goal inclusive, in travel order.

    Surface belts face the next tile; the goal faces `end_dir` (or keeps the
    last step's direction). `start_dir`, when given, is the direction items
    travel as they reach `start`; the route does not double back against it.
    Underground pairs carry extra={"type": "input"} / {"type": "output"} and
    both face the direction of travel.
    """
    start, goal = (int(start[0]), int(start[1])), (int(goal[0]), int(goal[1]))
    for label, d in (("end_dir", end_dir), ("start_dir", start_dir)):
        if d is not None and d not in STEP:
            raise RouteError(f"{label} {d} is not one of N/E/S/W")
    if bounds is None:
        bounds = (
            min(start[0], goal[0]) - DEFAULT_PAD,
            min(start[1], goal[1]) - DEFAULT_PAD,
            max(start[0], goal[0]) + DEFAULT_PAD,
            max(start[1], goal[1]) + DEFAULT_PAD,
        )
    ctx = _RouteContext(
        start=start,
        goal=goal,
        end_dir=end_dir,
        bounds=bounds,
        blocked=blocked,
        underground=underground,
        max_gap=max_gap,
        start_dir=start_dir,
    )
    _validate_endpoints(ctx)
    if start == goal:
        return [Entity(belt, start[0] + 0.5, start[1] + 0.5, N if end_dir is None else end_dir)]
    path = _search_route(ctx)
    return _build_belt_pieces(path, belt, underground, end_dir)
