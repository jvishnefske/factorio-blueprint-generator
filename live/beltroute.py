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
faces (head-on belts). Ties break by insertion order, so the result is
deterministic.

Not modelled: an unrelated underground of the same tier lying inside a hop's
gap (Factorio would pair with it). The caller's `blocked` should cover that.
"""

from __future__ import annotations

import heapq
import math
from collections.abc import Callable

from factorio_bot.blueprint import E, Entity, N, S, W

Tile = tuple[int, int]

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


def route_belt(
    start: Tile,
    goal: Tile,
    blocked: Callable[[Tile], bool],
    *,
    end_dir: int | None = None,
    belt: str = "transport-belt",
    underground: str | None = "underground-belt",
    max_gap: int = 4,
    bounds: tuple[int, int, int, int] | None = None,
) -> list[Entity]:
    """Belt pieces from start to goal inclusive, in travel order.

    Surface belts face the next tile; the goal faces `end_dir` (or keeps the
    last step's direction). Underground pairs carry extra={"type": "input"} /
    {"type": "output"} and both face the direction of travel.
    """
    start, goal = (int(start[0]), int(start[1])), (int(goal[0]), int(goal[1]))
    if end_dir is not None and end_dir not in STEP:
        raise RouteError(f"end_dir {end_dir} is not one of N/E/S/W")
    if bounds is None:
        bounds = (
            min(start[0], goal[0]) - DEFAULT_PAD,
            min(start[1], goal[1]) - DEFAULT_PAD,
            max(start[0], goal[0]) + DEFAULT_PAD,
            max(start[1], goal[1]) + DEFAULT_PAD,
        )
    x0, y0, x1, y1 = bounds

    def inside(t: Tile) -> bool:
        return x0 <= t[0] <= x1 and y0 <= t[1] <= y1

    for label, t in (("start", start), ("goal", goal)):
        if not inside(t):
            raise RouteError(f"belt route: {label} {t} is outside bounds {bounds}")
        if blocked(t):
            raise RouteError(f"belt route: {label} {t} is blocked")

    if start == goal:
        return [Entity(belt, start[0] + 0.5, start[1] + 0.5, N if end_dir is None else end_dir)]

    free: dict[Tile, bool] = {}

    def is_free(t: Tile) -> bool:
        v = free.get(t)
        if v is None:
            v = free[t] = inside(t) and not blocked(t)
        return v

    def h(t: Tile) -> int:
        return STEP_COST * (abs(t[0] - goal[0]) + abs(t[1] - goal[1]))

    def goal_extra(d: int) -> int | None:
        """Extra cost of arriving on the goal travelling d (None: not allowed)."""
        if end_dir is None or d == end_dir:
            return 0
        if d == _opposite(end_dir):
            return None
        return TURN_COST

    State = tuple[Tile, int | None, bool]
    s0: State = (start, None, False)
    best: dict[State, int] = {s0: 0}
    parent: dict[State, State | None] = {s0: None}
    heap: list[tuple[int, int, int, State]] = [(h(start), h(start), 0, s0)]
    seq = 0
    closed: set[State] = set()
    found: State | None = None

    def push(state: State, g: int, prev: State) -> None:
        nonlocal seq
        if g < best.get(state, g + 1):
            best[state] = g
            parent[state] = prev
            seq += 1
            hv = h(state[0])
            heapq.heappush(heap, (g + hv, hv, seq, state))

    while heap:
        _, _, _, state = heapq.heappop(heap)
        if state in closed:
            continue
        closed.add(state)
        tile, arr, hopped = state
        if tile == goal:
            found = state
            break
        g = best[state]
        # Surface steps.
        for d in DIRS:
            if arr is not None and d == _opposite(arr):
                continue
            if hopped and d != arr:
                continue  # an exit outputs straight ahead; the next belt may turn
            dx, dy = STEP[d]
            nt = (tile[0] + dx, tile[1] + dy)
            if nt == start or not is_free(nt):
                continue
            cost = STEP_COST + (TURN_COST if arr is not None and d != arr else 0)
            if nt == goal:
                extra = goal_extra(d)
                if extra is None:
                    continue
                cost += extra
            push((nt, d, False), g + cost, state)
        # Underground hops.
        if underground is None or hopped:
            continue
        for d in DIRS if arr is None else (arr,):
            dx, dy = STEP[d]
            for k in range(1, max_gap + 1):
                gap = (tile[0] + dx * k, tile[1] + dy * k)
                if gap in (start, goal) or not inside(gap):
                    break
                nt = (tile[0] + dx * (k + 1), tile[1] + dy * (k + 1))
                if nt == start or not is_free(nt):
                    continue
                cost = STEP_COST * (k + 1) + HOP_PENALTY + k
                if nt == goal and end_dir is not None and end_dir != d:
                    continue
                push((nt, d, True), g + cost, state)

    if found is None:
        raise RouteError(
            f"belt route: no route from {start} to {goal} within bounds {bounds}"
            f" (underground={underground!r}, max_gap={max_gap})"
        )

    path: list[State] = []
    cur: State | None = found
    while cur is not None:
        path.append(cur)
        cur = parent[cur]
    path.reverse()

    tiles = [s[0] for s in path]
    if len(set(tiles)) != len(tiles):
        raise RouteError(f"belt route: best route from {start} to {goal} crosses itself")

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
