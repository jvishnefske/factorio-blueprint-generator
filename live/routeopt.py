"""Route-aware reordering of build runs (campaign C10 step 2).

The compiler stands ``3 + size/2`` tiles from every placement and re-walks whenever the
next target is closer than that, so a belt laid along the character's own heading costs
one walk per tile (M5 baseline in ``live/PROGRESS.md``: 83% revisits, 537 walks < 3t).

This pass rewrites each *dependency layer* of the compiled mission: a maximal run of
consecutive ``walk`` / ``place`` steps of one milestone in which no step has a ``require``
condition. Placements in such a layer are mutually independent (the game accepts them in
any order), so the pass drops the layer's walks and re-plans them: it greedily picks
stand points that cover as many remaining placements as possible (within reach, never
inside any footprint stand-off of the layer) and orders the placements by stand point.
The layer's final position is kept (an extra walk is added if needed) so the following
steps' own reach assumptions still hold, and a layer is only rewritten when the new route,
including that return, is shorter, or has fewer walks at (nearly) the same distance.
"""

from __future__ import annotations

import math
from collections.abc import Callable
from dataclasses import dataclass

from live.mission import Mission, Step, near

REACH = 7.0  # the compiler's place reach
REACH_MARGIN = 0.5  # stand points are chosen this far inside REACH (walk tolerance)
RING_STEP = 0.5
RING_ANGLES = 16
NEAR_TOL = 1.0
#: a plan with fewer walks may be this much longer in tiles (each walk has fixed overhead)
WALK_TRADE = 1.10
#: stand_off = 3 + size/2, so stand_off - 2.5 is the site's half size plus half a tile
SITE_CLEARANCE_OFFSET = 2.5

StandOff = Callable[[Step], float]
CanStand = Callable[[float, float], bool]
Reachable = Callable[[tuple[float, float], tuple[float, float]], bool]


@dataclass(frozen=True)
class Layer:
    start: int  # index of the first step
    stop: int  # one past the last step


def _is_walk(step: Step) -> bool:
    return step.kind == "walk" and "x" in step.params and "y" in step.params


def _is_underground(step: Step) -> bool:
    return step.kind == "place" and str(step.params.get("entity", "")).endswith("underground-belt")


def _in_layer(step: Step) -> bool:
    """Walks and independent places; an underground belt is not independent.

    The game makes the first half of a pair the entrance and the second the exit, so
    the compiled order of its halves is part of the design and stays out of any layer.
    """
    return (
        not step.require and not _is_underground(step) and (step.kind == "place" or _is_walk(step))
    )


def find_layers(steps: list[Step]) -> list[Layer]:
    """Maximal runs of walk/place steps (one milestone, no ``require``) with >= 2 places."""
    layers: list[Layer] = []
    i = 0
    while i < len(steps):
        if not _in_layer(steps[i]):
            i += 1
            continue
        j = i + 1
        while j < len(steps) and _in_layer(steps[j]) and steps[j].milestone == steps[i].milestone:
            j += 1
        if sum(1 for s in steps[i:j] if s.kind == "place") >= 2:
            layers.append(Layer(i, j))
        i = j
    return layers


def _walk_len(points: list[tuple[float, float]]) -> float:
    return sum(math.dist(a, b) for a, b in zip(points, points[1:], strict=False))


def _candidates(
    target: tuple[float, float], so: float, can_stand: CanStand
) -> list[tuple[float, float]]:
    out = []
    r = so + 0.25
    while r <= REACH - REACH_MARGIN:
        for k in range(RING_ANGLES):
            a = 2 * math.pi * k / RING_ANGLES
            p = (round(target[0] + r * math.cos(a), 2), round(target[1] + r * math.sin(a), 2))
            if can_stand(*p):
                out.append(p)
        r += RING_STEP
    return out


def plan_layer(
    steps: list[Step],
    origin: tuple[float, float],
    stand_off: StandOff,
    can_stand: CanStand,
    reachable: Reachable,
) -> tuple[list[Step], tuple[float, float]] | None:
    """New step order for one layer, or None when no strictly shorter plan exists."""
    places = [s for s in steps if s.kind == "place"]
    walks = [s for s in steps if s.kind == "walk"]
    end = (float(walks[-1].params["x"]), float(walks[-1].params["y"])) if walks else origin
    old_pts = [origin] + [(float(w.params["x"]), float(w.params["y"])) for w in walks]
    old_len = _walk_len(old_pts)
    so = {s.id: stand_off(s) for s in places}
    xy = {s.id: (float(s.params["x"]), float(s.params["y"])) for s in places}

    def covers(p: tuple[float, float], s: Step) -> bool:
        d = math.dist(p, xy[s.id])
        return so[s.id] <= d <= REACH

    def blocked(p: tuple[float, float]) -> bool:
        # standing on any site of the layer would put the character on the build
        return any(math.dist(p, xy[s.id]) < so[s.id] - SITE_CLEARANCE_OFFSET for s in places)

    remaining = list(places)
    cur = origin
    new_walks: list[tuple[float, float]] = []
    ordered: list[tuple[tuple[float, float] | None, Step]] = []
    while remaining:
        here = [s for s in remaining if covers(cur, s)]
        if here:
            ordered.extend((None, s) for s in here)
            remaining = [s for s in remaining if s not in here]
            continue
        target = min(remaining, key=lambda s: math.dist(cur, xy[s.id]))
        pool = [s for s in remaining if math.dist(xy[s.id], xy[target.id]) <= 2 * REACH]
        best = None
        for p in _candidates(xy[target.id], so[target.id], can_stand):
            if blocked(p) or not reachable(p, cur):
                continue
            n = sum(1 for s in pool if covers(p, s))
            key = (-n, math.dist(cur, p), p)
            if best is None or key < best[0]:
                best = (key, p)
        if best is None:
            return None
        cur = best[1]
        new_walks.append(cur)
        got = [s for s in remaining if covers(cur, s)]
        ordered.append((cur, got[0]))
        ordered.extend((None, s) for s in got[1:])
        remaining = [s for s in remaining if s not in got]
    if math.dist(cur, end) > 1e-6:
        new_walks.append(end)
    new_len = _walk_len([origin, *new_walks])
    shorter = new_len < old_len - 1e-6
    fewer_walks = len(new_walks) < len(walks) and new_len <= old_len * WALK_TRADE + 2.0
    if not (shorter or fewer_walks):
        return None

    out: list[Step] = []
    spare = list(walks)
    for point, place in ordered:
        if point is not None:
            out.append(_walk_step(spare, place, point))
        out.append(place)
    if new_walks and new_walks[-1] == end and math.dist(cur, end) > 1e-6:
        out.append(_walk_step(spare, places[-1], end, suffix="-ret"))
    return out, end


def _walk_step(
    spare: list[Step], anchor: Step, point: tuple[float, float], suffix: str = "-pre"
) -> Step:
    x, y = point
    if spare:  # reuse an original walk's id so step ids stay stable and unique
        base = spare.pop(0)
        return Step(
            id=base.id,
            kind="walk",
            params={"x": x, "y": y},
            expect=[near(x, y, NEAR_TOL)],
            retries=base.retries,
            timeout=base.timeout,
            on_fail=base.on_fail,
            note=base.note,
            milestone=base.milestone,
        )
    return Step(
        id=f"{anchor.id}{suffix}",
        kind="walk",
        params={"x": x, "y": y},
        expect=[near(x, y, NEAR_TOL)],
        timeout=240.0,
        milestone=anchor.milestone,
    )


def reorder_mission(
    mission: Mission,
    stand_off: StandOff,
    can_stand: CanStand,
    reachable: Reachable,
    start: tuple[float, float] = (0.0, 0.0),
) -> dict:
    """Rewrite `mission.steps` in place; returns ``{"layers", "rewritten"}`` counts."""
    steps = mission.steps
    layers = find_layers(steps)
    rewritten = 0
    out: list[Step] = []
    pos = start
    last = 0
    for layer in layers:
        # position entering the layer: the last walk before it
        for s in steps[last : layer.start]:
            if _is_walk(s):
                pos = (float(s.params["x"]), float(s.params["y"]))
        out.extend(steps[last : layer.start])
        chunk = steps[layer.start : layer.stop]
        plan = plan_layer(chunk, pos, stand_off, can_stand, reachable)
        if plan is not None:
            chunk = plan[0]
            rewritten += 1
        out.extend(chunk)
        for s in steps[layer.start : layer.stop]:
            if _is_walk(s):
                pos = (float(s.params["x"]), float(s.params["y"]))
        last = layer.stop
    out.extend(steps[last:])
    mission.steps = out
    return {"layers": len(layers), "rewritten": rewritten}


__all__ = ["Layer", "find_layers", "plan_layer", "reorder_mission"]
