"""Tick-accurate octile movement planning for the WASD-driven Factorio character.

Factorio is a fixed-step simulation at 60 ticks/s and the character has no
inertia: each tick it moves by a constant step vector determined solely by
which direction keys are held. Only the 8 compass directions exist, so the
time-optimal path to a displacement (dx, dy) is octile: one diagonal leg
covering roughly min(|dx|, |dy|) followed by one straight leg for the
remainder, with integer tick counts.

This module is pure logic. It takes calibrated per-keyset step vectors as
input (`StepModel`) and plans integer-tick key-hold legs that minimize the
final Euclidean position error. It also provides supercover line-of-sight and
greedy any-angle smoothing to turn a grid A* path into few long waypoints.

Coordinates are screen/map tiles: x grows east, y grows south ("w" = north =
-y, "s" = south = +y, "a" = west = -x, "d" = east = +x).
"""

from __future__ import annotations

import math
from dataclasses import dataclass

# The 8 valid keysets and their unit directions (ux, uy) in {-1, 0, 1}.
DIRECTIONS: dict[frozenset[str], tuple[int, int]] = {
    frozenset({"w"}): (0, -1),
    frozenset({"s"}): (0, 1),
    frozenset({"a"}): (-1, 0),
    frozenset({"d"}): (1, 0),
    frozenset({"w", "d"}): (1, -1),
    frozenset({"w", "a"}): (-1, -1),
    frozenset({"s", "d"}): (1, 1),
    frozenset({"s", "a"}): (-1, 1),
}

_KEYS_FOR_DIR: dict[tuple[int, int], frozenset[str]] = {v: k for k, v in DIRECTIONS.items()}

# Factorio quantizes map positions to 1/256 tile.
QUANTUM = 1.0 / 256.0


def _quantize(v: float) -> float:
    """Round a per-axis step to the game's 1/256-tile fixed point."""
    return round(v / QUANTUM) * QUANTUM


@dataclass
class StepModel:
    """Per-keyset per-tick step vectors, in signed tiles/tick.

    `steps` maps each of the 8 valid keysets to the (sx, sy) displacement the
    character makes per tick while those keys are held.
    """

    steps: dict[frozenset[str], tuple[float, float]]

    @classmethod
    def nominal(cls, cardinal: float = 0.15, quantize: bool = True) -> StepModel:
        """Build all 8 keysets from a cardinal speed.

        Diagonal per-axis speed is cardinal/sqrt(2), and each axis component
        is quantized to 1/256 tile (round to nearest) to mimic the game's
        fixed-point positions. This is only a nominal model: real calibration
        (measuring actual per-keyset steps in a live game) replaces it,
        because the game's own rounding need not match this one exactly.
        """
        diag = cardinal / math.sqrt(2.0)
        card = _quantize(cardinal) if quantize else cardinal
        diag = _quantize(diag) if quantize else diag
        steps: dict[frozenset[str], tuple[float, float]] = {}
        for keys, (ux, uy) in DIRECTIONS.items():
            mag = diag if ux and uy else card
            steps[keys] = (ux * mag, uy * mag)
        return cls(steps)

    def step(self, keys: frozenset[str]) -> tuple[float, float]:
        """Per-tick (sx, sy) step for a keyset."""
        return self.steps[frozenset(keys)]

    def scaled(self, mult: float) -> StepModel:
        """This model with every step scaled by a walking-speed multiplier.

        Unquantized on purpose: on modified ground the engine's fixed-point
        steps alternate (e.g. 53/54 raw units) so the *average* per-tick step
        is exactly speed * mult; a leg's predicted displacement stays exact
        while individual ticks may be ±1/256 around it.
        """
        return StepModel({k: (sx * mult, sy * mult) for k, (sx, sy) in self.steps.items()})


@dataclass(frozen=True)
class Leg:
    """Hold `keys` for `ticks` consecutive ticks."""

    keys: frozenset[str]
    ticks: int

    def predicted(self, model: StepModel) -> tuple[float, float]:
        """Displacement this leg produces under `model`."""
        sx, sy = model.step(self.keys)
        return self.ticks * sx, self.ticks * sy


def _sign(v: float) -> int:
    return 1 if v > 0 else (-1 if v < 0 else 0)


def _decompose(
    dx: float, dy: float, model: StepModel
) -> tuple[frozenset[str] | None, float, frozenset[str] | None, float]:
    """Ideal real-valued octile decomposition of (dx, dy).

    Returns (diag_keys, diag_ticks, straight_keys, straight_ticks) where tick
    counts are non-negative reals and either keyset may be None when that leg
    does not apply (zero displacement on an axis, or zero total).
    """
    ux, uy = _sign(dx), _sign(dy)
    if ux == 0 and uy == 0:
        return None, 0.0, None, 0.0
    if ux == 0 or uy == 0:
        straight = _KEYS_FOR_DIR[(ux, uy)]
        hx, hy = model.step(straight)
        s_ideal = dx / hx if ux else dy / hy
        return None, 0.0, straight, max(0.0, s_ideal)
    diag = _KEYS_FOR_DIR[(ux, uy)]
    gx, gy = model.step(diag)
    tx, ty = dx / gx, dy / gy  # ticks to consume each axis diagonally
    d_ideal = min(tx, ty)
    # Straight leg runs along the axis with displacement left over.
    if tx >= ty:
        straight = _KEYS_FOR_DIR[(ux, 0)]
        hx, _ = model.step(straight)
        s_ideal = (dx - d_ideal * gx) / hx
    else:
        straight = _KEYS_FOR_DIR[(0, uy)]
        _, hy = model.step(straight)
        s_ideal = (dy - d_ideal * gy) / hy
    return diag, d_ideal, straight, max(0.0, s_ideal)


def _neighborhood(ideal: float) -> list[int]:
    """Integer candidates around a real tick count: floor/ceil +-1, clamped >= 0."""
    lo = math.floor(ideal) - 1
    hi = math.ceil(ideal) + 1
    return [t for t in range(max(0, lo), hi + 1)]


def plan_legs(dx: float, dy: float, model: StepModel) -> list[Leg]:
    """Octile plan for displacement (dx, dy): at most one diagonal + one straight leg.

    Integer tick counts are chosen by searching the small neighborhood of the
    ideal real-valued counts and picking the pair minimizing the final
    Euclidean error (ties broken toward fewer ticks, so a displacement closer
    to zero than any single tick could improve yields []). Zero-tick legs are
    dropped; the diagonal leg, when present, comes first.
    """
    diag, d_ideal, straight, s_ideal = _decompose(dx, dy, model)
    gx, gy = model.step(diag) if diag is not None else (0.0, 0.0)
    hx, hy = model.step(straight) if straight is not None else (0.0, 0.0)
    h2 = hx * hx + hy * hy

    best_err = math.hypot(dx, dy)  # the zero plan
    best_d, best_s = 0, 0
    d_cands = _neighborhood(d_ideal) if diag is not None else [0]
    for d in d_cands:
        rx, ry = dx - d * gx, dy - d * gy
        if straight is not None:
            # Least-squares optimal straight ticks for this diagonal count.
            s_star = max(0.0, (rx * hx + ry * hy) / h2)
            s_cands = _neighborhood(s_star)
        else:
            s_cands = [0]
        for s in s_cands:
            err = math.hypot(rx - s * hx, ry - s * hy)
            if err < best_err - 1e-12 or (abs(err - best_err) <= 1e-12 and d + s < best_d + best_s):
                best_err, best_d, best_s = err, d, s
    legs: list[Leg] = []
    if diag is not None and best_d > 0:
        legs.append(Leg(diag, best_d))
    if straight is not None and best_s > 0:
        legs.append(Leg(straight, best_s))
    return legs


def plan_route(points: list[tuple[float, float]], model: StepModel) -> list[Leg]:
    """Plan legs through consecutive waypoints, carrying rounding error forward.

    Each hop is planned from the PREDICTED current position toward the next
    waypoint, so per-hop rounding errors do not accumulate: the final error
    stays within the single-hop bound.
    """
    if not points:
        return []
    legs: list[Leg] = []
    x, y = points[0]
    for px, py in points[1:]:
        for leg in plan_legs(px - x, py - y, model):
            legs.append(leg)
            sx, sy = leg.predicted(model)
            x, y = x + sx, y + sy
    return legs


def ticks_lower_bound(dx: float, dy: float, model: StepModel) -> float:
    """Ideal real-valued total ticks of the octile decomposition (physical minimum)."""
    _, d_ideal, _, s_ideal = _decompose(dx, dy, model)
    return d_ideal + s_ideal


def _cell_fractions(a: tuple[float, float], b: tuple[float, float]) -> list:
    """[(cell, fraction of the segment's length inside it)] along a->b."""
    ax, ay = a
    bx, by = b
    dx, dy = bx - ax, by - ay
    if dx == 0 and dy == 0:
        return [((math.floor(ax), math.floor(ay)), 1.0)]

    def crossings(a0: float, d0: float) -> set[float]:
        if d0 == 0:
            return set()
        lo = math.ceil(min(a0, a0 + d0))
        hi = math.floor(max(a0, a0 + d0))
        return {(k - a0) / d0 for k in range(lo, hi + 1) if 0.0 <= (k - a0) / d0 <= 1.0}

    ts = sorted({0.0, 1.0} | crossings(ax, dx) | crossings(ay, dy))
    out = []
    for t0, t1 in zip(ts, ts[1:], strict=False):
        if t1 - t0 <= 1e-12:
            continue
        tm = (t0 + t1) / 2.0
        out.append(((math.floor(ax + tm * dx), math.floor(ay + tm * dy)), t1 - t0))
    return out


def path_tick_budget(
    points: list[tuple[float, float]],
    model: StepModel,
    tile_mult=None,
) -> float:
    """Ideal ticks along a waypoint path, honoring per-tile speed modifiers.

    `tile_mult(cx, cy) -> float` is the walking-speed multiplier of the tile at
    integer cell (cx, cy) (concrete 1.4, refined 1.5, grass 1.0 — see
    live/walkmodel.py). Each hop's octile lower bound is split over the cells
    the segment crosses, weighted by in-cell length, and divided by that cell's
    multiplier. With tile_mult=None (or all-1.0) this equals the plain sum of
    ticks_lower_bound per hop — numerically identical on grass.
    """
    total = 0.0
    for a, b in zip(points, points[1:], strict=False):
        base = ticks_lower_bound(b[0] - a[0], b[1] - a[1], model)
        if tile_mult is None:
            total += base
            continue
        total += base * sum(frac / tile_mult(cx, cy) for (cx, cy), frac in _cell_fractions(a, b))
    return total


# --------------------------------------------------------------------------
# any-angle smoothing of a grid path
# --------------------------------------------------------------------------


def _supercover_cells(a: tuple[float, float], b: tuple[float, float]) -> set[tuple[int, int]]:
    """All integer cells the segment a->b passes through.

    Crossing exactly through a grid corner adds all four touching cells, so a
    diagonal move between two cells never slips through a blocked corner.
    """
    ax, ay = a
    bx, by = b
    dx, dy = bx - ax, by - ay
    if dx == 0 and dy == 0:
        return {(math.floor(ax), math.floor(ay))}

    def crossings(a0: float, d0: float) -> set[float]:
        if d0 == 0:
            return set()
        lo = math.ceil(min(a0, a0 + d0))
        hi = math.floor(max(a0, a0 + d0))
        return {(k - a0) / d0 for k in range(lo, hi + 1) if 0.0 <= (k - a0) / d0 <= 1.0}

    tx = crossings(ax, dx)
    ty = crossings(ay, dy)
    ts = sorted({0.0, 1.0} | tx | ty)
    cells: set[tuple[int, int]] = set()
    for t0, t1 in zip(ts, ts[1:], strict=False):
        if t1 - t0 <= 1e-12:
            continue
        tm = (t0 + t1) / 2.0
        cells.add((math.floor(ax + tm * dx), math.floor(ay + tm * dy)))
    eps = 1e-9
    for t in tx:
        if any(abs(t - u) <= eps for u in ty):  # corner crossing
            cx = round(ax + t * dx)
            cy = round(ay + t * dy)
            cells |= {(cx - 1, cy - 1), (cx, cy - 1), (cx - 1, cy), (cx, cy)}
    return cells


def los_free(
    a: tuple[float, float],
    b: tuple[float, float],
    blocked: set[tuple[int, int]],
    clearance: float = 0.0,
) -> bool:
    """True if the segment a->b touches no blocked cell.

    With clearance > 0, every neighbor within ceil(clearance) (Chebyshev) of
    each supercover cell is also checked — a simple conservative inflation of
    the swept corridor by the character's radius.
    """
    cells = _supercover_cells(a, b)
    if clearance > 0:
        r = math.ceil(clearance)
        cells = {
            (cx + ox, cy + oy)
            for cx, cy in cells
            for ox in range(-r, r + 1)
            for oy in range(-r, r + 1)
        }
    return blocked.isdisjoint(cells)


def smooth(
    path: list[tuple[int, int]],
    blocked: set[tuple[int, int]],
    clearance: float = 0.0,
) -> list[tuple[float, float]]:
    """Greedy any-angle smoothing of a grid A* path.

    From the current vertex, keep the farthest later vertex with free line of
    sight and jump straight to it. Returns waypoints at cell centers
    (x + 0.5, y + 0.5); adjacent path cells are assumed traversable.
    """
    if not path:
        return []
    centers = [(x + 0.5, y + 0.5) for x, y in path]
    out = [centers[0]]
    i = 0
    while i < len(centers) - 1:
        j = len(centers) - 1
        while j > i + 1 and not los_free(centers[i], centers[j], blocked, clearance):
            j -= 1
        out.append(centers[j])
        i = j
    return out
