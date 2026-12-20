"""Route-quality metrics for compiled missions (campaign C10 step 1).

From a compiled :class:`live.mission.Mission`, reports per-milestone and total:

- ``walks``: number of ``walk`` steps with ``(x, y)`` coordinates;
- ``distance_tiles``: sum of straight-line distances between consecutive walk stops;
- ``short_walks``: walks shorter than :data:`SHORT_WALK_TILES` (3.0 tiles);
- ``revisits``: walks whose target lies within :data:`REVISIT_RADIUS_TILES` (4.0 tiles)
  of one of the previous :data:`REVISIT_WINDOW` (12) stops;
- ``round_trips``: long walks (>= :data:`ROUND_TRIP_MIN_TILES`, 20.0 tiles) that return
  within :data:`REVISIT_RADIUS_TILES` of a stop departed by >= :data:`ROUND_TRIP_MIN_TILES`
  within the last :data:`REVISIT_WINDOW` walks.

Wired into both the simulator / GUI report (`live/speedrun.py`) and the LAN bot report
(`live/lan.py`) so every run records its baseline before any reordering pass lands.
"""

from __future__ import annotations

import math
import re
from collections import deque

SHORT_WALK_TILES = 3.0
REVISIT_RADIUS_TILES = 4.0
REVISIT_WINDOW = 12
ROUND_TRIP_MIN_TILES = 20.0

_MILESTONE_RE = re.compile(r"^(m\d+)\b", re.IGNORECASE)


def step_milestone(step) -> str:
    """Milestone label for `step` (e.g. ``'M1'``..``'M10'``, or ``'other'``)."""
    ms = getattr(step, "milestone", None)
    if ms:
        return str(ms).upper()
    step_id = getattr(step, "id", "") or ""
    match = _MILESTONE_RE.match(step_id)
    if match:
        return match.group(1).upper()
    return "other"


def _empty_bucket() -> dict:
    return {
        "walks": 0,
        "distance_tiles": 0.0,
        "short_walks": 0,
        "revisits": 0,
        "round_trips": 0,
    }


def _finalize(bucket: dict) -> dict:
    walks = bucket["walks"]
    revisit_pct = round(100.0 * bucket["revisits"] / walks, 1) if walks else 0.0
    return {
        "walks": walks,
        "distance_tiles": round(bucket["distance_tiles"], 1),
        "short_walks": bucket["short_walks"],
        "revisits": bucket["revisits"],
        "revisit_pct": revisit_pct,
        "round_trips": bucket["round_trips"],
    }


def route_metrics(mission, *, start: tuple[float, float] = (0.0, 0.0)) -> dict:
    """Compute per-milestone and total walk route metrics for `mission`."""
    total = _empty_bucket()
    by_ms: dict[str, dict] = {}
    recent_stops: deque[tuple[float, float]] = deque(maxlen=REVISIT_WINDOW)
    recent_departures: deque[tuple[float, float]] = deque(maxlen=REVISIT_WINDOW)
    cx, cy = float(start[0]), float(start[1])

    for step in getattr(mission, "steps", mission):
        if getattr(step, "kind", None) != "walk":
            continue
        params = getattr(step, "params", None) or {}
        if "x" not in params or "y" not in params:
            continue
        gx, gy = float(params["x"]), float(params["y"])
        dist = math.hypot(gx - cx, gy - cy)
        ms = step_milestone(step)
        bucket = by_ms.setdefault(ms, _empty_bucket())

        is_short = dist < SHORT_WALK_TILES
        is_revisit = any(
            math.hypot(gx - sx, gy - sy) <= REVISIT_RADIUS_TILES for sx, sy in recent_stops
        )
        is_round_trip = dist >= ROUND_TRIP_MIN_TILES and any(
            math.hypot(gx - ox, gy - oy) <= REVISIT_RADIUS_TILES for ox, oy in recent_departures
        )

        for target in (total, bucket):
            target["walks"] += 1
            target["distance_tiles"] += dist
            if is_short:
                target["short_walks"] += 1
            if is_revisit:
                target["revisits"] += 1
            if is_round_trip:
                target["round_trips"] += 1

        if dist >= ROUND_TRIP_MIN_TILES:
            recent_departures.append((cx, cy))
        recent_stops.append((gx, gy))
        cx, cy = gx, gy

    return {
        "total": _finalize(total),
        "by_milestone": {ms: _finalize(b) for ms, b in by_ms.items()},
    }


def format_table(metrics: dict) -> str:
    """Render `route_metrics(...)` as a compact Markdown table."""
    header = (
        "| milestone | walks | distance (tiles) | short (<3t) "
        "| revisits (<=4t / last 12) | round trips (>=20t) |"
    )
    lines = [header, "|---|---:|---:|---:|---:|---:|"]
    for ms, row in metrics["by_milestone"].items():
        lines.append(
            f"| {ms} | {row['walks']} | {row['distance_tiles']:.1f} | {row['short_walks']} | "
            f"{row['revisits']} ({row['revisit_pct']:.1f}%) | {row['round_trips']} |"
        )
    tot = metrics["total"]
    lines.append(
        f"| **total** | **{tot['walks']}** | **{tot['distance_tiles']:.1f}** | "
        f"**{tot['short_walks']}** | **{tot['revisits']} ({tot['revisit_pct']:.1f}%)** | "
        f"**{tot['round_trips']}** |"
    )
    return "\n".join(lines)


__all__ = [
    "REVISIT_RADIUS_TILES",
    "REVISIT_WINDOW",
    "ROUND_TRIP_MIN_TILES",
    "SHORT_WALK_TILES",
    "format_table",
    "route_metrics",
    "step_milestone",
]
