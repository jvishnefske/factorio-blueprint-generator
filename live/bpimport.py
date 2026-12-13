"""R4: get a planner blueprint string into the live game and verify the ghosts.

The vanilla path has no console in it: an X client we own (live/xclip.py) owns
the CLIPBOARD selection on the game's private Xvfb, the game reads the
selection on ctrl+V (Factorio 2.0 imports a blueprint string straight into the
cursor), and a left click stamps the blueprint down as ghost entities.

This module holds the parts worth keeping and testing:

- `furnace_block` builds the test blueprint (a block of stone furnaces) with
  factorio_bot.blueprint, so the string under test is the planner's own codec.
- `blueprint_entities` reads (name, x, y, direction) back out of a string.
- `compare_ghosts` scores an observed ghost set against the blueprint: it
  solves for the single translation the game applied (a blueprint is stamped
  relative to the cursor) and then demands an exact per-entity match.
- `world_to_screen` is the R3 screen mapping at the measured scale
  (48.13 px/tile at default zoom in the 1280x720 llvmpipe window; pilot.py's
  nominal 32.0 is wrong for this setup and lands a tile off).

Driving the live game (clipboard ownership, key presses, screenshots) stays in
the lab snippets; everything here is pure and unit tested.
"""

from __future__ import annotations

import sys
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from factorio_bot.blueprint import Entity, assemble, decode, encode  # noqa: E402

# Measured on the 1280x720 llvmpipe window at default zoom (live/STATE.md R3).
PX_PER_TILE = 48.13


def furnace_block(
    cols: int = 10, rows: int = 5, name: str = "stone-furnace", pitch: float = 2.0
) -> list[Entity]:
    """`cols` x `rows` furnaces on a `pitch`-tile grid, top-left centered at (0, 0).

    stone-furnace is 2x2, so its center sits on a tile corner (integer
    coordinates) and a pitch of 2 packs the block solid.
    """
    return [Entity(name=name, x=c * pitch, y=r * pitch) for r in range(rows) for c in range(cols)]


def blueprint_string(entities: list[Entity], label: str = "r4-furnace-block") -> str:
    icons = [entities[0].name] if entities else ["blueprint"]
    return encode(assemble(entities, label=label, icons=icons))


def blueprint_entities(bp_string: str) -> list[tuple[str, float, float, int]]:
    """(name, x, y, direction) for every entity in a blueprint string.

    Raises ValueError when the string does not decode to a blueprint whose
    entities each have a string name, a numeric position and an integer
    direction.
    """
    bp = decode(bp_string)
    try:
        return [_entity_tuple(e) for e in bp["blueprint"]["entities"]]
    except (KeyError, TypeError, OverflowError) as exc:
        raise ValueError(f"malformed blueprint entity: {exc!r}") from exc


def _entity_tuple(e: dict) -> tuple[str, float, float, int]:
    name, pos, direction = e["name"], e["position"], e.get("direction", 0)
    if not isinstance(name, str):
        raise TypeError(f"entity name {name!r}")
    if isinstance(direction, bool) or not isinstance(direction, int):
        raise TypeError(f"entity direction {direction!r}")
    x, y = pos["x"], pos["y"]
    if not all(isinstance(v, (int, float)) and not isinstance(v, bool) for v in (x, y)):
        raise TypeError(f"entity position {pos!r}")
    return name, float(x), float(y), direction


def _score(
    expected: list[tuple[str, float, float]],
    observed: list[tuple[str, float, float]],
    offset: tuple[float, float],
) -> tuple[Counter, Counter, int]:
    dx, dy = offset
    want = Counter((n, round(x + dx, 3), round(y + dy, 3)) for n, x, y in expected)
    got = Counter((n, round(x, 3), round(y, 3)) for n, x, y in observed)
    return want, got, sum((want & got).values())


def _best_offset(
    expected: list[tuple[str, float, float]],
    observed: list[tuple[str, float, float]],
    candidates: int = 16,
) -> tuple[float, float]:
    """The translation that lines the most ghosts up with the blueprint.

    A blueprint is stamped relative to the cursor, so the whole ghost set is
    one unknown translation away from the blueprint coordinates. Pair votes
    propose candidates — on a periodic layout (a furnace grid) several of them
    tie, so each candidate is scored by how many entities it actually matches.
    """
    votes: Counter[tuple[float, float]] = Counter()
    by_name: dict[str, list[tuple[float, float]]] = {}
    for name, x, y in observed:
        by_name.setdefault(name, []).append((x, y))
    for name, ex, ey in expected:
        for ox, oy in by_name.get(name, []):
            votes[(round(ox - ex, 3), round(oy - ey, 3))] += 1
    if not votes:
        return (0.0, 0.0)
    best = max(
        (off for off, _ in votes.most_common(candidates)),
        key=lambda off: (_score(expected, observed, off)[2], -abs(off[0]) - abs(off[1])),
    )
    return best


def compare_ghosts(
    expected: list[tuple[str, float, float]],
    observed: list[tuple[str, float, float]],
    offset: tuple[float, float] | None = None,
) -> dict:
    """Exact-position comparison of a ghost set against the blueprint.

    Returns the solved translation, the number of blueprint entities found at
    exactly their translated position, and the ones missing / unaccounted for.
    """
    dx, dy = offset if offset is not None else _best_offset(expected, observed)
    want, got, matched = _score(expected, observed, (dx, dy))
    missing = sorted((want - got).elements())
    extra = sorted((got - want).elements())
    return {
        "offset": [dx, dy],
        "expected": sum(want.values()),
        "observed": sum(got.values()),
        "matched": matched,
        "missing": missing,
        "extra": extra,
        "exact": matched == sum(want.values()) and not extra,
    }


def world_to_screen(
    geometry: tuple[int, int, int, int],
    pose: tuple[float, float],
    tile: tuple[float, float],
    px_per_tile: float = PX_PER_TILE,
) -> tuple[int, int]:
    """Screen pixel for a world position, from the window geometry and pose.

    `geometry` is (x, y, w, h) as `GameSession.geometry()` reports it; the
    character is drawn at the window center.
    """
    wx, wy, ww, wh = geometry
    cx, cy = wx + ww / 2, wy + wh / 2
    return (
        int(round(cx + (tile[0] - pose[0]) * px_per_tile)),
        int(round(cy + (tile[1] - pose[1]) * px_per_tile)),
    )


def screen_to_world(
    geometry: tuple[int, int, int, int],
    pose: tuple[float, float],
    px: tuple[float, float],
    px_per_tile: float = PX_PER_TILE,
) -> tuple[float, float]:
    """Inverse of `world_to_screen` (where a click lands in world tiles)."""
    wx, wy, ww, wh = geometry
    cx, cy = wx + ww / 2, wy + wh / 2
    return (
        pose[0] + (px[0] - cx) / px_per_tile,
        pose[1] + (px[1] - cy) / px_per_tile,
    )
