"""Where to point the cursor so the game selects the entity we mean.

SelectedEntityChanged names a map position; the game selects the entity whose *selection box*
is under it (live/LAN.md). Selection boxes are not collision boxes: a tree's is 1.8 wide and
2.8 tall, standing on its trunk and reaching 2.2 tiles up, so it often covers a building next
to it, and a furnace's is 1.6 wide, narrower than its 2-tile footprint. Pointing at an
entity's centre selected the tree behind it (m5-1374, m5-1591), and pointing at its edge
selected nothing. The boxes are data (live/data/selection-boxes.json, from
tools/selection_boxes.py); this module picks a point inside the wanted entity's box that no
other box covers.
"""

from __future__ import annotations

import json
from functools import lru_cache
from pathlib import Path

DATA = Path(__file__).resolve().parent / "data" / "selection-boxes.json"
DEFAULT_BOX = (-0.5, -0.5, 0.5, 0.5)
#: Engine classes that never take the pointer from a building (ore under it, fish in water).
IGNORED_CLASSES = frozenset({"ResourceEntity", "Fish", "Character"})
#: How far inside a box (and outside the others') a chosen point should be.
MARGIN = 0.1
GRID = 5


@lru_cache(maxsize=1)
def _boxes() -> dict[str, tuple[float, float, float, float]]:
    raw = json.loads(DATA.read_text())
    return {name: (b[0], b[1], b[2], b[3]) for name, b in raw.items()}


def box(name: str, direction: int | None = None) -> tuple[float, float, float, float]:
    """The selection box of `name`, relative to its position, turned for `direction` (16-step:
    a quarter turn east or west swaps the sides)."""
    x0, y0, x1, y1 = _boxes().get(name, DEFAULT_BOX)
    d = (direction or 0) % 16
    if d == 4:  # east: a clockwise quarter turn
        return (-y1, x0, -y0, x1)
    if d == 12:  # west
        return (y0, -x1, y1, -x0)
    if d == 8:  # south
        return (-x1, -y1, -x0, -y0)
    return (x0, y0, x1, y1)


def world_box(e) -> tuple[float, float, float, float]:
    x0, y0, x1, y1 = box(e.name, getattr(e, "direction", None))
    return (e.x + x0, e.y + y0, e.x + x1, e.y + y1)


def gap(px: float, py: float, b: tuple[float, float, float, float]) -> float:
    """How far (px, py) is outside box `b` (negative: inside by that much)."""
    return max(b[0] - px, px - b[2], b[1] - py, py - b[3])


def pick_point(target, others) -> tuple[float, float]:
    """A point to aim at so `target` is selected: inside its box, outside every other entity's.

    The centre when it is free of the others (what the real client would hover on); else the
    free point nearest the centre; else the point least covered. `target`/`others` are decoded
    entities (name, x, y, direction, cls)."""
    tb = world_box(target)
    rivals = [world_box(o) for o in others if o.cls not in IGNORED_CLASSES and o is not target]

    def clearance(px: float, py: float) -> float:
        return min((gap(px, py, b) for b in rivals), default=1.0)

    centre = (target.x, target.y)
    if clearance(*centre) >= MARGIN and gap(*centre, tb) <= -MARGIN:
        return centre
    inset = MARGIN
    xs = [tb[0] + inset + i * (tb[2] - tb[0] - 2 * inset) / (GRID - 1) for i in range(GRID)]
    ys = [tb[1] + inset + j * (tb[3] - tb[1] - 2 * inset) / (GRID - 1) for j in range(GRID)]
    points = [(px, py) for px in xs for py in ys]
    free = [p for p in points if clearance(*p) >= MARGIN]
    if free:
        return min(free, key=lambda p: (p[0] - centre[0]) ** 2 + (p[1] - centre[1]) ** 2)
    best = max(points, key=lambda p: clearance(*p))
    return best if clearance(*best) > 0 else centre
