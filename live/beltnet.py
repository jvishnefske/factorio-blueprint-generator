"""Belt networks traced from what is actually built (campaign C3, logistics v1).

The simulator's old model let every ``connected`` entity draw from one shared
item pool. That says nothing about whether the belts between two blocks
exist, so a mission could "work" offline with a block standing alone in a
field. This module derives the item graph from the entities themselves, the
way the game does:

- a belt moves items onto the tile it faces (into another belt, the back or
  side of an underground entrance, or a splitter facing the same way);
- an underground entrance pairs with the first underground of the same name
  and direction downstream within its ``max_distance``; which one is the
  entrance is decided as the game decides it, by placement order (the second
  one placed in range becomes the exit);
- a splitter's two tiles are one node, each feeding the tile it faces;
- an inserter of reach ``r`` facing ``d`` picks up ``r`` tiles towards ``d``
  and drops ``r`` tiles the other way (the 2.0 blueprint convention, the same
  one ``factorio_bot.layout.inserter`` writes);
- a mining drill drops onto the tile at its ``output_offset``.

The result is a set of *networks* (weakly connected belt components, keyed by
their smallest tile so a pool survives a rebuild), a directed reachability
relation between belt tiles (items only go downstream), and per entity the
links it draws from and feeds into. Anything the game would leave dead - an
inserter with nothing to pick from or drop into - is listed in ``problems``.
"""

from __future__ import annotations

from collections.abc import Callable, Iterable
from dataclasses import dataclass, field
from typing import Any

Tile = tuple[int, int]

#: 16-way direction -> unit tile step (y grows south).
STEP: dict[int, Tile] = {0: (0, -1), 4: (1, 0), 8: (0, 1), 12: (-1, 0)}

#: Items one transport-belt tile holds (two lanes of four).
ITEMS_PER_BELT_TILE = 8


def _add(t: Tile, d: Tile, k: int = 1) -> Tile:
    return (t[0] + d[0] * k, t[1] + d[1] * k)


def rotate(offset, direction: int) -> tuple[float, float]:
    """A north-facing prototype offset turned to `direction` (clockwise)."""
    ox, oy = offset
    turns = (direction % 16) // 4
    for _ in range(turns):
        ox, oy = -oy, ox
    return ox, oy


def _tile(x: float, y: float) -> Tile:
    return (int(x // 1), int(y // 1))


@dataclass
class Link:
    """One way items enter or leave an entity.

    ``net``/``tile``: the belt network and the belt tile the items are taken
    from or put on. ``other``: a non-belt entity at the far end (machine to
    machine, drill into a furnace). ``via``: the inserter doing it (None for a
    drill's own output).
    """

    via: Any = None
    net: Tile | None = None
    tile: Tile | None = None
    other: Any = None


@dataclass
class BeltNet:
    """The traced logistics of one set of built entities."""

    #: belt tile -> network key (the network's smallest tile)
    net_of: dict[Tile, Tile] = field(default_factory=dict)
    #: network key -> belt tiles in it
    size: dict[Tile, int] = field(default_factory=dict)
    #: network key -> items/s it carries (its slowest belt)
    speed: dict[Tile, float] = field(default_factory=dict)
    #: belt tile -> tiles it moves items onto directly
    edges: dict[Tile, set[Tile]] = field(default_factory=dict)
    #: id(entity) -> links it draws from / feeds
    draws: dict[int, list[Link]] = field(default_factory=dict)
    feeds: dict[int, list[Link]] = field(default_factory=dict)
    problems: list[str] = field(default_factory=list)
    _reach: dict[Tile, frozenset[Tile]] = field(default_factory=dict)

    def downstream(self, tile: Tile) -> frozenset[Tile]:
        """Every belt tile items put on `tile` can reach (itself included)."""
        hit = self._reach.get(tile)
        if hit is not None:
            return hit
        seen = {tile}
        todo = [tile]
        while todo:
            for nxt in self.edges.get(todo.pop(), ()):
                if nxt not in seen:
                    seen.add(nxt)
                    todo.append(nxt)
        out = self._reach[tile] = frozenset(seen)
        return out

    def reaches(self, src: Tile, dst: Tile) -> bool:
        return dst in self.downstream(src)

    def capacity(self, net: Tile) -> int:
        return self.size.get(net, 0) * ITEMS_PER_BELT_TILE


def trace(
    gd,
    entities: Iterable[Any],
    footprint: Callable[[Any], list[Tile]],
    belted: Callable[[Any], bool] = lambda e: True,
) -> BeltNet:
    """Trace belts, undergrounds, splitters, inserters and drill outputs.

    `entities` need ``name``, ``x``, ``y``, ``direction`` (and optionally
    ``kind`` = "input"/"output" for an underground, which is only checked
    against what placement order makes it). Only entities for which `belted`
    is true get links; belts are always traced.
    """
    ents = [e for e in entities if not getattr(e, "ghost", False)]
    at: dict[Tile, Any] = {}
    for ent in ents:
        for t in footprint(ent):
            at[t] = ent
    net = BeltNet()

    belt_kind: dict[Tile, str] = {}  # "belt" | "ug-in" | "ug-out" | "splitter"
    belt_dir: dict[Tile, int] = {}
    belt_rate: dict[Tile, float] = {}
    splitter_mate: dict[Tile, Tile] = {}
    ug_pair: dict[Tile, Tile] = {}
    for ent in ents:
        name = ent.name
        d = ent.direction % 16
        if name in gd.belts:
            t = _tile(ent.x, ent.y)
            belt_kind[t], belt_dir[t] = "belt", d
            belt_rate[t] = gd.belts[name]["items_per_sec"]
        elif name in gd.splitters:
            tiles = footprint(ent)
            for t in tiles:
                belt_kind[t], belt_dir[t] = "splitter", d
                belt_rate[t] = gd.splitters[name]["items_per_sec"]
            if len(tiles) == 2:
                splitter_mate[tiles[0]], splitter_mate[tiles[1]] = tiles[1], tiles[0]
    # Undergrounds in placement order: an underground facing d becomes the exit
    # of the nearest unpaired entrance of the same name facing d upstream in
    # range, else it is an entrance itself.
    for ent in ents:
        if ent.name not in gd.undergrounds:
            continue
        t, d = _tile(ent.x, ent.y), ent.direction % 16
        step = STEP.get(d)
        if step is None:
            net.problems.append(f"{ent.name} at {t} faces {d}, not a cardinal direction")
            continue
        span = int(gd.undergrounds[ent.name].get("max_distance", 5))
        kind = "ug-in"
        for k in range(1, span + 1):
            back = _add(t, step, -k)
            if (
                belt_kind.get(back) == "ug-in"
                and back not in ug_pair
                and belt_dir[back] == d
                and getattr(at.get(back), "name", None) == ent.name
            ):
                kind = "ug-out"
                ug_pair[back], ug_pair[t] = t, back
                break
        belt_kind[t], belt_dir[t] = kind, d
        belt_rate[t] = gd.undergrounds[ent.name]["items_per_sec"]
        want = getattr(ent, "kind", None)
        if want and {"input": "ug-in", "output": "ug-out"}.get(want) != kind:
            net.problems.append(
                f"{ent.name} at {t} was meant as the {want} but the game makes it the "
                f"{'input' if kind == 'ug-in' else 'output'} (placement order)"
            )

    def accepts(dst: Tile, d: int) -> bool:
        kind = belt_kind.get(dst)
        if kind == "belt":
            return True  # straight on or side-loading
        if kind == "ug-in":
            return belt_dir[dst] == d or (belt_dir[dst] - d) % 8 != 0  # back or side
        if kind == "splitter":
            return belt_dir[dst] == d
        return False  # an exit's back is the underground side

    for t, kind in belt_kind.items():
        d = belt_dir[t]
        outs = net.edges.setdefault(t, set())
        if kind == "ug-in":
            if t in ug_pair:
                outs.add(ug_pair[t])
            continue
        if kind == "splitter" and t in splitter_mate:
            outs.add(splitter_mate[t])
        nxt = _add(t, STEP.get(d, (0, 0)))
        if nxt != t and accepts(nxt, d):
            outs.add(nxt)

    # An inserter moving items from one belt to another joins them.
    for ent in ents:
        if ent.name in gd.inserters and STEP.get(ent.direction % 16):
            reach = int(gd.inserters[ent.name].get("reach", 1))
            t, step = _tile(ent.x, ent.y), STEP[ent.direction % 16]
            a, b = _add(t, step, reach), _add(t, step, -reach)
            if a in belt_kind and b in belt_kind:
                net.edges.setdefault(a, set()).add(b)

    # Weakly connected components, keyed by their smallest tile.
    parent = {t: t for t in belt_kind}

    def find(t: Tile) -> Tile:
        while parent[t] != t:
            parent[t] = parent[parent[t]]
            t = parent[t]
        return t

    for t, outs in net.edges.items():
        for o in outs:
            a, b = find(t), find(o)
            if a != b:
                parent[max(a, b)] = min(a, b)
    groups: dict[Tile, list[Tile]] = {}
    for t in belt_kind:
        groups.setdefault(find(t), []).append(t)
    for tiles in groups.values():
        key = min(tiles)
        net.size[key] = len(tiles)
        net.speed[key] = min(belt_rate[t] for t in tiles)
        for t in tiles:
            net.net_of[t] = key

    def end(tile: Tile, ins: Any, role: str, me: Any) -> Link | None:
        if tile in net.net_of:
            return Link(via=ins, net=net.net_of[tile], tile=tile)
        other = at.get(tile)
        if other is None or other is me:
            net.problems.append(
                f"{me.name} at {_tile(me.x, me.y)} {role} {tile}, where nothing stands"
            )
            return None
        return Link(via=ins, other=other)

    for ent in ents:
        if ent.name in gd.inserters and belted(ent):
            d = ent.direction % 16
            step = STEP.get(d)
            if step is None:
                net.problems.append(f"{ent.name} faces {d}")
                continue
            reach = int(gd.inserters[ent.name].get("reach", 1))
            t = _tile(ent.x, ent.y)
            src = end(_add(t, step, reach), ent, "picks up from", ent)
            dst = end(_add(t, step, -reach), ent, "drops into", ent)
            if src is None or dst is None:
                continue
            if src.net is not None and dst.net is not None:
                continue  # belt to belt: already an edge of the network
            if src.net is None and dst.net is None:
                net.feeds.setdefault(id(src.other), []).append(Link(via=ent, other=dst.other))
                continue
            if src.net is None:  # entity -> belt
                net.feeds.setdefault(id(src.other), []).append(dst)
            else:  # belt -> entity
                net.draws.setdefault(id(dst.other), []).append(src)
        elif ent.name in gd.drills and belted(ent) and "output_offset" in gd.drills[ent.name]:
            ox, oy = rotate(gd.drills[ent.name]["output_offset"], ent.direction)
            out = _tile(ent.x + ox, ent.y + oy)
            if out in net.net_of:
                net.feeds.setdefault(id(ent), []).append(Link(net=net.net_of[out], tile=out))
    return net
