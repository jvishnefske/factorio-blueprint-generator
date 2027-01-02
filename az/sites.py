"""Where the macro actions build and mine: a fixed site plan for one map.

The macro-world (az/macro.py) and the SimWorld replay (az/executor.py) must
agree on geometry, so both read one :class:`SitePlan`, computed once from the
compiler's own placement routines on a throwaway :class:`~live.compiler.Compiler`:

- ``iron_pairs`` / ``copper_pairs``: (drill tile, furnace tile) burner pairs, the
  compiler's M2 bootstrap shape (a drill whose output tile a furnace covers);
- ``smelters``: furnace tiles for hand-fed smelting near the iron hub;
- ``mine_tile``: the ore tile hands mine for each resource;
- ``plant``: the steam plant layout and where the labs go.

Anchors are the points the character stands near for each activity; the macro
world walks between them at the character's running speed.
"""

from __future__ import annotations

import copy
import math
from dataclasses import dataclass, field, fields

from factorio_bot import gamedata
from live import compiler as co
from live.simworld import SimMap

MAX_IRON_PAIRS = 4
MAX_COPPER_PAIRS = 2
MAX_SMELTERS = 4
MAX_LABS = 2

#: Named places the character stands at; the order is the macro-world's `loc`.
SPAWN, HUB, COAL, COPPER, STONE, POWER, CPAIR, SMELT = range(8)
LOC_NAMES = ("spawn", "hub", "coal", "copper", "stone", "power", "cpair", "smelt")


@dataclass
class SitePlan:
    """Everything the macro actions need to know about the map."""

    anchors: list[tuple[float, float]]
    iron_pairs: list[tuple[tuple[int, int], tuple[int, int]]]
    copper_pairs: list[tuple[tuple[int, int], tuple[int, int]]]
    smelters: list[tuple[int, int]]
    mine_tile: dict[str, tuple[int, int]]
    plant: dict
    lab_tiles: list[tuple[int, int]]
    #: Seconds of tree/rock clearing each build needs (mining time / speed).
    clear_s: dict[str, float] = field(default_factory=dict)
    #: Tiles that must stay reserved so a second compiler plans the same way.
    reserved: set[tuple[int, int]] = field(default_factory=set)
    #: The map the sites were planned on, as it was before planning. Whoever turns macro
    #: actions into steps must read this map and no other (az/executor.py): the steps name
    #: the trees and rocks to clear, and those stand somewhere else on every seed.
    terrain: SimMap | None = field(default=None, repr=False, compare=False)

    def dist(self, a: int, b: int) -> float:
        (ax, ay), (bx, by) = self.anchors[a], self.anchors[b]
        return math.hypot(ax - bx, ay - by)


def _mean(points) -> tuple[float, float]:
    pts = list(points)
    return (sum(p[0] for p in pts) / len(pts), sum(p[1] for p in pts) / len(pts))


def _clear_seconds(comp: co.Compiler, blocks: list[tuple[int, int, int, int]]) -> float:
    """Hand-mining time to clear the trees and rocks standing in `blocks`."""
    total = 0.0
    speed = comp.gd.character.mining_speed
    for x0, y0, w, h in blocks:
        for _tile, name in comp.sites.natural_in(x0, y0, w, h):
            minable = comp.gd.minables.get(name)
            total += (minable.mining_time if minable else 0.5) / speed
    return total


def copy_map(terrain: SimMap) -> SimMap:
    """A map of its own for one reader: compilers and simulators use theirs up (a mined tree
    leaves the map, mined ore leaves its tile)."""
    return SimMap(**{f.name: copy.copy(getattr(terrain, f.name)) for f in fields(terrain)})


def plan_mismatch(plan: SitePlan, terrain: SimMap) -> str | None:
    """Why `plan` cannot have been made for `terrain` (None when it fits).

    A plan played on another seed's map fails late and far from the cause (a drill put on
    grass, a chop at a tree that is not there), so the game's own map is asked first: every
    planned drill and every hand-mining tile must lie on its ore.
    """
    drill = gamedata.load().entity_size("burner-mining-drill")
    for resource, pairs in (("iron-ore", plan.iron_pairs), ("copper-ore", plan.copper_pairs)):
        for d, _f in pairs:
            under = {
                terrain.resources.get((d[0] + i, d[1] + j))
                for i in range(drill[0])
                for j in range(drill[1])
            }
            if resource not in under:
                return f"the {resource} drill planned at {d} has no {resource} under it"
    for resource, tile in plan.mine_tile.items():
        if terrain.resources.get(tile) != resource:
            return f"the {resource} to hand-mine at {tile} is not there"
    return None


def plan_sites(terrain: SimMap, config: co.Config | None = None) -> SitePlan:
    """Plan every site on a throwaway compiler (its emitted steps are discarded)."""
    gd = gamedata.load()
    pristine = copy_map(terrain)  # planning the shore site already chops trees off `terrain`
    comp = co.Compiler(terrain=terrain, gd=gd, config=config or co.Config())
    drill = "burner-mining-drill"
    dw, dh = gd.entity_size(drill)
    clear: dict[str, float] = {}

    def block(tile, w=2, h=2):
        return (tile[0], tile[1], w, h)

    iron = comp._paired_drill_sites("iron-ore", MAX_IRON_PAIRS)
    hub = _mean((gd.entity_center(drill, *d)[0], gd.entity_center(drill, *d)[1]) for d, _f in iron)
    comp.pos = hub
    for i, (d, f) in enumerate(iron):
        clear[f"iron-pair-{i}"] = _clear_seconds(comp, [block(d, dw, dh), block(f)])
    copper_near = terrain.nearest("copper-ore", *hub)
    comp.pos = (copper_near[0] + 0.5, copper_near[1] + 0.5)
    copper = comp._paired_drill_sites("copper-ore", MAX_COPPER_PAIRS)
    copper_hub = _mean(
        (gd.entity_center(drill, *d)[0], gd.entity_center(drill, *d)[1]) for d, _f in copper
    )
    for i, (d, f) in enumerate(copper):
        clear[f"copper-pair-{i}"] = _clear_seconds(comp, [block(d, dw, dh), block(f)])
    smelters = []
    for i in range(MAX_SMELTERS):
        site = comp.sites.reserve(2, 2, near=(hub[0] + 4 + 3 * i, hub[1] + 4))
        clear[f"smelter-{i}"] = _clear_seconds(comp, [block(site)])
        smelters.append(site)
    # Hands never mine under a building: keep the mining tiles off every planned footprint.
    for d, f in (*iron, *copper):
        comp.built.update((d[0] + i, d[1] + j) for i in range(dw) for j in range(dh))
        comp.built.update((f[0] + i, f[1] + j) for i in range(2) for j in range(2))
    for site in smelters:
        comp.built.update((site[0] + i, site[1] + j) for i in range(2) for j in range(2))
    mine_tile: dict[str, tuple[int, int]] = {}
    for res in ("iron-ore", "copper-ore", "coal", "stone"):
        comp.pos = hub
        mine_tile[res] = comp.mining_tile(res, 60)
    comp.pos = hub
    n_before = len(comp.steps)
    pump, direction = comp._shore_site()
    clear["power"] = (
        sum(
            gd.minables[s.params.get("name", "tree-01")].mining_time
            if s.params.get("name") in gd.minables
            else 0.55
            for s in comp.steps[n_before:]
            if s.kind == "mine"
        )
        / gd.character.mining_speed
    )
    plant = comp.steam_plant_layout(pump, direction)
    lab_tiles = [plant["lab"]]
    lab2 = comp._plant_block(pump, direction, (6, 7, 3, 3))
    if comp.sites.is_free(*lab2, avoid_resources=True):
        lab_tiles.append((lab2[0], lab2[1]))
    stands = {
        SPAWN: (0.0, 0.0),
        HUB: hub,
        COAL: _stand(mine_tile["coal"]),
        COPPER: _stand(mine_tile["copper-ore"]),
        STONE: _stand(mine_tile["stone"]),
        POWER: (plant["lab"][0] + 1.5, plant["lab"][1] - 3.0),
        CPAIR: copper_hub,
        SMELT: _mean((s[0] + 1.0, s[1] + 1.0) for s in smelters),
    }
    anchors = [stands[i] for i in range(len(LOC_NAMES))]
    return SitePlan(
        anchors=anchors,
        iron_pairs=iron,
        copper_pairs=copper,
        smelters=smelters,
        mine_tile=mine_tile,
        plant=plant,
        lab_tiles=lab_tiles,
        clear_s=clear,
        reserved=set(comp.sites.reserved),
        terrain=pristine,
    )


def _stand(tile: tuple[int, int]) -> tuple[float, float]:
    """Where the hands stand to mine a tile: 1.6 tiles off its centre."""
    return (tile[0] + 0.5 - 1.6, tile[1] + 0.5)
