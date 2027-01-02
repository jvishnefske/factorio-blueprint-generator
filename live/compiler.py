"""The mission compiler: a map plus a goal in, an executable mission out.

The planner already answers *what* to build (``factorio_bot.solver`` for a
belted block, ``factorio_bot.lp`` for whole-factory rates and the research
order, ``factorio_bot.layout`` for where every belt and inserter goes). What
was missing — roadmap blocker 5 — is the thing that turns those answers into
ordered, individually verified actions. That is this module.

Design notes worth knowing before reading:

- **Ground is allocated, never guessed.** :class:`SiteBook` reserves tiles for
  every module and refuses to hand out a block that overlaps water, an earlier
  module, or a resource patch, and it reports the trees and rocks standing in
  the way so the mission can clear them first.
- **Hand crafting is resolved against the real recipe tree.**
  :func:`handcraft` walks the recipes the *character* can craft and stops at
  what it cannot (plates, which come out of a furnace; ore, which comes out of
  the ground), so the bootstrap mission knows exactly how much ore to mine and
  in which order to craft.
- **A blueprint is just a list of placements.** Everything the layout engine
  emits can be built two ways: one verified ``place`` step per entity (which
  works from the first minute of the game) or a single ``stamp`` step (which
  needs ``construction-robotics``, measured in R4). The compiler picks per
  module, so no milestone is blocked on the blueprint gate.
- **Every machine's configuration is verified separately.** A placed
  assembler gets its own ``set_recipe`` step whose expectation is the recipe
  read back out of the machine, which is the one entity-configuration field
  the memory reader decodes (live/STATE.md R2).

Known gap, reported and not hidden: the layout engine cannot route fluids, so
modules that run on oil (refinery, chemical plants) are emitted as machines
with their recipes set but without pipes, and the module is recorded in
``mission.meta["layout_gaps"]``. Those missions are honest in the simulator
(which idealises logistics) and need a pipe layout before a live run.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field, replace

from factorio_bot import gamedata, layout, lp, solver, techstate
from factorio_bot.blueprint import Entity, assemble, encode
from factorio_bot.gamedata import GameData
from live import beltnet, beltroute, craftsearch, routeopt
from live import mission as m
from live.goals import goal_order
from live.simworld import (
    FACING,
    FACING_NAME,
    SimMap,
    mining_area,
    offshore_pump_directions,
    rotate_offset,
    walk_over,
    walled_in,
)

# What the character can get out of the ground by hand, and what only a
# furnace can make. handcraft() stops recursing at both.
SMELTED = ("iron-plate", "copper-plate", "steel-plate", "stone-brick")
HAND_MINED = ("iron-ore", "copper-ore", "coal", "stone", "wood")

# Plates a smelting column makes; pack and part modules take them as inputs
# so that no module ends up with furnaces for two different ores in it.
PLATES = ("iron-plate", "copper-plate", "steel-plate")

# Recipe categories the layout engine cannot route (fluids), built as plain
# machine grids with their recipes set.
CHEMISTRY = (
    "oil-processing",
    "chemistry",
    "chemistry-or-cryogenics",
    "organic-or-chemistry",
)

FUEL = "coal"

#: 16-way direction -> unit tile step (y grows south).
STEP_OF = beltnet.STEP
LAUNCH_CARGO = "space-platform-starter-pack"


class CompileError(RuntimeError):
    """The goal cannot be compiled into a mission on this map."""


# -- ground allocation ---------------------------------------------------------


@dataclass
class SiteBook:
    """Hands out rectangles of buildable ground, once each."""

    terrain: SimMap
    reserved: set[tuple[int, int]] = field(default_factory=set)

    def blocked(self, tile: tuple[int, int], avoid_resources: bool = True) -> bool:
        if tile in self.reserved or tile in self.terrain.water:
            return True
        return avoid_resources and tile in self.terrain.resources

    def is_free(self, x0: int, y0: int, w: int, h: int, avoid_resources: bool = True) -> bool:
        return all(
            not self.blocked((x0 + i, y0 + j), avoid_resources) for i in range(w) for j in range(h)
        )

    def natural_in(self, x0: int, y0: int, w: int, h: int) -> list[tuple[tuple[int, int], str]]:
        """Trees and rocks in the way of a block, nearest-first: those whose
        collision box reaches into it, not only those standing on it (live
        m5-0848: a dead tree one tile over refused a belt)."""
        out = {}
        for i in range(w):
            for j in range(h):
                for tile in self.terrain.covering((x0 + i, y0 + j)):
                    out[tile] = self.terrain.natural(tile)
        return sorted(out.items(), key=lambda item: (item[0][1], item[0][0]))

    def reserve(
        self,
        w: int,
        h: int,
        near: tuple[float, float] = (0.0, 0.0),
        pad: int = 1,
        avoid_resources: bool = True,
        limit: int = 140,
    ) -> tuple[int, int]:
        """Reserve a w x h block (plus `pad` margin) as near `near` as possible."""
        cx, cy = int(round(near[0])), int(round(near[1]))
        for radius in range(0, limit):
            for x0, y0 in _ring(cx, cy, radius):
                if self.is_free(x0 - pad, y0 - pad, w + 2 * pad, h + 2 * pad, avoid_resources):
                    self.reserve_tiles(
                        (x0 - pad + i, y0 - pad + j)
                        for i in range(w + 2 * pad)
                        for j in range(h + 2 * pad)
                    )
                    return (x0, y0)
        raise CompileError(f"no free {w}x{h} site within {limit} tiles of {near}")

    def reserve_tiles(self, tiles) -> None:
        self.reserved.update(tiles)

    def release_tiles(self, tiles) -> None:
        """Give back tiles reserved for something that turned out not to fit."""
        self.reserved.difference_update(tiles)

    def drill_sites(
        self,
        gd: GameData,
        resource: str,
        drill: str,
        count: int,
        near: tuple[float, float],
        full_coverage: bool = True,
        allow_short: bool = False,
    ) -> list[tuple[int, int]]:
        """Top-left tiles where `drill` sits on `resource`, nearest first.

        A solid-ore drill wants its whole footprint on the patch (that is what
        its yield assumes); a pumpjack only needs the one oil tile under it, so
        fluid patches use `full_coverage=False`.
        """
        w, h = gd.entity_size(drill)
        patch = self.terrain.patch(resource)
        if not patch:
            raise CompileError(f"no {resource} on this map")
        patch_set = set(patch)
        candidates = sorted(patch, key=lambda t: (t[0] - near[0]) ** 2 + (t[1] - near[1]) ** 2)
        out: list[tuple[int, int]] = []
        for cx0, cy0 in candidates:
            if full_coverage:
                x0, y0 = cx0, cy0
            else:
                # A pumpjack reaches only the well under its centre (resource
                # searching radius 0.49), so the well is its middle tile.
                x0, y0 = cx0 - w // 2, cy0 - h // 2
            tiles = [(x0 + i, y0 + j) for i in range(w) for j in range(h)]
            covered = all(t in patch_set for t in tiles) if full_coverage else True
            if not covered:
                continue
            if any(t in self.reserved for t in tiles):
                continue
            if any(t in self.terrain.water for t in tiles):
                continue
            self.reserve_tiles(tiles)
            out.append((x0, y0))
            if len(out) == count:
                break
        if len(out) < count and not allow_short:
            raise CompileError(f"only {len(out)}/{count} {drill} sites fit on the {resource} patch")
        return out

    #: How much further than the nearest column that fits a richer one may
    #: stand (tiles). Unbounded, the richest fallback took the real map's far
    #: coal patch, 300 tiles of belt away.
    COLUMN_REACH = 32.0

    def drill_column(
        self,
        gd: GameData,
        resource: str,
        drill: str,
        count: int,
        near: tuple[float, float],
        need: float = 0.0,
        exclude: set[tuple[int, int]] | frozenset = frozenset(),
    ) -> tuple[int, int]:
        """The top-left tile of a column of `count` drills facing east onto
        one collector belt, nearest `near` first, and reserve it.

        Drill k stands at (x0, y0 + 3k) with its whole footprint on the patch;
        the collector runs south down column x0 + 3 from y0 + 1 to one tile
        past the last drill's output (where the onward belt starts), and the
        drills' poles stand in column x0 - 1 beside each drill's middle row.
        `need` and `exclude`: see find_column.
        """
        site, _held, tiles = self.find_column(gd, resource, drill, count, near, need, exclude)
        self.reserve_tiles(tiles)
        return site

    def _tile_free(self, tile: tuple[int, int]) -> bool:
        return tile not in self.reserved and tile not in self.terrain.water

    @staticmethod
    def _column_tiles(
        x0: int, y0: int, count: int
    ) -> tuple[list[tuple[int, int]], list[tuple[int, int]], list[tuple[int, int]]]:
        last = 3 * (count - 1) + 2  # collector rows y0+1 .. y0+last
        drills = [(x0 + i, y0 + j) for i in range(3) for j in range(3 * count)]
        belt = [(x0 + 3, y0 + j) for j in range(1, last + 1)]
        poles = [(x0 - 1, y0 + 3 * k + 1) for k in range(count)]
        return drills, belt, poles

    def _column_fits(
        self,
        drills: list[tuple[int, int]],
        extras: list[tuple[int, int]],
        patch_set: set[tuple[int, int]],
    ) -> bool:
        if not all(t in patch_set and self._tile_free(t) for t in drills):
            return False
        return all(self._tile_free(t) for t in extras)

    def _column_ore(
        self,
        gd: GameData,
        drill: str,
        count: int,
        x0: int,
        y0: int,
        patch_set: set[tuple[int, int]],
        excluded: set[tuple[int, int]],
    ) -> tuple[float, bool]:
        """What the column can mine that no other drill does, and whether
        it shares any ore with one."""
        area: set[tuple[int, int]] = set()
        for k in range(count):
            cx, cy = gd.entity_center(drill, x0, y0 + 3 * k)
            area.update(mining_area(drill, cx, cy, gd))
        shared = {t for t in area if t in excluded and t in patch_set}
        held = sum(self.terrain.amount(t) for t in area - shared if t in patch_set)
        return held, bool(shared)

    def _candidate_column(
        self, x0: int, y0: int, count: int, patch_set: set[tuple[int, int]]
    ) -> list[tuple[int, int]] | None:
        drills, belt, poles = self._column_tiles(x0, y0, count)
        if not self._column_fits(drills, belt + poles, patch_set):
            return None
        return drills + belt + poles

    def _iter_column_candidates(
        self,
        patch: list[tuple[int, int]],
        near: tuple[float, float],
        count: int,
        patch_set: set[tuple[int, int]],
    ):
        def dist(t: tuple[int, int]) -> float:
            return math.hypot(t[0] - near[0], t[1] - near[1])

        limit: float | None = None
        for x0, y0 in sorted(patch, key=lambda t: (dist(t), t)):
            d = dist((x0, y0))
            if limit is not None and d > limit:
                break
            tiles = self._candidate_column(x0, y0, count, patch_set)
            if tiles is None:
                continue
            if limit is None:
                limit = d + self.COLUMN_REACH
            yield (x0, y0), tiles

    def find_column(
        self,
        gd: GameData,
        resource: str,
        drill: str,
        count: int,
        near: tuple[float, float],
        need: float = 0.0,
        exclude: set[tuple[int, int]] | frozenset = frozenset(),
    ) -> tuple[tuple[int, int], float, list[tuple[int, int]]]:
        """drill_column's site without reserving it: (top-left, the ore its
        drills can mine, its tiles).

        The column should be able to mine `need` ore: what its drills' mining
        areas hold. It never shares ore with the tiles in `exclude` (other
        drills mine those: two columns on one area drain it twice as fast)
        unless no column that fits keeps clear of them.
        The nearest column that does wins; if none within COLUMN_REACH of the
        nearest one that fits does, the richest of those. Nearest alone put a
        power row's coal drills on the patch edge, overlapping the previous
        row's column, and the calibrated x10 sim ran every boiler dry at
        m5-4345.
        """
        if gd.entity_size(drill) != (3, 3):
            raise CompileError(f"a drill column wants 3x3 drills, not {drill}")
        patch = self.terrain.patch(resource)
        if not patch:
            raise CompileError(f"no {resource} on this map")
        patch_set = set(patch)
        excluded = set(exclude)

        # A column sharing ore only when no other fits (a small patch).
        best: tuple[bool, float, tuple[int, int], list[tuple[int, int]]] | None = None
        for (x0, y0), tiles in self._iter_column_candidates(patch, near, count, patch_set):
            held, shared = self._column_ore(gd, drill, count, x0, y0, patch_set, excluded)
            if held >= need and not shared:
                return (x0, y0), held, tiles
            candidate = (not shared, held, (x0, y0), tiles)
            if best is None or candidate[:2] > best[:2]:
                best = candidate
        if best is None:
            raise CompileError(f"no column of {count} {drill} fits on the {resource} patch")
        return best[2], best[1], best[3]


def _median(points: list[tuple[float, float]], rounds: int = 50) -> tuple[float, float]:
    """The point with the least summed distance to `points` (Weiszfeld)."""
    x = sum(p[0] for p in points) / len(points)
    y = sum(p[1] for p in points) / len(points)
    for _ in range(rounds):
        wx = wy = wsum = 0.0
        for px, py in points:
            d = math.hypot(px - x, py - y)
            if d < 1e-6:
                return (px, py)
            wx, wy, wsum = wx + px / d, wy + py / d, wsum + 1.0 / d
        x, y = wx / wsum, wy / wsum
    return (x, y)


def _ring(cx: int, cy: int, radius: int) -> list[tuple[int, int]]:
    if radius == 0:
        return [(cx, cy)]
    out = []
    for d in range(-radius, radius + 1):
        out.extend([(cx + d, cy - radius), (cx + d, cy + radius)])
        if abs(d) != radius:
            out.extend([(cx - radius, cy + d), (cx + radius, cy + d)])
    return sorted(set(out), key=lambda t: (abs(t[0] - cx) + abs(t[1] - cy), t))


# -- hand crafting -------------------------------------------------------------


@dataclass
class Bootstrap:
    """How to get `targets` into the inventory by hand: mine, smelt, then craft."""

    crafts: list[tuple[str, int]]  # (recipe, times), deepest first
    smelt: dict[str, int]  # plate -> count needed from a furnace
    mine: dict[str, int]  # raw -> count to mine by hand
    missing: dict[str, int]  # items with no hand route (reported, never hidden)


def handcraft(
    gd: GameData,
    tech: techstate.TechState,
    targets: dict[str, int],
    stock: dict[str, int] | None = None,
) -> Bootstrap:
    """Resolve `targets` into hand crafts plus the raw material they need.

    Recursion stops at what the character cannot craft: smelted plates (a
    furnace's job) and mined raws. Whatever is in `stock` is spent first.
    """
    have = dict(stock or {})
    crafts: list[tuple[str, int]] = []
    smelt: dict[str, int] = {}
    mine: dict[str, int] = {}
    missing: dict[str, int] = {}

    def take(item: str, count: int) -> int:
        """Spend from stock; return what is still needed."""
        used = min(have.get(item, 0), count)
        if used:
            have[item] = have.get(item, 0) - used
        return count - used

    def resolve(item: str, count: int, depth: int = 0) -> None:
        need = take(item, count)
        if need <= 0:
            return
        if depth > 12:
            raise CompileError(f"hand-craft recursion too deep at {item!r}")
        if item in HAND_MINED:
            mine[item] = mine.get(item, 0) + need
            return
        if item in SMELTED:
            smelt[item] = smelt.get(item, 0) + need
            return
        recipe = gd.recipes.get(item)
        if (
            recipe is None
            or not gd.hand_craftable(item)
            or item not in tech.unlocked_recipes
            or recipe.result_amount(item) <= 0
        ):
            missing[item] = missing.get(item, 0) + need
            return
        per = recipe.result_amount(item)
        times = int(math.ceil(need / per))
        for ing in recipe.ingredients:
            resolve(ing.name, int(math.ceil(ing.amount * times)), depth + 1)
        crafts.append((item, times))
        extra = int(per * times - need)
        if extra:
            have[item] = have.get(item, 0) + extra

    for item, count in sorted(targets.items()):
        resolve(item, count)
    return Bootstrap(crafts=crafts, smelt=smelt, mine=mine, missing=missing)


def smelting_ore(gd: GameData, smelt: dict[str, int]) -> dict[str, int]:
    """Ore (and intermediate plates) a set of smelted plates needs, recursively."""
    need: dict[str, int] = {}

    def add(plate: str, count: int, depth: int = 0) -> None:
        recipe = gd.recipes.get(plate)
        if recipe is None or depth > 6:
            return
        per = recipe.result_amount(plate) or 1
        times = int(math.ceil(count / per))
        for ing in recipe.ingredients:
            amount = int(math.ceil(ing.amount * times))
            if ing.name in SMELTED:
                add(ing.name, amount, depth + 1)
            else:
                need[ing.name] = need.get(ing.name, 0) + amount

    for plate, count in sorted(smelt.items()):
        add(plate, count)
    return need


def _is_furnace(gd: GameData, name: str) -> bool:
    machine = gd.machines.get(name)
    return machine is not None and machine.kind == "furnace"


def _entity_tiles(gd: GameData, ent: Entity) -> list[tuple[int, int]]:
    """Footprint tiles of a blueprint entity, in its own blueprint coordinates."""
    w, h = gd.entity_size(ent.name, ent.direction)
    x0 = int(math.floor(ent.x - w / 2 + 1e-6))
    y0 = int(math.floor(ent.y - h / 2 + 1e-6))
    return [(x0 + i, y0 + j) for i in range(w) for j in range(h)]


@dataclass
class Module:
    """A blueprint's worth of entities, plus where it ended up on the map."""

    name: str
    entities: list[Entity]
    origin: tuple[int, int] = (0, 0)  # added to every entity position
    inputs: dict[str, float] = field(default_factory=dict)
    outputs: dict[str, float] = field(default_factory=dict)
    layout_complete: bool = True
    note: str = ""
    # Furnaces carry no recipe in a blueprint (the game rejects it); a
    # single-product smelting module records what its furnaces must smelt so
    # the run can set it the way the game does - by feeding them one ore.
    smelt_recipe: str | None = None
    # Product -> stock level at which this module's machines stop (a mall's
    # limited output chest). One-off hardware must not be made forever: the
    # mall otherwise eats the steel the rest of the run needs.
    output_limits: dict[str, int] = field(default_factory=dict)
    # Logistics v1 (campaign C3): the layout's belt ports in module
    # coordinates - input item -> lane head tile (items enter it flowing
    # `port_dir`), and the output lane's tail tile.
    in_ports: dict[str, tuple[int, int]] = field(default_factory=dict)
    out_port: tuple[int, int] | None = None
    port_dir: int = 8
    # Chests (module-coordinate centres) feeding items from the shared bus
    # onto the module's belts through an inserter, because nothing routes
    # them there yet: each one is a layout gap. Centre -> the items.
    tap_chests: dict[tuple[float, float], list[str]] = field(default_factory=dict)
    # A chest the output belt ends in (module coordinates): the observable end.
    sink: tuple[int, int] | None = None

    def as_dict(self) -> dict:
        return {
            "name": self.name,
            "entities": len(self.entities),
            "origin": list(self.origin),
            "inputs": self.inputs,
            "outputs": self.outputs,
            "layout_complete": self.layout_complete,
            "note": self.note,
            **({"output_limits": self.output_limits} if self.output_limits else {}),
        }


# -- the compiler --------------------------------------------------------------


@dataclass
class Config:
    """Everything a compiled run depends on besides the map."""

    planet: str = "nauvis"
    labs: int = 12
    # construction-robotics is not a prerequisite of the silo, but it is what
    # unlocks the blueprint shortcuts (R4) and the bots that build ghosts, so
    # the run researches it: 3000 lab-seconds against the plan's 13000.
    goal_techs: tuple[str, ...] = ("rocket-silo", "construction-robotics")
    start_inventory: dict[str, int] = field(
        default_factory=lambda: {
            "burner-mining-drill": 1,
            "stone-furnace": 1,
            "wooden-chest": 1,
            "pistol": 1,
        }
    )
    researched: frozenset[str] = frozenset()
    plates_target: int = 100  # M2 exit test
    bootstrap_furnaces: int = 4
    bootstrap_drills: int = 2
    #: Ore a bootstrap drill's site should hold (on a map with per-tile amounts;
    #: a patch with no such site gets its richest ones).
    #: The pairs smelt every hand-made plate until the electric smeltery takes
    #: over in M5: ~1200 plates each on the real seed-424242 map, plus what a
    #: fuelled drill mines past its take. The nearest sites are the patch's
    #: edge (~700 ore under a 2x2): live, m5-0381 waited at a drill with none
    #: left, and offline with finite ore M5 stalled at m5-0702.
    pair_min_ore: int = 3000
    #: Game seconds of ore a belted feed's drill column must stand on (at
    #: the rate its consumer uses, on tiles no other drill mines). M5 alone
    #: takes ~133000 game s at the live x10 clock (calibrated sim): a power
    #: row's coal column on the patch edge ran dry at m5-4345, 115000 s in.
    feed_horizon_s: float = 200_000.0
    #: Hand-made red science for the first research: None is what the two
    #: technologies need (10 + 25 units, one pack each) and a few spare, a number
    #: overrides it.
    red_packs: int | None = None
    use_blueprints: bool = True  # stamp modules once construction-robotics is in
    monitor_chest: str = "wooden-chest"
    #: The hand-craft restriction. Once `automation` is researched, a shopping
    #: item whose hand crafting (its whole recipe tree, for the count asked)
    #: would take longer than this many seconds is made in an assembler cell
    #: instead of by the character. None turns the policy off. Before
    #: `automation` there is no alternative and hand crafting is unrestricted.
    #: 25 s (with an 8-machine cell) is the sim-tuned default: on the real
    #: seed-424242 map it cut M5's hand crafting from 1455 s to ~700 s and
    #: M5 from 11004 s to ~10200 s; 30 s saved less, 10-15 s added more GUI
    #: steps than they saved (live/PROGRESS.md, "hand-craft policy").
    hand_craft_limit: float | None = 25.0
    #: Logistics v1 (campaign C3): M5's red science and labs are belted - the
    #: red packs ride a routed belt to the labs and on into a chest the run
    #: watches, the modules' poles are wired to the plant, and only the
    #: plates still come off the shared bus through taps (layout gaps).
    belt_logistics: bool = True
    #: Assembling machines the cell may grow to (built four to a pole).
    cell_machines: int = 8
    #: Route-aware reordering of build layers (live/routeopt.py, campaign C10 step 2).
    route_opt: bool = True
    #: C4 m5-2819: the plates the run's hands take come from belted smelting
    #: columns of their own that end in a chest (Compiler.hand_feeders), not
    #: from the monitor chest, which only the simulator fills. A map with no
    #: room for their drill columns compiles without them (a layout gap).
    hand_columns: bool = True


#: Researched with hand-made science at the end of M3 (what M5 needs first).
M3_TECHS = ("automation", "electric-mining-drill")

#: The hand-craft restriction applies from this technology on: it unlocks the
#: assembling machine, the first alternative to the character's hands.
HAND_CRAFT_GATE = "automation"
#: What the assembler cell is built from. assembling-machine-2 would be 1.5x
#: faster but costs steel and needs automation-2 (green science), so the
#: cell stays on the first machine.
CELL_MACHINE = "assembling-machine-1"
CELL_POLE = "small-electric-pole"
#: One cell block: four 3x3 machines around one small pole whose 5x5 supply
#: area touches all four. (dx, dy) of each machine's top-left tile and the
#: pole's tile, in a 7x6 block.
CELL_BLOCK_MACHINES = ((0, 0), (4, 0), (0, 3), (4, 3))
CELL_BLOCK_POLE = (3, 2)
CELL_BLOCK_W, CELL_BLOCK_H = 7, 6


class Compiler:
    """Builds the mission for one run. One instance compiles one mission."""

    def __init__(
        self,
        terrain: SimMap | None = None,
        gd: GameData | None = None,
        config: Config | None = None,
    ):
        self.gd = gd or gamedata.load()
        source = terrain or SimMap.nauvis_like()
        self._source = source
        # The compiler owns a copy: clearing a block or chopping a tree is a
        # projection of what the run will have done by that point, and the
        # caller's map must not change underneath it.
        self.terrain = SimMap(
            resources=dict(source.resources),
            water=set(source.water),
            trees=dict(source.trees),
            rocks=dict(source.rocks),
            amounts=dict(source.amounts),
            boxes=dict(source.boxes),
            nests=list(source.nests),
            nest_clearance=source.nest_clearance,
        )
        self.cfg = config or Config()
        self.sites = SiteBook(self.terrain)
        self.stock: dict[str, int] = dict(self.cfg.start_inventory)
        self.researched: set[str] = set(self.cfg.researched)
        self.pos: tuple[float, float] = (0.0, 0.0)
        self.steps: list[m.Step] = []
        #: The footprint the current placement builds (walk_to's `seal`).
        self._seal: frozenset[tuple[int, int]] = frozenset()
        self.layout_gaps: list[str] = []
        self.notes: list[str] = []
        self._n = 0
        self._milestone = "M0"
        self._bus_chest: tuple[float, float] | None = None
        self._bus_chest_step: m.Step | None = None
        # Logistics v1 (C4, m5-2819): plate -> the chest a belted smelting
        # column of its own fills, where the run's hands take that plate.
        self.plate_chests: dict[str, tuple[float, float]] = {}
        # The plates that get such a column: the hands take them there, so the
        # bus smeltery makes no hand allowance of them (extend_smeltery).
        self.hand_plates: frozenset[str] = frozenset()
        # The tile in front of each belted module's input port: where that
        # lane's belt has to come in, so no pole may stand there.
        self.port_fronts: set[tuple[int, int]] = set()
        # (drill, furnace, plate) pairs from M2: they mine and smelt on their
        # own, so later milestones only have to fuel them and take the output.
        self.pairs: list[tuple[tuple[float, float], tuple[float, float], str]] = []
        self.furnace_pool: dict[str, list[tuple[float, float]]] = {}
        # Ore each bootstrap drill has been asked for (harvest), against what
        # the map says lies under it.
        self.pair_mined: dict[tuple[float, float], float] = {}
        self.rocket_modules: list[Module] = []
        self.has_roboport = False
        # Mining capacity already installed, per resource, so a later
        # milestone only adds what it is actually short of.
        self.mining_rate: dict[str, float] = {}
        # Smelting capacity installed, per plate, for the same reason.
        self.smelter_rate: dict[str, float] = {}
        # Plates whose smelting column is actually *built* (not just planned),
        # so the run can take them out of the monitor chest.
        self.smelter_built: dict[str, float] = {}
        # Cumulative ore demand, so the drills grow with the whole base.
        self.ore_need: dict[str, float] = {}
        self.modules: list[Module] = []
        # One steam plant, extended as the factory's draw grows.
        self.power_plant: dict | None = None
        # Belt-fed boiler rows (power_row), each on its own shore, and the
        # land behind them that later rows grow into (kept free of routes).
        self.power_rows: list[dict] = []
        self.power_growth: set[tuple[int, int]] = set()
        self.power_capacity = 0.0
        # Electric draw of things placed outside a module (mining drills, the
        # silo), so the power plant can be sized for the whole base.
        self.extra_watts = 0.0
        self._supply_depth = 0
        # Where M3 put the first lab (M5 feeds it the packs for logistics).
        self.first_lab: tuple[float, float] | None = None
        # Tiles under buildings this mission has placed: nobody can stand there.
        self.built: set[tuple[int, int]] = set()
        #: Crafting machine (name) placed at each centre: its recipe picker
        #: lists only what it can craft, which fixes the slot set_recipe clicks.
        self.machine_at: dict[tuple[float, float], str] = {}
        # The part of `built` the character walks across (belts and their
        # kin, simworld.walk_over): no place to stand, but no wall either.
        self.walk_over: set[tuple[int, int]] = set()
        # Ore tiles in the mining area of a drill this mission placed. The
        # drill spends them at its own pace, so the hands must not plan on
        # them: an electric drill's 5x5 area reaches a tile past its body, and
        # offline (C3b) a hand-mining order named a copper tile red science's
        # drill column had already emptied (m5-4055, out of reach).
        self.drilled: set[tuple[int, int]] = set()
        # Every pole this mission placed (centres), for wiring new ones in.
        self.poles: list[tuple[float, float]] = []
        # The poles really on a wire to the plant: everything but the legacy
        # ``connected`` modules' own poles (whose power the sim assumes).
        self.wired_poles: list[tuple[float, float]] = []
        # Logistics v1: belts routed between modules (place steps emitted).
        self.routes: list[dict] = []
        # The assembler cell: machines with the recipe they are set to and
        # whether an order is loaded in them; orders started and not taken.
        self.cell: list[dict] = []
        self.cell_blocks: list[tuple[int, int]] = []
        self.cell_orders: list[dict] = []
        self.cell_log: list[dict] = []
        self._building_cell = False
        self._cell_unpowered_noted = False
        # Projected hand-craft seconds (craft steps), for the run report.
        self.hand_seconds = 0.0
        # The first steam plant's boiler is hand-fuelled; until power_module
        # puts wired boilers on the bus, the cell's draw comes out of it.
        self.boiler: tuple[float, float] | None = None
        self.boiler_joules = 0.0
        self.grid_fed = False
        # Most coal each hand-fuelled burner may hold, assuming it burnt none
        # (by its centre). While a plain insert keeps this within the fuel
        # slot's one stack it cannot overflow; past that the burner is topped
        # up to a level instead (`insert`).
        self.fuel_bound: dict[tuple[float, float], int] = {}

    # -- step emission helpers -------------------------------------------

    def _id(self, tag: str) -> str:
        self._n += 1
        return f"{self._milestone.lower()}-{self._n:04d}-{tag}"

    def emit(self, kind: str, params: dict, expect: list[m.Condition], **kw) -> m.Step:
        step = m.Step(
            id=self._id(kw.pop("tag", kind)),
            kind=kind,
            params=params,
            expect=expect,
            milestone=self._milestone,
            **kw,
        )
        self.steps.append(step)
        return step

    def walk_to(
        self,
        x: float,
        y: float,
        reach: float = 6.0,
        tol: float = 2.0,
        stand_off: float = 0.0,
        seal: frozenset[tuple[int, int]] = frozenset(),
    ) -> None:
        """Walk to where the next action can be performed, if we are not there.

        `stand_off` is how far from the target to stand. It is not cosmetic:
        the character has collision, so standing *on* a build site makes the
        placement click land on the character and nothing gets built (seen
        live - the read-back reported "found character instead").

        `seal` is the footprint the action is about to build: the spot must
        not be walled in once it stands (see `free_after`).
        """
        self._seal = seal
        try:
            dist = math.hypot(self.pos[0] - x, self.pos[1] - y)
            if stand_off <= dist <= reach and self.free_after(*self.pos):
                return
            self._walk_to(x, y, reach, tol, stand_off)
        finally:
            self._seal = frozenset()

    def _walk_to(self, x: float, y: float, reach: float, tol: float, stand_off: float) -> None:
        dist = math.hypot(self.pos[0] - x, self.pos[1] - y)
        if dist < 1e-6:
            ux, uy = 1.0, 0.0
        else:
            ux, uy = (self.pos[0] - x) / dist, (self.pos[1] - y) / dist
        tx, ty = self.standing_spot(
            (x, y), (round(x + ux * stand_off, 2), round(y + uy * stand_off, 2)), stand_off, reach
        )
        self.emit(
            "walk",
            {"x": tx, "y": ty},
            [m.near(tx, ty, tol)],
            timeout=240.0,
        )
        self.pos = (tx, ty)

    #: Half the character's collision box plus a little: a standing spot needs
    #: this much free ground on every side.
    STAND_MARGIN = 0.3

    def can_stand(self, x: float, y: float) -> bool:
        """Is (x, y) ground the character can be on: no water, building or rock?

        Trees do not count. A trunk is a fifth of a tile wide and the walker
        slips between two neighbours (live/livenav.py), while in a forest
        every tile has one - ruling them out would leave nowhere to stand.
        """
        margin = self.STAND_MARGIN
        for cx in {math.floor(x - margin), math.floor(x + margin)}:
            for cy in {math.floor(y - margin), math.floor(y + margin)}:
                if self.stand_blocked((cx, cy)):
                    return False
        return True

    def stand_blocked(self, tile: tuple[int, int]) -> bool:
        """Is `tile` under something to keep off (a belt carries the character away)?"""
        return tile in self.built or tile in self.terrain.water or tile in self.terrain.rocks

    def walk_blocked(self, tile: tuple[int, int]) -> bool:
        """Is `tile` under something the character cannot walk through?"""
        return self.stand_blocked(tile) and tile not in self.walk_over

    def can_reach(self, x: float, y: float) -> bool:
        """Can the character stand at (x, y) *and* walk there from where it is?

        Open ground is not enough: run-20261212-112517 aimed m5-0361-walk at
        two free tiles that four drills it had just placed closed in on every
        side, and the walk ended 1.9 tiles short four times
        (:func:`live.simworld.walled_in` has the measurement).
        """
        return (
            self.can_stand(x, y)
            and not walled_in(self.walk_blocked, (x, y), self.pos)
            and self.free_after(x, y)
        )

    #: Where no walk ends: the pocket check's origin for "can still get out".
    _FAR = (1e9, 1e9)

    def free_after(self, x: float, y: float) -> bool:
        """Is (x, y) still open ground (not a pocket) once the footprint the
        current action builds (`_seal`) stands too?

        Live run-20261214-075355, m5-0608: a power row's pole went into the
        one-tile gap between two engine columns while the character stood in
        that gap, the poles above and below closed it, and m5-0609-walk
        failed from inside it four times. Each spot was reachable when it was
        chosen; what sealed it was the building placed from there.
        """
        seal = self._seal
        if not seal:
            return True

        def blocked(tile: tuple[int, int]) -> bool:
            return tile in seal or self.walk_blocked(tile)

        return not walled_in(blocked, (x, y), self._FAR)

    def standing_spot(
        self,
        target: tuple[float, float],
        wanted: tuple[float, float],
        stand_off: float,
        reach: float,
    ) -> tuple[float, float]:
        """Where to stand to act on `target`: `wanted` if that is open ground.

        `wanted` is the point `stand_off` from the target on the line back to
        where the character is. Nothing guaranteed it was ground: live
        (2026-12-12) the spot for fuelling the boiler, approached from the
        east, was *inside* the steam engine next to it, and the walk ended
        2.1 tiles short three times. When the wanted point is taken, the
        open point nearest to it that is still between `stand_off` and
        `reach` from the target is used instead. "Open" includes reachable
        on foot from where the character is: a free spot walled in by
        buildings is as unreachable as one inside a building
        (:meth:`can_reach`). With no reachable point at all the nearest open
        one (or the wanted one) stands and a note says so: the walker then
        stops at the nearest ground it finds, which is what every walk did
        before.
        """
        if self.can_reach(*wanted):
            return wanted
        spot = self.reachable_spot(target, wanted, stand_off, reach)
        if spot is not None:
            return spot
        self.notes.append(
            f"no ground reachable on foot within {reach} of {target}; walking towards {wanted}"
        )
        open_spots = self._open_spots(target, wanted, stand_off, reach)
        return open_spots[0] if open_spots else wanted

    def _open_spots(
        self,
        target: tuple[float, float],
        wanted: tuple[float, float],
        stand_off: float,
        reach: float,
    ) -> list[tuple[float, float]]:
        """Ground to stand on between `stand_off` and `reach` of `target`,
        nearest `wanted` first."""
        spots: list[tuple[float, tuple[float, float]]] = []
        rings = max(1, int((reach - 0.5 - stand_off) / 0.5) + 1)
        for ring in range(rings):
            radius = stand_off + 0.5 * ring
            for turn in range(24):
                angle = math.tau * turn / 24
                spot = (
                    round(target[0] + radius * math.cos(angle), 2),
                    round(target[1] + radius * math.sin(angle), 2),
                )
                if self.can_stand(*spot):
                    spots.append((math.hypot(spot[0] - wanted[0], spot[1] - wanted[1]), spot))
        spots.sort()
        return [spot for _, spot in spots]

    def reachable_spot(
        self,
        target: tuple[float, float],
        wanted: tuple[float, float],
        stand_off: float,
        reach: float,
    ) -> tuple[float, float] | None:
        """The open spot nearest `wanted` that the character can walk to, or None."""
        for spot in self._open_spots(target, wanted, stand_off, reach):
            if not walled_in(self.walk_blocked, spot, self.pos) and self.free_after(*spot):
                return spot
        return None

    def checkpoint(self, name: str, expect: list[m.Condition]) -> None:
        self.emit("checkpoint", {"name": name}, expect, retries=0, tag="checkpoint")

    # -- primitive wrappers (each carries its own read-back) --------------

    def craft(self, item: str, count: int, recipe: str | None = None) -> None:
        params: dict = {"item": item, "count": count}
        if recipe:
            params["recipe"] = recipe
        # The search for a recipe's name can list others first ("inserter"
        # shows the burner inserter first: live m5-0556 crafted those).
        unlocked = techstate.TechState(gd=self.gd, researched=frozenset(self.researched))
        slot = craftsearch.result_slot(recipe or item, unlocked.unlocked_recipes)
        if slot is None:
            raise CompileError(f"the crafting search for {recipe or item!r} does not show it")
        if slot != (0, 0):
            params["slot"] = list(slot)
        target = self.stock.get(item, 0) + count
        # The delta is the honest check: an absolute count can pass on stock
        # that was already there, and the projected stock can drift (a cleared
        # rock hands out stone, a craft rounds up).
        self.emit(
            "craft",
            params,
            [m.item_delta(item, at_least=count), m.has_item(item, count)],
            timeout=600.0,
        )
        self.stock[item] = target
        rec = self.gd.recipes[recipe or item]
        self.hand_seconds += math.ceil(count / (rec.result_amount(item) or 1)) * rec.energy
        for ing in self.gd.recipes[recipe or item].ingredients:
            per = self.gd.recipes[recipe or item].result_amount(item) or 1
            times = int(math.ceil(count / per))
            self.stock[ing.name] = max(0, self.stock.get(ing.name, 0) - int(ing.amount * times))

    def mine_resource(self, resource: str, count: int) -> None:
        tile = self.mining_tile(resource, count)
        self.walk_to(tile[0] + 0.5, tile[1] + 0.5, reach=2.2, tol=1.5, stand_off=1.6)
        self._spend_by_hand(resource, tile, count)
        target = self.stock.get(resource, 0) + count
        self.emit(
            "mine_resource",
            {
                "resource": resource,
                "count": count,
                "x": tile[0] + 0.5,
                "y": tile[1] + 0.5,
            },
            [m.item_delta(resource, at_least=count), m.has_item(resource, count)],
            timeout=max(120.0, count * 6.0),
        )
        self.stock[resource] = target

    def _spend_by_hand(self, resource: str, tile: tuple[int, int], count: int) -> None:
        """Take `count` ore off the compiler's map, as the hands will: the named
        tile first, then the nearest free ones in reach (live/actions.py moves
        on the same way). Without this the next order named a tile the hands
        had already emptied, and the game (and the simulator) went elsewhere."""
        minable = self.gd.minables.get(resource)
        if minable is None or minable.infinite or not self.terrain.amounts:
            return
        cycles = math.ceil(count / (minable.amount(resource) or 1))
        spent = self.terrain.take(tile, cycles)
        reach = self.gd.character.resource_reach_distance + 1.0
        while spent < cycles:
            nxt = self.terrain.nearest(resource, *self.pos, exclude=self.built | self.drilled)
            if (
                nxt is None
                or math.hypot(nxt[0] + 0.5 - self.pos[0], nxt[1] + 0.5 - self.pos[1]) > reach
            ):
                break
            spent += self.terrain.take(nxt, cycles - spent)

    #: Ore tiles tried, nearest first, for one that can be stood beside.
    MINING_TILE_CANDIDATES = 64

    #: Tiles within this distance of the named one are in the hands' reach
    #: from any standing spot (stand-off 1.6, resource reach 2.7 + 1).
    MINING_NEAR = 2.0

    def mining_tile(self, resource: str, count: int = 1) -> tuple[int, int]:
        """The nearest `resource` tile the hands can mine `count` ore at.

        Never one under a building: the game's cursor selects the building
        there, and holding the mine button picks it up (the old choice sent
        the hands under M5's own drills 12 times). One with ground in reach
        that the character can walk to: the nearest free copper tile can be a
        gap between electric drills. And, with finite ore, one with `count`
        ore on the free tiles around it: a 14-ore tile beside the drills took
        a 67-ore order (m5-0657, offline).
        """
        tiles = [
            t for t in self.terrain.patch(resource) if t not in self.built and t not in self.drilled
        ]
        if not tiles:
            raise CompileError(f"no {resource} on this map")
        tiles.sort(key=lambda t: (t[0] + 0.5 - self.pos[0]) ** 2 + (t[1] + 0.5 - self.pos[1]) ** 2)
        reachable: list[tuple[int, int]] = []
        for tile in tiles[: self.MINING_TILE_CANDIDATES]:
            target = (tile[0] + 0.5, tile[1] + 0.5)
            near = math.hypot(target[0] - self.pos[0], target[1] - self.pos[1]) <= 2.2
            if not near and self.reachable_spot(target, target, 1.6, 2.2) is None:
                continue
            if self._ore_near(resource, tile) >= count:
                return tile
            reachable.append(tile)
        self.notes.append(f"no {resource} tile near {self.pos} has {count} ore in reach on foot")
        return reachable[0] if reachable else tiles[0]

    def _ore_near(self, resource: str, tile: tuple[int, int]) -> float:
        """Ore on the free `resource` tiles within MINING_NEAR of `tile`."""
        r = int(math.ceil(self.MINING_NEAR))
        total = 0.0
        for dx in range(-r, r + 1):
            for dy in range(-r, r + 1):
                t = (tile[0] + dx, tile[1] + dy)
                if math.hypot(dx, dy) > self.MINING_NEAR or t in self.built or t in self.drilled:
                    continue
                if self.terrain.resources.get(t) == resource:
                    total += self.terrain.amount(t)
        return total

    def clear_block(self, x0: int, y0: int, w: int, h: int) -> None:
        """Mine the trees and rocks inside a block so placements can land."""
        for tile, name in self.sites.natural_in(x0, y0, w, h):
            self.mine_natural(tile, name, "clear")

    def mine_natural(
        self, tile: tuple[int, int], name: str, tag: str, expect: list | None = None
    ) -> None:
        """Walk to the tree or rock on `tile` and mine it.

        The check reads where the thing stands, not where the cursor points,
        and by no name: a map without names calls every tree a tree-01, so a
        named check passed while live m5-0724's tree-04 still stood. When the
        aim had to leave the trunk (another tree's selection box covers it),
        the step carries the trunk as `tx`/`ty` and is walked to from there;
        otherwise the step is what it always was (checkpoints still resume).
        """
        cx, cy = self.terrain.aim(tile)
        px, py = self.terrain.position(tile)
        params: dict = {"x": cx, "y": cy, "tol": 0.45}
        wx, wy = cx, cy
        # The live action looks for what it mines within `tol` of x/y unless
        # the step names the trunk: a tile-centre aim at a tree standing
        # further off than that found nothing (live m5-0847-clear, a trunk
        # 0.48 from its tile's centre).
        far = math.hypot(px - cx, py - cy) > params["tol"]
        if far or (cx, cy) not in ((tile[0] + 0.5, tile[1] + 0.5), (px, py)):
            params.update(tx=px, ty=py)
            wx, wy = px, py
        self.walk_to(wx, wy, reach=2.2, tol=1.5, stand_off=1.6)
        tol = 0.45 if tile in self.terrain.boxes else 0.75
        self.emit(
            "mine",
            params,
            [m.no_entity_at(px, py, tol), *(expect or [])],
            tag=tag,
            timeout=90.0,
        )
        self._consume_natural(tile, name)

    def _consume_natural(self, tile: tuple[int, int], name: str) -> None:
        """Record that the run has mined this tree/rock, and bank its yield."""
        self.terrain.trees.pop(tile, None)
        self.terrain.rocks.pop(tile, None)
        for res in self.gd.minables[name].results if name in self.gd.minables else ():
            self.stock[res.name] = self.stock.get(res.name, 0) + int(res.amount)

    @staticmethod
    def _place_params(
        entity: str,
        cx: float,
        cy: float,
        direction: int,
        connected: bool,
        belted: bool,
        kind: str | None,
        filters: list[str] | None,
    ) -> dict:
        params: dict = {"entity": entity, "x": cx, "y": cy, "direction": direction}
        if connected:
            params["connected"] = True
        if belted:
            params["belted"] = True
        if kind:
            params["type"] = kind
        if filters is not None:
            params["filters"] = list(filters)
        return params

    def _record_placed_entity(
        self,
        entity: str,
        cx: float,
        cy: float,
        footprint: set[tuple[int, int]],
        connected: bool,
        belted: bool,
    ) -> None:
        self.built.update(footprint)
        if entity in self.gd.machines or entity in self.gd.silos:
            self.machine_at[(cx, cy)] = entity
        if walk_over(entity):
            self.walk_over.update(footprint)
        if entity in self.gd.drills:
            self.drilled.update(mining_area(entity, cx, cy, self.gd))
        if self._burner(entity):
            # Empty when placed; a belt's inserter may fuel it on its own, so
            # a belted burner is only ever topped up to a level.
            self.fuel_bound[(cx, cy)] = self._stack(FUEL) if belted else 0
        if entity in self.gd.poles:
            self.poles.append((cx, cy))
            if not connected:
                self.wired_poles.append((cx, cy))

    def place(
        self,
        entity: str,
        tile: tuple[int, int],
        direction: int = 0,
        connected: bool = False,
        recipe: str | None = None,
        tag: str = "place",
        belted: bool = False,
        kind: str | None = None,
        filters: list[str] | None = None,
    ) -> tuple[float, float]:
        """Place `entity` with its top-left footprint tile on `tile`.

        The footprint is the one the entity has facing `direction` (a boiler
        turned east is 2x3, not 3x2), and the step's x/y are its true center.
        """
        cx, cy = self.gd.entity_center(entity, tile[0], tile[1], direction)
        item = self.gd.entities[entity].item if entity in self.gd.entities else entity
        w, h = self.gd.entity_size(entity, direction)
        footprint = {(tile[0] + i, tile[1] + j) for i in range(w) for j in range(h)}
        # Stand well clear and arrive accurately: the walk's tolerance has to
        # be smaller than the stand-off, or the character can end up on the
        # build site anyway (its collision then blocks the placement).
        self.walk_to(
            cx,
            cy,
            reach=7.0,
            tol=1.0,
            stand_off=3.0 + max(w, h) / 2,
            seal=frozenset() if walk_over(entity) else frozenset(footprint),
        )
        params = self._place_params(entity, cx, cy, direction, connected, belted, kind, filters)
        self.emit(
            "place",
            params,
            [
                # Only assert a direction when we asked for one: a chest has
                # no direction to store, and the memory reader correctly
                # reports None - which is UNKNOWN, not a pass (seen live).
                m.entity_at(entity, cx, cy, 0.6, direction=direction or None),
                m.item_delta(item, at_most=-1),
            ],
            tag=tag,
            timeout=60.0,
        )
        self.stock[item] = max(0, self.stock.get(item, 0) - 1)
        self._record_placed_entity(entity, cx, cy, footprint, connected, belted)
        if recipe is not None:
            self.set_recipe((cx, cy), recipe)
        return (cx, cy)

    def seed_furnace(self, pos: tuple[float, float], plate: str) -> None:
        """Give a furnace its recipe the only way the game allows: feed it ore.

        R2 validated that the recipe a furnace adopts is readable straight out
        of memory, so this is a configuration step with a real read-back.
        """
        ore = self.gd.recipes[plate].ingredients[0].name
        self.ensure_item(ore, 1)
        self.walk_to(pos[0], pos[1], reach=7.0, tol=2.0, stand_off=3.0)
        self.emit(
            "insert",
            {"x": pos[0], "y": pos[1], "item": ore, "count": 1},
            [m.entity_recipe(pos[0], pos[1], plate, product=plate), m.item_delta(ore, at_most=-1)],
            tag="seed",
            timeout=90.0,
        )
        self.stock[ore] = max(0, self.stock.get(ore, 0) - 1)

    def set_recipe(
        self, pos: tuple[float, float], recipe: str, limit: dict[str, int] | None = None
    ) -> None:
        params: dict = {"x": pos[0], "y": pos[1], "recipe": recipe}
        if limit:
            params["limit"] = dict(limit)
        slot = self.picker_slot(pos, recipe)
        if slot is not None and slot != (0, 0):
            params["slot"] = list(slot)
        self.emit(
            "set_recipe",
            params,
            [m.entity_recipe(pos[0], pos[1], recipe)],
            tag="recipe",
            timeout=90.0,
        )

    def picker_slot(self, pos: tuple[float, float], recipe: str) -> tuple[int, int] | None:
        """(column, row) of `recipe` in the recipe picker of the machine at `pos`.

        The picker's search can list others first ("inserter" shows the
        burner inserter first: live m5-1551 set that). None when the machine
        has no picker the table models (the silo) or the table does not know
        the recipe; a known recipe the search hides is a compile error.
        """
        machine = self.gd.machines.get(self.machine_at.get(pos, CELL_MACHINE))
        if machine is None or recipe not in craftsearch.table():
            return None
        unlocked = techstate.TechState(gd=self.gd, researched=frozenset(self.researched))
        shown = craftsearch.picker_unlocked(
            unlocked.unlocked_recipes,
            machine.categories,
            lambda r: self.gd.recipes[r].category if r in self.gd.recipes else None,
        )
        slot = craftsearch.result_slot(recipe, shown)
        if slot is None:
            raise CompileError(f"the recipe picker's search for {recipe!r} does not show it")
        return slot

    def insert(
        self, pos: tuple[float, float], item: str, count: int, product: str | None = None
    ) -> None:
        self.walk_to(pos[0], pos[1], reach=7.0, tol=2.0, stand_off=3.0)
        if item == FUEL and pos in self.fuel_bound:
            bound = self.fuel_bound[pos] + count
            if bound > self._stack(FUEL):
                # The slot may overflow: a burner that idles burns less than
                # its charge, so the harvest rounds' coal piles up (model M5,
                # m5-0873: the first iron furnace held 50 coal and the next 5
                # stayed in the hand). Top it up to what this round needs.
                self.fill(pos, count)
                return
            self.fuel_bound[pos] = bound
        # "at least one of it is in there" plus "exactly this much left my
        # hands": a burner eats its fuel while we watch, so demanding the full
        # count still be inside it double-feeds on the retry. Ore going into a
        # furnace names its plate (`product`): what was smelted already counts.
        self.emit(
            "insert",
            {"x": pos[0], "y": pos[1], "item": item, "count": count},
            [
                m.entity_contains(pos[0], pos[1], item, 1, product=product),
                m.item_delta(item, at_most=-count),
            ],
            tag="insert",
            timeout=90.0,
        )
        self.stock[item] = max(0, self.stock.get(item, 0) - count)

    def fill(self, pos: tuple[float, float], level: int, tag: str = "insert") -> None:
        """Top a burner's coal up to `level`, read off the entity live.

        Only "some coal is in it" is checked: what goes in is `level` minus
        what it holds, which the plan cannot know.
        """
        self.emit(
            "insert",
            {"x": pos[0], "y": pos[1], "item": FUEL, "count": level, "fill_to": level},
            [m.entity_contains(pos[0], pos[1], FUEL, 1)],
            tag=tag,
            timeout=90.0,
        )
        # Worst case for the hands: all of it went in.
        self.stock[FUEL] = max(0, self.stock.get(FUEL, 0) - level)
        if pos in self.fuel_bound:
            self.fuel_bound[pos] = max(self.fuel_bound[pos], level)

    def take(self, pos: tuple[float, float], item: str, count: int) -> None:
        self.walk_to(pos[0], pos[1], reach=7.0, tol=2.0, stand_off=3.0)
        target = self.stock.get(item, 0) + count
        self.emit(
            "take",
            {"x": pos[0], "y": pos[1], "item": item, "count": count},
            [m.item_delta(item, at_least=count), m.has_item(item, count)],
            tag="take",
            timeout=90.0,
        )
        self.stock[item] = target

    def research_timeout(self, tech: str) -> float:
        """How long this technology can take with the planned lab fleet.

        From the technology's own cost and the lab count, times three for
        starved labs and power dips - a flat timeout either gives up on
        `rocket-silo` (1000 units at 60 s = 5000 s of lab time even at full
        speed) or waits uselessly long on a 10-unit one.
        """
        spec = self.gd.techs[tech]
        if spec.unit_count is None:
            return 900.0
        speed = self.gd.labs["lab"]["speed"] * max(1, self.cfg.labs)
        return max(900.0, 3.0 * spec.unit_count * spec.unit_time / speed)

    def research(self, tech: str, timeout: float | None = None, wait: bool = True) -> None:
        """Queue a technology and (unless `wait` is off) wait for it to finish.

        With `wait` off the caller queues several technologies and then waits
        for each with :meth:`await_researched`: a tech clicked while another
        is running goes to the back of the game's research queue, so the labs
        never idle for the up to two minutes an autosave takes to confirm the
        first one. Trigger techs cannot be queued and always wait.

        A 2.0 trigger tech cannot be queued at all - the run has to do the
        thing (produce 50 plates, craft a lab, put a pumpjack on crude) - so
        this only waits for it, and the milestone that performs the trigger is
        the one that calls it.
        """
        spec = self.gd.techs[tech]
        if timeout is None:
            timeout = self.research_timeout(tech)
        if spec.trigger:
            what = spec.trigger.get("item") or spec.trigger.get("entity")
            self.notes.append(
                f"{tech} is a trigger tech: {spec.trigger['type']} "
                f"{what} x{spec.trigger.get('count', 1)}"
            )
            self.wait_for([m.researched(tech)], timeout=min(timeout, 900.0), poll=15.0)
            self.researched.add(tech)
            return
        self.emit("research", {"tech": tech}, [m.researching(tech)], tag="research")
        if spec.unit_count and self.first_lab is not None:
            # The first lab runs off the hand-fuelled boiler (one lab: the
            # fleet comes with the wired plant).
            lab = self.gd.labs["lab"]
            self.boiler_joules -= (
                spec.unit_count * spec.unit_time / lab["speed"] * lab["energy_usage"]
            )
        if wait:
            self.await_researched(tech, timeout)

    def await_researched(self, tech: str, timeout: float | None = None) -> None:
        """Wait for a technology that has been queued to finish."""
        if timeout is None:
            timeout = self.research_timeout(tech)
        if self.cell:
            # Before the hand-craft cell the boiler carries one lab, whose
            # draw research() charges; M3's 40 coal cover it (and M1-M3 keep
            # their steps, so their checkpoints resume).
            self.boiler_topup()
        self.emit(
            "wait",
            {"poll": 20.0},
            [m.researched(tech)],
            tag=f"wait-{tech}",
            timeout=timeout,
            retries=0,
        )
        self.researched.add(tech)

    def rate_check(self, item: str, rate: float, window: float = 600.0, slack: float = 0.85):
        """The milestone exit test: did the factory make `rate` x `window`?

        A ``wait`` step stops as soon as its expectation passes, so "produced
        N since this step started, within `window` seconds" is exactly a rate
        measurement: pass means at or above plan, a timeout means below it.
        """
        want = round(rate * window * slack, 2)
        self.emit(
            "wait",
            {"poll": 30.0},
            [m.production_delta(item, want)],
            tag=f"rate-{item}",
            timeout=window,
            retries=0,
        )
        self.notes.append(
            f"rate check: {item} >= {want:g} in {window:g}s ({slack:.0%} of the planned {rate:g}/s)"
        )

    #: A wait sees entities within 24 tiles of the character (the live
    #: snapshot, actions.LiveBackend): one further than VIEW is walked to
    #: within VIEW_WALK, which a walk's 2-tile tolerance keeps inside 24.
    VIEW = 23.0
    VIEW_WALK = 20.0

    def wait_for(self, expect: list[m.Condition], timeout: float, poll: float = 5.0) -> None:
        # A wait reads the entity it names from where the character stands.
        # Live, m5-0558 (run-20261214-044820) waited on a cell assembler from
        # the stone patch 140 tiles away: "no entity within 0.6", four times.
        # The sim sees every entity, so only the plan can keep this honest.
        for cond in expect:
            if cond.kind != "near" and "x" in cond.args and "y" in cond.args:
                x, y = float(cond.args["x"]), float(cond.args["y"])
                if math.hypot(x - self.pos[0], y - self.pos[1]) > self.VIEW:
                    self.walk_to(x, y, reach=self.VIEW_WALK, tol=2.0, stand_off=3.0)
        self.emit("wait", {"poll": poll}, expect, tag="wait", timeout=timeout, retries=0)

    # -- smelting by hand (the bootstrap's furnace loop) -------------------

    ORE_PER_LOAD = 50  # a stone furnace's source slot is one stack

    def smelt(self, furnaces: list[tuple[float, float]], plate: str, count: int) -> None:
        """Feed ore to hand-placed furnaces in stack-sized loads and collect plates.

        A furnace keeps the recipe of the first ore it ever sees, so iron and
        copper need separate furnaces; the caller passes the right ones.
        """
        if not furnaces:
            raise CompileError(f"no furnace assigned for {plate}")
        recipe = self.gd.recipes[plate]
        ore = recipe.ingredients[0].name
        per_craft = recipe.result_amount(plate) or 1
        ore_each = recipe.ingredients[0].amount
        per_load = max(1, int(self.ORE_PER_LOAD * per_craft / ore_each))
        left = count
        while left > 0:
            loads = []
            for pos in furnaces:
                if left <= 0:
                    break
                plates = min(per_load, left)
                load = int(math.ceil(plates * ore_each / per_craft))
                loads.append((pos, load, plates))
                left -= plates
            if not loads:
                break
            self.ensure_item(ore, sum(load for _, load, _ in loads))
            # One coal is 4 MJ and a stone furnace draws 90 kW, so a 50-ore
            # load needs about 4; round up and keep a spare.
            fuel = {pos: self.fuel_for(plates * recipe.energy, 90_000) for pos, _, plates in loads}
            self.ensure_fuel(sum(fuel.values()))
            for pos, load, _plates in loads:
                self.insert(pos, FUEL, fuel[pos])
                self.insert(pos, ore, load, product=plate)
            for pos, _load, plates in loads:
                self.wait_for(
                    [m.entity_contains(pos[0], pos[1], plate, plates)],
                    timeout=max(180.0, plates * recipe.energy * 3),
                    poll=5.0,
                )
                self.take(pos, plate, plates)

    # -- M1: the action primitives, each verified by read-back ------------

    def milestone_m1(self) -> None:
        """Exercise every primitive once, on a fresh map, with read-back checks.

        This is the M1 exit test: craft, place, rotate, insert, take, mine,
        recipe setting by insertion, and a configuration read-back - the short
        mission worth running live before anything long.
        """
        self._milestone = "M1"
        chest_site = self.sites.reserve(1, 1, near=(4, 4), pad=1)
        furnace_site = self.sites.reserve(2, 2, near=(8, 4), pad=1)
        self.clear_block(chest_site[0] - 1, chest_site[1] - 1, 3, 3)
        self.clear_block(furnace_site[0] - 1, furnace_site[1] - 1, 4, 4)

        # wood -> chest -> insert -> take -> mine back
        self.chop_wood(4)
        self.craft("wooden-chest", 1)
        chest = self.place("wooden-chest", chest_site)
        self.insert(chest, "wood", 1)
        self.take(chest, "wood", 1)
        self.emit(
            "mine",
            {"x": chest[0], "y": chest[1]},
            [
                m.no_entity_at(chest[0], chest[1], 0.6, "wooden-chest"),
                m.item_delta("wooden-chest", at_least=1),
            ],
            tag="reclaim",
            timeout=90.0,
        )
        self.stock["wooden-chest"] = self.stock.get("wooden-chest", 0) + 1

        # drill on ore -> rotate -> fuel; furnace -> ore -> recipe read-back
        self.ensure_fuel(6)
        self.mine_resource("iron-ore", 8)
        drill_tile = self.sites.drill_sites(
            self.gd, "iron-ore", "burner-mining-drill", 1, near=self.pos
        )[0]
        drill = self.place("burner-mining-drill", drill_tile, direction=0)
        self.emit(
            "rotate",
            {"x": drill[0], "y": drill[1], "steps": 1},
            [m.entity_at("burner-mining-drill", drill[0], drill[1], 0.6, direction=4)],
            tag="rotate",
            timeout=60.0,
        )
        self.insert(drill, FUEL, 3)
        furnace = self.place("stone-furnace", furnace_site)
        self.insert(furnace, FUEL, 3)
        self.insert(furnace, "iron-ore", 8, product="iron-plate")
        # Inserting ore is how a furnace gets its recipe (R2): read it back.
        self.emit(
            "checkpoint",
            {"name": "m1-recipe-readback"},
            [m.entity_recipe(furnace[0], furnace[1], "iron-plate", product="iron-plate")],
            tag="checkpoint",
            retries=0,
        )
        self.wait_for([m.entity_contains(furnace[0], furnace[1], "iron-plate", 8)], timeout=180.0)
        self.take(furnace, "iron-plate", 8)
        self.checkpoint("m1-primitives", [m.has_item("iron-plate", 8)])

    # -- M2: first plates, unattended ------------------------------------

    def milestone_m2(self) -> None:
        """Burner drills on ore feeding stone furnaces, with a hand-fed fuel loop.

        The pairs it leaves behind (``self.pairs``) are the bootstrap
        smeltery every later milestone draws its plates from.
        """
        self._milestone = "M2"
        furnaces = self.cfg.bootstrap_furnaces
        drills = self.cfg.bootstrap_drills
        # Everything this milestone places, resolved down to hand-mined ore.
        self.supply({"stone-furnace": furnaces, "burner-mining-drill": drills})
        # Fuel for the drills and the furnaces, by hand, before anything runs.
        self.ensure_fuel(10 * (drills + furnaces))

        iron: list[tuple[float, float]] = []
        for tile, site in self._paired_drill_sites("iron-ore", drills):
            drill = self.place("burner-mining-drill", tile)
            self.insert(drill, FUEL, 10)
            self.clear_block(site[0], site[1], 2, 2)
            pos = self.place("stone-furnace", site, tag="smelter")
            self.insert(pos, FUEL, 10)
            iron.append(pos)
            self.pairs.append((drill, pos, "iron-plate"))

        # Two more furnaces off the patch for copper, so the iron ones keep
        # their recipe (a furnace never switches while it holds its ore).
        copper: list[tuple[float, float]] = []
        for i in range(max(1, furnaces - len(iron))):
            site = self.sites.reserve(2, 2, near=(iron[0][0] + 4 + 3 * i, iron[0][1] + 4))
            self.clear_block(site[0], site[1], 2, 2)
            copper.append(self.place("stone-furnace", site, tag="smelter"))
        self.furnace_pool["copper-plate"] = copper

        per_furnace = int(math.ceil(self.cfg.plates_target / len(iron)))
        for pos in iron:
            self.wait_for(
                [m.entity_contains(pos[0], pos[1], "iron-plate", per_furnace)],
                timeout=3600.0,
                poll=15.0,
            )
            self.take(pos, "iron-plate", per_furnace)
        self.checkpoint("m2-first-plates", [m.has_item("iron-plate", self.cfg.plates_target)])

    def _paired_drill_sites(
        self, resource: str, count: int
    ) -> list[tuple[tuple[int, int], tuple[int, int]]]:
        """`count` (drill tile, furnace site) pairs, nearest the character first.

        A drill site is only worth having if a furnace fits over its output
        tile. Choosing all the drill sites first and the furnaces afterwards
        packed the drills shoulder to shoulder on a real map, and the second
        drill sat exactly where the first one's furnace had to go.
        """
        drill = "burner-mining-drill"
        w, h = self.gd.entity_size(drill)
        patch = self.terrain.patch(resource)
        if not patch:
            raise CompileError(f"no {resource} on this map")
        patch_set = set(patch)
        ordered = sorted(patch, key=lambda t: (t[0] - self.pos[0]) ** 2 + (t[1] - self.pos[1]) ** 2)
        # Nearest first among the sites holding `pair_min_ore`; a patch too
        # poor for that gets its richest sites instead (still nearest on ties).
        rich = [t for t in ordered if self._site_ore(drill, t) >= self.cfg.pair_min_ore]
        rest = sorted(
            (t for t in ordered if self._site_ore(drill, t) < self.cfg.pair_min_ore),
            key=lambda t: -self._site_ore(drill, t),
        )
        pairs: list[tuple[tuple[int, int], tuple[int, int]]] = []
        for x0, y0 in rich + rest:
            tiles = [(x0 + i, y0 + j) for i in range(w) for j in range(h)]
            if not all(t in patch_set for t in tiles):
                continue
            if any(self.sites.blocked(t, avoid_resources=False) for t in tiles):
                continue
            self.sites.reserve_tiles(tiles)
            try:
                site = self._furnace_site_for(self._drill_output_tile((x0, y0)))
            except CompileError:
                self.sites.release_tiles(tiles)
                continue
            pairs.append(((x0, y0), site))
            if len(pairs) == count:
                return pairs
        raise CompileError(
            f"only {len(pairs)}/{count} {drill} sites on the {resource} patch leave room "
            "for a furnace at their output"
        )

    def _site_ore(self, drill: str, tile: tuple[int, int]) -> float:
        """Ore a drill whose top-left is `tile` can mine (inf: unbounded map)."""
        cx, cy = self.gd.entity_center(drill, *tile)
        area = mining_area(drill, cx, cy)
        return sum(self.terrain.amount(t) for t in area if self.terrain.resources.get(t))

    def _drill_output_tile(self, drill_tile: tuple[int, int]) -> tuple[int, int]:
        cx, cy = self.gd.entity_center("burner-mining-drill", *drill_tile)
        ox, oy = self.gd.drills["burner-mining-drill"]["output_offset"]
        return (int(math.floor(cx + ox)), int(math.floor(cy + oy)))

    def _furnace_site_for(self, out_tile: tuple[int, int]) -> tuple[int, int]:
        """A 2x2 furnace site whose footprint covers a drill's output tile."""
        for dx, dy in ((-1, -1), (0, -1), (-1, 0), (0, 0)):
            x0, y0 = out_tile[0] + dx, out_tile[1] + dy
            tiles = [(x0 + i, y0 + j) for i in range(2) for j in range(2)]
            if out_tile in tiles and all(
                not self.sites.blocked(t, avoid_resources=False) for t in tiles
            ):
                self.sites.reserve_tiles(tiles)
                return (x0, y0)
        raise CompileError(f"no furnace site covers the drill output tile {out_tile}")

    # -- supply: where the next building's materials come from -------------

    PLATES_PER_LOAD = 100  # a furnace's output slot is one stack

    def harvest(self, plate: str, count: int) -> None:
        """Collect `count` plates from the drill-fed bootstrap pairs.

        The pairs mine and smelt on their own; all they need from us is fuel,
        so each round tops up the drill and the furnace and then waits for the
        plates to appear before taking them.
        """
        pairs = [p for p in self.pairs if p[2] == plate]
        if not pairs:
            raise CompileError(f"no bootstrap pair smelts {plate}")
        left = count
        while left > 0:
            round_total = 0
            loads = []
            # Every pair works at once, so the order is shared out evenly. It
            # used to fill the first pair to a full stack before the second got
            # anything: M3's 408 plates then came out of one drill in four
            # serial ~300 s waits, with the other pair idle (measured in
            # run-20261212-081851, and in the simulator on the same map).
            share = -(-left // len(pairs))
            for drill, furnace, _plate in pairs:
                if round_total >= left:
                    break
                take = min(self.PLATES_PER_LOAD, share, left - round_total)
                loads.append((drill, furnace, take))
                round_total += take
            # The pair has to run long enough to smelt `take` plates: the
            # furnace burns for take x recipe time, the drill for as long as it
            # takes to mine the ore that feeds it.
            smelt_seconds = take_seconds = 0.0
            fuel: list[tuple[tuple[float, float], int]] = []
            for drill, furnace, take in loads:
                smelt_seconds = take * self.gd.recipes[plate].energy
                take_seconds = take / self.drill_rate("burner-mining-drill", plate)
                fuel.append((drill, self.fuel_for(take_seconds, 150_000)))
                fuel.append((furnace, self.fuel_for(smelt_seconds, 90_000)))
            self.ensure_fuel(sum(n for _, n in fuel))
            for pos, amount in fuel:
                self.insert(pos, FUEL, amount)
            for drill, furnace, take in loads:
                self.pair_mined[drill] = self.pair_mined.get(drill, 0.0) + take
                self.wait_for(
                    [m.entity_contains(furnace[0], furnace[1], plate, take)],
                    timeout=max(300.0, take * 10.0),
                    poll=15.0,
                )
                self.take(furnace, plate, take)
            left -= round_total

    def pair_ore(self, drill: tuple[float, float]) -> float:
        """Ore left under a bootstrap drill, by the map's amounts (inf: unbounded)."""
        area = mining_area("burner-mining-drill", drill[0], drill[1])
        left = sum(self.terrain.amount(t) for t in area if self.terrain.resources.get(t))
        return left - self.pair_mined.get(drill, 0.0)

    def pairs_have_ore(self, plate: str, count: int) -> bool:
        """Can the pairs smelting `plate` still mine `count` more ore between them?"""
        pairs = [p for p in self.pairs if p[2] == plate]
        left = sum(max(0.0, self.pair_ore(p[0])) for p in pairs)
        # A margin, because the hands mine the same tiles (the nearest ore to
        # the pair is often under it) and a fuelled drill keeps going past the
        # take: offline the pairs ran dry 4 ore short of this estimate.
        return bool(pairs) and left >= count * 1.25 + self.PLATES_PER_LOAD * len(pairs)

    def fuel_for(self, seconds: float, watts: float, spare: int = 2) -> int:
        """Coal items to keep a `watts` burner running for `seconds`."""
        value = self.gd.fuel_value(FUEL) or 4e6
        return max(2, int(math.ceil(seconds * watts / value)) + spare)

    def drill_rate(self, drill: str, plate: str) -> float:
        """Ore per second one drill delivers for a plate's input resource."""
        ore = self.gd.recipes[plate].ingredients[0].name
        minable = self.gd.minables.get(ore)
        if minable is None:
            raise CompileError(f"{plate} is not smelted from a mined resource")
        return self.gd.drills[drill]["mining_speed"] / minable.mining_time

    def base_materials(self, recipe: str, count: int) -> tuple[dict[str, int], dict[str, int]]:
        """(plates, raws) one hand craft needs, down to the base materials.

        The crafting GUI makes the intermediates, so what has to be in the
        inventory is the base of the tree - and resolving it from scratch
        (ignoring whatever intermediates the projection thinks it has) is what
        keeps a long run from stranding on a craft.
        """
        tech = techstate.TechState(gd=self.gd, researched=frozenset(self.researched))
        base = {k: v for k, v in self.stock.items() if k in SMELTED or k in HAND_MINED}
        plan = handcraft(self.gd, tech, {recipe: count}, stock=base)
        return plan.smelt, plan.mine

    def ensure_item(self, item: str, count: int) -> None:
        """Top the inventory up to `count` of an item, however it has to come.

        Wood is chopped, a mined resource is mined, a plate the smeltery
        already makes is taken out of the monitor chest, and anything else
        goes back through supply().

        Taking plates off the bus matters for more than convenience: the
        compiler's stock is a *projection*, and in a run thousands of steps
        long it drifts. A wait-then-take against the chest is checked at
        runtime, so a drifted projection cannot strand a craft.
        """
        if self.plate_source(item) is not None:
            # Not "top up to count" but "fetch count": the projection is never
            # trusted for plates, because the take is verified at runtime and
            # a spare plate in the pocket costs nothing.
            # Two hours, not half of one: the mall draws iron through circuits
            # until its own stocks are full (sim, LP plan m9-13202-wait: a
            # refill of ~1200 circuits kept the chest at iron-plate=0 for over
            # 1800 s, then iron came back on its own within 600 s). A take that
            # is verified at runtime should outwait a refill, not abort on one.
            self.obtain(item, count, timeout=7200.0)
            return
        short = count - self.stock.get(item, 0)
        if short <= 0:
            return
        if item == "wood":
            self.chop_wood(short)
        elif item in self.gd.minables and self.gd.minables[item].section == "resource":
            self.mine_resource(item, short)
        else:
            # "short more than I have": the existing stock is already spoken
            # for, so supply must not count it as covering the request.
            self.supply({item: short}, ignore_stock=frozenset({item}))

    def ensure_fuel(self, count: int) -> None:
        """Mine coal if the projected inventory cannot cover `count` more."""
        self.ensure_item(FUEL, count)

    def chop_wood(self, count: int) -> None:
        """Mine trees until `count` wood is in the inventory."""
        per = 4
        trees = sorted(
            self.terrain.trees.items(),
            key=lambda kv: (kv[0][0] - self.pos[0]) ** 2 + (kv[0][1] - self.pos[1]) ** 2,
        )
        got = 0
        for tile, name in trees:
            if got >= count:
                break
            got += int(self.gd.mining_yield(name, "wood") or per)
            self.mine_natural(tile, name, "chop", [m.item_delta("wood", at_least=1)])
        if got < count:
            raise CompileError(f"not enough trees nearby for {count} wood")

    MARGIN = 0.1  # mine a little more than the arithmetic says
    # The LP's steady state assumes every machine is fed continuously. With
    # finite inserters and a shared bus the losses multiply down a chain:
    # measured offline, the mall's five-deep processing-unit line ran at about
    # a third of plan. One-off hardware is cheap, so build it oversized.
    MALL_OVERSIZE = 3.0
    # Plates per second the smeltery makes *beyond* what the modules consume,
    # so there is a surplus on the bus for hand crafting. Sized exactly, the
    # factory eats every plate it makes and the run cannot pick one up.
    HAND_ALLOWANCE = 1.0

    def supply(
        self, targets: dict[str, int], ignore_stock: frozenset[str] = frozenset()
    ) -> Bootstrap:
        """Get `targets` into the inventory: raw, then plates, then crafts.

        Re-planned between phases, because getting the raw material changes
        the stock (a cleared rock hands out stone, a fallback furnace spends
        it). Each pass only fills what is still missing, so the projection
        cannot drift into crafting with ingredients that were already spent.
        """
        tech = techstate.TechState(gd=self.gd, researched=frozenset(self.researched))
        plan = handcraft(self.gd, tech, targets, stock=self._budget(ignore_stock))
        if plan.missing:
            raise CompileError(f"no hand route to {plan.missing} (tech: {sorted(self.researched)})")
        if self._supply_depth > self.SUPPLY_DEPTH:
            raise CompileError(f"supply recursion too deep for {sorted(targets)}")
        self._supply_depth += 1
        try:
            machine = self.machine_items(targets, ignore_stock)
            # Machine orders first: their machines craft while the character
            # hand-crafts the rest of the list, and are emptied at the end.
            orders = [self.cell_start(item, count) for item, count in machine.items()]
            hand = {k: v for k, v in targets.items() if k not in machine}
            out = self._supply(hand, tech, ignore_stock) if hand else plan
            for order in orders:
                # Emptying an order can load its machines again, and that
                # round tops its ingredients up from the projected stock: hide
                # the rest of this list from it (m8-10034: a steam-engine
                # order's second round put 30 of the pipe order's 64 pipes
                # into its machine, and the power row ran out of pipe).
                held = {
                    k: min(self.stock.get(k, 0), v)
                    for k, v in targets.items()
                    if k != order["item"] and self.stock.get(k, 0) > 0
                }
                for k, v in held.items():
                    self.stock[k] -= v
                try:
                    self.cell_collect(order)
                finally:
                    for k, v in held.items():
                        self.stock[k] = self.stock.get(k, 0) + v
            return out
        finally:
            self._supply_depth -= 1

    def _budget(self, ignore_stock: frozenset[str]) -> dict[str, int]:
        return {k: (0 if k in ignore_stock else v) for k, v in self.stock.items()}

    def _supply(
        self, targets: dict[str, int], tech, ignore_stock: frozenset[str] = frozenset()
    ) -> Bootstrap:
        for _ in range(3):
            plan = handcraft(self.gd, tech, targets, stock=self._budget(ignore_stock))
            if not plan.mine and not plan.smelt:
                break
            for raw, count in sorted(plan.mine.items()):
                if not count:
                    continue
                want = int(math.ceil(count * (1 + self.MARGIN))) + 2
                if raw == "wood":
                    self.chop_wood(want)
                else:
                    self.mine_resource(raw, want)
            for plate, count in sorted(plan.smelt.items()):
                if not count:
                    continue
                want = int(math.ceil(count * (1 + self.MARGIN))) + 2
                pairs = any(p[2] == plate for p in self.pairs)
                if (
                    pairs
                    and self.plate_source(plate) is not None
                    and not self.pairs_have_ore(plate, want)
                ):
                    # The bootstrap pairs' ore is spent (the map says how much
                    # was under them) and the bus makes this plate: each craft
                    # below takes its own off the monitor chest (ensure_item).
                    # Harvesting would wait at a drill with nothing to mine
                    # (m5-0381 live; offline with finite ore, m6-3313 waited
                    # at an exhausted pair beside 1000 plates on the bus).
                    # While the pairs still have ore they are used: they are a
                    # supply of their own, and taking the hands' plates off the
                    # bus instead starves the science cells (measured: M8 then
                    # timed out on processing-unit research).
                    continue
                if pairs:
                    self.harvest(plate, want)
                else:
                    for raw, amount in sorted(smelting_ore(self.gd, {plate: want}).items()):
                        self.mine_resource(raw, amount)
                    furnaces = self.spare_furnaces(
                        plate, count=min(3, max(1, int(math.ceil(want / self.ORE_PER_LOAD))))
                    )
                    self.smelt(furnaces, plate, want)
        for recipe, times in plan.crafts:
            rec = self.gd.recipes[recipe]
            per = rec.result_amount(recipe) or 1
            # Top up this craft's own ingredients first: the projected stock
            # can drift (a shared plate went to another module), and a craft
            # that runs short strands the whole mission.
            plates, raws = self.base_materials(recipe, int(per * times))
            for item, need in sorted(raws.items()):
                self.ensure_item(item, need)
            for item, need in sorted(plates.items()):
                self.ensure_item(item, need)
            self.craft(recipe, int(per * times))
        self.notes.append(f"supply {sorted(targets.items())}")
        return plan

    # -- the hand-craft restriction and the assembler cell -----------------

    #: How deep supply() may nest. A machine order fetches its ingredients
    #: through supply() again (an inserter order makes its circuits in the
    #: cell, which hand-craft their cable), so the cell adds a level or two.
    SUPPLY_DEPTH = 6

    def hand_craft_seconds(self, item: str, count: int, stock: dict[str, int]) -> float:
        """Seconds the character would spend hand crafting `count` of `item`.

        The whole recipe tree, from what `stock` does not already cover - the
        crafting GUI queues the intermediates, and the character makes them
        one after another at crafting speed 1.
        """
        tech = techstate.TechState(gd=self.gd, researched=frozenset(self.researched))
        plan = handcraft(self.gd, tech, {item: count}, stock=stock)
        return sum(self.gd.recipes[r].energy * times for r, times in plan.crafts)

    def cell_can_make(self, item: str) -> bool:
        """Can the cell's machine craft `item` with what is researched now?"""
        recipe = self.gd.recipes.get(item)
        machine = self.gd.machines[CELL_MACHINE]
        tech = techstate.TechState(gd=self.gd, researched=frozenset(self.researched))
        return (
            recipe is not None
            and recipe.category in machine.categories
            and item in tech.unlocked_recipes
            and recipe.result_amount(item) > 0
            and not any(self.gd.is_fluid(i.name) for i in recipe.ingredients)
        )

    def machine_items(
        self, targets: dict[str, int], ignore_stock: frozenset[str] = frozenset()
    ) -> dict[str, int]:
        """The part of a shopping list the hand-craft limit sends to the cell.

        Nothing before `automation` (no alternative), nothing with the policy
        off, nothing the cell's machine cannot craft, and never the cell's own
        machines and pole while it is being built. Everything else whose hand
        crafting would exceed the limit goes to an assembler.
        """
        limit = self.cfg.hand_craft_limit
        if limit is None or HAND_CRAFT_GATE not in self.researched or self._building_cell:
            return {}
        if not self.poles:
            # No pole network to hang a cell on (a mission compiled without
            # M3's steam plant): the character's hands are the only option.
            return {}
        if not self.grid_fed and self.extra_watts > 0:
            # Wired electric load (M5's first electric drills) is on the grid
            # before power_module() has put boilers on the bus: the one
            # hand-fuelled boiler cannot carry it, and a cell waiting on a
            # dead network would stall the run. Hands, until the plant grows.
            if not self._cell_unpowered_noted:
                self._cell_unpowered_noted = True
                self.notes.append(
                    "hand-craft limit suspended: wired load before the steam plant "
                    "is extended, the first boiler cannot power the cell"
                )
            return {}
        budget = self._budget(ignore_stock)
        out: dict[str, int] = {}
        for item, count in sorted(targets.items()):
            if count <= 0 or not self.cell_can_make(item):
                continue
            seconds = self.hand_craft_seconds(item, count, budget)
            if seconds > limit:
                out[item] = count
                self.notes.append(
                    f"hand-craft limit: {item} x{count} is {seconds:.0f}s by hand "
                    f"(> {limit:g}s); made in the assembler cell"
                )
        return out

    def cell_machine_time(self, item: str, crafts: int) -> float:
        """Machine-seconds `crafts` of `item` take in the cell's machine."""
        return crafts * self.gd.recipes[item].energy / self.gd.machines[CELL_MACHINE].speed

    def cell_round_cap(self, item: str) -> int:
        """Crafts one machine can be loaded with at once.

        A hand-fed assembler's ingredient slots take one stack each, and its
        output slot holds one stack before it stops (both refused/stopped by
        the simulator as by the game).
        """
        recipe = self.gd.recipes[item]
        per = recipe.result_amount(item) or 1
        caps = [self._stack(item) // max(1, int(math.ceil(per)))]
        caps += [
            self._stack(i.name) // max(1, int(math.ceil(i.amount))) for i in recipe.ingredients
        ]
        return max(1, min(caps))

    def _burner(self, entity: str) -> bool:
        """True for an entity with a burner fuel slot (boiler, burner drill, furnace)."""
        if entity in self.gd.boilers:
            return True
        drill = self.gd.drills.get(entity)
        if drill is not None:
            return bool(drill.get("fuel_categories"))
        info = self.gd.entities.get(entity)
        if info is not None and info.energy == "burner":
            return True
        machine = self.gd.machines.get(entity)
        return bool(machine and machine.energy == "burner")

    def _stack(self, item: str) -> int:
        return int(self.gd.items.get(item, {}).get("stack_size", 50))

    def cell_start(self, item: str, count: int) -> dict:
        """Start an order: get the ingredients, load free machines, move on.

        The machines are not waited for here - supply() hand-crafts the rest
        of its list first and empties them in cell_collect(). The number of
        machines is what brings the order's machine time down to about the
        hand-craft limit, up to the cell's size.
        """
        recipe = self.gd.recipes[item]
        per = recipe.result_amount(item) or 1
        crafts = int(math.ceil(count / per))
        seconds = self.cell_machine_time(item, crafts)
        limit = self.cfg.hand_craft_limit or 30.0
        want = max(1, min(self.cfg.cell_machines, crafts, int(math.ceil(seconds / limit))))
        self.cell_ensure(want)
        order = {
            "item": item,
            "count": count,
            "crafts": crafts,
            "per": per,
            "left": crafts,
            "machines": [],
            "done": False,
        }
        # Ingredients for the first round, before any machine is claimed: a
        # nested order for an ingredient may need the same machines.
        cap = self.cell_round_cap(item)
        first = min(crafts, want * cap)
        self.cell_ingredients(item, first)
        # Claiming machines can empty an older order, whose next round tops
        # its own ingredients up from the projected stock: hide this order's
        # until they are in its machines (seen offline: a belt order's gears
        # went into an assembler order's second round).
        held = {
            i.name: min(self.stock.get(i.name, 0), int(math.ceil(i.amount * first)))
            for i in recipe.ingredients
        }
        for name, count in held.items():
            self.stock[name] -= count
        machines = self.cell_allocate(want, item)
        for name, count in held.items():
            self.stock[name] = self.stock.get(name, 0) + count
        self.cell_load(order, machines, fetch=False)
        self.cell_orders.append(order)
        self.cell_log.append(
            {
                "item": item,
                "count": count,
                "machines": len(machines),
                "machine_seconds": round(seconds, 1),
                "milestone": self._milestone,
            }
        )
        return order

    def cell_ingredients(self, item: str, crafts: int) -> None:
        """Get the ingredients for `crafts` of a recipe into the inventory.

        Crafted ingredients first (making them spends plates), base materials
        last, so the plate top-up sees what the intermediates used.
        """
        recipe = self.gd.recipes[item]
        needs = [(i.name, int(math.ceil(i.amount * crafts))) for i in recipe.ingredients]
        tech = techstate.TechState(gd=self.gd, researched=frozenset(self.researched))
        trees = {}
        for name, need in needs:
            plan = handcraft(self.gd, tech, {name: need})
            trees[name] = {r for r, _ in plan.crafts} | set(plan.smelt) | set(plan.mine)
            trees[name].discard(name)
        # An ingredient another one is made of comes after it: the lab's belts
        # are crafted from gears, so fetching the gears first lets the belt
        # craft spend them (seen offline: a lab order short of 22 gears).
        # Base materials come last for the same reason.
        names = [n for n, _ in needs]
        users = {n: sum(n in trees[o] for o in names if o != n) for n in names}
        base = SMELTED + HAND_MINED
        for name, need in sorted(needs, key=lambda n: (n[0] in base, users[n[0]], n[0])):
            self.ensure_item(name, need)

    def cell_allocate(self, want: int, recipe: str | None = None) -> list[dict]:
        """Up to `want` free machines; empties the oldest order if none is free.

        An order that is being emptied right now (its next round is fetching
        ingredients, which can nest another order) is not waited on; with
        nothing else to empty, the cell grows by a machine past its size.
        Machines already set to `recipe` come first: a recipe change is a GUI
        round trip live (and hands the machine's contents back).
        """
        free = [mc for mc in self.cell if mc["order"] is None]
        while not free:
            waiting = [o for o in self.cell_orders if not o.get("collecting")]
            if waiting:
                self.cell_collect(waiting[0])
            else:
                self.cell_ensure(len(self.cell) + 1, force=True)
            free = [mc for mc in self.cell if mc["order"] is None]
        free.sort(key=lambda mc: mc["recipe"] != recipe)
        return free[:want]

    def cell_load(self, order: dict, machines: list[dict], fetch: bool = True) -> None:
        """One round: split what is left of the order over `machines` and load them.

        `fetch` off means the caller already has this round's ingredients (the
        first round's are fetched before the machines are claimed).
        """
        item = order["item"]
        recipe = self.gd.recipes[item]
        cap = self.cell_round_cap(item)
        k = len(machines)
        loads = []
        left = order["left"]
        for n, mc in enumerate(machines):
            share = min(cap, int(math.ceil(left / (k - n))))
            if share <= 0:
                # Less left than machines (a last round): this one is free.
                mc["order"] = None
                continue
            loads.append((mc, share))
            left -= share
        crafts = sum(share for _, share in loads)
        if fetch:
            self.cell_ingredients(item, crafts)
        seconds = max(self.cell_machine_time(item, share) for _, share in loads)
        self.cell_power(len(loads) * self.gd.machines[CELL_MACHINE].energy_usage * seconds)
        for mc, share in loads:
            pos = mc["pos"]
            # A little further out than insert()'s own stand-off, so the
            # inserts that follow do not each re-walk a rounding error.
            self.walk_to(pos[0], pos[1], reach=7.0, tol=1.0, stand_off=3.5)
            if mc["recipe"] != item:
                self.set_recipe(pos, item)
                mc["recipe"] = item
            for ing in recipe.ingredients:
                self.insert(pos, ing.name, int(math.ceil(ing.amount * share)), product=item)
            mc["order"] = order
            order["machines"].append((mc, share))
        order["left"] -= crafts

    def cell_collect(self, order: dict) -> None:
        """Wait for an order's machines, take the output; reload until done."""
        if order["done"]:
            return
        item, per = order["item"], order["per"]
        order["collecting"] = True
        self.boiler_topup()
        while True:
            for mc, share in order["machines"]:
                pos = mc["pos"]
                made = int(share * per)
                self.wait_for(
                    [m.entity_contains(pos[0], pos[1], item, made)],
                    timeout=max(120.0, 3.0 * self.cell_machine_time(item, share)),
                    poll=2.0,
                )
                self.take(pos, item, made)
            machines = [mc for mc, _ in order["machines"]]
            order["machines"] = []
            if order["left"] <= 0:
                for mc in machines:
                    mc["order"] = None
                break
            self.cell_load(order, machines)
        order["done"] = True
        self.cell_orders.remove(order)

    def cell_power(self, joules: float) -> None:
        """Keep the hand-fuelled first boiler ahead of the cell's draw.

        Until power_module() puts wired boilers on the bus, every watt the
        cell and the first lab use is coal the character put in that boiler
        (one 50-coal stack fits). Over-fuelling costs a little coal; running
        dry stalls every machine on the network.
        """
        if self.grid_fed or self.boiler is None:
            return
        self.boiler_joules -= joules
        value = self.gd.fuel_value(FUEL) or 4e6
        if self.boiler_joules >= self.BOILER_RESERVE * value:
            return
        # Top up to BOILER_TOPUP projected, not to a full stack: the projection
        # overestimates the draw, and coal that does not fit stays in hand
        # (a failed insert live).
        self.boiler_topup(max(10, int(self.BOILER_TOPUP - max(0.0, self.boiler_joules) / value)))

    def boiler_topup(self, coal: int | None = None) -> None:
        """Top the hand-fuelled first boiler up to BOILER_FILL, read live.

        The projection above charges the machines' working draw only, and
        the plan cannot know how much game time passes between two visits:
        idle drain (1/30 of every machine's usage) runs on game time, and at
        x10 every click costs ten times the game seconds. Live, m5-0454
        (run-20261214-041136): the boiler's 40 coal from M3 ran out ~9400
        game seconds later and every machine stopped. So before each wait
        on powered work the character tops it up: `fill_to` makes the step
        insert only what is missing (at most `coal`), whatever was burnt.
        """
        if self.grid_fed or self.boiler is None:
            return
        value = self.gd.fuel_value(FUEL) or 4e6
        coal = int(coal or self.BOILER_TOPUP)
        back = self.pos
        self.ensure_fuel(coal)
        pos = self.boiler
        self.walk_to(pos[0], pos[1], reach=7.0, tol=2.0, stand_off=3.0)
        self.emit(
            "insert",
            {"x": pos[0], "y": pos[1], "item": FUEL, "count": coal, "fill_to": self.BOILER_FILL},
            [m.entity_contains(pos[0], pos[1], FUEL, 1)],
            tag="boiler",
            timeout=90.0,
        )
        # Worst case for the hands (all of it went in), best for the boiler.
        self.stock[FUEL] = max(0, self.stock.get(FUEL, 0) - coal)
        if pos in self.fuel_bound:
            self.fuel_bound[pos] = max(self.fuel_bound[pos], self.BOILER_FILL)
        self.boiler_joules = min(self.boiler_joules + coal * value, self.BOILER_FILL * value)
        # Back to where the plan was: later sites are chosen near the
        # character, and a detour must not move them.
        self.walk_to(back[0], back[1], reach=0.0, tol=2.0)

    #: Coal the first boiler should never be projected below (the lab and the
    #: model's estimate of the draw are not exact).
    BOILER_RESERVE = 10
    BOILER_TOPUP = 30
    #: What a top-up fills the boiler to (its fuel slot holds one 50-coal stack).
    BOILER_FILL = 40

    def cell_ensure(self, count: int, force: bool = False) -> None:
        """Grow the cell to at least `count` machines (capped by the config)."""
        if not force:
            count = min(count, self.cfg.cell_machines)
        if len(self.cell) >= count:
            return
        self._building_cell = True
        try:
            new = count - len(self.cell)
            blocks_needed = int(math.ceil(count / len(CELL_BLOCK_MACHINES))) - len(self.cell_blocks)
            self.supply(
                {CELL_MACHINE: new, CELL_POLE: max(0, blocks_needed) + 2},
                ignore_stock=frozenset({CELL_MACHINE, CELL_POLE}),
            )
            while len(self.cell) < count:
                slot = len(self.cell) % len(CELL_BLOCK_MACHINES)
                if slot == 0:
                    self.cell_blocks.append(self._cell_block())
                bx, by = self.cell_blocks[-1]
                dx, dy = CELL_BLOCK_MACHINES[slot]
                pos = self.place(CELL_MACHINE, (bx + dx, by + dy), tag="cell")
                self.cell.append({"pos": pos, "recipe": None, "order": None})
        finally:
            self._building_cell = False
        self.notes.append(f"assembler cell: {len(self.cell)} x {CELL_MACHINE}")

    def _cell_block(self) -> tuple[int, int]:
        """Reserve a cell block next to the pole network and wire its pole in."""
        near = self.first_lab or self.poles[-1]
        if self.cell_blocks:
            bx, by = self.cell_blocks[-1]
            near = (bx + CELL_BLOCK_W + 2, by)
        tile = self.sites.reserve(CELL_BLOCK_W, CELL_BLOCK_H, near=near, pad=1)
        self.clear_block(tile[0] - 1, tile[1] - 1, CELL_BLOCK_W + 2, CELL_BLOCK_H + 2)
        pole = (tile[0] + CELL_BLOCK_POLE[0], tile[1] + CELL_BLOCK_POLE[1])
        self.link_pole((pole[0] + 0.5, pole[1] + 0.5))
        self.place(CELL_POLE, pole, tag="cell-pole")
        return tile

    def link_pole(self, target: tuple[float, float]) -> None:
        """Place poles from the nearest existing one until `target` is in wire reach."""
        reach = self.gd.poles[CELL_POLE]["wire_reach"]
        for _ in range(64):
            src = min(self.poles, key=lambda p: math.hypot(p[0] - target[0], p[1] - target[1]))
            dist = math.hypot(src[0] - target[0], src[1] - target[1])
            if dist <= reach:
                return
            # The free tile closest to `target` that is still in reach of src.
            best = None
            for r in range(int(reach) + 1):
                for tx, ty in _ring(int(math.floor(src[0])), int(math.floor(src[1])), r):
                    c = (tx + 0.5, ty + 0.5)
                    if math.hypot(c[0] - src[0], c[1] - src[1]) > reach:
                        continue
                    if self.sites.blocked((tx, ty), avoid_resources=False):
                        continue
                    if (tx, ty) in self.built:
                        continue
                    d = math.hypot(c[0] - target[0], c[1] - target[1])
                    if best is None or d < best[0]:
                        best = (d, (tx, ty))
            if best is None or best[0] >= dist:
                raise CompileError(f"cannot wire a pole from {src} towards {target}")
            tile = best[1]
            self.sites.reserve_tiles([tile])
            self.clear_block(tile[0], tile[1], 1, 1)
            self.ensure_item(CELL_POLE, 1)
            self.place(CELL_POLE, tile, tag="cell-pole")
        raise CompileError(f"pole line to {target} did not converge")

    @staticmethod
    def _wire_hops(reach: float) -> list[tuple[int, int]]:
        r = int(reach)
        return [
            (dx, dy)
            for dx in range(-r, r + 1)
            for dy in range(-r, r + 1)
            if (dx or dy) and math.hypot(dx, dy) <= reach
        ]

    def _can_place_wire_pole(
        self,
        tile: tuple[int, int],
        bounds: tuple[int, int, int, int],
        came: dict[tuple[int, int], tuple[int, int] | None],
        avoid: set[tuple[int, int]] | frozenset[tuple[int, int]],
    ) -> bool:
        x0, y0, x1, y1 = bounds
        if tile in came or not (x0 <= tile[0] <= x1 and y0 <= tile[1] <= y1):
            return False
        if tile in self.built or tile in avoid or tile in self.terrain.water:
            return False
        return tile not in self.port_fronts  # a lane's belt comes in here

    def _seed_wire_frontier(
        self,
        bounds: tuple[int, int, int, int],
        target: tuple[float, float],
        reach: float,
    ) -> tuple[list, dict[tuple[int, int], tuple[int, int] | None]]:
        import heapq

        x0, y0, x1, y1 = bounds
        frontier: list = []
        came: dict[tuple[int, int], tuple[int, int] | None] = {}
        for p in self.wired_poles:
            if x0 <= p[0] <= x1 and y0 <= p[1] <= y1:
                t = (int(math.floor(p[0])), int(math.floor(p[1])))
                came[t] = None
                heapq.heappush(
                    frontier, (math.hypot(p[0] - target[0], p[1] - target[1]) / reach, 0, t)
                )
        return frontier, came

    def _search_wire_goal(
        self,
        targets: list[tuple[float, float]],
        target: tuple[float, float],
        bounds: tuple[int, int, int, int],
        reach: float,
        avoid: set[tuple[int, int]] | frozenset[tuple[int, int]],
    ) -> tuple[dict[tuple[int, int], tuple[int, int] | None], tuple[int, int] | None]:
        import heapq

        hops = self._wire_hops(reach)
        frontier, came = self._seed_wire_frontier(bounds, target, reach)
        while frontier:
            _f, g, t = heapq.heappop(frontier)
            cx, cy = t[0] + 0.5, t[1] + 0.5
            if came[t] is not None and any(
                math.hypot(cx - tx, cy - ty) <= reach for tx, ty in targets
            ):
                return came, t
            for dx, dy in hops:
                n = (t[0] + dx, t[1] + dy)
                if not self._can_place_wire_pole(n, bounds, came, avoid):
                    continue
                came[n] = t
                h = math.hypot(n[0] + 0.5 - target[0], n[1] + 0.5 - target[1]) / reach
                heapq.heappush(frontier, (g + 1 + h, g + 1, n))
        return came, None

    @staticmethod
    def _reconstruct_wire_chain(
        came: dict[tuple[int, int], tuple[int, int] | None], goal: tuple[int, int]
    ) -> list[tuple[int, int]]:
        chain: list[tuple[int, int]] = []
        t: tuple[int, int] | None = goal
        while t is not None and came[t] is not None:
            chain.append(t)
            t = came[t]
        return chain

    def _wire_chain(
        self, targets: list[tuple[float, float]], avoid: set[tuple[int, int]] = frozenset()
    ) -> None:
        """The fewest poles from the wired network to within reach of a target.

        A search over free tiles (not the greedy step of :meth:`link_pole`,
        which strands behind the first building in the way): each hop is one
        pole within wire reach of the last. Poles go on any tile nothing stands
        on (`avoid`: tiles about to be built on), reserved or not: a module's
        own margin is where its wire usually comes in.
        """
        reach = self.gd.poles[CELL_POLE]["wire_reach"]
        if not self.wired_poles:
            raise CompileError(f"no wired pole to reach {targets[0]} from")

        src, target = min(
            ((p, t) for p in self.wired_poles for t in targets),
            key=lambda pt: math.hypot(pt[0][0] - pt[1][0], pt[0][1] - pt[1][1]),
        )
        if math.hypot(src[0] - target[0], src[1] - target[1]) <= reach:
            return
        pad = 12
        bounds = (
            int(min(src[0], target[0])) - pad,
            int(min(src[1], target[1])) - pad,
            int(max(src[0], target[0])) + pad,
            int(max(src[1], target[1])) + pad,
        )
        came, goal = self._search_wire_goal(targets, target, bounds, reach, avoid)
        if goal is None:
            raise CompileError(f"cannot wire a pole line from {src} to {target}")
        chain = self._reconstruct_wire_chain(came, goal)
        # Poles of its own: the module's are already in the stock, and topping
        # up to one (ensure_item) spent them on the wire, leaving the module
        # short (offline, model map: m5-3050 had no pole left to place).
        self.acquire({CELL_POLE: len(chain)})
        for tile in reversed(chain):
            if not self.sites.blocked(tile, avoid_resources=False):
                self.sites.reserve_tiles([tile])
            self.clear_block(tile[0], tile[1], 1, 1)
            self.place(CELL_POLE, tile, tag="wire-pole")

    def machine_only(self, items: dict[str, int]) -> dict[str, int]:
        """The part of a shopping list the character cannot hand-craft at all."""
        tech = techstate.TechState(gd=self.gd, researched=frozenset(self.researched))
        out: dict[str, int] = {}
        for item, count in sorted(items.items()):
            plan = handcraft(self.gd, tech, {item: count}, stock=self._budget(frozenset({item})))
            if plan.missing:
                out[item] = count
        return out

    def acquire(self, items: dict[str, int]) -> None:
        """Get a shopping list: hand-craft what we can, take the rest off the bus."""
        factory = self.machine_only(items)
        hand = {k: v for k, v in items.items() if k not in factory}
        if hand:
            self.supply(hand, ignore_stock=frozenset(hand))
        for item, count in sorted(factory.items()):
            self.obtain(item, count)

    def obtain(self, item: str, count: int, timeout: float = 7200.0) -> None:
        """Get `count` of an item, by hand if the character can make it at all.

        Late-game items (the silo, the launch cargo) need machine-only
        intermediates - acid, plastic, concrete - so there is no hand route:
        for those the run waits for the factory to put them on the bus and
        takes them out of the monitor chest.
        """
        tech = techstate.TechState(gd=self.gd, researched=frozenset(self.researched))
        plan = handcraft(self.gd, tech, {item: count}, stock=self._budget(frozenset({item})))
        source = self.plate_source(item)
        if not plan.missing and source is None:
            self.supply({item: count}, ignore_stock=frozenset({item}))
            return
        chest = source or self.bus_chest()
        self.notes.append(f"{item} x{count} comes from the factory")
        # The monitor chest shows one stack of each item, so a big order is
        # taken in stack-sized rounds.
        stack = int(self.gd.items.get(item, {}).get("stack_size", 50))
        left = count
        while left > 0:
            batch = min(stack, left)
            self.wait_for(
                [m.entity_contains(chest[0], chest[1], item, batch)],
                timeout=timeout,
                poll=30.0,
            )
            self.take(chest, item, batch)
            left -= batch

    def spare_furnaces(self, plate: str, count: int = 1) -> list[tuple[float, float]]:
        """Hand-fed furnaces dedicated to one plate (a furnace never switches).

        A stone furnace costs nothing but hand-mined stone, so this can
        bootstrap itself before any plate exists.
        """
        pool = self.furnace_pool.setdefault(plate, [])
        while len(pool) < count:
            if self.stock.get("stone-furnace", 0) < 1:
                # Mine its stone rather than borrowing from a pending supply
                # plan's budget: a stone furnace is 5 hand-mined stone.
                self.mine_resource("stone", 5)
                self.craft("stone-furnace", 1)
            site = self.sites.reserve(2, 2, near=(self.pos[0] + 4, self.pos[1] + 4))
            self.clear_block(site[0], site[1], 2, 2)
            pool.append(self.place("stone-furnace", site, tag="smelter"))
        return pool

    # -- M3: steam power, a lab, and the first researched technology ------

    def milestone_m3(self) -> None:
        """Steam power, one lab, hand-made red science, the first techs.

        The 2.0 gates decide the order: 50 iron plates (M2) trigger steam
        power, 10 copper plates trigger electronics, and crafting a lab
        triggers the red science pack. Only then can anything be researched.
        """
        self._milestone = "M3"
        self.wait_for([m.researched("steam-power")], timeout=300.0, poll=10.0)
        self.researched.add("steam-power")

        # 10 copper plates -> electronics (circuits, poles, inserters, the lab)
        self.mine_resource("copper-ore", 20)
        self.smelt(self.spare_furnaces("copper-plate"), "copper-plate", 15)
        self.wait_for([m.researched("electronics")], timeout=300.0, poll=10.0)
        self.researched.add("electronics")

        # Power: pump on the shore, a pipe, boiler, engine. Coal by hand for now.
        plant = self.steam_plant_layout(*self._shore_site())
        kit = {
            "offshore-pump": 1,
            "pipe": 1,
            "boiler": 1,
            "steam-engine": 1,
            "small-electric-pole": len(plant["poles"]),
        }
        self.supply(kit)
        pump = self.place("offshore-pump", plant["pump"], direction=plant["pump_dir"], tag="power")
        self.place("pipe", plant["pipe"], tag="power")
        boiler = self.place("boiler", plant["boiler"], direction=plant["boiler_dir"], tag="power")
        self.place("steam-engine", plant["engine"], direction=plant["engine_dir"], tag="power")
        self.power_plant = {
            "shore": plant["pump"],
            "dir": plant["pump_dir"],
            "pump": pump,
            "next": self.STEAM_PLANT_H + 1,
        }
        self.power_capacity = self.gd.generator_power("steam-engine")
        self.ensure_fuel(40)
        self.insert(boiler, FUEL, 40)
        self.boiler = boiler
        self.boiler_joules = 40 * (self.gd.fuel_value(FUEL) or 4e6)
        self.notes.append(
            f"steam plant at {pump} facing {FACING_NAME[plant['pump_dir']]}, boiler {boiler}"
        )

        # The lab: crafting one is what triggers the red science pack tech.
        self.supply({"lab": 1})
        lab = self.place("lab", plant["lab"], tag="lab")
        self.first_lab = lab
        for pole_tile in plant["poles"]:
            self.place("small-electric-pole", pole_tile, tag="pole")
        self.wait_for([m.researched("automation-science-pack")], timeout=300.0, poll=10.0)
        self.researched.add("automation-science-pack")

        # Hand-made red science for the two technologies M5 needs. The lab
        # does not wait for all of it: a first batch goes in and both
        # technologies are queued, and the rest is made - harvest waits and
        # crafting included - while the lab works through the first batch
        # (a unit is 10 s of lab time against 5 s to craft a pack, and the
        # plates are the slow part). Making all of it first put ~700 s of
        # harvest and hand-crafting in front of 350 s of research, one after
        # the other.
        packs = self.cfg.red_packs
        if packs is None:
            # A unit is one pack; a few spare cover a lab that ends a unit short.
            packs = sum(self.gd.techs[t].unit_count or 0 for t in M3_TECHS) + self.PACK_SPARE
        pack = "automation-science-pack"
        first = min(packs, self.FIRST_PACK_BATCH)
        self.supply({pack: first})
        self.insert(lab, pack, first)
        for tech in M3_TECHS:
            self.research(tech, wait=False)
        if packs > first:
            self.supply({pack: packs - first})
            self.insert(lab, pack, packs - first)
        self.await_researched("automation")
        self.await_researched("electric-mining-drill")
        self.checkpoint(
            "m3-first-research",
            [m.researched("automation"), m.researched("electric-mining-drill")],
        )

    #: Packs put in the lab before the rest are made: 20 is 200 s of lab time.
    FIRST_PACK_BATCH = 20
    PACK_SPARE = 5

    #: The first steam plant, drawn for a pump on tile (0, 0) that faces north
    #: (water north of it): name -> (top-left dx, dy, width, height). The rest
    #: of the plant is south and east of the pump; steam_plant_layout() turns
    #: this one drawing about the pump tile to face whichever side the water
    #: is on.
    STEAM_PLANT = {
        "pump": (0, 0, 1, 1),
        "pipe": (0, 1, 1, 1),
        "boiler": (1, 1, 3, 2),  # tiles x+1..x+3, y+1..y+2, turned south
        "engine": (1, 3, 3, 5),  # tiles x+1..x+3, y+3..y+7, vertical
        "pole-engine": (4, 5, 1, 1),
        "pole-boiler": (4, 3, 1, 1),
        "lab": (6, 4, 3, 3),  # tiles x+6..x+8, y+4..y+6
    }
    #: Bounding box of that drawing: 9 tiles along the shore, 8 away from it.
    STEAM_PLANT_W = 9
    STEAM_PLANT_H = 8

    def _plant_block(
        self, pump: tuple[int, int], direction: int, block: tuple[int, int, int, int]
    ) -> tuple[int, int, int, int]:
        """A rectangle of the north-facing drawing, turned to face `direction`.

        Returns (x0, y0, w, h) in map tiles. Turning a rectangle a quarter
        swaps its sides and moves its top-left corner, which is why the pieces
        are turned as whole footprints and not as single tiles.
        """
        dx, dy, w, h = block
        ax, ay = rotate_offset(dx, dy, direction)
        bx, by = rotate_offset(dx + w - 1, dy + h - 1, direction)
        return (
            pump[0] + min(ax, bx),
            pump[1] + min(ay, by),
            abs(ax - bx) + 1,
            abs(ay - by) + 1,
        )

    def _shore_site(
        self,
        w: int | None = None,
        h: int | None = None,
        near: tuple[float, float] | None = None,
    ) -> tuple[tuple[int, int], int]:
        """Where the steam plant's pump goes: (pump tile, direction it faces).

        The game's rule (simworld.offshore_pump_water_tiles): the pump stands
        on a ground tile and the 3-wide, 2-deep block of tiles in front of it
        is all water, in any of the four directions. Its output is on the
        opposite side, so the plant hangs off the back of the pump and that
        whole block has to be land nobody else has claimed. Nearest such site
        to where the character is wins.

        The player does not get to choose which way the pump faces: the game
        turns it toward the water by itself, and on a corner tile where two
        directions satisfy the rule it picked one of them whatever was pressed
        (measured live on (-39, -33) of the seed-424242 map: valid facing both
        south and west, always built facing west). So a tile only counts when
        exactly one direction is valid - then the game's choice is ours.
        """
        water = self.terrain.water
        w = self.STEAM_PLANT_W if w is None else w
        h = self.STEAM_PLANT_H if h is None else h
        near = self.pos if near is None else near
        candidates = []
        for wx, wy in water:
            for direction, (fx, fy) in FACING.items():
                tile = (wx - fx, wy - fy)
                if offshore_pump_directions(water, tile) == [direction]:
                    dist = (tile[0] + 0.5 - near[0]) ** 2 + (tile[1] + 0.5 - near[1]) ** 2
                    candidates.append((dist, tile, direction))
        for _dist, pump, direction in sorted(candidates):
            block = self._plant_block(pump, direction, (0, 0, w, h))
            if not self.sites.is_free(*block, avoid_resources=True):
                continue
            x0, y0, w, h = block
            self.sites.reserve_tiles((x0 + i, y0 + j) for i in range(w) for j in range(h))
            self.clear_block(x0, y0, w, h)
            return pump, direction
        raise CompileError(
            "no shore where an offshore pump faces a 3x2 block of water "
            "with room for a steam plant behind it"
        )

    def steam_plant_layout(self, pump: tuple[int, int], direction: int = 0) -> dict:
        """Where every piece of the first steam plant goes, as top-left tiles.

        `direction` is the side of the pump the water is on (0 north, 4 east,
        8 south, 12 west). The plant is drawn once, for a pump facing north,
        and turned about the pump tile; the drawing is derived from the
        prototypes' fluid connections (2.0.77), not from how the pieces look
        side by side - the first plan put pump, boiler and engine in a row
        with gaps and no pipe, which connects nothing:

        - pump (1x1, facing north): output on its south side;
        - a pipe on the tile south of the pump turns the water east;
        - boiler (3x2) turned to face *south*: its water connections are then
          on the west and east ends of its northern row, so the west one meets
          the pipe; its steam leaves from the middle of the south side;
        - steam engine (3x5, vertical) directly south of the boiler: its north
          connection is the tile under the boiler's steam outlet;
        - a pole beside the engine whose supply area also reaches the lab.

        Turned a quarter, the boiler stands 2x3 and the engine lies 5x3, so
        the tiles returned are the top-left corners of the *turned*
        footprints; ``boiler_dir`` and ``engine_dir`` are what to place them
        with (the engine is symmetric: 0 is vertical, 4 horizontal). ``bbox``
        is the (x0, y0, w, h) of the whole plant.
        """
        at = {
            name: self._plant_block(pump, direction, block)[:2]
            for name, block in self.STEAM_PLANT.items()
        }
        return {
            "pump": at["pump"],
            "pump_dir": direction,
            "pipe": at["pipe"],
            "boiler": at["boiler"],
            "boiler_dir": (8 + direction) % 16,
            "engine": at["engine"],
            "engine_dir": direction % 8,
            "poles": [at["pole-engine"], at["pole-boiler"]],
            "lab": at["lab"],
            "bbox": self._plant_block(
                pump, direction, (0, 0, self.STEAM_PLANT_W, self.STEAM_PLANT_H)
            ),
        }

    # -- modules: a blueprint's worth of entities with a home on the map ---

    def module_from_target(
        self,
        name: str,
        target: str,
        rate: float,
        inputs: frozenset[str] = frozenset(),
        machine_overrides: dict[str, str] | None = None,
    ) -> Module:
        """A belted block for one product, from the solver and the layout engine."""
        tech = techstate.TechState(gd=self.gd, researched=frozenset(self.researched))
        plan = solver.solve(
            self.gd, tech, target, rate, inputs=inputs, machine_overrides=machine_overrides
        )
        try:
            entities, io = layout.layout_belts_io(self.gd, plan)
        except layout.LayoutError as exc:
            # The layout engine has limits (pole coverage on wide blocks, more
            # than one fluid ingredient). Falling back to a machine grid keeps
            # the machines and their recipes real and verified, and records the
            # module as one whose logistics still need routing.
            self.notes.append(f"{name}: layout failed ({exc}); built as a machine grid")
            mod = self.module_from_lines(
                name, [(st.recipe, st.machine, st.machines) for st in plan.stages]
            )
            mod.inputs = dict(plan.external_inputs)
            mod.outputs = {target: rate}
            return mod
        return Module(
            name=name,
            entities=entities,
            inputs=dict(plan.external_inputs),
            outputs={target: rate},
            layout_complete=True,
            note=f"{target} at {rate:g}/s, {len(entities)} entities",
            in_ports={
                item: (int(port["tile"][0]), int(port["tile"][1]))
                for item, port in io["inputs"].items()
                if port["kind"] == "belt"
            },
            out_port=(
                (int(io["output"]["tile"][0]), int(io["output"]["tile"][1]))
                if io["output"]["kind"] == "belt"
                else None
            ),
        )

    def module_from_lines(self, name: str, lines, width: int = 26) -> Module:
        """A grid of machines with their recipes set, for what layout cannot route.

        Used for the fluid chain (refinery, chemical plants) and for lab farms:
        the machines and their configuration are real and verified, the pipes
        and belts between them are not laid out (recorded as a layout gap).
        """
        entities: list[Entity] = []
        x = y = row_h = 0
        for recipe, machine, count in lines:
            w, h = self.gd.entity_size(machine)
            for _ in range(count):
                if x + w > width:
                    x, y, row_h = 0, y + row_h + 1, 0
                entities.append(
                    Entity(name=machine, x=x + w / 2, y=y + h / 2, recipe=recipe or None)
                )
                x += w + 1
                row_h = max(row_h, h)
        self.layout_gaps.append(name)
        return Module(
            name=name,
            entities=entities,
            layout_complete=False,
            note=f"{len(entities)} machines, logistics not routed",
        )

    def module_bbox(self, mod: Module) -> tuple[int, int, int, int]:
        tiles = [t for e in mod.entities for t in _entity_tiles(self.gd, e)]
        xs = [t[0] for t in tiles]
        ys = [t[1] for t in tiles]
        return min(xs), min(ys), max(xs) - min(xs) + 1, max(ys) - min(ys) + 1

    def module_items(self, mod: Module) -> dict[str, int]:
        counts: dict[str, int] = {}
        for ent in mod.entities:
            info = self.gd.entities.get(ent.name)
            item = info.item if info else ent.name
            counts[item] = counts.get(item, 0) + 1
        return counts

    def build_module(
        self, mod: Module, near: tuple[float, float] | None = None, belted: bool = False
    ) -> Module:
        """Find ground, get the materials, then build every entity, verified.

        `belted` (logistics v1): the module takes and gives items only through
        its own belts and inserters, and its poles are wired to the plant;
        otherwise it is a legacy ``connected`` module on the ideal shared pool.
        """
        min_x, min_y, w, h = self.module_bbox(mod)
        origin = self.sites.reserve(w, h, near=near or self.pos, avoid_resources=True)
        mod.origin = (origin[0] - min_x, origin[1] - min_y)
        self.clear_block(origin[0], origin[1], w, h)
        self.acquire(self.module_items(mod))
        self.modules.append(mod)
        self.extra_watts += self.module_watts(mod)
        if mod.smelt_recipe and not belted:
            # A belted column's plates ride its own belt, not the bus.
            self.smelter_built[mod.smelt_recipe] = self.smelter_rate.get(mod.smelt_recipe, 1.0)
        # Stamping a blueprint only helps once there are bots to build the
        # ghosts: before the first roboport, a stamped module stays a field of
        # ghosts forever (seen offline). Hand-placing always works.
        if belted:
            sx, sy = STEP_OF[mod.port_dir]
            self.port_fronts |= {
                (hx + mod.origin[0] - sx, hy + mod.origin[1] - sy)
                for hx, hy in mod.in_ports.values()
            }
            self._place_module(mod, belted=True)
        elif (
            self.cfg.use_blueprints
            and self.has_roboport
            and "construction-robotics" in self.researched
        ):
            self._stamp_module(mod)
        else:
            self._place_module(mod)
        return mod

    def _place_module(self, mod: Module, belted: bool = False) -> None:
        """One verified placement per entity: works from minute one of a run."""
        dx, dy = mod.origin
        taps = mod.tap_chests if belted else {}
        poles = [e for e in mod.entities if e.name in self.gd.poles]
        if belted and poles:
            # The layout wires its own poles together; one wire to the plant
            # (to whichever of them is easiest to reach) powers them all.
            used = {
                (tx + dx, ty + dy) for e in mod.entities for tx, ty in _entity_tiles(self.gd, e)
            }
            self._wire_chain([(p.x + dx, p.y + dy) for p in poles], avoid=used)
        for ent in mod.entities:
            tiles = _entity_tiles(self.gd, ent)
            tile = (min(t[0] for t in tiles) + dx, min(t[1] for t in tiles) + dy)
            tap = taps.get((ent.x, ent.y))
            pos = self.place(
                ent.name,
                tile,
                direction=ent.direction,
                connected=not belted or tap is not None,
                tag=f"build-{mod.name}",
                belted=belted,
                kind=ent.extra.get("type"),
                filters=tap,
            )
            if ent.recipe:
                self.set_recipe(pos, ent.recipe, self.recipe_limit(mod, ent.recipe))
            elif mod.smelt_recipe and _is_furnace(self.gd, ent.name):
                self.seed_furnace(pos, mod.smelt_recipe)

    # -- logistics v1 (campaign C3) ------------------------------------------

    def add_taps(self, mod: Module, items: list[str]) -> None:
        """Feed these input ports from the shared bus: a chest (filtered to the
        item) and an inserter onto the lane head, and a pole for the inserter.

        A tap is the honest marker of a link nothing routes yet - offline the
        chest shows the bus, live it is a chest someone has to fill - so each
        one is recorded as a layout gap.
        """
        sx, sy = STEP_OF[mod.port_dir]
        for item in items:
            hx, hy = mod.in_ports[item]
            ins = (hx - sx, hy - sy)
            chest = (hx - 2 * sx, hy - 2 * sy)
            # The inserter faces its pickup (the chest), see layout.inserter.
            mod.entities.append(
                Entity("inserter", ins[0] + 0.5, ins[1] + 0.5, (mod.port_dir + 8) % 16)
            )
            mod.entities.append(Entity(self.cfg.monitor_chest, chest[0] + 0.5, chest[1] + 0.5))
            # A pole beside the chest powers the inserter (5x5 supply area).
            px, py = chest[0] + abs(sy), chest[1] + abs(sx)
            mod.entities.append(Entity(CELL_POLE, px + 0.5, py + 0.5))
            mod.tap_chests[(chest[0] + 0.5, chest[1] + 0.5)] = [item]
            self.layout_gaps.append(f"{mod.name}: {item} tapped from the bus")

    def lab_row(self, count: int, pack: str, tapped: list[str]) -> Module:
        """`count` labs fed off one belt that ends in a chest.

        The belt enters at (0, 0) flowing east; each lab has an inserter off
        it and a small pole in the gap after it; the last inserter empties the
        belt into the chest, which is what the run watches.

        `tapped`: packs made by modules not belted yet, fed from the bus. Each
        gets a dead-end belt of its own south of the labs (rows 6 and 7, an
        inserter and a long-handed one per lab), with a tap at its head. On
        the red belt they jammed it: the bus never backs up, so the tap filled
        the belt with green packs and the red ones could not get on
        (offline, model map, m8-7281: twelve labs with green and blue, no red).
        A dead-end belt backs up and throttles its tap instead.
        """
        if len(tapped) > 2:
            raise CompileError(f"a lab row has belts for two tapped packs, not {tapped}")
        ents: list[Entity] = []
        end = 4 * count
        for i in range(count):
            bx = 4 * i
            ents.extend(
                [
                    Entity("lab", bx + 1.5, 3.5),
                    Entity("inserter", bx + 1.5, 1.5, 0),  # picks (bx+1, 0)
                    Entity(CELL_POLE, bx + 3.5, 1.5),
                ]
            )
            if tapped:
                ents.extend(
                    [
                        Entity(CELL_POLE, bx + 3.5, 5.5),
                        Entity("inserter", bx + 1.5, 5.5, 8),  # picks (bx+1, 6)
                    ]
                )
            if len(tapped) > 1:
                ents.append(Entity("long-handed-inserter", bx + 2.5, 5.5, 8))  # (bx+2, 7)
        ents += [Entity("transport-belt", x + 0.5, 0.5, 4) for x in range(end)]
        ents.append(Entity("inserter", end + 0.5, 0.5, 12))  # picks (end-1, 0)
        ents.append(Entity(self.cfg.monitor_chest, end + 1.5, 0.5))
        mod = Module(
            name="labs",
            entities=ents,
            layout_complete=True,
            note=f"{count} labs on one belt",
            in_ports={pack: (0, 0)},
            port_dir=4,
            sink=(end + 1, 0),
        )
        for row, item in zip((6, 7), sorted(tapped), strict=False):
            ents += [Entity("transport-belt", x + 0.5, row + 0.5, 4) for x in range(end)]
            ents.append(Entity("inserter", -0.5, row + 0.5, 12))  # picks the chest
            ents.append(Entity(self.cfg.monitor_chest, -1.5, row + 0.5))
            mod.tap_chests[(-1.5, row + 0.5)] = [item]
        if tapped:
            ents.append(Entity(CELL_POLE, -0.5, 5.5))
            self.layout_gaps.append(f"labs: {', '.join(sorted(tapped))} tapped from the bus")
        return mod

    def route_link(self, src: Module, dst: Module, item: str) -> list[Entity]:
        """Lay a belt from `src`'s output lane into `dst`'s input port for `item`."""
        if src.out_port is None or item not in dst.in_ports:
            raise CompileError(f"no belt port from {src.name} to {dst.name} for {item}")
        ox, oy = src.origin
        sx, sy = STEP_OF[src.port_dir]
        start = (src.out_port[0] + ox + sx, src.out_port[1] + oy + sy)
        return self.route_into(start, dst, item, src.name, start_dir=src.port_dir)

    def route_into(
        self,
        start: tuple[int, int],
        dst: Module,
        item: str,
        src_name: str,
        start_dir: int | None = None,
    ) -> list[Entity]:
        """Lay a belt from the free tile `start` into `dst`'s input port for `item`.

        `start_dir` is the direction items already travel as they reach
        `start`. Without it the router once began a drill column's lane with
        an underground entrance facing back up the column, fed from its front
        by the collector belt: it took nothing, and red science's copper
        column starved (model map, m5-6333-wait with the hand columns).
        Turning off the start, on the surface or into an entrance, side-loads
        and is kept.
        """
        if item not in dst.in_ports:
            raise CompileError(f"no belt port on {dst.name} for {item}")
        hx, hy = dst.in_ports[item]
        dx, dy = STEP_OF[dst.port_dir]
        goal = (hx + dst.origin[0] - dx, hy + dst.origin[1] - dy)

        # The tile in front of each of dst's other ports is where that port's
        # own belt has to come in: a route across it walls the port off (the
        # model map: the coal lane's belt ran past the ore port, m5 iron-ore
        # goal blocked).
        others = {
            (px + dst.origin[0] - dx, py + dst.origin[1] - dy)
            for name, (px, py) in dst.in_ports.items()
            if name != item
        }

        def blocked(tile: tuple[int, int]) -> bool:
            return (
                tile in self.built
                or tile in self.terrain.water
                or tile in others
                or tile in self.power_growth
            )

        try:
            pieces = beltroute.route_belt(
                start, goal, blocked, end_dir=dst.port_dir, start_dir=start_dir
            )
        except beltroute.RouteError as exc:
            raise CompileError(f"belt {src_name} -> {dst.name} ({item}): {exc}") from exc
        tiles = sorted(beltroute.belt_tiles(pieces))
        self.sites.reserve_tiles([t for t in tiles if not self.sites.blocked(t, False)])
        counts: dict[str, int] = {}
        for piece in pieces:
            counts[piece.name] = counts.get(piece.name, 0) + 1
        self.acquire(counts)
        for piece in pieces:
            tile = (int(math.floor(piece.x)), int(math.floor(piece.y)))
            self.clear_block(tile[0], tile[1], 1, 1)
            self.place(
                piece.name,
                tile,
                direction=piece.direction,
                belted=True,
                kind=piece.extra.get("type"),
                tag=f"belt-{item}",
            )
        self.routes.append(
            {
                "from": src_name,
                "to": dst.name,
                "item": item,
                "start": start,
                "goal": goal,
                "pieces": len(pieces),
            }
        )
        return pieces

    def belted_feed(
        self, resource: str, count: int, dst: Module, item: str, rate: float = 0.0
    ) -> None:
        """Electric drills on `resource` belted into `dst`'s `item` port.

        A column of drills (Sites.drill_column) nearest the port drops onto
        one collector, which a routed belt carries into the lane head; the
        drills' poles are chained to the plant. These drills feed only `dst`:
        they are not bus mining capacity. `rate` (items/s `dst` uses) sizes
        the ore the column must stand on: `cfg.feed_horizon_s` of it, on
        tiles no other drill mines.
        """
        drill = "electric-mining-drill"
        hx, hy = dst.in_ports[item]
        port = (hx + dst.origin[0], hy + dst.origin[1])
        # A longer column stands on more ore: add drills (up to twice as many
        # and two more) until one near the port holds the horizon's worth.
        need = rate * self.cfg.feed_horizon_s
        found = None
        for n in range(count, 2 * count + 3):
            try:
                site = self.sites.find_column(
                    self.gd, resource, drill, n, near=port, need=need, exclude=self.drilled
                )
            except CompileError:
                break
            if found is None or site[1] > found[1][1]:
                found = (n, site)
            if site[1] >= need:
                break
        if found is None:
            raise CompileError(f"no column of {count} {drill} fits on the {resource} patch")
        count, ((x0, y0), _held, tiles) = found
        self.sites.reserve_tiles(tiles)
        last = 3 * (count - 1) + 1
        self.acquire(
            {
                self.gd.entities[drill].item: count,
                "transport-belt": last,
                CELL_POLE: count,
            }
        )
        self.extra_watts += count * self.gd.drills[drill]["energy_usage"]
        tag = f"feed-{resource}"
        for k in range(count):
            self.clear_block(x0, y0 + 3 * k, 3, 3)
            self.place(drill, (x0, y0 + 3 * k), direction=4, belted=True, tag=tag)
        for j in range(1, last + 1):
            self.clear_block(x0 + 3, y0 + j, 1, 1)
            self.place("transport-belt", (x0 + 3, y0 + j), direction=8, belted=True, tag=tag)
        # The column's poles reach each other; one chain to the plant (to the
        # nearest of them) powers them all, as in _place_module.
        pole_tiles = [(x0 - 1, y0 + 3 * k + 1) for k in range(count)]
        start = (x0 + 3, y0 + last + 1)
        self._wire_chain([(t[0] + 0.5, t[1] + 0.5) for t in pole_tiles], avoid={*pole_tiles, start})
        for t in pole_tiles:
            self.clear_block(t[0], t[1], 1, 1)
            self.place(CELL_POLE, t, belted=True, tag=tag)
        # The collector runs south (direction 8) into `start`.
        self.route_into(start, dst, item, f"drills-{resource}", start_dir=8)
        self.notes.append(f"{dst.name}: {count}x {drill} on {resource} belted into its {item} lane")

    def recipe_limit(self, mod: Module, recipe: str) -> dict[str, int] | None:
        """The output limit a machine of `mod` on `recipe` gets, if any."""
        if not mod.output_limits:
            return None
        products = {res.name for res in self.gd.recipes[recipe].results}
        limit = {k: v for k, v in mod.output_limits.items() if k in products}
        return limit or None

    def one_off_limits(self, mod: Module, finals: dict[str, int]) -> dict[str, int]:
        """Stock levels that let `mod` make `finals` once, and no more.

        Every item the module's own machines make gets a limit equal to what
        one set of `finals` needs of it, walked down the module's recipes (an
        intermediate the module makes for itself is capped at one set's worth
        too). The machines restock to that level as the run takes items out.
        """
        made = {}
        for ent in mod.entities:
            if ent.recipe:
                for res in self.gd.recipes[ent.recipe].results:
                    made.setdefault(res.name, ent.recipe)
        need: dict[str, float] = {}

        def add(item: str, count: float, depth: int = 0) -> None:
            if item not in made or depth > 20:
                return
            need[item] = need.get(item, 0.0) + count
            recipe = self.gd.recipes[made[item]]
            crafts = count / (recipe.result_amount(item) or 1)
            for ing in recipe.ingredients:
                if not self.gd.is_fluid(ing.name):
                    add(ing.name, ing.amount * crafts, depth + 1)

        for item, count in sorted(finals.items()):
            add(item, float(count))
        return {item: max(1, int(math.ceil(n))) for item, n in sorted(need.items())}

    def _stamp_module(self, mod: Module) -> None:
        """One blueprint import for the whole module, then wait for the bots.

        Ghosts are invisible to the memory reader (live/STATE.md R4), so the
        stamp's own read-back cannot be trusted live yet - it continues on
        failure and the following wait, on entities the reader *can* see, is
        the real gate.
        """
        dx, dy = mod.origin
        # The bots build the ghosts out of the inventory, so the stamp spends
        # the module's items just as hand placement does. Not counting them
        # left the projection holding the M4 demo's furnaces, which a later
        # hand-fed smelter then "placed" from stock that was not there.
        for item, count in self.module_items(mod).items():
            self.stock[item] = max(0, self.stock.get(item, 0) - count)
        bp = encode(
            assemble(
                mod.entities,
                label=mod.name,
                icons=[mod.entities[0].name] if mod.entities else ["blueprint"],
            )
        )
        sample = mod.entities[:3]
        first = sample[0]
        self.walk_to(first.x + dx, first.y + dy, reach=8.0, tol=2.0, stand_off=4.0)
        self.emit(
            "stamp",
            {"blueprint": bp, "x": float(dx), "y": float(dy), "connected": True},
            [m.entity_at(f"{first.name}-ghost", first.x + dx, first.y + dy, 0.6)],
            tag=f"stamp-{mod.name}",
            on_fail="continue",
            timeout=180.0,
        )
        self.wait_for(
            [m.entity_at(e.name, e.x + dx, e.y + dy, 0.6) for e in sample],
            timeout=600.0,
            poll=10.0,
        )
        if mod.smelt_recipe:
            for ent in mod.entities:
                if _is_furnace(self.gd, ent.name):
                    self.seed_furnace((ent.x + dx, ent.y + dy), mod.smelt_recipe)
        # A blueprint carries recipes but not output limits: set those by hand.
        for ent in mod.entities:
            limit = self.recipe_limit(mod, ent.recipe) if ent.recipe else None
            if limit:
                pos = (ent.x + dx, ent.y + dy)
                self.walk_to(*pos, reach=8.0, tol=2.0, stand_off=2.5)
                self.set_recipe(pos, ent.recipe, limit)

    # -- the factory plan -------------------------------------------------

    def factory_plan(self) -> lp.ResearchPlan:
        """Size the whole run: research order, pack rates and the LP factory."""
        start = techstate.TechState(gd=self.gd, researched=frozenset(self.researched))
        return lp.research_plan(
            self.gd,
            start,
            list(self.cfg.goal_techs),
            labs=self.cfg.labs,
            resources=self.gd.planet_resources(self.cfg.planet),
        )

    def smelter_overrides(self) -> dict[str, str]:
        """Force smelting onto stone furnaces in a module we must build by hand.

        At full tech the LP picks the electric furnace, which needs advanced
        circuits, which need plastic - so the mall that is supposed to *make*
        machine-only hardware would itself need machine-only hardware. A stone
        furnace is five hand-mined stone and crafts the same recipes.
        """
        return {
            name: "stone-furnace"
            for name, recipe in self.gd.recipes.items()
            if recipe.category == "smelting"
        }

    def fluid_module(
        self,
        name: str,
        targets: dict[str, float],
        inputs: frozenset[str] = frozenset(),
        categories: tuple[str, ...] | None = None,
        machine_overrides: dict[str, str] | None = None,
    ) -> Module:
        """A module the layout engine cannot route: the fluid chains.

        The LP is re-solved at the *current* tech state, not the goal one, so
        the recipes it picks are ones the run can actually set (basic oil
        processing before advanced is researched, for instance).
        """
        tech = techstate.TechState(gd=self.gd, researched=frozenset(self.researched))
        sol = lp.optimize_rates(
            self.gd,
            tech,
            targets,
            inputs=inputs,
            resources=self.gd.planet_resources(self.cfg.planet),
            machine_overrides=machine_overrides,
        )
        if sol.status != "optimal":
            raise CompileError(f"{name}: LP {sol.status}")
        lines = [
            (line.recipe, line.machine, line.machines)
            for line in sol.lines
            if categories is None or self.gd.recipes[line.recipe].category in categories
        ]
        if not lines:
            raise CompileError(f"{name}: nothing to build for {sorted(targets)}")
        mod = self.module_from_lines(name, lines)
        mod.inputs = dict(sol.raw_inputs)
        mod.outputs = dict(targets)
        mod.note = f"{mod.note}; {', '.join(sorted(r for r, _, _ in lines))}"
        return mod

    def plate_module(self, plate: str, rate: float, suffix: str = "") -> Module:
        """A dedicated smelting column for one plate, so every furnace in it
        smelts the same thing (and can be configured by feeding it ore)."""
        # Stone furnaces, not electric ones: an electric furnace needs
        # advanced circuits (so plastic), which would make the smeltery
        # depend on the factory it is supposed to feed.
        mod = self.module_from_target(
            f"smelting-{plate}{suffix}",
            plate,
            rate,
            machine_overrides=self.smelter_overrides(),
        )
        mod.smelt_recipe = plate
        return mod

    def mining_module(self, resource: str, rate: float, drill: str | None = None):
        """Drills on a patch, belted onto the bus. Returns the rate installed.

        The drill follows the resource: a fluid patch needs a pumpjack, and a
        mining drill refuses to go down on one at all. Capacity already
        installed for this resource counts, so asking twice does not build
        twice.
        """
        minable = self.gd.minables[resource]
        if drill is None:
            drill = "pumpjack" if minable.category == "basic-fluid" else "electric-mining-drill"
        have = self.mining_rate.get(resource, 0.0)
        if have >= rate - 1e-9:
            return have
        rate -= have
        per_drill = self.gd.drills[drill]["mining_speed"] / minable.mining_time
        per_drill *= max(1.0, minable.results[0].amount if minable.results else 1.0)
        count = max(1, int(math.ceil(rate / per_drill)))
        tiles = self.sites.drill_sites(
            self.gd,
            resource,
            drill,
            count,
            near=self.pos,
            full_coverage=minable.category != "basic-fluid",
            allow_short=True,
        )
        if len(tiles) < count:
            self.notes.append(
                f"mining {resource}: only {len(tiles)} of {count} {drill} sites fit "
                f"({len(tiles) * per_drill:.2f}/s of the {rate:.2f}/s wanted)"
            )
            count = len(tiles)
        self.acquire({self.gd.entities[drill].item: count})
        name = f"mining-{resource}"
        if self.gd.drills[drill]["energy"] == "electric":
            self.extra_watts += count * self.gd.drills[drill]["energy_usage"]
        for tile in tiles:
            self.place(drill, tile, connected=True, tag=f"drill-{resource}")
        self.layout_gaps.append(name)
        installed = have + count * per_drill
        self.mining_rate[resource] = installed
        self.modules.append(
            Module(
                name=name,
                entities=[],
                layout_complete=False,
                outputs={resource: count * per_drill},
                note=f"{count}x {drill} on {resource} (+{count * per_drill:.2f}/s)",
            )
        )
        return installed

    def power_module(self, watts: float) -> None:
        """Grow the steam plant until it can serve `watts`, fuelled off the bus.

        One plant that gets extended, not a new one per milestone: shoreline
        is scarce, and a second pump in a second bay would be a worse model of
        what a run actually does.
        """
        per_engine = self.gd.generator_power("steam-engine")
        have = self.power_capacity
        if have >= watts:
            return
        if self.cfg.belt_logistics and self.power_plant is not None:
            self.power_row(watts)
            return
        engines = max(1, int(math.ceil((watts - have) / per_engine)))
        boilers = max(1, int(math.ceil(engines * per_engine / 1.8e6)))
        self.acquire({"boiler": boilers, "steam-engine": engines})
        if self.power_plant is None:
            self.acquire({"offshore-pump": 1})
            shore, facing = self._shore_site()
            pump = self.place("offshore-pump", shore, direction=facing, connected=True, tag="power")
            self.power_plant = {
                "shore": shore,
                "dir": facing,
                "pump": pump,
                "next": self.STEAM_PLANT_H + 1,
            }
        # Extensions go behind the first plant, further from the water: the
        # shore is in front of the pump in whichever direction it faces, and
        # the site book never hands out water or the first plant's own block.
        shore = self.power_plant["shore"]
        ax, ay = rotate_offset(0, 1, self.power_plant["dir"])
        depth = self.power_plant["next"]
        for name, count in (("boiler", boilers), ("steam-engine", engines)):
            w, h = self.gd.entity_size(name)
            for _ in range(count):
                tile = self.sites.reserve(w, h, near=(shore[0] + ax * depth, shore[1] + ay * depth))
                self.clear_block(tile[0], tile[1], w, h)
                self.place(name, tile, connected=True, tag="power")
                behind = (tile[0] - shore[0]) * ax + (tile[1] - shore[1]) * ay
                depth = max(depth, behind) + 4
        self.power_plant["next"] = depth
        self.power_capacity = have + engines * per_engine
        self.grid_fed = True
        # Boilers burn 0.45 coal/s per 1.8 MW; burner furnaces burn more, so
        # keep the coal drills ahead of the plant with a margin.
        if self.mining_rate.get(FUEL):
            self.mining_module(FUEL, self.power_capacity / 1.8e6 * 0.45 * 2.0 + 1.0)
        self.layout_gaps.append("power")
        self.notes.append(
            f"power +{boilers} boilers +{engines} steam engines "
            f"(now {self.power_capacity / 1e6:.1f} MW, coal "
            f"{self.power_capacity / 1.8e6 * 0.45:.2f}/s)"
        )

    #: A belt-fed row of boilers, drawn for a pump on tile (0, 0) facing north
    #: (water north of it), unit i of n: name -> (dx, dy, w, h) of the north-
    #: facing drawing (power_row_layout turns it). Pieces checked against the
    #: prototypes' connections the same way as STEAM_PLANT:
    #: - pipes run south from the pump to the first boiler's water inlet;
    #: - boilers face south, end to end along the row with a pipe between two
    #:   (water connections on the west and east ends of a boiler's northern
    #:   row, so the water passes through each boiler to the next);
    #: - two steam engines (3x5, vertical) stacked south of each boiler (the
    #:   first one's north end is under the boiler's steam outlet, the second
    #:   takes the steam through the first): 1.8 MW, one boiler's output;
    #: - a coal belt along row 1 flowing west, an inserter on row 2 above each
    #:   boiler's middle tile picking from the belt (north), dropping into the
    #:   boiler (south);
    #: - poles in the gap column after each boiler, at rows 2, 7 and 12: row 2
    #:   covers the inserters either side, rows 7 and 12 the engines either
    #:   side, all within one another's wire reach.
    ROW_STRIDE = 4
    ROW_H = 15

    def power_row_layout(
        self, pump: tuple[int, int], direction: int, n: int, rows: int = 1, first: int = 0
    ) -> dict:
        """Every piece of `rows` stacked rows of n boilers (top-left tiles,
        turned to face `direction`), each row's belt head, and the direction
        coal enters them.

        Rows stack away from the water, ROW_H apart; the pipe column at dx 0
        runs down beside them and meets each row's first boiler (a steam
        engine's fluid connections are on its ends only, so the pipe passing
        its side connects nothing). `first` > 0 lays rows first.. behind
        rows already built off the same pump: only the new pieces, the pipe
        column carried on from the last row's boiler.
        """
        k, rh = self.ROW_STRIDE, self.ROW_H

        def at(dx: int, dy: int, w: int = 1, h: int = 1) -> tuple[int, int]:
            return self._plant_block(pump, direction, (dx, dy, w, h))[:2]

        out: dict = {
            "pump": pump,
            "pump_dir": direction,
            "pipes": [
                at(0, y)
                for y in range(
                    1 if first == 0 else rh * (first - 1) + 4, rh * (first + rows - 1) + 4
                )
            ],
            "boilers": [],
            "boiler_dir": (8 + direction) % 16,
            "engines": [],
            "engine_dir": direction % 8,
            "inserters": [],
            "inserter_dir": direction % 16,
            "belts": [],
            "belt_dir": (12 + direction) % 16,
            "heads": [],
            "poles": [],
            "bbox": self._plant_block(pump, direction, (0, rh * first, k * n + 1, rh * rows)),
        }
        for r in range(first, first + rows):
            y = rh * r
            out["pipes"] += [at(k + k * i, y + 3) for i in range(n - 1)]
            out["boilers"] += [at(1 + k * i, y + 3, 3, 2) for i in range(n)]
            out["engines"] += [
                at(1 + k * i, y + 5 + 5 * j, 3, 5) for i in range(n) for j in range(2)
            ]
            out["inserters"] += [at(2 + k * i, y + 2) for i in range(n)]
            out["belts"] += [at(x, y + 1) for x in range(2, k * (n - 1) + 3)]
            out["heads"].append(at(k * (n - 1) + 2, y + 1))
            out["poles"] += [at(k + k * i, y + d) for i in range(n) for d in (2, 7, 12)]
        out["head"] = out["heads"][0]
        return out

    #: Coal each new boiler gets by hand, so the row (and the electric drills
    #: that will feed it) can start before the first coal arrives by belt.
    ROW_BOOT_COAL = 50

    def power_row(self, watts: float) -> None:
        """Grow the power by a belt-fed boiler row on its own stretch of shore.

        Live, nothing feeds a boiler but an inserter or a hand (m5-0753: the
        first version placed boilers and engines with no pipe, no wire and no
        fuel, and the simulator fuelled them off the shared pool). So each
        row is a real plant: its own offshore pump, pipes, boilers with two
        engines each, its poles wired to the network, and a coal belt from a
        column of electric drills with an inserter into every boiler. Until
        that belt exists, the first boiler stays hand-fuelled (`grid_fed`).
        """
        per_engine = self.gd.generator_power("steam-engine")
        while self.power_capacity < watts:
            want = max(1, int(math.ceil((watts - self.power_capacity) / (2 * per_engine))))
            # The most boilers (up to `want`) a free stretch of shore takes,
            # long rows first (later ones extend them backwards); then another site.
            shapes = sorted(
                {
                    (min(n * rows, want), n, rows)
                    for n in range(1, min(want, self.ROW_MAX) + 1)
                    for rows in range(1, self.ROW_DEPTH + 1)
                    if n * (rows - 1) < want
                },
                key=lambda t: (-t[0], t[2], -t[1]),
            )
            if self._extend_row(want):
                continue
            for _total, n, rows in shapes:
                try:
                    site = self._shore_site(
                        self.ROW_STRIDE * n + 1,
                        self.ROW_H * rows,
                        near=self.power_plant["shore"],
                    )
                except CompileError:
                    continue
                self._power_row(n, rows, *site)
                break
            else:
                raise CompileError("no shore with room for even one belt-fed boiler")

    def _extend_row(self, want: int) -> bool:
        """Lay up to `want` boilers' worth of rows behind a row already built
        (its pump's water carries on down the pipe column), as many rows as
        the free land behind it takes. False when no row has room."""
        # Rows behind may be shorter than the first: the pipe column at dx 0
        # feeds any of them.
        options = sorted(
            (
                (-min(want, n * rows), rows, -n, i)
                for i, plant in enumerate(self.power_rows)
                for n in range(1, plant["n"] + 1)
                for rows in range(1, self.ROW_DEPTH + 1)
                if n * (rows - 1) < want
            )
        )
        for _total, rows, neg_n, i in options:
            plant, n = self.power_rows[i], -neg_n
            built = plant["rows"]
            x0, y0, w, h = self._plant_block(
                plant["pump"],
                plant["dir"],
                (0, self.ROW_H * built, self.ROW_STRIDE * n + 1, self.ROW_H * rows),
            )
            block = {(x0 + i, y0 + j) for i in range(w) for j in range(h)}
            # Its own growth land is reserved already; anything else is not.
            if any(self.sites.blocked(t) and t not in self.power_growth for t in block):
                continue
            self.power_growth -= block
            self.sites.reserve_tiles(block)
            self.clear_block(x0, y0, w, h)
            self._power_row(n, rows, plant["pump"], plant["dir"], first=built)
            return True
        return False

    #: The widest and the deepest a boiler row gets (boilers along, rows back).
    ROW_MAX = 6
    ROW_DEPTH = 4

    def _power_row(
        self, n: int, rows: int, pump_tile: tuple[int, int], facing: int, first: int = 0
    ) -> None:
        """Build `rows` rows of n boilers off one pump on `pump_tile` (see
        power_row); `first` > 0 extends that pump's plant behind its rows."""
        per_engine = self.gd.generator_power("steam-engine")
        row = self.power_row_layout(pump_tile, facing, n, rows, first)
        width = n
        n *= rows  # boilers in all
        self.acquire(
            {
                "offshore-pump": 1 if first == 0 else 0,
                "pipe": len(row["pipes"]),
                "boiler": n,
                "steam-engine": 2 * n,
                "inserter": n,
                "transport-belt": len(row["belts"]),
                CELL_POLE: len(row["poles"]),
            }
        )
        tag = "power"
        if first == 0:
            # The land behind a new row, for the rows that will extend it:
            # free tiles only, so it never takes what is already claimed.
            x0, y0, w, h = self._plant_block(
                pump_tile,
                facing,
                (0, self.ROW_H * rows, self.ROW_STRIDE * width + 1, self.ROW_H * self.ROW_DEPTH),
            )
            grow = {
                (x0 + i, y0 + j)
                for i in range(w)
                for j in range(h)
                if not self.sites.blocked((x0 + i, y0 + j))
            }
            self.sites.reserve_tiles(grow)
            self.power_growth |= grow
            self.place("offshore-pump", row["pump"], direction=facing, tag=tag)
        for tile in row["pipes"]:
            self.place("pipe", tile, tag=tag)
        boilers = [
            self.place("boiler", t, direction=row["boiler_dir"], belted=True, tag=tag)
            for t in row["boilers"]
        ]
        for tile in row["engines"]:
            self.place("steam-engine", tile, direction=row["engine_dir"], tag=tag)
        for tile in row["belts"]:
            self.place("transport-belt", tile, direction=row["belt_dir"], belted=True, tag=tag)
        for tile in row["inserters"]:
            self.place("inserter", tile, direction=row["inserter_dir"], belted=True, tag=tag)
        pole_tiles = list(row["poles"])
        self._wire_chain([(t[0] + 0.5, t[1] + 0.5) for t in pole_tiles], avoid=set(pole_tiles))
        for tile in pole_tiles:
            self.place(CELL_POLE, tile, belted=True, tag=tag)
        self.power_capacity += 2 * n * per_engine
        # The coal belt: electric drills on the nearest coal, routed into the
        # row's head. A boiler at full load burns 1.8 MW / 4 MJ = 0.45 coal/s.
        drill = "electric-mining-drill"
        per_drill = self.gd.drills[drill]["mining_speed"] / self.gd.minables[FUEL].mining_time
        burn = 2 * n * per_engine / (self.gd.fuel_value(FUEL) or 4e6)
        drills = max(1, int(math.ceil(burn * (1.0 + self.MARGIN) / per_drill)))
        per_row = max(1, int(math.ceil(drills / rows)))
        for r, at in enumerate(row["heads"]):
            head = Module(
                name=f"power-row-{pump_tile[0]}_{pump_tile[1]}-{first + r}",
                entities=[],
                in_ports={FUEL: at},
                port_dir=row["belt_dir"],
            )
            self.belted_feed(FUEL, per_row, head, FUEL, rate=burn / len(row["heads"]))
        # Only now the boot coal: the drills that keep the row going run on
        # its power. Put in before the belt was laid (~150 pieces on the real
        # map, each a click that costs ten game seconds at x10) it burnt out
        # first, and with no power no drill ever mined (calibrated x10 sim,
        # m5-0954). The first boiler gets its last top-up here as well.
        self.boiler_topup()
        for pos in boilers:
            self.ensure_fuel(self.ROW_BOOT_COAL)
            # Up to a level, not a count: the belt's inserter may have fed the
            # boiler already, and its slot holds one stack (live m5-1037: 5
            # coal in it, 45 of 50 went in, the step wanted all 50 to leave).
            self.walk_to(pos[0], pos[1], reach=7.0, tol=2.0, stand_off=3.0)
            self.emit(
                "insert",
                {
                    "x": pos[0],
                    "y": pos[1],
                    "item": FUEL,
                    "count": self.ROW_BOOT_COAL,
                    "fill_to": self.ROW_BOOT_COAL,
                },
                [m.entity_contains(pos[0], pos[1], FUEL, 1)],
                tag="insert",
                timeout=90.0,
            )
            self.stock[FUEL] = max(0, self.stock.get(FUEL, 0) - self.ROW_BOOT_COAL)
        plant = next((p for p in self.power_rows if p["pump"] == pump_tile), None)
        if plant is None:
            plant = {"pump": pump_tile, "dir": facing, "n": width, "rows": 0, "boilers": []}
            self.power_rows.append(plant)
        plant["rows"] += rows
        plant["boilers"] += boilers
        self.grid_fed = True
        self.notes.append(
            f"power row at {pump_tile}: +{n} belt-fed boilers +{2 * n} steam engines "
            f"(now {self.power_capacity / 1e6:.1f} MW), {drills} coal drills"
        )

    def plate_source(self, item: str) -> tuple[float, float] | None:
        """Where the run's hands take `item` from the factory, if anywhere.

        A plate with a belted hand column (`hand_column`) comes out of that
        column's chest, which the game really fills. Otherwise a plate the
        bus smeltery makes comes out of the monitor chest (the shared-pool
        model: live, nothing fills it - m5-2819 waited 1800 s on 0 plates).
        """
        if item in self.plate_chests:
            return self.plate_chests[item]
        if self._bus_chest is not None and self.smelter_built.get(item):
            return self._bus_chest
        return None

    def bus_chest(self) -> tuple[float, float]:
        """A connected chest: the factory's observable window (and our stock)."""
        if self._bus_chest is None:
            chest = self.cfg.monitor_chest
            self.acquire({chest: 1})
            tile = self.sites.reserve(1, 1, near=self.pos, pad=0)
            self.clear_block(tile[0], tile[1], 1, 1)
            self._bus_chest = self.place(chest, tile, connected=True, tag="bus")
            self._bus_chest_step = self.steps[-1]
        return self._bus_chest

    def filter_bus_chest(self) -> list[str]:
        """Filter the monitor chest to every item the mission reads from it.

        The chest is the run's window on the bus, one stack per item. Left
        unfiltered it shows whatever kinds come first, and once the bus
        carries more kinds than the chest has slots the rest are invisible:
        M9 waited forever for steel-plate on a 16-slot chest. Run after the
        whole mission is compiled, because the shopping list grows with it.
        Live, each filter is one filtered inserter off the bus.
        """
        if self._bus_chest is None or self._bus_chest_step is None:
            return []
        cx, cy = self._bus_chest
        items: set[str] = set()
        for step in self.steps:
            if step.kind == "take" and (step.params["x"], step.params["y"]) == (cx, cy):
                items.add(step.params["item"])
            for cond in (*step.expect, *step.require):
                args = cond.args
                if cond.kind == "entity_contains" and (args["x"], args["y"]) == (cx, cy):
                    items.add(args["item"])
        filters = sorted(items)
        slots = self.gd.entities[self.cfg.monitor_chest].inventory_size or 16
        if len(filters) > slots:
            raise CompileError(
                f"the monitor chest has {slots} slots and the run reads {len(filters)} "
                f"items from it: {filters}"
            )
        self._bus_chest_step.params["filters"] = filters
        return filters

    # -- research driving -------------------------------------------------

    def research_available(self, plan, packs: set[str]) -> list[str]:
        """Research everything in the plan whose science packs we now produce.

        The plan's order is prerequisite-correct, so walking it in order and
        skipping what needs packs we do not have yet keeps the sequence valid.
        """
        done: list[str] = []
        for entry in plan.order:
            tech = self.gd.techs[entry.tech]
            if entry.tech in self.researched:
                continue
            if not set(tech.packs) <= packs:
                continue
            if any(p not in self.researched for p in tech.prerequisites):
                continue
            if tech.trigger:
                # Someone has to do the thing first; the milestone that
                # arranges it picks the tech up (M7 for oil processing).
                continue
            self.research(entry.tech)
            done.append(entry.tech)
        return done

    def module_inputs(self, modules: list[Module]) -> dict[str, float]:
        """Every external input these modules consume, per second, summed."""
        need: dict[str, float] = {}
        for mod in modules:
            for item, rate in mod.inputs.items():
                need[item] = need.get(item, 0.0) + rate
        return need

    def supply_ore(self, modules: list[Module]) -> None:
        """Extend the drills for these modules' ore, cumulatively.

        The accumulation matters: mining_module only adds what a resource is
        short of, so handing it one module's need at a time leaves the base
        mining for the newest module alone.
        """
        for ore, rate in sorted(self.ore_needs(modules).items()):
            if ore == FUEL:
                continue
            self.ore_need[ore] = self.ore_need.get(ore, 0.0) + rate
            self.mining_module(ore, self.ore_need[ore])

    def ore_needs(self, modules: list[Module]) -> dict[str, float]:
        """Raw mined inputs these modules consume, per second, summed."""
        need: dict[str, float] = {}
        for mod in modules:
            for item, rate in mod.inputs.items():
                if item in self.gd.minables:
                    need[item] = need.get(item, 0.0) + rate
        return need

    POWER_HEADROOM = 1.5  # measured: 1.3 left the factory at 96% satisfaction

    def module_watts(self, mod: Module) -> float:
        """Electric draw of one module's entities."""
        watts = 0.0
        for ent in mod.entities:
            info = self.gd.entities.get(ent.name)
            if info is not None and info.energy == "electric":
                watts += info.energy_usage
            elif ent.name in self.gd.labs:
                watts += self.gd.labs[ent.name]["energy_usage"]
        return watts

    def power_for(self, modules: list[Module], extra_watts: float = 0.0) -> float:
        """Electric draw of these modules *plus everything already built*.

        The accumulated draw is the point: a plant sized only for the module
        being added now leaves the whole factory brown-out, and in this model
        inserters are electric too - so a power shortfall starves machines of
        their ingredients rather than merely slowing them.
        """
        watts = extra_watts + self.extra_watts + sum(self.module_watts(m) for m in modules)
        return watts * self.POWER_HEADROOM

    # -- M5: red science automated ----------------------------------------

    def milestone_m5(self, plan) -> None:
        """The first self-running factory: coal, power, ore, plates, red packs.

        The bootstrap order comes out of the model: a connected burner drill on
        coal fuels itself off the bus and still nets coal, so a hand-mined seed
        in the bus chest starts the coal loop, the coal runs the boilers, the
        boilers power the electric drills, and from there the factory feeds
        itself.

        The smeltery is sized once, for the *whole* research plan's ore intake,
        not per science pack. Modules share one item pool, so a smeltery sized
        for the red packs alone gets drained by the first module that wants a
        plate and the later packs never flow (measured: a sim run reached blue
        science with 20 k ore on the bus and three iron plates).
        """
        self._milestone = "M5"
        # M3 makes exactly the packs its own two techs need, so logistics
        # (undergrounds/splitters the layout kit needs) brings its own.
        pack = "automation-science-pack"
        units = self.gd.techs["logistics"].unit_count or 0
        if self.first_lab is not None and units:
            self.supply({pack: units})
            self.insert(self.first_lab, pack, units)
        self.research("logistics")

        chest = self.bus_chest()
        self.ensure_fuel(100)
        self.insert(chest, FUEL, 100)

        rate = plan.pack_rates.get("automation-science-pack", 0.3)
        red = self.module_from_target(
            "red-science", "automation-science-pack", rate, inputs=frozenset(PLATES)
        )
        belted = self.cfg.belt_logistics and red.out_port is not None
        # The hand columns are chosen before the smeltery is sized: the hand
        # allowance of their plates is theirs, not the bus's.
        hands = self.hand_feeders() if belted and self.cfg.hand_columns else {}
        self.hand_plates = frozenset(hands)
        smelters = self.smeltery(plan)
        feeders: dict[str, Module] = {}
        feed_watts = 0.0
        if belted:
            feeders = self.red_feeders(red)
            self.add_taps(red, sorted(set(red.in_ports) - set(feeders)))
            feed_watts = self.feed_watts(feeders)
            later = {
                p for entry in plan.order for p in self.gd.techs[entry.tech].packs if p != pack
            }
            labs = self.lab_row(self.cfg.labs, pack, sorted(later))
        else:
            labs = self.module_from_lines("labs", [(None, "lab", self.cfg.labs)])
        feed_watts += self.feed_watts(hands)
        load = [red, labs, *smelters, *feeders.values(), *hands.values()]
        watts = self.power_for(load, extra_watts=1.0e6 + feed_watts)

        self.mining_module(FUEL, 1.0 + watts / 4.0e6, drill="burner-mining-drill")
        # The plant grows before the electric drills go down: wired load on
        # the first, hand-fuelled boiler alone drains it, and the assembler
        # cell (the hand-craft limit) hangs off the same network.
        self.power_module(self.power_for(load, extra_watts=1.0e6 + feed_watts))
        for plate, column in sorted(hands.items()):
            self.build_hand_column(plate, column)
        self.supply_ore(smelters)
        for mod in smelters:
            self.build_module(mod, near=(chest[0] + 10, chest[1] - 30))
        self.build_module(red, near=(chest[0] + 10, chest[1]), belted=belted)
        for plate, feeder in sorted(feeders.items()):
            self.build_feeder(feeder, red, plate)
        if belted:
            ox, oy = red.origin
            tail = (red.out_port[0] + ox, red.out_port[1] + oy)
            self.build_module(labs, near=(tail[0] + 4, tail[1] + 8), belted=True)
            self.route_link(red, labs, pack)
            # The packs the labs do not take end up in the row's chest.
            watch = (labs.sink[0] + labs.origin[0] + 0.5, labs.sink[1] + labs.origin[1] + 0.5)
        else:
            self.build_module(labs, near=(chest[0] + 10, chest[1] + 30))
            watch = chest
        self.wait_for(
            [m.entity_contains(watch[0], watch[1], pack, 20)],
            timeout=3600.0,
            poll=30.0,
        )
        self.rate_check(pack, rate)
        self.checkpoint("m5-red-automated", [m.entity_contains(watch[0], watch[1], pack, 20)])
        self.research_available(plan, {"automation-science-pack"})

    # -- logistics v1: red science fed by belts end to end (campaign C3b) ----

    def red_feeders(self, red: Module) -> dict[str, Module]:
        """A belted smelting column per plate lane of `red`, sized for it alone.

        The bus smeltery keeps feeding everything else; these columns exist
        so red science runs on what belts bring it - live, a tap is a chest
        nobody fills. A plate whose column the layout engine cannot give belt
        ports (ore, coal and an output lane) stays on a tap.
        """
        out: dict[str, Module] = {}
        for plate in sorted(red.in_ports):
            if plate not in ("iron-plate", "copper-plate"):
                continue
            mod = self.plate_module(plate, red.inputs.get(plate, 0.0), suffix="-red")
            ore = self.gd.recipes[plate].ingredients[0].name
            if mod.out_port is None or not {ore, FUEL} <= set(mod.in_ports):
                self.notes.append(f"{mod.name}: no belt ports, {plate} stays on a tap")
                continue
            out[plate] = mod
        return out

    def feed_drills(self, feeder: Module) -> dict[str, int]:
        """Electric drills a feeder's ore and coal lanes need."""
        speed = self.gd.drills["electric-mining-drill"]["mining_speed"]
        out = {}
        for item, rate in sorted(feeder.inputs.items()):
            if item in feeder.in_ports and item in self.gd.minables:
                per_drill = speed / self.gd.minables[item].mining_time
                out[item] = max(1, int(math.ceil(rate * (1.0 + self.MARGIN) / per_drill)))
        return out

    def feed_watts(self, feeders: dict[str, Module]) -> float:
        usage = self.gd.drills["electric-mining-drill"]["energy_usage"]
        return sum(usage * n for f in feeders.values() for n in self.feed_drills(f).values())

    def build_feeder(self, feeder: Module, red: Module, plate: str) -> None:
        """Build one feeder column by its ore patch, belt its plates into
        red science, and belt drills on ore and coal into its lanes."""
        hx, hy = red.in_ports[plate]
        port = (hx + red.origin[0], hy + red.origin[1])
        # Three belts meet at the column (ore in, coal in, plates out), so it
        # goes where their total length is least: near the geometric median
        # of the ore and coal nearest the port and the port itself. Next to
        # the ore patch, the real map's coal (60-90 tiles away) cost 250
        # more belt pieces than this.
        sources = [self._nearest_tile(item, port) for item in sorted(self.feed_drills(feeder))]
        self.build_module(feeder, near=_median([port, *sources]), belted=True)
        self.route_link(feeder, red, plate)
        for item, count in sorted(self.feed_drills(feeder).items()):
            self.belted_feed(item, count, feeder, item, rate=feeder.inputs[item])

    def hand_feeders(self) -> dict[str, Module]:
        """A belted smelting column per hand plate, sized for the hands alone.

        The run's own crafting takes plates out of the factory (ensure_item).
        The bus smeltery's monitor chest is the shared-pool model, and live
        nothing fills it: m5-2819 waited 1800 s for 24 iron plates in a chest
        that held the 100 coal put in by hand. These columns are fed by their
        own belted drills and end in a chest (`chest_sink`), so the plates the
        run takes are ones the game made. A plate whose column gets no belt
        ports stays on the bus (a layout gap).
        """
        out: dict[str, Module] = {}
        for plate in ("iron-plate", "copper-plate"):
            mod = self.plate_module(plate, self.HAND_ALLOWANCE, suffix="-hand")
            ore = self.gd.recipes[plate].ingredients[0].name
            if mod.out_port is None or not {ore, FUEL} <= set(mod.in_ports):
                self.layout_gaps.append(f"{mod.name}: no belt ports, {plate} stays on the bus")
                continue
            out[plate] = mod
        return out

    def chest_sink(self, item: str) -> Module:
        """One belt tile flowing east into an inserter and a chest.

        The end of a hand column's plate lane: the chest is what the run takes
        from, and once it is full the lane backs up and the column idles.
        """
        ents = [
            Entity("transport-belt", 0.5, 0.5, 4),
            Entity("inserter", 1.5, 0.5, 12),  # picks (0, 0), drops into (2, 0)
            Entity(self.cfg.monitor_chest, 2.5, 0.5),
            Entity(CELL_POLE, 1.5, 1.5),
        ]
        return Module(
            name=f"sink-{item}",
            entities=ents,
            layout_complete=True,
            note=f"{item} lane into a chest",
            in_ports={item: (0, 0)},
            port_dir=4,
            sink=(2, 0),
        )

    def build_hand_column(self, plate: str, feeder: Module) -> tuple[float, float]:
        """Build `feeder` and its sink near the base, belt drills on its ore
        and coal into it, and make its chest the plate's source for the hands."""
        sink = self.chest_sink(plate)
        base = self._bus_chest or self.pos
        sources = [self._nearest_tile(item, base) for item in sorted(self.feed_drills(feeder))]
        self.build_module(feeder, near=_median([base, *sources]), belted=True)
        # The input lanes first: the plate belt is one tile out of the column,
        # and routed first it can run across the tile an input lane needs.
        for item, count in sorted(self.feed_drills(feeder).items()):
            self.belted_feed(item, count, feeder, item, rate=feeder.inputs[item])
        ox, oy = feeder.origin
        tail = (feeder.out_port[0] + ox, feeder.out_port[1] + oy)
        self.build_module(sink, near=(tail[0] + 3, tail[1] + 3), belted=True)
        self.route_link(feeder, sink, plate)
        chest = (sink.sink[0] + sink.origin[0] + 0.5, sink.sink[1] + sink.origin[1] + 0.5)
        self.plate_chests[plate] = chest
        self.notes.append(f"{plate} for the hands: {feeder.name} into the chest at {chest}")
        return chest

    def _nearest_tile(self, resource: str, to: tuple[float, float]) -> tuple[int, int]:
        patch = self.terrain.patch(resource)
        if not patch:
            raise CompileError(f"no {resource} on this map")
        return min(patch, key=lambda t: ((t[0] - to[0]) ** 2 + (t[1] - to[1]) ** 2, t))

    def smeltery(self, plan) -> list[Module]:
        """Smelting columns sized for the whole plan's ore intake.

        The LP's raw inputs are the honest totals: one iron ore is one iron
        plate, and the steel line's own iron draw is already inside that ore
        figure.
        """
        raw = plan.factory.raw_inputs
        return self.extend_smeltery(
            {
                "iron-plate": raw.get("iron-ore", 0.0),
                "copper-plate": raw.get("copper-ore", 0.0),
                "steel-plate": sum(
                    line.crafts_per_sec
                    for line in plan.factory.lines
                    if line.recipe == "steel-plate"
                ),
            }
        )

    def plate_chain(self, needs: dict[str, float]) -> dict[str, float]:
        """Add the plates that making these plates consumes.

        Steel is five iron plates, so a steel column is a large iron-plate
        consumer in its own right: a smeltery sized without it starves the
        whole base of iron (measured - the bus never held 25 iron plates while
        the steel columns ate every one).
        """
        out = dict(needs)
        for plate, rate in sorted(needs.items()):
            recipe = self.gd.recipes.get(plate)
            if recipe is None or rate <= 0:
                continue
            for ing in recipe.ingredients:
                if ing.name in PLATES:
                    out[ing.name] = out.get(ing.name, 0.0) + ing.amount * rate
        return out

    def extend_smeltery(self, needs: dict[str, float]) -> list[Module]:
        """Add smelting capacity for any plate the base is short of.

        Called again whenever a new consumer appears (the mall wants plates
        too), and it only builds the shortfall. Steel takes plates as an input
        so its furnaces smelt steel and nothing else - a furnace keeps the
        first recipe it is fed - and it waits for `steel-processing`.
        """
        tech = techstate.TechState(gd=self.gd, researched=frozenset(self.researched))
        needs = self.plate_chain(needs)
        mods: list[Module] = []
        for plate in PLATES:  # iron, then copper, then steel: chain order
            rate = needs.get(plate, 0.0)
            if rate <= 0:
                continue
            have = self.smelter_rate.get(plate, 0.0)
            if have >= rate - 1e-9:
                continue
            if plate not in tech.unlocked_recipes:
                self.notes.append(f"smeltery: {plate} deferred, its recipe is not unlocked yet")
                continue
            # The surplus is for the hands, so none for steel (never hand-taken)
            # nor for a plate with a hand column of its own (C4 m5-2819): the
            # hands take that one from the column's chest, never off the bus.
            # Counted twice, the M5 smeltery grew by 1.1/s of iron and copper
            # each - furnaces, drills and the circuits to craft them - and the
            # model-map M5 took 15043 s, past the four-hour mark.
            hand_taken = plate != "steel-plate" and plate not in self.hand_plates
            allowance = self.HAND_ALLOWANCE if hand_taken else 0.0
            short = (rate + allowance - have) * (1.0 + self.MARGIN)
            if plate == "steel-plate":
                mod = self.module_from_target(
                    f"smelting-{plate}-{len(self.modules)}",
                    plate,
                    short,
                    inputs=frozenset({"iron-plate"}),
                    machine_overrides=self.smelter_overrides(),
                )
                mod.smelt_recipe = plate
            else:
                mod = self.plate_module(plate, short, suffix=f"-{len(self.modules)}")
            self.smelter_rate[plate] = have + short
            mods.append(mod)
            self.notes.append(f"smeltery: +{short:.2f}/s of {plate} (now {have + short:.2f}/s)")
        return mods

    # -- M6: green science -------------------------------------------------

    def milestone_m6(self, plan) -> None:
        self._milestone = "M6"
        chest = self.bus_chest()
        rate = plan.pack_rates.get("logistic-science-pack", 0.3)
        green = self.module_from_target(
            "green-science", "logistic-science-pack", rate, inputs=frozenset(PLATES)
        )
        # Plates come from the one smeltery, sized for the whole plan; new
        # plate recipes (steel, once steel-processing is in) join it here.
        smelters = self.smeltery(plan)
        self.power_module(self.power_for([green, *smelters]))
        self.supply_ore(smelters)
        for mod in smelters:
            self.build_module(mod, near=(chest[0] - 40, chest[1] - 30))
        self.build_module(green, near=(chest[0] - 40, chest[1]))
        self.wait_for(
            [m.entity_contains(chest[0], chest[1], "logistic-science-pack", 20)],
            timeout=3600.0,
            poll=30.0,
        )
        self.rate_check("logistic-science-pack", rate)
        self.checkpoint(
            "m6-green-automated",
            [m.entity_contains(chest[0], chest[1], "logistic-science-pack", 20)],
        )
        self.research_available(plan, {"automation-science-pack", "logistic-science-pack"})

    # -- M7: oil ------------------------------------------------------------

    def milestone_m7(self, plan) -> None:
        """Crude oil, refining and the chemistry the later packs need.

        `oil-processing` is a trigger tech in 2.0: a pumpjack touching crude
        oil is what unlocks the refinery, so the pumpjacks go down first. The
        chemistry is sized for the blue-science rate and built from recipes
        that are unlocked *now* - advanced oil processing is still three
        technologies away at this point.
        """
        self._milestone = "M7"
        crude = plan.factory.raw_inputs.get("crude-oil", 10.0)
        self.mining_module("crude-oil", crude)
        self.wait_for([m.researched("oil-processing")], timeout=900.0, poll=15.0)
        self.researched.add("oil-processing")
        self.research_available(plan, {"automation-science-pack", "logistic-science-pack"})

        blue_rate = plan.pack_rates.get("chemical-science-pack", 0.2)
        oil = self.fluid_module(
            "oil-and-chemistry",
            {"chemical-science-pack": blue_rate},
            inputs=frozenset({*PLATES, "iron-ore", "copper-ore", "coal", "stone"}),
            categories=CHEMISTRY,
        )
        self.power_module(self.power_for([oil]))
        chest = self.bus_chest()
        self.build_module(oil, near=(chest[0], chest[1] - 40))
        self.checkpoint(
            "m7-oil",
            [m.researched("oil-processing"), m.entity_recipe(*self._first_recipe_pos(oil))],
        )

    def _first_recipe_pos(self, mod: Module) -> tuple[float, float, str]:
        for ent in mod.entities:
            if ent.recipe:
                return (ent.x + mod.origin[0], ent.y + mod.origin[1], ent.recipe)
        raise CompileError(f"module {mod.name} configures no recipe")

    # -- M8: blue science and the rest of the research ---------------------

    def milestone_m8(self, plan) -> None:
        self._milestone = "M8"
        chest = self.bus_chest()
        rate = plan.pack_rates.get("chemical-science-pack", 0.2)
        blue = self.module_from_target(
            "blue-science",
            "chemical-science-pack",
            rate,
            inputs=frozenset({*PLATES, "sulfur", "plastic-bar"}),
        )
        smelters = self.smeltery(plan)
        self.power_module(self.power_for([blue, *smelters]))
        for mod in smelters:
            self.build_module(mod, near=(chest[0] + 50, chest[1] - 30))
        self.build_module(blue, near=(chest[0] + 50, chest[1]))
        self.wait_for(
            [m.entity_contains(chest[0], chest[1], "chemical-science-pack", 10)],
            timeout=7200.0,
            poll=30.0,
        )
        self.rate_check("chemical-science-pack", rate)
        self.checkpoint(
            "m8-blue-automated",
            [m.entity_contains(chest[0], chest[1], "chemical-science-pack", 10)],
        )
        self.research_available(
            plan,
            {"automation-science-pack", "logistic-science-pack", "chemical-science-pack"},
        )
        self.build_mall(plan)

    def build_mall(self, plan) -> Module:
        """Build what the rest of the run needs and hands cannot make.

        By this point the hardware itself is machine-only (an electric furnace
        needs advanced circuits, which need plastic), and the blueprint
        pipeline needs a roboport before a stamped module can ever be built.
        So the rocket modules are *planned* here, the mall is sized to produce
        what they are built from plus the roboports, the silo and the launch
        cargo, and a roboport goes down as soon as there is one.
        """
        chest = self.bus_chest()
        self.rocket_modules = self.plan_rocket_modules()
        hardware: dict[str, int] = {"roboport": 2}
        for mod in self.rocket_modules:
            for item, count in self.module_items(mod).items():
                hardware[item] = hardware.get(item, 0) + count
        over = self.MALL_OVERSIZE
        targets = {
            item: count * over / 1800.0 for item, count in self.machine_only(hardware).items()
        }
        targets["rocket-silo"] = over / 3600.0
        targets[LAUNCH_CARGO] = over / 3600.0
        self.notes.append(f"mall builds: {sorted(targets)}")
        mall = self.fluid_module(
            "mall",
            targets,
            inputs=frozenset({*PLATES, "iron-ore", "copper-ore", "coal", "stone", "water"}),
            machine_overrides=self.smelter_overrides(),
        )
        # The mall makes one-off hardware: one set of it, restocked as the run
        # takes it, never a bus-full. Unlimited, it made rocket silos (1000
        # steel each) and platform foundations until the bus held ten stacks,
        # and every steel plate went there - M9 then waited forever for 16
        # steel in the monitor chest (measured on the model map).
        finals = dict(self.machine_only(hardware))
        finals["rocket-silo"] = 1
        finals[LAUNCH_CARGO] = 1
        mall.output_limits = self.one_off_limits(mall, finals)
        # Live, that is a limited output chest per machine, which the bot does
        # not build yet (logistics are idealised): a layout gap.
        self.layout_gaps.append("mall-output-limits")
        # The mall draws plates like any other consumer, and it is the first
        # thing to need stone (concrete for the silo): extend the smeltery and
        # the drills for both, or it starves everything else.
        extra = self.extend_smeltery(
            {p: r for p, r in mall.inputs.items() if p in PLATES}
        ) + self.extend_smeltery(
            {p: r for p, r in self.module_inputs(self.rocket_modules).items() if p in PLATES}
        )
        self.supply_ore([mall, *extra])
        self.power_module(self.power_for([mall, *extra, *self.rocket_modules]))
        for mod in extra:
            self.build_module(mod, near=(chest[0] + 20, chest[1] - 40))
        self.build_module(mall, near=(chest[0] - 60, chest[1] + 40))
        # A roboport has to exist before any module is stamped rather than
        # hand-placed, and its *coverage* is not modelled offline: a live run
        # needs one within range of every stamped block.
        self.obtain("roboport", 1, timeout=7200.0)
        tile = self.sites.reserve(4, 4, near=(chest[0] + 6, chest[1] + 6))
        self.clear_block(tile[0], tile[1], 4, 4)
        self.place("roboport", tile, connected=True, tag="roboport")
        self.has_roboport = True
        self.layout_gaps.append("roboport-coverage")
        self.mall = mall
        return mall

    def retire_one_off(self, item: str) -> None:
        """Stop the mall making `item` again once the run has taken the one it needs.

        The mall restocks to its limits as items are taken, which is right for
        hardware used up along the way but not for the silo or the launch
        cargo: a second silo is 200 processing units the rocket is waiting
        for. Live, that is emptying the item's limited output chest slot.
        """
        mall = getattr(self, "mall", None)
        if mall is None or item not in mall.output_limits:
            return
        dx, dy = mall.origin
        for ent in mall.entities:
            if ent.recipe and item in {r.name for r in self.gd.recipes[ent.recipe].results}:
                pos = (ent.x + dx, ent.y + dy)
                self.walk_to(*pos, reach=8.0, tol=2.0, stand_off=2.5)
                self.set_recipe(pos, ent.recipe, {item: 0})
        mall.output_limits[item] = 0

    def plan_rocket_modules(self) -> list[Module]:
        """Plan (do not build) a module per solid rocket-part ingredient."""
        recipe = self.gd.recipes["rocket-part"]
        parts = self.gd.silos["rocket-silo"]["rocket_parts_required"]
        rate = parts / 1800.0
        return [
            self.module_from_target(
                f"rocket-{ingredient.name}",
                ingredient.name,
                rate * ingredient.amount,
                inputs=frozenset({*PLATES, "sulfuric-acid", "plastic-bar"}),
            )
            for ingredient in recipe.ingredients
            if not self.gd.is_fluid(ingredient.name)
        ]

    # -- M4 (late, by necessity): the blueprint pipeline -------------------

    def milestone_m4(self) -> None:
        """Prove the blueprint path once construction robotics is in.

        R4 measured that every blueprint shortcut - including "Import string" -
        is locked until this technology, and the technology itself costs blue
        science, so this milestone cannot run before M8 however the roadmap
        numbers it.
        """
        self._milestone = "M4"
        if "construction-robotics" not in self.researched:
            self.notes.append("M4 skipped: construction-robotics is not in the goal set")
            return
        chest = self.bus_chest()
        demo = Module(
            name="bp-demo",
            entities=[Entity(name="stone-furnace", x=1.0 + 2 * i, y=1.0) for i in range(10)],
            note="R4/R5 check: a stamped block built by bots",
        )
        self.build_module(demo, near=(chest[0] + 14, chest[1]))
        dx, dy = demo.origin
        self.checkpoint(
            "m4-blueprint-pipeline",
            [m.entity_at("stone-furnace", e.x + dx, e.y + dy, 0.6) for e in demo.entities[:3]],
        )

    # -- M9: the rocket's inputs, and the last research --------------------

    def milestone_m9(self, plan) -> None:
        """The rocket's inputs, and the mall that builds what hands cannot.

        By this point the machines themselves are machine-only: an electric
        furnace needs advanced circuits, which need plastic. So the modules are
        *planned* first, the mall is sized to produce whatever they are built
        from (plus the silo and the launch cargo), and only then are they
        built - taking their electric furnaces off the bus.
        """
        self._milestone = "M9"
        packs = {"automation-science-pack", "logistic-science-pack", "chemical-science-pack"}
        self.research_available(plan, packs)
        chest = self.bus_chest()
        mods = self.rocket_modules or self.plan_rocket_modules()
        self.power_module(self.power_for(mods))
        for mod in mods:
            self.build_module(mod, near=(chest[0] + 60, chest[1] + 40))
        self.checkpoint(
            "m9-rocket-silo-researched",
            [m.researched("rocket-silo"), m.has_item("iron-plate", 0)],
        )

    # -- M10: the silo and the launch --------------------------------------

    def milestone_m10(self) -> None:
        self._milestone = "M10"
        chest = self.bus_chest()
        self.obtain("rocket-silo", 1, timeout=14400.0)
        self.retire_one_off("rocket-silo")
        w, h = self.gd.entity_size("rocket-silo")
        tile = self.sites.reserve(w, h, near=(chest[0] + 20, chest[1] + 20))
        self.clear_block(tile[0], tile[1], w, h)
        silo = self.place("rocket-silo", tile, connected=True, tag="silo")
        self.set_recipe(silo, "rocket-part")
        parts = self.gd.silos["rocket-silo"]["rocket_parts_required"]
        self.obtain(LAUNCH_CARGO, 1, timeout=14400.0)
        self.retire_one_off(LAUNCH_CARGO)
        self.wait_for(
            [m.entity_contains(silo[0], silo[1], "rocket-part", parts, tol=4.5)],
            timeout=14400.0,
            poll=60.0,
        )
        self.insert(silo, LAUNCH_CARGO, 1)
        self.emit(
            "launch",
            {"x": silo[0], "y": silo[1], "cargo": LAUNCH_CARGO, "tol": 4.5},
            [m.rockets_launched(1)],
            tag="launch",
            timeout=600.0,
        )
        self.checkpoint("m10-rocket-launched", [m.rockets_launched(1)])

    # -- the whole run ------------------------------------------------------

    def optimize_routes(self) -> dict:
        """Re-plan the walks of every build layer (see :mod:`live.routeopt`)."""
        if not self.cfg.route_opt:
            return {"enabled": False}

        def stand_off(step: m.Step) -> float:
            w, h = self.gd.entity_size(step.params["entity"], step.params.get("direction", 0))
            return 3.0 + max(w, h) / 2

        draft = m.Mission(name="route-opt", steps=self.steps)
        stats = routeopt.reorder_mission(
            draft,
            stand_off,
            self.can_stand,
            lambda spot, origin: not walled_in(self.walk_blocked, spot, origin),
        )
        self.steps = draft.steps
        return {"enabled": True, **stats}

    def compile(self, through: str = "M10") -> m.Mission:
        """Compile the run up to and including `through` ("M1".."M10").

        The milestone order is derived from the game's requirement graph
        (``live/goals.py``), not chosen here.
        """
        order = goal_order(gd=self.gd)
        if through not in order:
            raise CompileError(f"unknown milestone {through!r}; known: {order}")
        wanted = order[: order.index(through) + 1]
        try:
            return self._compile(through, wanted)
        except CompileError as exc:
            if not self.plate_chests:
                raise
            # The hand columns' drill columns took ore a later column needed
            # (the model map's one small coal patch). Compile again without
            # them: the hands then take plates off the monitor chest, which
            # only the simulator fills, so it is recorded as a gap.
            # Start over on this same object, keeping any method a caller
            # patched onto it (buildorder.mark_milestones wraps build_module).
            patched = {k: v for k, v in vars(self).items() if hasattr(Compiler, k)}
            Compiler.__init__(
                self, terrain=self._source, gd=self.gd, config=replace(self.cfg, hand_columns=False)
            )
            vars(self).update(patched)
            mission = self.compile(through)
            self.layout_gaps.append(f"no room for the hand columns ({exc}): plates off the bus")
            mission.meta["layout_gaps"] = sorted(set(self.layout_gaps))
            return mission

    def _compile(self, through: str, wanted: list[str]) -> m.Mission:
        plan = self.factory_plan()
        self.notes.append(
            f"research plan: {len(plan.order)} techs, {plan.labs} labs, "
            f"{plan.time_seconds / 3600:.1f} h of lab time, "
            f"{plan.factory.total_machines} machines, "
            f"{plan.factory.total_power_w / 1e6:.1f} MW"
        )
        for name in wanted:
            if name == "M1":
                self.milestone_m1()
            elif name == "M2":
                self.milestone_m2()
            elif name == "M3":
                self.milestone_m3()
            elif name == "M4":
                self.milestone_m4()
            elif name == "M5":
                self.milestone_m5(plan)
            elif name == "M6":
                self.milestone_m6(plan)
            elif name == "M7":
                self.milestone_m7(plan)
            elif name == "M8":
                self.milestone_m8(plan)
            elif name == "M9":
                self.milestone_m9(plan)
            elif name == "M10":
                self.milestone_m10()
        self.filter_bus_chest()
        route_opt = self.optimize_routes()
        mission = m.Mission(
            name=f"speedrun-{through.lower()}",
            steps=self.steps,
            meta={
                "route_opt": route_opt,
                "planet": self.cfg.planet,
                "goal_techs": list(self.cfg.goal_techs),
                "labs": self.cfg.labs,
                "milestones": wanted,
                "research_techs": [s.tech for s in plan.order],
                "pack_rates": plan.pack_rates,
                "lab_hours": round(plan.time_seconds / 3600, 2),
                "factory_machines": plan.factory.total_machines,
                "factory_power_mw": round(plan.factory.total_power_w / 1e6, 2),
                "layout_gaps": sorted(set(self.layout_gaps)),
                "hand_craft": {
                    "limit_s": self.cfg.hand_craft_limit,
                    "gate": HAND_CRAFT_GATE,
                    "machine": CELL_MACHINE,
                    "cell_machines": len(self.cell),
                    "orders": self.cell_log,
                    "hand_seconds": round(self.hand_seconds, 1),
                },
                "modules": [mod.as_dict() for mod in self.modules],
                "notes": self.notes,
                "warnings": plan.warnings,
            },
        )
        mission.validate()
        return mission


def compile_mission(
    terrain: SimMap | None = None,
    gd: GameData | None = None,
    config: Config | None = None,
    through: str = "M10",
) -> m.Mission:
    """Compile a speedrun mission (the module's one-call entry point)."""
    return Compiler(terrain=terrain, gd=gd, config=config).compile(through=through)
