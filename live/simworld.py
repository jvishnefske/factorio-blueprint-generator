"""An offline Factorio model: executes a compiled mission without the game.

Why this exists. A run from a fresh map to a rocket launch is hours of real
time on one machine, so a compiler bug found live costs a whole evening. The
roadmap's method (live/ROADMAP.md §7) separates two questions — *does the plan
work* and *can the bot execute it* — and this module answers the first one. It
implements the same backend protocol the live bot does (live/engine.py), so
the identical mission, with the identical read-back contracts, runs here first.

What is modelled faithfully (all numbers from factorio_bot/data/game-data.json,
nothing hardcoded):

- hand crafting, limited to the character's own crafting categories, with the
  recipe's real ingredients and craft time;
- hand mining at ``mining_speed / mining_time`` with the real yields;
- placement: the item must be in the inventory, the footprint (turned with
  the entity's direction) must be free and tile-aligned, the player must be in
  build range, a mining drill must sit on its resource (a real 2.0 rule that
  silently ate a placement live), and an offshore pump must face a 3x2 block
  of water (the prototype's tile_buildability_rules, checked against the game);
- burner fuel accounting in joules, per entity, from the item's fuel value;
- crafting machines and furnaces at ``speed / recipe.energy`` crafts/sec,
  including a furnace adopting a smelting recipe when ore is inserted;
- a hand-fed assembling machine the way the game treats one: it takes only
  its recipe's ingredients (none without a recipe), one stack of each by
  hand, stops when its output slot holds a stack, and hands its contents back
  when its recipe is changed;
- the steam chain: offshore pump -> water, boiler burns fuel -> steam,
  steam engine -> watts, with electric machines scaled by supply/demand;
- labs consuming the real science packs and advancing the real research costs;
- the rocket silo accumulating its 50 rocket parts and launching with cargo.

What is deliberately idealised, and why it is still useful:

- **Logistics are ideal.** Belts, inserters and pipes are not simulated;
  entities marked ``connected`` (everything built from a module blueprint)
  draw ingredients from, and deposit products into, one shared item pool (the
  "bus") and one pool per fluid. So this checks a plan's *resource and tech
  coherence and its rates*, never its belt layout. Hand-placed entities are
  not connected and must be hand-fed, which is exactly what M2/M3 do.
  Entities placed ``belted`` are the exception (logistics v1, see
  live/beltnet.py): they get and give items only along the belts, inserters
  and drill outputs actually built around them.
- **One electric network for the wired factory.** A ``connected`` entity is
  on the grid wherever it stands; an electric machine runs at
  ``min(1, capacity/demand)``. A *hand-placed* (unconnected) electric
  consumer - the M3 lab, an assembler cell - is powered only where the game
  would power it: inside the supply area of a pole whose wire network
  reaches a generator (or a connected pole).
- **Continuous rates.** Machines are integrated over sub-steps rather than
  per-tick, so timings are plan-accurate, not tick-accurate.

A *connected container* (chest) is the bus's observable window: its contents
report the shared pool, capped at its own capacity. That keeps the verification
contracts live-checkable — ``entity_contains`` on a chest is something the
memory reader can answer, where "the bus" is not.
"""

from __future__ import annotations

import json
import math
import random
from collections.abc import Callable
from dataclasses import dataclass, field
from pathlib import Path

from factorio_bot import gamedata
from factorio_bot.gamedata import GameData
from live import beltnet, craftsearch
from live.engine import BackendError
from live.mission import EntitySpec, Step, WorldView

# Status strings a machine reports when it is not working. Memory cannot read
# the game's own status (live/STATE.md R2), so these are diagnostics for sim
# runs, never something a mission condition is allowed to depend on.
WORKING = "working"
NO_FUEL = "no-fuel"
NO_POWER = "no-power"
NO_INGREDIENTS = "no-ingredients"
NO_RECIPE = "no-recipe"
NO_RESOURCE = "no-resource"
OUTPUT_FULL = "output-full"
IDLE = "idle"

CHARACTER_CRAFTING_SPEED = 1.0
# How deep the crafting GUI will chase missing intermediates for us.
HAND_CRAFT_DEPTH = 6
GHOSTS_PER_SECOND_PER_ROBOPORT = 0.5  # construction-bot build rate, modelled
CONTAINER_STACKS_DEFAULT = 16
# One inserter's throughput, and how many recipe-fulls of each ingredient it
# keeps in a machine. Without a bound on what a machine may hold, a fast
# consumer drains the shared pool and starves every other module - measured:
# a run reached blue science with 24 000 spare circuits and one iron plate.
INSERTER_ITEMS_PER_SEC = 2.3
INPUT_BUFFER_RECIPES = 4
#: Fuel items an inserter keeps in a belted burner machine's fuel slot (the
#: game's inserters stop topping fuel up at a small count, not a full stack).
BELT_FUEL_ITEMS = 5.0
#: Relative slack when a machine counts the crafts its inputs cover. Inputs are
#: fractional (belt and bus draws are rates), so 60 foundations can arrive as
#: 59.99999999999999 and, floored, never make the one craft they are enough for
#: (the M10 starter pack stood full and idle for 13 000 s).
AMOUNT_EPS = 1e-9
#: Fuel slots of every burner the missions build (boiler, stone and steel
#: furnace, burner mining drill, burner inserter: one each in 2.0's data;
#: the data dump has no fuel_inventory_size). A slot holds one stack, so a
#: hand insert into a burner that already burns some coal moves only the
#: rest of the stack (live, m5-1037: 45 of 50 went in, the step failed).
FUEL_SLOTS = 1
# A machine making one-off hardware to a limit (a mall) holds one craft's
# ingredients: four crafts of rocket silo is 4000 steel parked in one machine.
LIMITED_BUFFER_RECIPES = 1
# Belts and chests are finite, so a product nobody consumes backs its machine
# up and stops it. Without that, an oversized module makes items forever and
# drains the shared plates the rest of the factory needs - measured: 13 000
# spare transport belts while blue science ran at a third of plan.
BUS_CAP_STACKS = 10
FLUID_CAP = 25_000.0
# How much steam the boilers keep ahead of the engines' draw.
STEAM_BUFFER_SECONDS = 5.0
# What an idle electric machine draws, as a share of its working usage: the
# game's default drain is 1/30 (assembling-machine-1: 75 kW + 2.5 kW drain).
IDLE_DRAIN = 1.0 / 30.0


@dataclass(frozen=True)
class Calibration:
    """How much longer the live bot takes than the model's physics, per action.

    Fitted on live runs by live/calibrate.py and stored, with its provenance,
    in live/data/sim-calibration.json (:func:`load_calibration`). The default
    SimWorld has none and keeps its idealised timings (a 0.2 s settle after
    every action, straight-line walks); with one, every action costs what the
    live bot was measured to spend on it:

    - game-time terms (the game's own clock, whatever the speed): walks are
      ``walk_detour`` times the straight line, hand mining and crafting take
      ``mine_factor``/``craft_factor`` times their recipe time, and a research
      step waits ``research_confirm_game_s`` for the autosave that confirms it;
    - wall-time terms (clicks, GUI settles, read-backs): ``overhead_wall_s`` per
      step kind. At ``game.speed`` N they cost N times as many game seconds,
      which is why fast mode spends more ticks than the default;
    - ``fast``: the same terms fitted on --fast runs, used when speed > 1;
    - ``research_seen_after_game_s``: a wait on a technology sees it finished
      only when an autosave shows it (live/actions.AutosaveResearch).
    """

    walk_detour: float = 1.0
    mine_factor: float = 1.0
    craft_factor: float = 1.0
    overhead_wall_s: dict = field(default_factory=dict)
    research_confirm_game_s: float = 0.0
    research_seen_after_game_s: float = 0.0
    default_overhead_wall_s: float = 0.2
    #: The same terms measured in fast mode (game.speed > 1), where every
    #: action spends more wall time (speed changes around exact-count inserts,
    #: more mover corrections); None: use the speed-1 terms at every speed.
    fast: Calibration | None = None

    def overhead(self, kind: str) -> float:
        return float(self.overhead_wall_s.get(kind, self.default_overhead_wall_s))

    def for_speed(self, speed: float) -> Calibration:
        """The terms that apply at this game speed."""
        return self.fast if (speed > 1.0 and self.fast is not None) else self

    @classmethod
    def from_dict(cls, raw: dict) -> Calibration:
        params = raw.get("params", raw)
        fast = params.get("fast")
        return cls(
            walk_detour=float(params.get("walk_detour", 1.0)),
            mine_factor=float(params.get("mine_factor", 1.0)),
            craft_factor=float(params.get("craft_factor", 1.0)),
            overhead_wall_s=dict(params.get("overhead_wall_s", {})),
            research_confirm_game_s=float(params.get("research_confirm_game_s", 0.0)),
            research_seen_after_game_s=float(params.get("research_seen_after_game_s", 0.0)),
            default_overhead_wall_s=float(params.get("default_overhead_wall_s", 0.2)),
            fast=cls.from_dict(fast) if fast else None,
        )


#: The fitted constants (live/calibrate.py writes them, with provenance).
CALIBRATION_FILE = Path(__file__).resolve().parent / "data" / "sim-calibration.json"


def load_calibration(path: Path | str | None = None) -> Calibration:
    """The committed calibration (or the one at `path`)."""
    return Calibration.from_dict(json.loads(Path(path or CALIBRATION_FILE).read_text()))


@dataclass
class SimEntity:
    """One built entity. Unconnected entities only hold what was hand-fed."""

    name: str
    x: float
    y: float
    direction: int = 0
    recipe: str | None = None
    inputs: dict[str, float] = field(default_factory=dict)
    outputs: dict[str, float] = field(default_factory=dict)
    fuel: dict[str, float] = field(default_factory=dict)
    progress: float = 0.0
    connected: bool = False
    rocket_parts: int = 0
    cargo: str | None = None
    status: str = IDLE
    ghost: bool = False
    # Product -> how many may stand in stock before this machine stops: a
    # mall's limited output chest. Unset, a wired machine only stops when
    # the bus itself is full (BUS_CAP_STACKS).
    limits: dict[str, float] = field(default_factory=dict)
    # A connected chest fed by filtered inserters shows only these items
    # (None: a little of everything, first come first served).
    filters: tuple[str, ...] | None = None
    # Logistics v1 (live/beltnet.py): fed and emptied only by the belts,
    # inserters and drill outputs actually built around it, never the bus.
    belted: bool = False
    # An underground belt's intended half ("input"/"output"), checked against
    # what placement order makes it.
    kind: str | None = None

    @property
    def pos(self) -> tuple[float, float]:
        return (self.x, self.y)


# Selection boxes (left, top, right, bottom around the position) of the
# trees and rocks on a nauvis map, from the 2.0.77 data dump
# (data.raw.tree / data.raw["simple-entity"]). The game hands the cursor to
# whatever selection box it is in, and a tree's box reaches 2.2 tiles above
# its trunk: live m5-0724-chop aimed at a tree-04's trunk (116.94, -11.31)
# that sat inside the box of the tree-04 in front of it (116.375, -9.625),
# the game selected that one (frame 41:10 of run-20261214-090852: its box
# drawn exactly there, in red) and 3 x 90 s of mining got no wood.
TREE_SELECTION = (-0.9, -2.2, 0.9, 0.6)
NATURAL_SELECTION = {
    "dry-tree": (-0.6, -1.5, 0.6, 0.3),
    "dead-tree-desert": (-0.8, -0.8, 0.8, 0.8),
    "dead-grey-trunk": (-0.8, -0.8, 0.8, 0.8),
    "dead-dry-hairy-tree": (-0.8, -0.8, 0.8, 0.8),
    "dry-hairy-tree": (-0.8, -0.8, 0.8, 0.8),
    "huge-rock": (-1.7, -1.3, 1.7, 1.3),
    "big-rock": (-1.2, -1.2, 1.2, 1.2),
    "big-sand-rock": (-1.0, -1.0, 1.0, 0.75),
}
# How far inside its own selection box, and outside every other one, a moved
# aim must stay (a click on an edge is a coin toss), and the grid it is
# searched on.
AIM_MARGIN = 0.15
AIM_GRID = 0.1


# Entities the character walks over: their collision mask has no "player"
# layer (2.0.77 utility-constants default_collision_masks: transport-belt,
# underground-belt, splitter, loader, linked-belt {floor, meltable, object,
# transport_belt, water_tile}; pipe-to-ground; the character's own mask is
# {player, train, is_object}). The live navigator reads those masks from
# memory and walks across belts; a model that walls the character in with
# belts fails walks the game makes (model-map m5-4311-walk, CI of PR #26/#27:
# a stand spot between two belt columns and two underground ends).
WALK_OVER_SUFFIXES = ("transport-belt", "underground-belt", "splitter", "loader", "pipe-to-ground")


def walk_over(name: str) -> bool:
    """Can the character walk across an entity called `name`?"""
    return name.endswith(WALK_OVER_SUFFIXES) or name.startswith(("loader", "linked-belt"))


def selection_box(name: str) -> tuple[float, float, float, float]:
    """A tree's or rock's selection box around its position (tree by default:
    a map dump without names says every tree is a tree-01)."""
    return NATURAL_SELECTION.get(name, TREE_SELECTION)


#: How far a building's collision box stops short of its tiles (a belt's is
#: +-0.4 in its 1x1 tile): a tree's box must reach further in to block it.
COVER_INSET = 0.1


#: How far from an enemy spawner or worm the plan keeps its sites (tiles).
#: Biters stand up to ~15 tiles from their spawner and see the character at 30;
#: a small worm shoots 25. Live (run-20270101-103430, m5-0718) the character
#: died 38 tiles from a spawner and 32 from a worm, on a coal patch an enemy
#: expansion had settled beside. Two chunks keeps the whole site clear of that.
NEST_CLEARANCE = 64.0


@dataclass
class SimMap:
    """The terrain facts the bot's actions depend on."""

    resources: dict[tuple[int, int], str] = field(default_factory=dict)
    water: set[tuple[int, int]] = field(default_factory=set)
    trees: dict[tuple[int, int], str] = field(default_factory=dict)
    rocks: dict[tuple[int, int], str] = field(default_factory=dict)
    # Ore left per resource tile. A tile with no entry never runs out (the
    # model map's default, and every fluid). With amounts, mining spends them
    # and an exhausted tile stops being a resource - which is what stalled a
    # live run at m5-0381: the bootstrap drill's four tiles held 519 ore.
    amounts: dict[tuple[int, int], int] = field(default_factory=dict)
    # Where a tree or rock really stands, and its box (x, y, x0, y0, x1, y1),
    # from the oracle. The tiles above are the floor of that position.
    boxes: dict[tuple[int, int], tuple[float, ...]] = field(default_factory=dict)
    # Enemy spawners and worms (x, y), from the oracle. Ore within
    # `nest_clearance` tiles of one is not ore the plan may use: `patch` leaves
    # it out, so no drill, belt or hand-mining site is chosen there.
    nests: list[tuple[float, float]] = field(default_factory=list)
    nest_clearance: float = NEST_CLEARANCE
    _nest_memo: dict[tuple[int, int], bool] = field(default_factory=dict, repr=False, compare=False)

    def nest_distance(self, x: float, y: float) -> float:
        """Tiles from (x, y) to the nearest known nest (inf without nests)."""
        return min((math.hypot(nx - x, ny - y) for nx, ny in self.nests), default=math.inf)

    def in_nest_range(self, tile: tuple[int, int]) -> bool:
        if not self.nests:
            return False
        near = self._nest_memo.get(tile)
        if near is None:
            near = self.nest_distance(tile[0] + 0.5, tile[1] + 0.5) < self.nest_clearance
            self._nest_memo[tile] = near
        return near

    def position(self, tile: tuple[int, int]) -> tuple[float, float]:
        """Where the tree or rock on `tile` stands (the tile centre if unknown)."""
        box = self.boxes.get(tile)
        if box is None:
            return (tile[0] + 0.5, tile[1] + 0.5)
        return (box[0], box[1])

    def natural(self, tile: tuple[int, int]) -> str | None:
        return self.trees.get(tile) or self.rocks.get(tile)

    def _natural_covers_tile(
        self,
        candidate: tuple[int, int],
        tile: tuple[int, int],
        bounds: tuple[float, float, float, float],
    ) -> bool:
        if self.natural(candidate) is None:
            return False
        box = self.boxes.get(candidate)
        if box is None:
            return candidate == tile
        lo_x, lo_y, hi_x, hi_y = bounds
        _x, _y, x0, y0, x1, y1 = box
        return x0 < hi_x and x1 > lo_x and y0 < hi_y and y1 > lo_y

    def covering(self, tile: tuple[int, int]) -> list[tuple[int, int]]:
        """The trees and rocks (by their tiles) whose collision box reaches
        into `tile`: a building there collides with them.

        A tree is filed under the tile its position is in, but its box is
        wider than that: live m5-0848, the game refused a belt at (101.5,
        -19.5) because "Dead grey trunk is in the way" - the trunk stood at
        (100.69, -18.94), one tile over, its box reaching to x 101.29 and
        y -19.54. The tile is shrunk by COVER_INSET, the 0.1 by which a
        building's own collision box stops short of its tiles (a belt's is
        +-0.4), so a box that only grazes the edge does not count. Without
        a known box (a map with no oracle boxes) it is the tile's own tree.
        """
        bounds = (
            tile[0] + COVER_INSET,
            tile[1] + COVER_INSET,
            tile[0] + 1 - COVER_INSET,
            tile[1] + 1 - COVER_INSET,
        )
        return [
            (tile[0] + dx, tile[1] + dy)
            for dx in (-2, -1, 0, 1, 2)
            for dy in (-2, -1, 0, 1, 2)
            if self._natural_covers_tile((tile[0] + dx, tile[1] + dy), tile, bounds)
        ]

    def selected(self, point: tuple[float, float]) -> tuple[int, int] | None:
        """The tree or rock the game selects under `point`: of the selection
        boxes that hold it, the one drawn in front (the largest y).

        Only things with a known position count (an oracle map); on a map
        without them it is the tile under the point, as before."""
        best: tuple[int, int] | None = None
        best_y = -math.inf
        fx, fy = int(math.floor(point[0])), int(math.floor(point[1]))
        for dx in range(-3, 4):
            for dy in range(-2, 4):
                t = (fx + dx, fy + dy)
                name = self.natural(t)
                if name is None or t not in self.boxes:
                    continue
                x, y = self.position(t)
                left, top, right, bottom = selection_box(name)
                inside = x + left <= point[0] <= x + right and y + top <= point[1] <= y + bottom
                if inside and y > best_y:
                    best, best_y = t, y
        return best

    def occluded(
        self, point: tuple[float, float], tile: tuple[int, int], margin: float = 0.0
    ) -> bool:
        """Does another tree's or rock's selection box (grown by `margin`) hold `point`?"""
        fx, fy = int(math.floor(point[0])), int(math.floor(point[1]))
        for dx in range(-3, 4):
            for dy in range(-2, 4):
                t = (fx + dx, fy + dy)
                name = self.natural(t)
                if t == tile or name is None or t not in self.boxes:
                    continue
                x, y = self.position(t)
                left, top, right, bottom = selection_box(name)
                if (
                    x + left - margin <= point[0] <= x + right + margin
                    and y + top - margin <= point[1] <= y + bottom + margin
                ):
                    return True
        return False

    def aim(self, tile: tuple[int, int]) -> tuple[float, float]:
        """Where to point at the tree or rock on `tile`: the tile's centre,
        unless that misses the thing's box, then the thing itself. Live
        m5-0397-chop aimed at (-30.5, -42.5) for a tree at (-30.69, -43.0)
        whose box ends at y -42.60, mined nothing, and the plan counted the
        wood anyway (every run since iter 6).

        Neither may lie in another tree's or rock's selection box (the game
        selects that one instead, live m5-0724): then the point of this
        one's own selection box, clear of every other, nearest its position.
        """
        cx, cy = tile[0] + 0.5, tile[1] + 0.5
        box = self.boxes.get(tile)
        if box is None:
            return (cx, cy)
        x, y, x0, y0, x1, y1 = box
        first = (cx, cy) if x0 <= cx <= x1 and y0 <= cy <= y1 else (x, y)
        if not self.occluded(first, tile):
            return first
        left, top, right, bottom = selection_box(self.natural(tile) or "")
        best, best_d = first, math.inf
        nx = int(round((right - left - 2 * AIM_MARGIN) / AIM_GRID))
        ny = int(round((bottom - top - 2 * AIM_MARGIN) / AIM_GRID))
        for i in range(nx + 1):
            for j in range(ny + 1):
                p = (
                    round(x + left + AIM_MARGIN + i * AIM_GRID, 4),
                    round(y + top + AIM_MARGIN + j * AIM_GRID, 4),
                )
                d = math.hypot(p[0] - x, p[1] - y)
                if d < best_d and not self.occluded(p, tile, AIM_MARGIN):
                    best, best_d = p, d
        return best

    def resource_at(self, tile: tuple[int, int]) -> str | None:
        return self.resources.get(tile)

    def amount(self, tile: tuple[int, int]) -> float:
        """Ore left on a tile: 0 off the patch, infinite without an amount."""
        if tile not in self.resources:
            return 0.0
        return float(self.amounts.get(tile, math.inf))

    def take(self, tile: tuple[int, int], count: int) -> int:
        """Spend up to `count` ore from a tile; returns how much there was."""
        if tile not in self.resources:
            return 0
        if tile not in self.amounts:
            return count
        got = min(count, self.amounts[tile])
        left = self.amounts[tile] - got
        if left <= 0:
            del self.amounts[tile]
            del self.resources[tile]
        else:
            self.amounts[tile] = left
        return got

    def patch_amount(self, name: str, tiles=None) -> float:
        """Total ore of `name` on `tiles` (default: the whole map); inf if unbounded."""
        pool = (
            self.patch(name)
            if tiles is None
            else [t for t in tiles if self.resources.get(t) == name]
        )
        return sum(self.amount(t) for t in pool)

    def patch(self, name: str) -> list[tuple[int, int]]:
        """The tiles of `name` the plan may use: none within reach of a nest."""
        return sorted(
            t for t, res in self.resources.items() if res == name and not self.in_nest_range(t)
        )

    def nearest(self, name: str, x: float, y: float, exclude=frozenset()) -> tuple[int, int] | None:
        """The `name` tile nearest (x, y), skipping the tiles in `exclude`."""
        tiles = [t for t in self.patch(name) if t not in exclude]
        if not tiles:
            return None
        return min(tiles, key=lambda t: (t[0] + 0.5 - x) ** 2 + (t[1] + 0.5 - y) ** 2)

    def clearest_direction(
        self, x: float = 0.0, y: float = 0.0, length: int = 40, width: int = 4
    ) -> tuple[str, int]:
        """The WASD key whose corridor from (x, y) has the fewest obstacles.

        The pose lock walks the character in each direction and demands exact
        tick-for-tick displacement, so it has to start on open ground: a
        corridor blocked by a crash-site wreck makes a hold produce no motion
        and the lock fails outright (seen live). Picking the clearest direction
        first and walking that way is what ``mission_first_plates`` does.
        """
        obstacles = [*self.water, *self.trees, *self.rocks]
        best, best_count = "d", 10**9
        for key, (dx, dy) in (("d", (1, 0)), ("a", (-1, 0)), ("s", (0, 1)), ("w", (0, -1))):
            count = 0
            for ox, oy in obstacles:
                along = (ox - x) * dx + (oy - y) * dy
                across = abs((ox - x) * dy - (oy - y) * dx)
                if 0 <= along <= length and across <= width:
                    count += 1
            if count < best_count:
                best, best_count = key, count
        return best, best_count

    @classmethod
    def nauvis_like(cls, seed: int = 424242, ore: dict[str, int] | None = None) -> SimMap:
        """A deterministic synthetic start area: five patches, water, trees, rocks.

        Patch sizes are generous (a speedrun's drills sit on them for hours);
        the point is the *shape* of the problem — ore is somewhere else than
        the player, water is in one direction — not map-gen fidelity. Use
        :meth:`from_oracle` to run against a real map instead.
        """
        rng = random.Random(seed)
        resources: dict[tuple[int, int], str] = {}
        amounts: dict[tuple[int, int], int] = {}

        def blob(name: str, cx: int, cy: int, radius: int) -> None:
            base = (ore or {}).get(name)
            for dx in range(-radius, radius + 1):
                for dy in range(-radius, radius + 1):
                    if dx * dx + dy * dy <= radius * radius:
                        resources[(cx + dx, cy + dy)] = name
                        if base:
                            # Richer in the middle, as a real patch is: 1.5x
                            # the base at the centre down to 0.5x at the rim.
                            edge = math.sqrt(dx * dx + dy * dy) / max(1, radius)
                            amounts[(cx + dx, cy + dy)] = max(1, int(base * (1.5 - edge)))

        # Generous patches on purpose: a real Nauvis start has several of each
        # within a few hundred tiles, and mining *outposts* (belts or rail from
        # a far patch) are a roadmap gap - so the model map should not be the
        # binding constraint when the real map would not be.
        blob("iron-ore", 28, -4, 15)
        blob("copper-ore", -34, 8, 13)
        blob("coal", 4, 34, 14)
        blob("stone", 20, -30, 10)
        blob("crude-oil", 70, 60, 6)
        water = {(x, y) for x in range(-70, -54) for y in range(-10, 12)}
        trees = {(rng.randrange(-40, 40), rng.randrange(-40, 40)): "tree-01" for _ in range(300)}
        rocks = {(rng.randrange(-30, 30), rng.randrange(-30, 30)): "big-rock" for _ in range(20)}
        for tile in list(trees):
            if tile in resources or tile in water:
                del trees[tile]
        for tile in list(rocks):
            if tile in resources or tile in water or tile in trees:
                del rocks[tile]
        return cls(resources=resources, water=water, trees=trees, rocks=rocks, amounts=amounts)

    @classmethod
    def from_oracle(cls, db: dict) -> SimMap:
        """Build the map from an oracle dump (live/oracle.dump_map output)."""
        resources = {
            (int(math.floor(r["x"])), int(math.floor(r["y"]))): r["name"]
            for r in db.get("resources", [])
        }
        # Solid ore runs out; an oil well's "amount" is its yield, not a stock.
        amounts = {
            (int(math.floor(r["x"])), int(math.floor(r["y"]))): int(r["amount"])
            for r in db.get("resources", [])
            if r.get("amount") is not None and r["name"] != "crude-oil"
        }
        water = {(int(math.floor(t["x"])), int(math.floor(t["y"]))) for t in db.get("water", [])}
        trees = {
            (int(math.floor(t["x"])), int(math.floor(t["y"]))): t.get("name", "tree-01")
            for t in db.get("trees", [])
        }
        rocks = {
            (int(math.floor(t["x"])), int(math.floor(t["y"]))): t.get("name", "big-rock")
            for t in db.get("rocks", [])
        }
        boxes = {
            (int(math.floor(t["x"])), int(math.floor(t["y"]))): (
                float(t["x"]),
                float(t["y"]),
                float(t["x0"]),
                float(t["y0"]),
                float(t["x1"]),
                float(t["y1"]),
            )
            for t in [*db.get("trees", []), *db.get("rocks", [])]
            if all(k in t for k in ("x0", "y0", "x1", "y1"))
        }
        # The crash site's wrecks block ground exactly like rocks do, and the
        # oracle lists them separately.
        for wreck in db.get("crash_site", []):
            rocks.setdefault(
                (int(math.floor(wreck["x"])), int(math.floor(wreck["y"]))),
                wreck.get("name", "crash-site-spaceship-wreck"),
            )
        nests = [(float(n["x"]), float(n["y"])) for n in db.get("nests", [])]
        return cls(
            resources=resources,
            water=water,
            trees=trees,
            rocks=rocks,
            amounts=amounts,
            boxes=boxes,
            nests=nests,
        )


#: Half-width of each drill's mining area, in tiles (prototype
#: ``resource_searching_radius``; not in the data extract). An electric drill
#: mines a 5x5 square around its 3x3 body, a burner drill its own 2x2.
MINING_RADIUS = {
    "burner-mining-drill": 0.99,
    "electric-mining-drill": 2.49,
    "big-mining-drill": 6.49,
    "pumpjack": 0.49,
}


def mining_area(name: str, x: float, y: float, gd=None) -> list[tuple[int, int]]:
    """Tiles a drill centred at (x, y) mines, in the order it spends them."""
    radius = MINING_RADIUS.get(name)
    if radius is None:
        w = (gd.drills[name]["width"] if gd is not None else 3) / 2 - 0.01
        radius = w
    x0, x1 = int(math.floor(x - radius)), int(math.floor(x + radius))
    y0, y1 = int(math.floor(y - radius)), int(math.floor(y + radius))
    return [(i, j) for j in range(y0, y1 + 1) for i in range(x0, x1 + 1)]


#: Unit tile vector an entity faces, per Factorio direction (y grows south).
FACING = {0: (0, -1), 4: (1, 0), 8: (0, 1), 12: (-1, 0)}
FACING_NAME = {0: "north", 4: "east", 8: "south", 12: "west"}


def rotate_offset(dx: int, dy: int, direction: int) -> tuple[int, int]:
    """Turn a tile offset drawn for direction 0 (north) to face `direction`.

    Clockwise as the game turns an entity, with y growing south: what pointed
    north (0, -1) points east (1, 0) at direction 4.
    """
    for _ in range((direction % 16) // 4):
        dx, dy = -dy, dx
    return dx, dy


def offshore_pump_water_tiles(tile: tuple[int, int], direction: int) -> list[tuple[int, int]]:
    """The six tiles that must be water for an offshore pump on `tile`.

    From the 2.0.77 prototype (base/prototypes/entity/entities.lua,
    ``offshore-pump.tile_buildability_rules``): the area {{-0.4,-0.4},{0.4,0.4}}
    - the pump's own tile - must be ground and not water, and the area
    {{-1,-2},{1,-1}} must be water. That second box is written for a pump
    facing north and turns with the entity, so it is the 3-wide, 2-deep block
    in front of the pump: with facing vector f and side vector s, the tiles
    ``tile + k*f + j*s`` for k in (1, 2), j in (-1, 0, 1). Checked against
    ``surface.can_place_entity`` for every tile and direction of a 27x41
    window of the seed-424242 lake (tests/data/offshore-pump-rule-2.0.77.json).

    `direction` is therefore the side the water is on; the pump's one fluid
    output is on the opposite side, ``tile - f``.
    """
    x, y = tile
    return [
        (x + ox, y + oy)
        for k in (1, 2)
        for j in (-1, 0, 1)
        for ox, oy in [rotate_offset(j, -k, direction)]
    ]


def offshore_pump_can_build(
    water: set[tuple[int, int]], tile: tuple[int, int], direction: int
) -> bool:
    """True when the game lets an offshore pump facing `direction` go on `tile`.

    `water` is the set of water tiles (everything else counts as ground); the
    rule itself is spelled out in :func:`offshore_pump_water_tiles`.
    """
    if direction not in FACING or tile in water:
        return False
    return all(t in water for t in offshore_pump_water_tiles(tile, direction))


def offshore_pump_directions(water: set[tuple[int, int]], tile: tuple[int, int]) -> list[int]:
    """The directions (0/4/8/12) an offshore pump on `tile` could face."""
    return [d for d in FACING if offshore_pump_can_build(water, tile, d)]


#: How far (in tiles, Chebyshev) the free ground around a walk target has to
#: reach before it counts as open country rather than a pocket.
POCKET_RADIUS = 16


def walled_in(
    blocked: Callable[[tuple[int, int]], bool],
    point: tuple[float, float],
    origin: tuple[float, float],
    radius: int = POCKET_RADIUS,
) -> bool:
    """True when the character cannot get from `origin` to `point` on foot.

    The game's answer, measured on run-20261212-112517 (m5-0361-walk): four
    3x3 drills placed edge to edge left two free tiles between them, and the
    gaps between their collision boxes (0.3 of a tile) are narrower than the
    character (0.4), so no character can enter. The walk aimed there ended
    1.9 tiles short four times. Tile occupancy captures that: the free tiles
    the character can move through are the ones no building covers, joined
    edge to edge (two buildings meeting at a corner leave a 0.3 x 0.3 gap,
    too narrow for a diagonal squeeze too).

    `blocked(tile)` says whether a tile is covered (building, water, rock).
    The free region around `point` is flooded; it is open when it contains
    `origin`'s tile or reaches `radius` tiles out (a pocket bigger than that
    is no pocket a planner makes). A point on a blocked tile is walled in.
    """
    start = (math.floor(point[0]), math.floor(point[1]))
    goal = (math.floor(origin[0]), math.floor(origin[1]))
    if blocked(start):
        return True
    seen = {start}
    todo = [start]
    while todo:
        tile = todo.pop()
        if tile == goal:
            return False
        if max(abs(tile[0] - start[0]), abs(tile[1] - start[1])) >= radius:
            return False
        for nxt in (
            (tile[0] + 1, tile[1]),
            (tile[0] - 1, tile[1]),
            (tile[0], tile[1] + 1),
            (tile[0], tile[1] - 1),
        ):
            if nxt not in seen and not blocked(nxt):
                seen.add(nxt)
                todo.append(nxt)
    return True


def footprint(
    gd: GameData, name: str, x: float, y: float, direction: int = 0
) -> list[tuple[int, int]]:
    """Tiles an entity of this name covers when centered at (x, y).

    A non-square entity facing east or west (direction 4/12) covers its
    footprint turned a quarter: a boiler is 3x2 at 0/8 and 2x3 at 4/12.

    Raises when the center does not land on the entity's own grid (an even
    footprint centers on a tile corner, an odd one on a tile center) — a
    misaligned center is a compiler bug worth failing loudly on.
    """
    w, h = gd.entity_size(name, direction)
    x0, y0 = x - w / 2, y - h / 2
    if abs(x0 - round(x0)) > 1e-6 or abs(y0 - round(y0)) > 1e-6:
        raise ValueError(f"{name} center ({x}, {y}) is off its {w}x{h} grid")
    x0, y0 = int(round(x0)), int(round(y0))
    return [(x0 + i, y0 + j) for i in range(w) for j in range(h)]


class SimWorld:
    """A deterministic offline world that executes mission steps.

    Pass it to :class:`live.engine.Engine` as the backend, with the engine's
    clock and sleep wired to this world, so ``wait`` steps run the factory::

        world = SimWorld(gamedata.load())
        engine = Engine(world, clock=lambda: world.time, sleep=world.advance)
    """

    def __init__(
        self,
        gd: GameData | None = None,
        sim_map: SimMap | None = None,
        inventory: dict[str, int] | None = None,
        researched: set[str] | None = None,
        start: tuple[float, float] = (0.0, 0.0),
        max_substeps: int = 400,
        min_dt: float = 0.05,
        log=None,
        calibration: Calibration | None = None,
        speed: float = 1.0,
    ):
        self.gd = gd or gamedata.load()
        # Live timings (None: the idealised model) and the game.speed they run at.
        self.speed = float(speed)
        self.calibration = calibration.for_speed(self.speed) if calibration else None
        # Technology -> game time it finished (for the autosave latency).
        self.research_done_at: dict[str, float] = {}
        self._prepared: str | None = None  # the step whose overhead was spent
        self.map = sim_map or SimMap.nauvis_like()
        # The freeplay start kit, as the real game hands it out.
        self.inventory: dict[str, int] = dict(
            inventory
            if inventory is not None
            else {"burner-mining-drill": 1, "stone-furnace": 1, "wooden-chest": 1, "pistol": 1}
        )
        self.researched: set[str] = set(researched or ())
        self.research_queue: list[str] = []
        self.research_units: float = 0.0
        self.x, self.y = start
        self.time = 0.0
        self.entities: list[SimEntity] = []
        self.bus: dict[str, float] = {}  # ideal shared item pool
        self.fluids: dict[str, float] = {}
        self.production: dict[str, float] = {}
        self.rockets_launched = 0
        self.max_substeps = max_substeps
        self.min_dt = min_dt
        self.log = log or (lambda *_: None)
        self.power_ratio = 1.0
        self.power_capacity = 0.0
        self.power_demand = 0.0
        self._steam_demand = 0.0
        self.events: list[str] = []
        # Trigger techs (2.0) are researched by doing: producing 50 iron plates
        # unlocks steam power, a pumpjack touching crude oil unlocks oil
        # processing. These record what has been done.
        self.mined: set[str] = set()
        self.built: set[str] = set()
        self._ghost_credit = 0.0
        self._unlocked_cache: tuple[frozenset[str], set[str]] | None = None
        # Seconds the character spent hand crafting (the hand-craft policy's
        # yardstick; live/compiler.Config.hand_craft_limit).
        self.hand_craft_seconds = 0.0
        # ids of hand-placed electric consumers a live pole network covers,
        # recomputed when an advance starts (entities only change in actions).
        self._grid: set[int] = set()
        # Pure per-name lookups, memoised: the factory loop asks them millions
        # of times per run (profiled: half the wall time of an M5 run).
        self._machine_cache: dict[str, tuple | None] = {}
        self._consumer_cache: dict[str, bool] = {}
        self._load_cache: dict[str, tuple[str | None, float]] = {}
        self._footprint_cache: dict[tuple, list[tuple[int, int]]] = {}
        # Tile -> entity while an advance runs (only ghosts change then).
        self._occupied_cache: dict[tuple[int, int], SimEntity] | None = None
        # Logistics v1: items on each traced belt network (keyed by its
        # smallest tile) and the belt tiles each item was put on, so a
        # consumer only gets what can flow downstream to it.
        self.belt_pools: dict[tuple[int, int], dict[str, float]] = {}
        self.belt_sources: dict[tuple[int, int], dict[str, set[tuple[int, int]]]] = {}
        self._belts: beltnet.BeltNet | None = None
        self._belt_budget: dict[tuple[int, int], float] = {}

    # -- helpers ----------------------------------------------------------

    def _machine(self, name: str):
        """Crafting-machine data for a name, including the silo."""
        try:
            return self._machine_cache[name]
        except KeyError:
            spec = self._machine_cache[name] = self._machine_spec(name)
            return spec

    def _machine_spec(self, name: str):
        machine = self.gd.machines.get(name)
        if machine is not None:
            return machine.categories, machine.speed, machine.energy, machine.energy_usage
        silo = self.gd.silos.get(name)
        if silo is not None:
            # A silo draws its (much larger) active_energy_usage while it is
            # building rocket parts, which is what sizing the power plant needs.
            return (
                frozenset(silo["categories"]),
                silo["speed"],
                "electric",
                max(silo["energy_usage"], silo["active_energy_usage"]),
            )
        return None

    def entity_at(self, x: float, y: float, tol: float = 0.6) -> SimEntity | None:
        hits = [e for e in self.entities if math.hypot(e.x - x, e.y - y) <= tol]
        return min(hits, key=lambda e: math.hypot(e.x - x, e.y - y)) if hits else None

    def _mining_area(self, ent: SimEntity) -> list[tuple[int, int]]:
        key = ("area", ent.name, ent.x, ent.y)
        tiles = self._footprint_cache.get(key)
        if tiles is None:
            tiles = self._footprint_cache[key] = mining_area(ent.name, ent.x, ent.y, self.gd)
        return tiles

    def _footprint(self, ent: SimEntity) -> list[tuple[int, int]]:
        key = (ent.name, ent.x, ent.y, ent.direction)
        tiles = self._footprint_cache.get(key)
        if tiles is None:
            tiles = self._footprint_cache[key] = footprint(
                self.gd, ent.name, ent.x, ent.y, ent.direction
            )
        return tiles

    def occupied(self) -> dict[tuple[int, int], SimEntity]:
        if self._occupied_cache is not None:
            return self._occupied_cache
        taken: dict[tuple[int, int], SimEntity] = {}
        for ent in self.entities:
            if ent.ghost:
                continue
            for tile in self._footprint(ent):
                taken[tile] = ent
        return taken

    def electric_consumer(self, ent: SimEntity) -> bool:
        """Does this entity run on electricity (and so need the grid)?"""
        try:
            return self._consumer_cache[ent.name]
        except KeyError:
            out = self._consumer_cache[ent.name] = self._electric_consumer(ent.name)
            return out

    def _load_spec(self, name: str) -> tuple[str | None, float]:
        """(kind, watts) of an electric consumer by name; (None, 0) otherwise."""
        try:
            return self._load_cache[name]
        except KeyError:
            pass
        spec = self._machine(name)
        out: tuple[str | None, float] = (None, 0.0)
        if spec is not None:
            if spec[2] == "electric":
                out = ("machine", spec[3])
        elif name in self.gd.labs:
            out = ("lab", self.gd.labs[name]["energy_usage"])
        elif name in self.gd.drills and self.gd.drills[name]["energy"] == "electric":
            out = ("drill", self.gd.drills[name]["energy_usage"])
        self._load_cache[name] = out
        return out

    def _electric_consumer(self, name: str) -> bool:
        spec = self._machine(name)
        if spec is not None:
            return spec[2] == "electric"
        if name in self.gd.labs:
            return True
        drill = self.gd.drills.get(name)
        if drill is not None:
            return drill["energy"] == "electric"
        inserter = self.gd.inserters.get(name)
        return inserter is not None and not inserter["burner"]

    def powered(self, ent: SimEntity) -> bool:
        """Is this electric consumer on a live network?

        Wired (connected) entities are on the idealised grid. A hand-placed
        one needs a pole: placing an assembler where no pole reaches is
        allowed by the game, it just never runs.
        """
        return ent.connected or id(ent) in self._grid

    def pole_covered(self) -> set[int]:
        """ids of hand-placed electric consumers inside a live pole's supply area.

        Poles join when they are within both their wire reaches; a network is
        live when one of its poles covers a generator (or solar panel) or is
        itself part of the wired factory. An entity is covered when one of its
        tiles has its centre within the pole's supply distance (the 5x5 square
        of a small pole), which is the rule tests/test_realmap.py checks the
        first steam plant against.
        """
        poles = [e for e in self.entities if not e.ghost and e.name in self.gd.poles]
        # A hand-placed generator is on a network only where a pole covers it
        # too (the game's rule for every electric entity, producers included).
        consumers = [
            e
            for e in self.entities
            if not e.ghost
            and not e.connected
            and (self.electric_consumer(e) or e.name in self.gd.generators)
        ]
        if not poles or not consumers:
            return set()
        parent = list(range(len(poles)))

        def find(i: int) -> int:
            while parent[i] != i:
                parent[i] = parent[parent[i]]
                i = parent[i]
            return i

        for i, a in enumerate(poles):
            reach_a = self.gd.poles[a.name]["wire_reach"]
            for j in range(i + 1, len(poles)):
                b = poles[j]
                reach = min(reach_a, self.gd.poles[b.name]["wire_reach"])
                if math.hypot(a.x - b.x, a.y - b.y) <= reach + 1e-9:
                    parent[find(i)] = find(j)

        def covers(pole: SimEntity, ent: SimEntity) -> bool:
            area = self.gd.poles[pole.name]["supply_area"]
            return any(
                abs(tx + 0.5 - pole.x) <= area and abs(ty + 0.5 - pole.y) <= area
                for tx, ty in self._footprint(ent)
            )

        sources = [
            e
            for e in self.entities
            if not e.ghost and (e.name in self.gd.generators or e.name in self.gd.solar_panels)
        ]
        live = {
            find(i)
            for i, pole in enumerate(poles)
            if pole.connected or any(covers(pole, src) for src in sources)
        }
        return {
            id(ent)
            for ent in consumers
            if any(find(i) in live and covers(pole, ent) for i, pole in enumerate(poles))
        }

    def hand_fed_assembler(self, ent: SimEntity) -> bool:
        """A hand-placed assembling machine (not a furnace, not wired, not
        emptied by an inserter)."""
        machine = self.gd.machines.get(ent.name)
        if ent.connected or machine is None or machine.kind != "assembling-machine":
            return False
        return not (ent.belted and self._belt_links(ent, "feeds"))

    def stack_size(self, item: str) -> int:
        return int(self.gd.items.get(item, {}).get("stack_size", 50))

    def container_slots(self, name: str) -> int:
        info = self.gd.entities.get(name)
        return (info.inventory_size if info else 0) or CONTAINER_STACKS_DEFAULT

    def is_container(self, name: str) -> bool:
        return name in self.gd.chests

    def _pool(self, ent: SimEntity, item: str) -> dict[str, float]:
        """Where this entity's `item` lives.

        Fluids come straight from the shared pool when the entity is wired
        (pipes), but *items* always come out of the entity's own input buffer:
        a connected machine's inserters top that buffer up from the bus
        (:meth:`_refill`), which is what limits a machine's draw to its own
        crafting rate instead of to however much the bus happens to hold.
        """
        if self.gd.is_fluid(item):
            return self.fluids if ent.connected else ent.inputs
        return ent.inputs

    def _available(self, ent: SimEntity, item: str) -> float:
        return self._pool(ent, item).get(item, 0.0)

    def _consume(self, ent: SimEntity, item: str, amount: float) -> None:
        pool = self._pool(ent, item)
        left = pool.get(item, 0.0) - amount
        if left <= 1e-9:
            pool.pop(item, None)
        else:
            pool[item] = left

    def bus_cap(self, item: str) -> float:
        """How much of an item the belts and chests hold before backing up."""
        if self.gd.is_fluid(item):
            return FLUID_CAP
        return self.gd.items.get(item, {}).get("stack_size", 50) * BUS_CAP_STACKS

    def _backed_up(self, ent: SimEntity, results) -> bool:
        """True when every product of a wired machine has nowhere left to go."""
        if ent.belted and not ent.connected and results and self._belt_links(ent, "feeds"):
            # Its output inserters could not keep up: a stack of each waits.
            return all(
                ent.outputs.get(res.name, 0.0) >= self.stack_size(res.name)
                for res in results
                if not self.gd.is_fluid(res.name)
            )
        if not ent.connected or not results:
            return False
        return all(
            (self.fluids if self.gd.is_fluid(res.name) else self.bus).get(res.name, 0.0)
            >= min(self.bus_cap(res.name), ent.limits.get(res.name, math.inf))
            for res in results
        )

    def _produce(self, ent: SimEntity, item: str, amount: float) -> None:
        if ent.belted and not ent.connected and not self.gd.is_fluid(item):
            left = amount - self._belt_put(ent, item, amount)
            if left > 1e-12:
                ent.outputs[item] = ent.outputs.get(item, 0.0) + left
            self.production[item] = self.production.get(item, 0.0) + amount
            return
        if self.gd.is_fluid(item):
            pool = self.fluids if ent.connected else ent.outputs
        else:
            pool = self.bus if ent.connected else ent.outputs
        pool[item] = pool.get(item, 0.0) + amount
        self.production[item] = self.production.get(item, 0.0) + amount

    def _spend(self, item: str, count: int) -> None:
        """Take `count` of an item out of the player's inventory."""
        left = self.inventory.get(item, 0) - count
        if left <= 0:
            self.inventory.pop(item, None)
        else:
            self.inventory[item] = left

    def _burn(self, ent: SimEntity, joules: float) -> float:
        """Burn up to `joules` from the entity's fuel; returns the fraction served."""
        if joules <= 0:
            return 1.0
        served = 0.0
        for item in sorted(ent.fuel, key=lambda i: -self.gd.fuel_value(i)):
            value = self.gd.fuel_value(item)
            if value <= 0:
                continue
            want = (joules - served) / value
            have = ent.fuel[item]
            used = min(want, have)
            served += used * value
            if have - used <= 1e-9:
                ent.fuel.pop(item)
            else:
                ent.fuel[item] = have - used
            if served >= joules - 1e-9:
                return 1.0
        if ent.connected:  # a wired burner pulls fuel off the bus
            for item in sorted(self.bus, key=lambda i: -self.gd.fuel_value(i)):
                value = self.gd.fuel_value(item)
                if value <= 0:
                    continue
                want = (joules - served) / value
                used = min(want, self.bus[item])
                served += used * value
                self._consume(ent, item, used)
                if served >= joules - 1e-9:
                    return 1.0
        return served / joules

    # -- the simulation ---------------------------------------------------

    def advance(self, seconds: float) -> None:
        """Run the factory for `seconds` of game time (used by wait steps)."""
        if seconds <= 0:
            return
        steps = max(1, min(self.max_substeps, int(math.ceil(seconds / self.min_dt))))
        dt = seconds / steps
        self._grid = self.pole_covered()
        self._occupied_cache = None
        self._occupied_cache = self.occupied()
        self._trace_belts()
        try:
            for _ in range(steps):
                self._step(dt)
        finally:
            self._occupied_cache = None
        self.time += seconds
        self.check_triggers()

    def _step(self, dt: float) -> None:
        # Power first: the generators' steam draw at the current load is what
        # tells the boilers how much to make, and therefore how much fuel to
        # burn. A boiler that always burned flat out would waste 30x its coal
        # running one lab.
        self._run_power(dt)
        self._run_fluids(dt)
        self._run_ghosts(dt)
        if self._belts is not None:
            self._belt_budget = {net: rate * dt for net, rate in self._belts.speed.items()}
        for ent in self.entities:
            if ent.ghost:
                continue
            if ent.belted and self._belts is not None:
                self._run_belted(ent, dt)
            if ent.name in self.gd.drills:
                self._run_drill(ent, dt)
            elif ent.name in self.gd.labs:
                self._run_lab(ent, dt)
            elif self._machine(ent.name) is not None:
                self._run_machine(ent, dt)

    # -- logistics v1: traced belts ------------------------------------------

    def _trace_belts(self) -> None:
        """Trace the built belts (live/beltnet.py) and carry the pools over."""
        if not any(e.belted for e in self.entities):
            self._belts = None
            return
        net = beltnet.trace(self.gd, self.entities, self._footprint, lambda e: e.belted)
        pools, sources = self.belt_pools, self.belt_sources
        self.belt_pools, self.belt_sources = {}, {}
        for key, pool in pools.items():
            new = net.net_of.get(key)
            if new is None:
                continue  # that belt is gone, and its items with it
            into = self.belt_pools.setdefault(new, {})
            for item, amount in pool.items():
                into[item] = into.get(item, 0.0) + amount
            for item, tiles in sources.get(key, {}).items():
                self.belt_sources.setdefault(new, {}).setdefault(item, set()).update(
                    t for t in tiles if t in net.net_of
                )
        for problem in net.problems:
            if problem not in self.events:
                self.events.append(problem)
                self.log(f"[sim] logistics: {problem}")
        self._belts = net

    def belt_problems(self) -> list[str]:
        """What the traced logistics would leave dead (see live/beltnet.py)."""
        self._trace_belts()
        return list(self._belts.problems) if self._belts else []

    def _belt_links(self, ent: SimEntity, which: str) -> list[beltnet.Link]:
        if self._belts is None:
            return []
        return getattr(self._belts, which).get(id(ent), [])

    def _link_live(self, link: beltnet.Link) -> bool:
        """An inserter only moves items while it has power."""
        if link.via is None:
            return True
        if self.gd.inserters.get(link.via.name, {}).get("burner"):
            return True
        return self.power_ratio > 1e-9 and self.powered(link.via)

    def _belt_put(self, ent: SimEntity, item: str, amount: float) -> float:
        """Hand `amount` of `item` to whatever `ent`'s output links reach."""
        placed = 0.0
        for link in self._belt_links(ent, "feeds"):
            if placed >= amount - 1e-12:
                break
            if not self._link_live(link):
                continue
            want = amount - placed
            if link.other is not None:
                room = self.stack_size(item) * 2 - link.other.inputs.get(item, 0.0)
                take = max(0.0, min(want, room))
                if take > 0:
                    link.other.inputs[item] = link.other.inputs.get(item, 0.0) + take
                    self._maybe_set_furnace_recipe(link.other, item)
                    placed += take
                continue
            pool = self.belt_pools.setdefault(link.net, {})
            room = self._belts.capacity(link.net) - sum(pool.values())
            take = max(0.0, min(want, room, self._belt_budget.get(link.net, 0.0)))
            if take <= 1e-12:
                continue
            pool[item] = pool.get(item, 0.0) + take
            self._belt_budget[link.net] = self._belt_budget.get(link.net, 0.0) - take
            self.belt_sources.setdefault(link.net, {}).setdefault(item, set()).add(link.tile)
            placed += take
        return placed

    def _belt_available(self, link: beltnet.Link, item: str) -> float:
        """How much `item` on the link's network can flow to its pickup tile."""
        pool = self.belt_pools.get(link.net)
        if not pool or pool.get(item, 0.0) <= 1e-12:
            return 0.0
        tiles = self.belt_sources.get(link.net, {}).get(item, ())
        if not any(self._belts.reaches(t, link.tile) for t in tiles):
            return 0.0
        return pool[item]

    def _belt_take(self, link: beltnet.Link, item: str, amount: float) -> float:
        take = min(amount, self._belt_available(link, item))
        if take <= 1e-12:
            return 0.0
        pool = self.belt_pools[link.net]
        left = pool[item] - take
        if left <= 1e-9:
            pool.pop(item)
        else:
            pool[item] = left
        return take

    def _refill_from_link(
        self,
        ent: SimEntity,
        link: beltnet.Link,
        items: list[tuple[str, float]],
        dt: float,
        recipes_ahead: float,
        burner: bool,
    ) -> None:
        budget = INSERTER_ITEMS_PER_SEC * dt * self.power_ratio
        if burner:
            budget -= self._belt_fuel(ent, link, budget)
        for name, per_craft in items:
            if budget <= 1e-12:
                break
            if self.gd.is_fluid(name):
                continue
            cap = max(1.0, per_craft * recipes_ahead)
            want = min(cap - ent.inputs.get(name, 0.0), budget)
            if want <= 1e-9:
                continue
            got = self._belt_take(link, name, want)
            if got > 0:
                ent.inputs[name] = ent.inputs.get(name, 0.0) + got
                budget -= got

    def _belt_refill(self, ent: SimEntity, items: list[tuple[str, float]], dt: float) -> None:
        """A belted machine's input inserters top its buffer up off the belts.

        A burner machine's inserters also load its fuel slot, as the game's
        do: a belted stone furnace burns only the coal that reaches it by belt
        (it has no bus to pull from, see :meth:`_burn`).
        """
        recipes_ahead = LIMITED_BUFFER_RECIPES if ent.limits else INPUT_BUFFER_RECIPES
        burner = getattr(self.gd.machines.get(ent.name), "energy", "") == "burner"
        for link in self._belt_links(ent, "draws"):
            if link.net is not None and self._link_live(link):
                self._refill_from_link(ent, link, items, dt, recipes_ahead, burner)

    def _belt_fuel(self, ent: SimEntity, link: beltnet.Link, budget: float) -> float:
        """Top a burner's fuel slot up to BELT_FUEL_ITEMS from one link; returns
        how many items the inserter spent on it."""
        have = sum(ent.fuel.values())
        moved = 0.0
        for item in sorted(self.belt_pools.get(link.net, {})):
            want = min(BELT_FUEL_ITEMS - have - moved, budget - moved)
            if want <= 1e-9:
                break
            if self.gd.fuel_value(item) <= 0 or not self._burns(ent, item):
                continue
            got = self._belt_take(link, item, want)
            if got > 0:
                ent.fuel[item] = ent.fuel.get(item, 0.0) + got
                moved += got
        return moved

    def _drain_belted_outputs(self, ent: SimEntity) -> None:
        depleted: list[str] = []
        for item, amount in ent.outputs.items():
            moved = self._belt_put(ent, item, amount)
            if moved <= 1e-12:
                continue
            left = amount - moved
            if left <= 1e-9:
                depleted.append(item)
            else:
                ent.outputs[item] = left
        for item in depleted:
            ent.outputs.pop(item)

    def _fuel_belted_boiler(self, ent: SimEntity, dt: float) -> None:
        # A belted boiler burns only what its inserters bring off the
        # belt (no shared pool: m5-0753 live, a pool-fed boiler was coal
        # nobody delivered).
        for link in self._belt_links(ent, "draws"):
            if link.net is not None and self._link_live(link):
                self._belt_fuel(ent, link, INSERTER_ITEMS_PER_SEC * dt * self.power_ratio)

    def _run_belted_tap(self, ent: SimEntity, dt: float) -> None:
        # A tap (live/compiler.add_taps): a chest on the shared bus whose
        # inserter puts its filtered items onto a belt.
        for item in ent.filters or ():
            rate = INSERTER_ITEMS_PER_SEC * dt * self.power_ratio
            moved = self._belt_put(ent, item, min(rate, self.bus.get(item, 0.0)))
            if moved > 1e-12:
                self.bus[item] -= moved
                if self.bus[item] <= 1e-9:
                    self.bus.pop(item)

    def _drain_container_to_belt(self, ent: SimEntity, dt: float) -> None:
        # A chest's own contents go out first (inserters pulling from it).
        depleted: list[str] = []
        for item, amount in ent.inputs.items():
            rate = INSERTER_ITEMS_PER_SEC * dt * self.power_ratio
            moved = self._belt_put(ent, item, min(rate, amount))
            if moved <= 1e-12:
                continue
            left = amount - moved
            if left <= 1e-9:
                depleted.append(item)
            else:
                ent.inputs[item] = left
        for item in depleted:
            ent.inputs.pop(item)

    def _fill_container_from_link(
        self, ent: SimEntity, link: beltnet.Link, room: int, dt: float
    ) -> None:
        budget = INSERTER_ITEMS_PER_SEC * dt * self.power_ratio
        for item in sorted(self.belt_pools.get(link.net, {})):
            # One stack per kind, like the bus window it replaces.
            have = ent.inputs.get(item, 0.0)
            if have <= 1e-12 and len(ent.inputs) >= room:
                continue
            got = self._belt_take(link, item, min(budget, self.stack_size(item) - have))
            if got > 0:
                ent.inputs[item] = have + got
                budget -= got

    def _run_belted_container(self, ent: SimEntity, dt: float) -> None:
        self._drain_container_to_belt(ent, dt)
        room = self.container_slots(ent.name)
        for link in self._belt_links(ent, "draws"):
            if link.net is not None and self._link_live(link):
                self._fill_container_from_link(ent, link, room, dt)

    def _adopt_furnace_recipe_from_link(self, ent: SimEntity, link: beltnet.Link) -> bool:
        for item in sorted(self.belt_pools.get(link.net, {})):
            if self._belt_available(link, item) > 0:
                self._maybe_set_furnace_recipe(ent, item)
                if ent.recipe:
                    return True
        return False

    def _adopt_belted_furnace_recipe(self, ent: SimEntity) -> None:
        for link in self._belt_links(ent, "draws"):
            if link.net is not None and self._adopt_furnace_recipe_from_link(ent, link):
                return

    def _run_belted(self, ent: SimEntity, dt: float) -> None:
        """Per step: empty what waits in the output, fill a belted chest, and
        let a furnace adopt the recipe of the ore its inserters bring."""
        self._drain_belted_outputs(ent)
        if ent.name in self.gd.boilers:
            self._fuel_belted_boiler(ent, dt)
            return
        if self.is_container(ent.name):
            if ent.connected:
                self._run_belted_tap(ent, dt)
            else:
                self._run_belted_container(ent, dt)
        elif not ent.recipe and getattr(self.gd.machines.get(ent.name), "kind", "") == "furnace":
            self._adopt_belted_furnace_recipe(ent)

    def _run_fluids(self, dt: float) -> None:
        for ent in self.entities:
            if ent.ghost:
                continue
            pump = self.gd.offshore_pumps.get(ent.name)
            if pump:
                fluid = pump["fluid"]
                self.fluids[fluid] = self.fluids.get(fluid, 0.0) + pump["pumping_speed"] * 60 * dt
                ent.status = WORKING
                continue
            boiler = self.gd.boilers.get(ent.name)
            if boiler:
                self._run_boiler(ent, boiler, dt)

    def _run_boiler(self, ent: SimEntity, boiler: dict, dt: float) -> None:
        """Heat only the steam the engines are actually drawing, plus slack."""
        out, inp = boiler["output_fluid"], boiler["input_fluid"]
        water = self.fluids.get(inp, 0.0)
        target = self._steam_demand * STEAM_BUFFER_SECONDS
        short = max(0.0, target - self.fluids.get(out, 0.0))
        want = min(self.gd.boiler_output_per_sec(ent.name) * dt, short, water)
        if want <= 1e-12:
            ent.status = IDLE if self._steam_demand <= 1e-12 else NO_INGREDIENTS
            return
        per_unit = boiler["energy_consumption"] / max(1e-9, self.gd.boiler_output_per_sec(ent.name))
        served = self._burn(ent, want * per_unit)
        if served <= 1e-9:
            ent.status = NO_FUEL
            return
        made = want * served
        self.fluids[inp] = water - made
        self.fluids[out] = self.fluids.get(out, 0.0) + made
        ent.status = WORKING

    def _run_power(self, dt: float) -> None:
        """Serve the electric load: solar first, then as much steam as needed."""
        demand = 0.0
        researching = bool(self.research_queue)
        for ent in self.entities:
            if ent.ghost:
                continue
            kind, usage = self._load_spec(ent.name)
            if kind is None:
                continue  # draws no electricity at all
            if not ent.connected and id(ent) not in self._grid:
                continue  # off the grid: draws nothing (and runs at nothing)
            # A hand-placed machine that is working (or would be, but for
            # power) draws its full usage; an idle one only the drain.
            # Charging idle machines in full ran the first hand-fuelled boiler
            # dry under four empty assemblers (offline, the hand-craft cell's
            # first version). Wired machines keep drawing in full: their
            # inserters are what the model folds into them, and those run.
            idle = not ent.connected and ent.status not in (WORKING, NO_POWER)
            load = IDLE_DRAIN if idle else 1.0
            if kind == "machine":
                if ent.recipe:
                    demand += usage * load
            elif kind == "lab":
                if researching:
                    demand += usage * load
            else:
                demand += usage * load

        free = 0.0  # solar costs nothing to run, so it always runs
        generators = []
        for ent in self.entities:
            if ent.ghost:
                continue
            if ent.name in self.gd.solar_panels:
                free += self.gd.solar_panels[ent.name]["production"]
                ent.status = WORKING
            elif ent.name in self.gd.generators and (ent.connected or id(ent) in self._grid):
                generators.append(ent)
            elif ent.name in self.gd.generators:
                ent.status = NO_POWER  # no pole takes its power anywhere

        nominal = sum(self.gd.generator_power(e.name) for e in generators)
        want = max(0.0, demand - free)
        capacity = free
        steam_rate = 0.0
        for ent in generators:
            gen = self.gd.generators[ent.name]
            power = self.gd.generator_power(ent.name)
            share = power if nominal <= 1e-9 else power / nominal * min(want, nominal)
            full_fluid = gen["fluid_usage_per_tick"] * 60 * dt
            wanted_fluid = full_fluid * (share / power if power else 0.0)
            steam_rate += gen["fluid_usage_per_tick"] * 60 * (share / power if power else 0.0)
            available = self.fluids.get(gen["fluid"], 0.0)
            used = min(wanted_fluid, available)
            if used > 1e-12:
                self.fluids[gen["fluid"]] = available - used
                capacity += power * (used / full_fluid)
                ent.status = WORKING
            else:
                ent.status = NO_INGREDIENTS if wanted_fluid > 0 else IDLE
        # What the boilers should replace, with a few seconds of slack.
        self._steam_demand = steam_rate
        self.power_capacity = capacity
        self.power_demand = demand
        self.power_ratio = 1.0 if demand <= 1e-9 else min(1.0, capacity / demand)

    def nominal_power(self) -> float:
        """Watts the built generators and panels could deliver at full load."""
        return sum(
            self.gd.generator_power(e.name) or self.gd.solar_panels[e.name]["production"]
            for e in self.entities
            if not e.ghost and (e.name in self.gd.generators or e.name in self.gd.solar_panels)
        )

    def _run_ghosts(self, dt: float) -> None:
        """Construction bots build stamped ghosts from the bus, then the player."""
        ghosts = [e for e in self.entities if e.ghost]
        if not ghosts:
            return
        roboports = sum(1 for e in self.entities if e.name == "roboport" and not e.ghost)
        if not roboports or "construction-robotics" not in self.researched:
            return
        self._ghost_credit += GHOSTS_PER_SECOND_PER_ROBOPORT * roboports * dt
        built = 0
        while self._ghost_credit >= 1.0 and ghosts:
            ghost = ghosts.pop(0)
            item = self.gd.entities.get(ghost.name)
            item_name = item.item if item else ghost.name
            if self.bus.get(item_name, 0) >= 1:
                self.bus[item_name] -= 1
            elif self.inventory.get(item_name, 0) >= 1:
                self._spend(item_name, 1)
            else:
                # Nothing to build it from: the ghost stays a ghost, and the
                # bots go on to the ones they can build, as in the game. A
                # `break` here let two unbuildable furnaces hold up a whole
                # stamped rocket module (offline, M9).
                continue
            ghost.ghost = False
            self._ghost_credit -= 1.0
            built += 1
        if not ghosts:
            # Every ghost was tried: idle bots bank no build credit.
            self._ghost_credit = min(self._ghost_credit, 1.0)
        if built:
            # A built ghost now takes up ground.
            self._occupied_cache = None
            self._occupied_cache = self.occupied()
            self.log(f"[sim] construction bots built {built} ghosts")

    def _run_drill(self, ent: SimEntity, dt: float) -> None:
        drill = self.gd.drills[ent.name]
        tiles = self._mining_area(ent)
        # The ore under the drill's body decides what it mines; the rest of
        # its reach only counts when the body's own tiles are spent (a drill
        # on iron whose reach touches stone must not start mining stone).
        resource = next(
            (
                self.map.resource_at(t)
                for t in (*self._footprint(ent), *tiles)
                if self.map.resource_at(t) and t in tiles
            ),
            None,
        )
        if resource is None:
            ent.status = NO_RESOURCE
            return
        minable = self.gd.minables.get(resource)
        if minable is None:
            ent.status = NO_RESOURCE
            return
        ratio = 1.0
        if drill["energy"] == "burner":
            ratio = self._burn(ent, drill["energy_usage"] * dt)
            if ratio <= 1e-9:
                ent.status = NO_FUEL
                return
        else:
            ratio = self.power_ratio if self.powered(ent) else 0.0
            if ratio <= 1e-9:
                ent.status = NO_POWER
                return
        if not ent.connected and sum(ent.outputs.values()) > 200:
            ent.status = OUTPUT_FULL
            return
        if self._backed_up(ent, minable.results):
            ent.status = OUTPUT_FULL
            return
        ent.progress += (drill["mining_speed"] / minable.mining_time) * dt * ratio
        cycles = math.floor(ent.progress)
        if cycles and not minable.infinite and self.map.amounts:
            # Each cycle spends one unit of ore from the area, first tile first.
            spent = 0
            for tile in tiles:
                if spent >= cycles:
                    break
                if self.map.resource_at(tile) == resource:
                    spent += self.map.take(tile, cycles - spent)
            cycles = spent
            if not cycles:
                ent.progress = 0.0
                ent.status = NO_RESOURCE
                return
        if cycles:
            ent.progress -= cycles
            for res in minable.results:
                amount = cycles * res.amount
                if res.type == "fluid" or float(amount).is_integer():
                    self._deliver_drill_output(ent, res.name, amount)
                else:
                    self._deliver_drill_output(ent, res.name, math.floor(amount))
        self.mined.add(resource)
        ent.status = WORKING

    def _deliver_drill_output(self, ent: SimEntity, item: str, amount: float) -> None:
        """Drills feed the bus when wired, else the entity they point at, else a buffer."""
        if ent.connected or (ent.belted and self._belt_links(ent, "feeds")):
            self._produce(ent, item, amount)
            return
        drill = self.gd.drills[ent.name]
        ox, oy = drill["output_offset"]
        tile = (int(math.floor(ent.x + ox)), int(math.floor(ent.y + oy)))
        target = self.occupied().get(tile)
        if target is not None and target is not ent and not target.ghost:
            target.inputs[item] = target.inputs.get(item, 0.0) + amount
            self.production[item] = self.production.get(item, 0.0) + amount
            self._maybe_set_furnace_recipe(target, item)
            return
        self._produce(ent, item, amount)

    def _maybe_set_furnace_recipe(self, ent: SimEntity, item: str) -> None:
        """A furnace adopts the smelting recipe of whatever ore it is fed (R2)."""
        spec = self._machine(ent.name)
        if spec is None or ent.recipe:
            return
        categories = spec[0]
        for name, recipe in sorted(self.gd.recipes.items()):
            if recipe.category not in categories or recipe.hidden:
                continue
            if name not in self._unlocked_recipes():
                continue
            ings = [i.name for i in recipe.ingredients]
            if ings == [item]:
                ent.recipe = name
                return

    def _unlocked_recipes(self) -> set[str]:
        from factorio_bot import techstate

        key = frozenset(self.researched)
        cached = self._unlocked_cache
        if cached is None or cached[0] != key:
            state = techstate.TechState(gd=self.gd, researched=key)
            self._unlocked_cache = (key, state.unlocked_recipes)
        return self._unlocked_cache[1]

    def _refill(self, ent: SimEntity, items: list[tuple[str, float]], dt: float) -> None:
        """Inserters topping a connected machine's input buffer up from the bus.

        Inserters are electric, so an unpowered module does not even get fed.
        A belted machine is topped up by its own inserters off the belts.
        """
        if ent.belted and not ent.connected:
            self._belt_refill(ent, items, dt)
            return
        if not ent.connected:
            return
        budget = INSERTER_ITEMS_PER_SEC * dt * self.power_ratio
        if budget <= 0:
            return
        recipes_ahead = LIMITED_BUFFER_RECIPES if ent.limits else INPUT_BUFFER_RECIPES
        for name, per_craft in items:
            if self.gd.is_fluid(name):
                continue
            cap = max(1.0, per_craft * recipes_ahead)
            have = ent.inputs.get(name, 0.0)
            want = min(cap - have, budget)
            if want <= 1e-9:
                continue
            available = self.bus.get(name, 0.0)
            take = min(want, available)
            if take <= 1e-9:
                continue
            left = available - take
            if left <= 1e-9:
                self.bus.pop(name, None)
            else:
                self.bus[name] = left
            ent.inputs[name] = have + take

    def _run_machine(self, ent: SimEntity, dt: float) -> None:
        categories, speed, energy_kind, energy_usage = self._machine(ent.name)
        if not ent.recipe:
            ent.status = NO_RECIPE
            return
        recipe = self.gd.recipes[ent.recipe]
        if energy_kind == "electric" and (self.power_ratio <= 1e-9 or not self.powered(ent)):
            # Checked before anything else so the diagnosis is the real cause:
            # with no power the inserters do not run either, and the machine
            # would otherwise report an empty input buffer.
            ent.status = NO_POWER
            return
        if ent.limits and self._backed_up(ent, recipe.results):
            # A limited machine whose output stands at its limit stops pulling
            # ingredients too: its inserters only fill the input for a craft
            # it can still hand on.
            ent.status = OUTPUT_FULL
            return
        self._refill(ent, [(ing.name, ing.amount) for ing in recipe.ingredients], dt)
        silo = self.gd.silos.get(ent.name)
        if silo and ent.rocket_parts >= silo["rocket_parts_required"]:
            ent.status = OUTPUT_FULL
            return
        ratio = 1.0
        # Crafting is discrete: a machine consumes whole ingredients and
        # produces whole items, so a read-back never sees 49.98 plates.
        affordable = math.inf
        for ing in recipe.ingredients:
            affordable = min(
                affordable,
                math.floor(self._available(ent, ing.name) / ing.amount + AMOUNT_EPS),
            )
        if affordable < 1 and ent.progress < 1:
            ent.status = NO_INGREDIENTS
            return
        if self._backed_up(ent, recipe.results):
            ent.status = OUTPUT_FULL
            return
        if self.hand_fed_assembler(ent) and any(
            ent.outputs.get(res.name, 0.0) + res.amount > self.stack_size(res.name)
            for res in recipe.results
            if not self.gd.is_fluid(res.name)
        ):
            # The result slot is one stack: a hand-fed machine nobody empties
            # stops there.
            ent.status = OUTPUT_FULL
            return
        wanted = speed / recipe.energy * dt
        allowed = max(0.0, min(wanted, affordable - ent.progress))
        if allowed <= 1e-12:
            ent.status = OUTPUT_FULL if affordable >= 1 else NO_INGREDIENTS
            return
        if energy_kind == "burner":
            ratio = self._burn(ent, energy_usage * dt * (allowed / wanted))
            if ratio <= 1e-9:
                ent.status = NO_FUEL
                return
        elif energy_kind == "electric":
            ratio = self.power_ratio
            if ratio <= 1e-9:
                ent.status = NO_POWER
                return
        ent.progress += allowed * ratio
        # The epsilon matters for a hand-fed machine loaded with an exact
        # number of crafts: progress summed over sub-steps parks at 1 - 1e-15
        # on the last one, which then never completes (seen offline).
        while ent.progress >= 1.0 - 1e-9:
            for ing in recipe.ingredients:
                if self._available(ent, ing.name) < ing.amount - AMOUNT_EPS * ing.amount:
                    ent.progress = 0.0
                    ent.status = NO_INGREDIENTS
                    return
            for ing in recipe.ingredients:
                self._consume(ent, ing.name, ing.amount)
            ent.progress = max(0.0, ent.progress - 1.0)
            if silo:
                ent.rocket_parts = min(silo["rocket_parts_required"], ent.rocket_parts + 1)
                self.production["rocket-part"] = self.production.get("rocket-part", 0.0) + 1
            else:
                for res in recipe.results:
                    self._produce(ent, res.name, res.amount)
        ent.status = WORKING

    def _run_lab(self, ent: SimEntity, dt: float) -> None:
        if not self.research_queue:
            ent.status = IDLE
            return
        tech = self.gd.techs[self.research_queue[0]]
        if tech.unit_count is None or not tech.unit_ingredients:
            # Nothing a lab can work on (a trigger tech slipped into the queue).
            self.research_queue.pop(0)
            return
        lab = self.gd.labs[ent.name]
        self._refill(ent, [(pack, amount) for pack, amount in tech.unit_ingredients], dt)
        ratio = self.power_ratio if self.powered(ent) else 0.0
        if ratio <= 1e-9:
            ent.status = NO_POWER
            return
        units = lab["speed"] * ratio * dt / tech.unit_time
        for pack, amount in tech.unit_ingredients:
            have = self._available(ent, pack)
            units = min(units, have / amount)
        if units <= 1e-9:
            ent.status = NO_INGREDIENTS
            return
        for pack, amount in tech.unit_ingredients:
            self._consume(ent, pack, units * amount)
        self.research_units += units
        ent.status = WORKING
        if self.research_units >= tech.unit_count:
            self._finish_research()

    def trigger_satisfied(self, tech: str) -> bool:
        """Has this trigger tech's condition been met by something we did?"""
        spec = self.gd.techs[tech].trigger
        if not spec:
            return False
        kind = spec["type"]
        if kind == "craft-item":
            return self.production.get(spec["item"], 0.0) >= spec.get("count", 1)
        if kind == "mine-entity":
            return spec["entity"] in self.mined
        if kind == "build-entity":
            return spec["entity"] in self.built
        return False  # capture-spawner / create-space-platform: not modelled

    def check_triggers(self) -> list[str]:
        """Grant every trigger tech whose condition and prerequisites are met."""
        granted = []
        for name, tech in self.gd.techs.items():
            if name in self.researched or not tech.trigger:
                continue
            if any(p not in self.researched for p in tech.prerequisites):
                continue
            if self.trigger_satisfied(name):
                self.researched.add(name)
                self.research_done_at[name] = self.time
                self._unlocked_cache = None
                granted.append(name)
                self.events.append(f"triggered {name}")
                self.log(f"[sim] trigger tech {name} at t={self.time:.0f}s")
        return granted

    def _finish_research(self) -> None:
        tech = self.research_queue.pop(0)
        self.researched.add(tech)
        self.research_done_at[tech] = self.time
        self.research_units = 0.0
        self._unlocked_cache = None
        self.events.append(f"researched {tech}")
        self.log(f"[sim] researched {tech} at t={self.time:.0f}s")

    # -- observation ------------------------------------------------------

    def observe(self) -> WorldView:
        entities = [
            EntitySpec(name=name, x=tile[0] + 0.5, y=tile[1] + 0.5, status="natural")
            for pool in (self.map.trees, self.map.rocks)
            for tile, name in pool.items()
        ]
        for ent in self.entities:
            if ent.ghost:
                entities.append(
                    EntitySpec(name=f"{ent.name}-ghost", x=ent.x, y=ent.y, status="ghost")
                )
                continue
            if ent.connected and self.is_container(ent.name):
                contents = self._bus_window(self.container_slots(ent.name), ent.filters)
            else:
                contents = {
                    k: int(v)
                    for k, v in {**ent.inputs, **ent.outputs}.items()
                    if not self.gd.is_fluid(k) and int(v) > 0
                }
                if ent.rocket_parts:
                    # A silo keeps its parts in the rocket, not an inventory; the
                    # game shows them as the silo's progress. M10's wait reads
                    # them as contents, which the model never reported: the wait
                    # timed out beside a finished rocket (offline, model map).
                    contents["rocket-part"] = ent.rocket_parts
            entities.append(
                EntitySpec(
                    name=ent.name,
                    x=ent.x,
                    y=ent.y,
                    direction=ent.direction,
                    recipe=ent.recipe,
                    contents=contents,
                    fuel={k: int(v) for k, v in ent.fuel.items() if int(v) > 0},
                    status=ent.status,
                )
            )
        return WorldView(
            x=self.x,
            y=self.y,
            tick=int(self.time * 60),
            inventory={k: int(v) for k, v in self.inventory.items() if int(v) > 0},
            entities=entities,
            researched=frozenset(self._researched_as_seen()),
            researching=self.research_queue[0] if self.research_queue else None,
            research_queue=tuple(self.research_queue),
            rockets_launched=self.rockets_launched,
            production=dict(self.production),
        )

    def _researched_as_seen(self) -> set[str]:
        """What a live read would report: a finished technology (lab or trigger)
        shows up an autosave later."""
        lag = self.calibration.research_seen_after_game_s if self.calibration else 0.0
        if lag <= 0:
            return self.researched
        return {
            t for t in self.researched if self.time - self.research_done_at.get(t, -math.inf) >= lag
        }

    def _bus_window(self, slots: int, filters: tuple[str, ...] | None = None) -> dict[str, int]:
        """What a connected chest shows of the shared pool.

        One slot per item kind, one stack deep, like a chest an inserter keeps
        topped up: a chest next to the bus sees a little of everything rather
        than being filled to the brim by whatever is most plentiful.

        With `filters` the chest holds those items only - one filtered
        inserter each. Without, it shows the first `slots` kinds in name
        order, so once the bus carries more kinds than the chest has slots
        the rest never show (M9 waited forever for steel-plate, the 17th kind
        on a 16-slot wooden chest).
        """
        out: dict[str, int] = {}
        pool = (
            sorted(self.bus.items())
            if filters is None
            else [(item, self.bus.get(item, 0.0)) for item in filters]
        )
        for item, amount in pool:
            if len(out) >= slots:
                break
            stack = self.gd.items.get(item, {}).get("stack_size", 50)
            held = int(min(amount, stack))
            if held > 0:
                out[item] = held
        return out

    # -- actions (the backend protocol) ------------------------------------

    def prepare(self, step: Step) -> None:
        """Calibrated: the live bot's per-action overhead (wall seconds of
        approach, clicks and GUI settles, N game seconds each at speed N).

        It comes before the action lands, as live: a read-back right after a
        click sees the world as the click left it. Spent after the action, at
        speed 10 it let a burner drill burn its three coal before the check
        that it holds any, and the retry fed it the furnace's coal.
        """
        if self.calibration is not None and step.id != self._prepared:
            # once per step: the fitted overhead already averages the live retries
            self._prepared = step.id
            self.advance(self.calibration.overhead(step.kind) * self.speed)

    def settle(self, step: Step) -> None:
        """Let the factory run briefly after every action, as the real one would.

        Calibrated, the overhead went in :meth:`prepare`; what is left is a
        research step's wait for the autosave that confirms it.
        """
        cal = self.calibration
        if cal is None:
            self.advance(float(step.params.get("settle", 0.2)))
        elif step.kind == "research":
            self.advance(cal.research_confirm_game_s)

    def do_walk(self, step: Step) -> str:
        tx, ty = float(step.params["x"]), float(step.params["y"])
        taken = {t for t, ent in self.occupied().items() if not walk_over(ent.name)}

        def blocked(tile: tuple[int, int]) -> bool:
            return tile in taken or tile in self.map.water or tile in self.map.rocks

        if walled_in(blocked, (tx, ty), (self.x, self.y)):
            # The game's walker stops at the edge of what it can reach and the
            # walk's `near` check fails (m5-0361-walk, run-20261212-112517);
            # staying put fails it the same way.
            return f"({tx}, {ty}) cannot be reached on foot from ({self.x:.1f}, {self.y:.1f})"
        dist = math.hypot(tx - self.x, ty - self.y)
        speed = self.gd.character.running_speed * 60  # tiles/sec
        detour = self.calibration.walk_detour if self.calibration else 1.0
        self.advance(detour * dist / speed if speed else 0.0)
        self.x, self.y = tx, ty
        return f"walked {dist:.1f} tiles"

    def do_craft(self, step: Step) -> str:
        item, count = step.params["item"], int(step.params["count"])
        recipe_name = step.params.get("recipe") or item
        if not self.gd.hand_craftable(recipe_name):
            raise BackendError(f"{recipe_name!r} is not hand-craftable")
        if recipe_name not in self._unlocked_recipes():
            raise BackendError(f"{recipe_name!r} is not unlocked")
        # The game crafts what sits at the clicked search result, not what
        # the step names (live m5-0556: "inserter", first result -> burner
        # inserters). Recipes the table does not know keep the old model.
        if recipe_name in craftsearch.table():
            slot = tuple(step.params.get("slot") or (0, 0))
            shown = craftsearch.layout(craftsearch.query(recipe_name), self._unlocked_recipes())
            clicked = shown.get(slot)
            if clicked is None:
                return f"recipe search for {recipe_name!r} showed no result at slot {slot}"
            if clicked != recipe_name:
                # One click is one craft of whatever was clicked.
                per = self.gd.recipes[recipe_name].result_amount(item) or 1
                count = int(math.ceil(count / per))
                recipe_name, item = clicked, self.gd.recipes[clicked].results[0].name
                count *= self.gd.recipes[recipe_name].result_amount(item) or 1
        recipe = self.gd.recipes[recipe_name]
        per_craft = recipe.result_amount(item)
        if per_craft <= 0:
            raise BackendError(f"recipe {recipe_name!r} does not produce {item!r}")
        crafts = int(math.ceil(count / per_craft))
        missing = self._hand_craft(recipe_name, crafts)
        if missing is not None:
            return f"short of {missing}"
        self.check_triggers()
        return f"crafted {crafts}x {recipe_name}"

    def _hand_craft(self, recipe_name: str, crafts: int, depth: int = 0) -> str | None:
        """Hand-craft `crafts` of a recipe, making missing intermediates first.

        This is what the game's own crafting GUI does: clicking a recipe queues
        the sub-recipes the player is short of, as long as the base materials
        are there. Modelling it matters - without it a mission has to predict
        every intermediate exactly, and a static prediction cannot track a
        shared factory.

        Returns None on success, or the name of the item it could not make.
        """
        recipe = self.gd.recipes[recipe_name]
        if depth > HAND_CRAFT_DEPTH:
            return f"{recipe_name} (intermediate chain too deep)"
        for ing in recipe.ingredients:
            need = int(math.ceil(ing.amount * crafts))
            have = self.inventory.get(ing.name, 0)
            if have >= need:
                continue
            short = need - have
            sub = self.gd.recipes.get(ing.name)
            if (
                sub is None
                or not self.gd.hand_craftable(ing.name)
                or ing.name not in self._unlocked_recipes()
            ):
                return f"{ing.name}: {have} < {need}"
            per = sub.result_amount(ing.name) or 1
            failed = self._hand_craft(ing.name, int(math.ceil(short / per)), depth + 1)
            if failed is not None:
                return failed
        for ing in recipe.ingredients:
            self._spend(ing.name, int(math.ceil(ing.amount * crafts)))
        for res in recipe.results:
            got = int(res.amount * crafts)
            self.inventory[res.name] = self.inventory.get(res.name, 0) + got
            self.production[res.name] = self.production.get(res.name, 0.0) + got
        seconds = crafts * recipe.energy / CHARACTER_CRAFTING_SPEED
        if self.calibration is not None:
            seconds *= self.calibration.craft_factor
        self.hand_craft_seconds += seconds
        self.advance(seconds)
        return None

    def do_mine_resource(self, step: Step) -> str:
        name, count = step.params["resource"], int(step.params["count"])
        # Ore under a building cannot be hand mined: the cursor selects the
        # building, and holding the button there picks the building up.
        built = self.occupied()
        if "x" in step.params:
            tile = (int(math.floor(step.params["x"])), int(math.floor(step.params["y"])))
            if tile in built:
                return f"{name} at {tile} is under {built[tile].name}"
            if self.map.resource_at(tile) != name:
                tile = self.map.nearest(name, self.x, self.y, exclude=built)
        else:
            tile = self.map.nearest(name, self.x, self.y, exclude=built)
        if tile is None:
            raise BackendError(f"no {name} on this map")
        reach = self.gd.character.resource_reach_distance + 1.0
        if math.hypot(tile[0] + 0.5 - self.x, tile[1] + 0.5 - self.y) > reach:
            return f"{name} at {tile} is out of reach from ({self.x:.1f}, {self.y:.1f})"
        minable = self.gd.minables[name]
        per = minable.amount(name) or 1
        cycles = math.ceil(count / per)
        if not minable.infinite and self.map.amounts:
            # Hand mining spends the tile too, moving on to the next nearest
            # one within reach as each runs out.
            spent = self.map.take(tile, cycles)
            while spent < cycles:
                nxt = self.map.nearest(name, self.x, self.y, exclude=built)
                if nxt is None or math.hypot(nxt[0] + 0.5 - self.x, nxt[1] + 0.5 - self.y) > reach:
                    break
                spent += self.map.take(nxt, cycles - spent)
            cycles = spent  # at least 1: an exhausted tile is no longer on the map
        for res in minable.results:
            got = int(cycles * res.amount)
            self.inventory[res.name] = self.inventory.get(res.name, 0) + got
            self.production[res.name] = self.production.get(res.name, 0.0) + got
        self.mined.add(name)
        factor = self.calibration.mine_factor if self.calibration else 1.0
        self.advance(factor * cycles * minable.mining_time / self.gd.character.mining_speed)
        return f"mined {cycles * per}x {name}"

    def do_mine(self, step: Step) -> str:
        """Mine a built entity (or a tree/rock) at a position back into the hand."""
        x, y = float(step.params["x"]), float(step.params["y"])
        ent = self.entity_at(x, y, tol=float(step.params.get("tol", 0.6)))
        if ent is not None:
            info = self.gd.entities.get(ent.name)
            item = info.item if info else ent.name
            self.entities.remove(ent)
            self.inventory[item] = self.inventory.get(item, 0) + 1
            for pool in (ent.inputs, ent.outputs, ent.fuel):
                for name, amount in pool.items():
                    if not self.gd.is_fluid(name):
                        self.inventory[name] = self.inventory.get(name, 0) + int(amount)
            self.advance((info.mining_time or 0.5) if info is not None else 0.5)
            return f"mined {ent.name} at ({x}, {y})"
        if "tx" in step.params:
            # The aim is off the trunk (another tree's box covers it): the
            # game mines what is selected under the cursor, or nothing.
            target = (float(step.params["tx"]), float(step.params["ty"]))
            tile = (int(math.floor(target[0])), int(math.floor(target[1])))
            if self.map.selected((x, y)) != tile:
                return f"nothing to mine at ({x}, {y}): another tree is selected there"
        else:
            tile = (int(math.floor(x)), int(math.floor(y)))
            box = self.map.boxes.get(tile)
            if box is not None and not (box[2] <= x <= box[4] and box[3] <= y <= box[5]):
                # The cursor is beside the tree, not on it (live m5-0397).
                return f"nothing to mine at ({x}, {y})"
            tol = float(step.params.get("tol", 0.6))
            if box is not None and math.hypot(box[0] - x, box[1] - y) > tol:
                # The live action looks for its target within tol of the aim
                # when the step names no trunk (live m5-0847-clear).
                return f"nothing to mine at ({x}, {y}): the tree stands further off than {tol}"
            front = self.map.selected((x, y))
            if front is not None and front != tile:
                # Another tree's box is drawn over this one here (live m5-0724).
                return f"nothing to mine at ({x}, {y}): {front} is selected there"
        natural = self.map.trees.pop(tile, None) or self.map.rocks.pop(tile, None)
        if natural is None:
            return f"nothing to mine at ({x}, {y})"
        minable = self.gd.minables[natural]
        self.mined.add(natural)
        for res in minable.results:
            self.inventory[res.name] = self.inventory.get(res.name, 0) + int(res.amount)
            self.production[res.name] = self.production.get(res.name, 0.0) + int(res.amount)
        self.advance(minable.mining_time / self.gd.character.mining_speed)
        return f"mined {natural} at {tile}"

    def do_place(self, step: Step) -> str:
        name = step.params["entity"]
        x, y = float(step.params["x"]), float(step.params["y"])
        direction = int(step.params.get("direction", 0))
        info = self.gd.entities.get(name)
        item = info.item if info else name
        if self.inventory.get(item, 0) < 1:
            return f"no {item} in the inventory"
        if math.hypot(x - self.x, y - self.y) > self.gd.character.build_distance + 1.5:
            return f"({x}, {y}) is out of build range from ({self.x:.1f}, {self.y:.1f})"
        tiles = footprint(self.gd, name, x, y, direction)
        taken = self.occupied()
        for tile in tiles:
            if tile in taken:
                return f"{taken[tile].name} already occupies {tile}"
            if tile in self.map.water:
                return f"{tile} is water"
            for t in self.map.covering(tile):
                return f"{tile} is blocked by a {self.map.natural(t)} at {self.map.position(t)}"
        if name in self.gd.drills and self.gd.drills[name]["resource_categories"]:
            cats = self.gd.drills[name]["resource_categories"]
            found = None
            # What the drill can reach decides, as in the game: a pumpjack
            # needs the well under its centre, not just under its body.
            for tile in mining_area(name, x, y, self.gd):
                res = self.map.resource_at(tile)
                if res and self.gd.minables[res].category in cats:
                    found = res
                    break
            if found is None:
                # The 2.0 rule that ate a placement live: drills refuse to go
                # down off their resource, consuming nothing.
                return f"{name} cannot be placed off a {'/'.join(cats)} resource"
        if name in self.gd.offshore_pumps and not offshore_pump_can_build(
            self.map.water, tiles[0], direction
        ):
            # The game's answer live was "Cannot build on Sand": touching
            # water is not enough, the pump has to face a 3x2 block of it.
            dry = [
                t for t in offshore_pump_water_tiles(tiles[0], direction) if t not in self.map.water
            ]
            return (
                f"{name} facing {FACING_NAME.get(direction, direction)} on {tiles[0]} needs "
                f"the 3x2 tiles in front of it to be water; not water: {dry}"
            )
        self._spend(item, 1)
        ent = SimEntity(
            name=name,
            x=x,
            y=y,
            direction=direction,
            connected=bool(step.params.get("connected", False)),
            belted=bool(step.params.get("belted", False)),
            kind=step.params.get("type"),
        )
        if step.params.get("recipe"):
            ent.recipe = step.params["recipe"]
        if step.params.get("filters") is not None:
            slots = self.container_slots(name)
            filters = tuple(step.params["filters"])
            if len(filters) > slots:
                return f"{name} has {slots} slots, not {len(filters)} filters"
            ent.filters = filters
        self.entities.append(ent)
        self.built.add(name)
        self.advance(0.2)
        return f"placed {name} at ({x}, {y}) facing {direction}"

    def do_rotate(self, step: Step) -> str:
        x, y = float(step.params["x"]), float(step.params["y"])
        ent = self.entity_at(x, y)
        if ent is None:
            return f"nothing at ({x}, {y}) to rotate"
        steps = int(step.params.get("steps", 1))
        ent.direction = (ent.direction + 4 * steps) % 16
        self.advance(0.2)
        return f"{ent.name} now faces {ent.direction}"

    def do_insert(self, step: Step) -> str:
        x, y = float(step.params["x"]), float(step.params["y"])
        item = step.params["item"]
        ent = self.entity_at(x, y, tol=float(step.params.get("tol", 0.6)))
        if ent is None:
            return f"nothing at ({x}, {y}) to insert into"
        have = self.inventory.get(item, 0)
        count = int(step.params.get("count") or have)
        if step.params.get("fill_to") is not None:
            # Top up to a level (actions.do_insert): only what is missing.
            held = int(ent.fuel.get(item, 0.0) + ent.inputs.get(item, 0.0))
            missing = int(step.params["fill_to"]) - held
            if missing <= 0:
                self.advance(0.3)
                return f"{ent.name} already holds {item}={held}"
            count = min(count, missing) if step.params.get("count") else missing
        if have < 1:
            return f"no {item} in the inventory"
        count = min(count, have)
        if self.hand_fed_assembler(ent):
            # The game's rules for a hand-fed assembler: nothing goes in
            # before it has a recipe, only that recipe's ingredients go in,
            # and each ingredient slot takes one stack.
            if not ent.recipe:
                return f"{ent.name} has no recipe; it accepts nothing"
            ingredients = {i.name for i in self.gd.recipes[ent.recipe].ingredients}
            if item not in ingredients:
                return f"{item} is not an ingredient of {ent.recipe}"
            room = self.stack_size(item) - int(ent.inputs.get(item, 0.0))
            if room <= 0:
                return f"{ent.name}'s {item} slot is full"
            count = min(count, room)
        fuel = not (ent.connected and self.is_container(ent.name)) and (
            self.gd.fuel_value(item) > 0 and self._burns(ent, item)
        )
        if fuel:
            # The game moves what fits the fuel slot and leaves the rest in
            # the hand; the step's item_delta then sees the shortfall.
            room = self.fuel_room(ent, item)
            if room <= 0:
                self.advance(0.3)
                return f"{ent.name}'s fuel slot is full ({item} not inserted)"
            count = min(count, room)
        self._spend(item, count)
        if ent.connected and self.is_container(ent.name):
            self.bus[item] = self.bus.get(item, 0.0) + count
        elif fuel:
            ent.fuel[item] = ent.fuel.get(item, 0.0) + count
        else:
            ent.inputs[item] = ent.inputs.get(item, 0.0) + count
            self._maybe_set_furnace_recipe(ent, item)
        self.advance(0.3)
        return f"inserted {count}x {item} into {ent.name}"

    def fuel_room(self, ent: SimEntity, item: str) -> int:
        """Items of `item` a burner's fuel slots still take by hand.

        Each slot holds one stack of one item. The item burning now is out of
        the slot in the game; here it is the fractional part of the count.
        """
        slots = FUEL_SLOTS
        room = 0
        for other, held in ent.fuel.items():
            n = int(held)
            if n <= 0:
                continue
            slots -= 1
            if other == item:
                room += self.stack_size(item) - n
        return max(0, room + max(0, slots) * self.stack_size(item))

    def _burns(self, ent: SimEntity, item: str) -> bool:
        """True when this entity burns that fuel category (boiler, burner machine)."""
        category = self.gd.fuel_category(item)
        if category is None:
            return False
        boiler = self.gd.boilers.get(ent.name)
        if boiler is not None:
            return category in boiler["fuel_categories"]
        drill = self.gd.drills.get(ent.name)
        if drill is not None:
            return category in drill["fuel_categories"]
        info = self.gd.entities.get(ent.name)
        if info is not None and info.energy == "burner":
            return category in info.fuel_categories or not info.fuel_categories
        machine = self.gd.machines.get(ent.name)
        return bool(machine and machine.energy == "burner" and category in machine.fuel_categories)

    def do_take(self, step: Step) -> str:
        x, y = float(step.params["x"]), float(step.params["y"])
        item = step.params["item"]
        ent = self.entity_at(x, y, tol=float(step.params.get("tol", 0.6)))
        if ent is None:
            return f"nothing at ({x}, {y}) to take from"
        if ent.connected and self.is_container(ent.name):
            if ent.filters is not None and item not in ent.filters:
                return f"{ent.name} is filtered to {list(ent.filters)}, not {item}"
            pool = self.bus
        else:
            pool = ent.outputs if item in ent.outputs else ent.inputs
        have = pool.get(item, 0.0)
        count = min(int(step.params.get("count") or have), int(have))
        if count < 1:
            return f"{ent.name} holds no {item}"
        pool[item] = have - count
        if pool[item] <= 1e-9:
            pool.pop(item)
        self.inventory[item] = self.inventory.get(item, 0) + count
        self.advance(0.3)
        return f"took {count}x {item} from {ent.name}"

    def do_set_recipe(self, step: Step) -> str:
        x, y = float(step.params["x"]), float(step.params["y"])
        recipe = step.params["recipe"]
        ent = self.entity_at(x, y, tol=float(step.params.get("tol", 0.6)))
        if ent is None:
            return f"nothing at ({x}, {y}) to configure"
        spec = self._machine(ent.name)
        if spec is None:
            return f"{ent.name} has no recipe to set"
        if recipe not in self.gd.recipes:
            raise BackendError(f"unknown recipe {recipe!r}")
        if self.gd.recipes[recipe].category not in spec[0]:
            return f"{ent.name} cannot craft {recipe!r}"
        if recipe not in self._unlocked_recipes():
            return f"{recipe!r} is not unlocked yet"
        if recipe in craftsearch.table() and ent.name in self.gd.machines:
            # The game sets what sits at the clicked picker result, not what
            # the step names (live m5-1551: "inserter", first result -> the
            # burner inserter). The picker lists what the machine can craft.
            slot = tuple(step.params.get("slot") or (0, 0))
            shown = craftsearch.layout(
                craftsearch.query(recipe),
                craftsearch.picker_unlocked(
                    self._unlocked_recipes(),
                    spec[0],
                    lambda r: self.gd.recipes[r].category if r in self.gd.recipes else None,
                ),
            )
            clicked = shown.get(slot)
            if clicked is None:
                return f"recipe picker for {recipe!r} showed no result at slot {slot}"
            recipe = clicked
        if ent.recipe != recipe and not ent.connected:
            # Changing a machine's recipe hands its ingredients and products
            # back to the player (this model only consumes ingredients when a
            # craft completes, so a half-done craft's are still in `inputs`).
            for pool in (ent.inputs, ent.outputs):
                for name, amount in pool.items():
                    if not self.gd.is_fluid(name) and int(amount) > 0:
                        self.inventory[name] = self.inventory.get(name, 0) + int(amount)
                pool.clear()
            ent.progress = 0.0
        ent.recipe = recipe
        limit = step.params.get("limit")
        if limit is not None:
            # Only the recipe's own products can be limited; anything else is
            # a compiler bug worth failing loudly on.
            products = {res.name for res in self.gd.recipes[recipe].results}
            if not set(limit) <= products:
                extra = sorted(set(limit) - products)
                raise BackendError(f"limit on {extra}: not made by {recipe}")
            ent.limits = {k: float(v) for k, v in limit.items()}
        self.advance(0.4)
        return f"{ent.name} set to {recipe}"

    def do_research(self, step: Step) -> str:
        tech = step.params["tech"]
        if tech not in self.gd.techs:
            raise BackendError(f"unknown technology {tech!r}")
        if tech in self.researched:
            return f"{tech} already researched"
        # The 2.0 research queue takes a technology whose prerequisites are
        # queued ahead of it; only a prerequisite nobody asked for is missing.
        missing = [
            p
            for p in self.gd.techs[tech].prerequisites
            if p not in self.researched and p not in self.research_queue
        ]
        if missing:
            return f"{tech} is missing prerequisites {missing}"
        if tech not in self.research_queue:
            if not self.research_queue:
                # Progress belongs to the head of the queue: queuing behind a
                # running technology must not reset it (it did, which only a
                # run that never queues two at once could get away with).
                self.research_units = 0.0
            self.research_queue.append(tech)
        spec = self.gd.techs[tech]
        if spec.trigger:
            # Trigger techs cannot be queued in a lab at all: the game grants
            # them when the player does the thing.
            self.research_queue.remove(tech)
            self.check_triggers()
            if tech in self.researched:
                return f"{tech} granted by its trigger"
            want = spec.trigger
            what = want.get("item") or want.get("entity")
            return f"{tech} needs its trigger: {want['type']} {what} x{want.get('count', 1)}"
        self.advance(0.4)
        return f"queued research {tech}"

    def do_stamp(self, step: Step) -> str:
        """Stamp a blueprint string as ghosts at an anchor (the M4 pipeline)."""
        from factorio_bot.blueprint import decode

        if "construction-robotics" not in self.researched:
            # Measured live (live/STATE.md R4): every blueprint shortcut,
            # including "Import string", is locked until that technology.
            return "blueprint import is locked until construction-robotics"
        bp = decode(step.params["blueprint"])["blueprint"]
        ax, ay = float(step.params["x"]), float(step.params["y"])
        connected = bool(step.params.get("connected", True))
        made = 0
        for entity in bp.get("entities", []):
            name = entity["name"]
            x = ax + float(entity["position"]["x"])
            y = ay + float(entity["position"]["y"])
            ent = SimEntity(
                name=name,
                x=x,
                y=y,
                direction=int(entity.get("direction", 0)),
                recipe=entity.get("recipe"),
                connected=connected,
                ghost=True,
            )
            self.entities.append(ent)
            made += 1
        self.advance(0.4)
        return f"stamped {made} ghosts at ({ax}, {ay})"

    def do_launch(self, step: Step) -> str:
        """Launch the rocket: 50 parts plus cargo in the silo."""
        x, y = float(step.params["x"]), float(step.params["y"])
        ent = self.entity_at(x, y, tol=float(step.params.get("tol", 4.5)))
        if ent is None or ent.name not in self.gd.silos:
            return f"no rocket silo at ({x}, {y})"
        required = self.gd.silos[ent.name]["rocket_parts_required"]
        if ent.rocket_parts < required:
            return f"rocket has {ent.rocket_parts}/{required} parts"
        cargo = step.params.get("cargo")
        if cargo:
            if ent.inputs.get(cargo, 0) < 1 and self.inventory.get(cargo, 0) < 1:
                return f"no {cargo} to launch"
            if ent.inputs.get(cargo, 0) >= 1:
                ent.inputs[cargo] -= 1
            else:
                self._spend(cargo, 1)
        ent.rocket_parts = 0
        self.rockets_launched += 1
        self.events.append(f"rocket launched at t={self.time:.0f}s")
        self.advance(1.0)
        return f"rocket launched (total {self.rockets_launched})"

    def do_checkpoint(self, step: Step) -> str:
        return f"checkpoint {step.params['name']} at t={self.time:.0f}s"
