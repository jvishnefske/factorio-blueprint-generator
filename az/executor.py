"""Replay macro actions in the real SimWorld, through the compiler's own emitters.

The macro-world (az/macro.py) is a fast surrogate; this module is the judge. A
list of macro action ids is turned into the compiler's verified mission steps
(walk, mine_resource, craft, place, insert, take, research - each with its own
read-back), and every step is run by :class:`live.engine.Engine` on a fresh
:class:`live.simworld.SimWorld` of the real seed-424242 map. A plan counts only
if every step verifies and both M3 technologies finish; its time is the game
time SimWorld stamps on the second technology (``research_done_at``).
"""

from __future__ import annotations

from dataclasses import dataclass, field

from az import macro, sites
from az import world as world_mod
from factorio_bot import gamedata
from live import compiler as co
from live import mission as m
from live.engine import VERIFIED, Engine
from live.simworld import SimWorld

FUEL = "coal"
PACK = "automation-science-pack"


class ReplayError(RuntimeError):
    """A macro action did not verify in SimWorld."""


@dataclass
class Trace:
    """What one replayed action did: game time before/after and what the hands held."""

    label: str
    t0: float
    t1: float
    inventory: dict[str, int] = field(default_factory=dict)
    steps: int = 0


@dataclass
class Replay:
    ok: bool
    goal_time: float | None
    error: str | None
    traces: list[Trace]
    final_time: float


def _noop(*_args) -> None:
    return None


class Executor:
    """One SimWorld run; call :meth:`run_action` per macro action (or :meth:`run`)."""

    def __init__(
        self,
        plan: sites.SitePlan,
        start: dict[str, int] | None = None,
        calibration=None,
        *,
        world=None,
        engine: Engine | None = None,
    ):
        """SimWorld by default; pass `world` and `engine` to drive another backend (the real
        game, az/real/world.py): `world` needs the attributes this class reads (``time``,
        ``inventory``, ``researched``, ``research_done_at``, ``entity_at``, ``advance``)."""
        self.plan = plan
        start = dict(start or world_mod.START)
        self.gd = gamedata.load()
        if world is None:
            self.world = SimWorld(
                gd=self.gd,
                sim_map=self._map(),
                inventory=dict(start),
                log=_noop,
                calibration=calibration,
            )
        else:
            self.world = world
        # The compiler reads the map the sites were planned on. It read the seed-424242
        # fixture whatever the plan's seed was: on every other seed the first `clear` aimed
        # at a tree of that map ("nothing to mine at (58.5, 79.5)", seed 2688415).
        self.comp = co.Compiler(
            terrain=self._map(),
            gd=self.gd,
            config=co.Config(start_inventory=dict(start)),
        )
        self.comp.sites.reserve_tiles(plan.reserved)
        self.engine = engine or Engine(
            self.world,
            log=_noop,
            clock=lambda: self.world.time,
            sleep=self.world.advance,
        )
        self.cursor = 0
        self.pairs: list[dict] = []
        self.smelters: list[dict] = []
        self.labs: list[tuple[float, float]] = []
        self.boiler: tuple[float, float] | None = None
        self.traces: list[Trace] = []

    # -- plumbing ------------------------------------------------------------

    def _map(self):
        """A fresh copy of the plan's own map (the fixture map for a plan that names none)."""
        if self.plan.terrain is None:
            return world_mod.real_map(True)
        return sites.copy_map(self.plan.terrain)

    def flush(self) -> int:
        """Run the steps the compiler emitted since the last call."""
        new = self.comp.steps[self.cursor :]
        self.cursor = len(self.comp.steps)
        for step in new:
            res = self.engine.run_step(step)
            if res.status != VERIFIED:
                raise ReplayError(f"{step.describe()}: {res.status} ({res.detail})")
        return len(new)

    def goal_time(self) -> float | None:
        done = [self.world.research_done_at.get(t) for t in macro.GOAL]
        return None if None in done else max(done)

    @property
    def goal_reached(self) -> bool:
        return all(t in self.world.researched for t in macro.GOAL)

    def _inv(self, item: str) -> int:
        return int(self.world.inventory.get(item, 0))

    def _insert(self, pos, item: str, count: int, product: str | None = None) -> None:
        if count > 0:
            self.comp.insert(pos, item, count, product=product)

    # -- the actions ---------------------------------------------------------

    def run_action(self, a: macro.Action) -> Trace:
        if self.goal_reached:
            raise ReplayError("goal already reached")
        t0 = self.world.time
        getattr(self, f"_do_{a.kind}")(a)
        n = self.flush() if a.kind != "wait" else 0
        tr = Trace(a.label(), t0, self.world.time, dict(self.world.inventory), n)
        self.traces.append(tr)
        return tr

    def _do_mine(self, a: macro.Action) -> None:
        tile = self.plan.mine_tile[a.a]
        cx, cy = tile[0] + 0.5, tile[1] + 0.5
        self.comp.walk_to(cx, cy, reach=2.2, tol=1.5, stand_off=1.6)
        self.comp.emit(
            "mine_resource",
            {"resource": a.a, "count": a.b, "x": cx, "y": cy},
            [m.item_delta(a.a, at_least=a.b)],
            timeout=max(120.0, a.b * 6.0),
        )

    def _do_craft(self, a: macro.Action) -> None:
        self.comp.emit(
            "craft",
            {"item": a.a, "count": a.b},
            [m.item_delta(a.a, at_least=a.b)],
            timeout=600.0,
        )

    def _place_pair(self, kind: str) -> None:
        idx = sum(1 for p in self.pairs if p["kind"] == kind)
        table = self.plan.iron_pairs if kind == "iron" else self.plan.copper_pairs
        dtile, ftile = table[idx]
        dw, dh = self.gd.entity_size("burner-mining-drill")
        self.comp.clear_block(dtile[0], dtile[1], dw, dh)
        drill = self.comp.place("burner-mining-drill", dtile)
        self.comp.clear_block(ftile[0], ftile[1], 2, 2)
        furnace = self.comp.place("stone-furnace", ftile, tag="smelter")
        self.pairs.append({"kind": kind, "drill": drill, "furnace": furnace})

    def _do_build_pair(self, a: macro.Action) -> None:
        self._place_pair(a.a)

    def _do_build_smelter(self, a: macro.Action) -> None:
        tile = self.plan.smelters[len(self.smelters)]
        self.comp.clear_block(tile[0], tile[1], 2, 2)
        pos = self.comp.place("stone-furnace", tile, tag="smelter")
        self.smelters.append({"kind": a.a, "pos": pos})

    def _do_build_power(self, a: macro.Action) -> None:
        plant = self.plan.plant
        self.comp.emit(
            "craft", {"item": "pipe", "count": 1}, [m.item_delta("pipe", at_least=1)], timeout=60.0
        )
        x0, y0, w, h = plant["bbox"]
        self.comp.clear_block(x0, y0, w, h)
        self.comp.place("offshore-pump", plant["pump"], direction=plant["pump_dir"], tag="power")
        self.comp.place("pipe", plant["pipe"], tag="power")
        self.boiler = self.comp.place(
            "boiler", plant["boiler"], direction=plant["boiler_dir"], tag="power"
        )
        self.comp.place("steam-engine", plant["engine"], direction=plant["engine_dir"], tag="power")

    def _do_build_lab(self, a: macro.Action) -> None:
        first = not self.labs
        tile = self.plan.lab_tiles[len(self.labs)]
        self.labs.append(self.comp.place("lab", tile, tag="lab"))
        if first:
            for pole in self.plan.plant["poles"]:
                self.comp.place("small-electric-pole", pole, tag="pole")

    def _do_fuel_pairs(self, a: macro.Action) -> None:
        for p in self.pairs:
            if p["kind"] == a.a:
                self._insert(p["drill"], FUEL, a.b)
                self._insert(p["furnace"], FUEL, a.b)

    def _do_fuel_boiler(self, a: macro.Action) -> None:
        self._insert(self.boiler, FUEL, a.b)

    def _do_load(self, a: macro.Action) -> None:
        mine = [s for s in self.smelters if s["kind"] == a.a]
        base, rem = divmod(a.b, len(mine))
        plate = macro.PLATE_OF[a.a]
        for j, s in enumerate(mine):
            ore_each = base + (1 if j < rem else 0)
            self._insert(s["pos"], FUEL, macro._load_coal(ore_each))
            self._insert(s["pos"], f"{a.a}-ore", ore_each, product=plate)

    def _take_from(self, pos, plate: str) -> None:
        ent = self.world.entity_at(*pos)
        count = int(ent.outputs.get(plate, 0.0)) if ent else 0
        if count >= 1:
            self.comp.take(pos, plate, count)

    def _do_take(self, a: macro.Action) -> None:
        src, kind = a.a.split(":")
        plate = macro.PLATE_OF[kind]
        if src == "pair":
            for p in self.pairs:
                if p["kind"] == kind:
                    self._take_from(p["furnace"], plate)
        else:
            for s in self.smelters:
                if s["kind"] == kind:
                    self._take_from(s["pos"], plate)

    def _do_insert_packs(self, a: macro.Action) -> None:
        total = self._inv(PACK)
        base, rem = divmod(total, len(self.labs))
        for i, pos in enumerate(self.labs):
            self._insert(pos, PACK, base + (1 if i < rem else 0))

    def _do_queue(self, a: macro.Action) -> None:
        self.comp.emit("research", {"tech": a.a}, [m.researching(a.a)], tag="research")

    def _do_wait(self, a: macro.Action) -> None:
        left = float(a.b)
        while left > 1e-9 and not self.goal_reached:
            chunk = min(1.0, left)
            self.world.advance(chunk)
            left -= chunk

    # -- whole plans -----------------------------------------------------------

    def run(self, actions: list[int]) -> Replay:
        error = None
        try:
            for act in actions:
                if self.goal_reached:
                    break
                self.run_action(macro.ACTIONS[act])
        except ReplayError as exc:
            error = str(exc)
        goal = self.goal_time()
        return Replay(
            ok=error is None and goal is not None,
            goal_time=goal,
            error=error if error else (None if goal is not None else "goal not reached"),
            traces=self.traces,
            final_time=self.world.time,
        )


def replay(plan: sites.SitePlan, actions: list[int], start: dict[str, int] | None = None) -> Replay:
    """Replay `actions` on a fresh SimWorld."""
    return Executor(plan, start).run(actions)
