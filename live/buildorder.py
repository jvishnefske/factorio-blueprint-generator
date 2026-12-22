"""The LP build-order front-end: plan the run with the MILP, compile it in that order.

``speedrun.py --planner lp`` compiles M1-M3 exactly as the default compiler
does (the hand bootstrap has no choices worth a solver), then hands the rest
of the run to factorio_bot.buildplan:

1. **Catalogue.** The compiler's own modules become MILP actions, measured
   rather than guessed: a science cell, a smelting column, a pair of drills on
   one ore patch, a steam engine, a lab are built once by a scratch compiler
   at the goal tech state to read their entities, item cost (down to plates),
   hand-craft seconds, electric draw and rates. The one-off blocks the run
   needs (oil and chemistry, the mall and its roboport, the blueprint demo,
   the rocket modules, the silo) come from a reference compile of the default
   compiler. Ore patches come from the map, with their finite ore and an
   approximate drill-slot count; distances are octile from the base.
2. **Plan.** buildplan.solve picks how many of each to build in which period,
   the research order and the lab count, minimising the weighted milestone
   times (the rocket weighs most).
3. **Compile.** The plan's ordered list is executed through the very same
   compiler primitives (build_module, mining, power_module, research) and the
   same milestone checkpoints, so every step is verified by the same engine.
   Research is *queued* when the plan says so and only waited for when a
   build needs it - the default compiler waits out every technology.

Trade-offs, plainly: coal is not in the MILP (power_module sizes the coal
drills off the steam plant, as it does by default); the bootstrap furnaces
are an initial stock, not a production line; walking inside a site is folded
into a per-entity placement cost; the one-off blocks are taken at the size
the default compiler builds them.
"""

from __future__ import annotations

import dataclasses
import math
from collections import deque

from factorio_bot import buildplan as bp
from factorio_bot import solver, techstate
from live import compiler as co
from live import mission as m
from live.simworld import BUS_CAP_STACKS

#: Unit sizes of the scalable actions (per unit built).
SCIENCE_UNIT = {
    "automation-science-pack": 0.1,
    "logistic-science-pack": 0.1,
    "chemical-science-pack": 0.05,
}
SMELT_UNIT = {"iron-plate": 1.0, "copper-plate": 1.0, "steel-plate": 0.25}
DRILLS_PER_UNIT = 2
ENGINES_PER_UNIT = 1
#: Character seconds per entity placed beyond hand crafting: the walk to its
#: standing spot, the placement, a recipe. Measured on the model map's default
#: run (walking seconds over entities placed, M5-M8).
PLACE_SECONDS = 1.5
#: Items outside the MILP's flows: coal is sized off the steam plant by
#: power_module (as by default) and burner fuel comes off the same bus; stone
#: and bricks are hand-gathered for the few things that need them.
UNTRACKED = frozenset({"coal", "stone", "stone-brick", "wood"})
BRICK_SECONDS = 2 * 2.0 + 3.2  # two stone by hand, one smelt
#: Recipes blue science is made of: the oil block's chemistry is solved for it.
BLUE_CHAIN = ("chemical-science-pack", "plastic-bar", "advanced-circuit", "sulfur", "engine-unit")
#: Which science colour each milestone automates, and the chest level its
#: checkpoint waits for (the default compiler's exit tests).
MILESTONE_PACK = {
    "M5": ("automation-science-pack", 20),
    "M6": ("logistic-science-pack", 20),
    "M8": ("chemical-science-pack", 10),
}
#: The order milestones are tagged in (the default compiler's order).
MILESTONES = ["M5", "M6", "M7", "M8", "M4", "M9", "M10"]
#: Base milestone weights for the objective: the rocket is what counts.
GOAL_WEIGHTS = {"M5": 1.0, "M6": 1.0, "M7": 1.0, "M8": 2.0, "M4": 0.5, "M9": 2.0, "M10": 10.0}


# -- the map's ore patches -----------------------------------------------------


def patch_sites(terrain, base: tuple[float, float], min_tiles: int = 9) -> list[bp.Site]:
    """One site per connected ore patch (8-neighbourhood), with its ore and slots."""
    sites: list[bp.Site] = []
    seen: set[tuple[int, int]] = set()
    for tile in sorted(terrain.resources):
        if tile in seen:
            continue
        name = terrain.resources[tile]
        comp = []
        todo = deque([tile])
        seen.add(tile)
        while todo:
            t = todo.popleft()
            comp.append(t)
            for dx in (-1, 0, 1):
                for dy in (-1, 0, 1):
                    nb = (t[0] + dx, t[1] + dy)
                    if nb not in seen and terrain.resources.get(nb) == name:
                        seen.add(nb)
                        todo.append(nb)
        if len(comp) < min_tiles and name != "crude-oil":
            continue
        cx = sum(t[0] for t in comp) / len(comp) + 0.5
        cy = sum(t[1] for t in comp) / len(comp) + 0.5
        # A 3x3 drill needs its whole body on ore; packed with the site book's
        # spacing about one drill fits per dozen tiles. A pumpjack needs one well.
        slots = len(comp) if name == "crude-oil" else max(1, len(comp) // 12)
        sites.append(
            bp.Site(
                name=f"{name}@{int(cx)},{int(cy)}",
                x=cx,
                y=cy,
                resource=name,
                ore=terrain.patch_amount(name, comp),
                slots=slots,
            )
        )
    sites.sort(key=lambda s: (s.resource, math.hypot(s.x - base[0], s.y - base[1]), s.name))
    return sites


# -- the catalogue ---------------------------------------------------------------


def unlocking_techs(gd, recipes) -> frozenset[str]:
    """The technologies that unlock these recipes (none for enabled ones)."""
    out: set[str] = set()
    by_recipe: dict[str, str] = {}
    for name, tech in gd.techs.items():
        for unlock in tech.unlocks:
            by_recipe.setdefault(unlock, name)
    for recipe in recipes:
        if recipe in gd.recipes and not gd.recipes[recipe].enabled and recipe in by_recipe:
            out.add(by_recipe[recipe])
    return frozenset(out)


class Catalogue:
    """Measures the actions from the compiler's own modules."""

    def __init__(self, compiler: co.Compiler, plan, reference: co.Compiler):
        self.c = compiler
        self.gd = compiler.gd
        self.plan = plan
        self.ref = reference
        # logistics is researched at the head of M5 (the layout kit needs it).
        goal = set(compiler.researched) | {s.tech for s in plan.order} | {"logistics"}
        self.base_techs = set(compiler.researched) | {"logistics"}
        self.scratch = co.Compiler(terrain=compiler.terrain, gd=compiler.gd, config=compiler.cfg)
        self.scratch.researched = set(self.base_techs)
        self.goal_tech = techstate.TechState(gd=self.gd, researched=frozenset(goal))
        self.charged: set[str] = set()  # intermediates whose bus buffer is costed

    def at_techs(self, techs) -> None:
        """Set the scratch compiler to the tech state a module is built at:
        what is in now plus the prerequisite closure of `techs` - so a red
        cell is costed with the machines it will really get, not the goal's."""
        closure = set(self.base_techs)
        todo = list(techs)
        while todo:
            t = todo.pop()
            if t in closure:
                continue
            closure.add(t)
            todo.extend(self.gd.techs[t].prerequisites)
        self.scratch.researched = closure

    # cost of a list of items, in base materials, plus the hands' seconds
    def item_cost(self, items: dict[str, int]) -> tuple[dict[str, float], float]:
        """Plates (and machine-only items) a list of items costs, and hand seconds.

        Hand-gathered raws (wood, stone, coal) are not in the MILP's flows:
        they cost the character their mining time instead.
        """
        plan = co.handcraft(self.gd, self.goal_tech, dict(items), stock={})
        cost: dict[str, float] = {}
        seconds = sum(self.gd.recipes[r].energy * t for r, t in plan.crafts)
        for k, v in {**plan.smelt, **plan.missing}.items():
            if k in UNTRACKED:
                # A brick is two hand-mined stone through a hand-fed furnace.
                seconds += v * BRICK_SECONDS
                continue
            cost[k] = cost.get(k, 0.0) + v
        for raw, count in plan.mine.items():
            minable = self.gd.minables.get(raw)
            per = minable.mining_time if minable is not None else 1.0
            seconds += count * per / self.gd.character.mining_speed
        return cost, seconds

    def module_action(self, name: str, site: str, mod: co.Module, kind: str, **kw) -> bp.Action:
        items = self.scratch.module_items(mod)
        cost, seconds = self.item_cost(items)
        recipes = {e.recipe for e in mod.entities if e.recipe} | set(items)
        rates = {
            k: -v for k, v in mod.inputs.items() if not self.gd.is_fluid(k) and k not in UNTRACKED
        }
        for k, v in mod.outputs.items():
            rates[k] = rates.get(k, 0.0) + v
        return bp.Action(
            name=name,
            site=site,
            cost=cost,
            labour=seconds + PLACE_SECONDS * len(mod.entities),
            rates=rates,
            power=self.scratch.module_watts(mod),
            techs=unlocking_techs(self.gd, recipes) - self.base_techs,
            kind=kind,
            **kw,
        )

    def unit_rate(self, pack: str, inputs) -> float:
        """One final-stage machine's output: a cell sized so that what it can
        draw is what the plan thinks it draws (a 0.1/s green cell is 1.2
        machines, built as 2, and runs at 0.167/s - measured, it starved iron)."""
        tstate = techstate.TechState(gd=self.gd, researched=frozenset(self.scratch.researched))
        plan = solver.solve(self.gd, tstate, pack, SCIENCE_UNIT[pack], inputs=inputs)
        final = next(st for st in plan.stages if pack in st.outputs)
        return final.outputs[pack] / max(1e-9, final.machines_exact)

    def buffers(self, mod: co.Module, finals) -> dict[str, float]:
        """Plates locked in the bus buffers of a module's intermediates.

        Every machine hands its product to the shared pool, which holds ten
        stacks of each kind before it backs up, so a new module's gear, circuit
        and cable machines fill those first: thousands of plates, once.
        """
        cost: dict[str, float] = {}
        for ent in mod.entities:
            if not ent.recipe:
                continue
            for res in self.gd.recipes[ent.recipe].results:
                item = res.name
                if item in finals or item in self.charged or self.gd.is_fluid(item):
                    continue
                if item in co.PLATES or item in UNTRACKED:
                    continue
                # The bus is one pool: an intermediate's buffer fills once,
                # for the first action that makes it (actions are catalogued
                # red, green, blue, then the blocks - the order the tech tree
                # builds them in).
                self.charged.add(item)
                stack = int(self.gd.items.get(item, {}).get("stack_size", 50))
                cap = stack * BUS_CAP_STACKS
                cap = min(cap, mod.output_limits.get(item, cap))
                for k, v in self.raw_plates(item, cap).items():
                    cost[k] = cost.get(k, 0.0) + v
        return cost

    #: Where raw_plates stops: what the MILP tracks (plates, oil products) and
    #: what it leaves to others (raws, fluids).
    RAW_STOPS = frozenset({*co.PLATES, "plastic-bar", "sulfur"})

    def raw_plates(self, item: str, count: float, depth: int = 0) -> dict[str, float]:
        """`count` of an item down to plates, plastic and sulfur, by machine or hand
        (an engine unit in a buffer is iron and steel, whoever makes it)."""
        if item in self.RAW_STOPS:
            return {item: count}
        recipe = self.gd.recipes.get(item)
        if (
            recipe is None
            or depth > 12
            or item in UNTRACKED
            or self.gd.is_fluid(item)
            or self.gd.minables.get(item) is not None
        ):
            return {}
        per = recipe.result_amount(item) or 1
        out: dict[str, float] = {}
        for ing in recipe.ingredients:
            for k, v in self.raw_plates(ing.name, ing.amount * count / per, depth + 1).items():
                out[k] = out.get(k, 0.0) + v
        return out

    def science(self, pack: str) -> bp.Action:
        inputs = frozenset({*co.PLATES, "sulfur", "plastic-bar"})
        tech = unlocking_techs(self.gd, [pack])
        self.at_techs(tech)
        rate = self.unit_rate(pack, inputs)
        mod = self.scratch.module_from_target(f"unit-{pack}", pack, rate, inputs=inputs)
        act = self.module_action(
            f"science:{pack}",
            "science",
            mod,
            "science",
            max_units=24,
            always_on=True,
            params={"pack": pack, "rate": rate},
            once_cost=self.buffers(mod, {pack}),
        )
        return bp.Action(**{**act.__dict__, "techs": act.techs | (tech - self.base_techs)})

    def smelt(self, plate: str) -> bp.Action:
        rate = SMELT_UNIT[plate]
        self.at_techs(unlocking_techs(self.gd, [plate]))
        if plate == "steel-plate":
            mod = self.scratch.module_from_target(
                f"unit-{plate}",
                plate,
                rate,
                inputs=frozenset({"iron-plate"}),
                machine_overrides=self.scratch.smelter_overrides(),
            )
        else:
            mod = self.scratch.plate_module(plate, rate)
        act = self.module_action(
            f"smelt:{plate}",
            "smelting",
            mod,
            "smelt",
            max_units=40,
            always_on=True,
            params={"plate": plate, "rate": rate},
        )
        tech = unlocking_techs(self.gd, [plate]) - self.base_techs
        return bp.Action(**{**act.__dict__, "techs": act.techs | tech})

    def mine(self, site: bp.Site) -> bp.Action:
        drill = "pumpjack" if site.resource == "crude-oil" else "electric-mining-drill"
        minable = self.gd.minables[site.resource]
        per = self.gd.drills[drill]["mining_speed"] / minable.mining_time
        per *= max(1.0, minable.results[0].amount if minable.results else 1.0)
        n = DRILLS_PER_UNIT
        cost, seconds = self.item_cost({self.gd.entities[drill].item: n})
        rate = per * n
        return bp.Action(
            name=f"mine:{site.name}",
            site=site.name,
            cost=cost,
            labour=seconds + PLACE_SECONDS * n,
            rates={site.resource: rate},
            power=self.gd.drills[drill]["energy_usage"] * n,
            techs=unlocking_techs(self.gd, [self.gd.entities[drill].item]) - self.base_techs,
            ore=0.0 if self.gd.minables[site.resource].infinite else rate,
            max_units=max(1, (site.slots or 50) // n),
            kind="mine",
            params={"resource": site.resource, "drills": n, "x": site.x, "y": site.y},
            always_on=False,
        )

    def power(self) -> bp.Action:
        per = self.gd.generator_power("steam-engine")
        items = {"steam-engine": ENGINES_PER_UNIT, "boiler": 1}
        cost, seconds = self.item_cost(items)
        return bp.Action(
            name="power:steam",
            site="power",
            cost=cost,
            labour=seconds + PLACE_SECONDS * 2,
            power=-per * ENGINES_PER_UNIT,
            max_units=60,
            # the M3 engine runs off a hand-fuelled boiler: not the grid's
            initial=max(0, int(self.c.power_capacity // per) - 1),
            kind="power",
            params={"watts": per * ENGINES_PER_UNIT},
        )

    def labs(self) -> bp.Action:
        cost, seconds = self.item_cost({"lab": 1})
        lab = self.gd.labs["lab"]
        return bp.Action(
            name="labs",
            site="science",
            cost=cost,
            labour=seconds + PLACE_SECONDS,
            power=lab["energy_usage"],
            lab_speed=lab["speed"],
            max_units=40,
            # M3's lab is hand-fed: it never takes a pack off the bus, so it is
            # no research capacity for the plan (counting it, a finite-ore plan
            # built no wired lab and its research never ran).
            initial=0,
            kind="labs",
        )

    def block(
        self,
        key: str,
        modules: list[co.Module],
        extra_items: dict | None = None,
        techs: frozenset = frozenset(),
        rates: dict | None = None,
        ref_techs: bool = False,
        draws: bool = False,
        max_units: int = 1,
    ) -> bp.Action:
        """A one-off block. With `draws`, its modules' plate inputs run for good
        (the rocket modules feed the silo for as long as the run lasts)."""
        items: dict[str, int] = dict(extra_items or {})
        recipes: set[str] = set()
        watts = 0.0
        entities = 0
        for mod in modules:
            for k, v in self.scratch.module_items(mod).items():
                items[k] = items.get(k, 0) + v
            recipes |= {e.recipe for e in mod.entities if e.recipe}
            watts += self.scratch.module_watts(mod)
            entities += len(mod.entities)
        cost, seconds = self.item_cost({k: v for k, v in items.items() if not self.machine_only(k)})
        for k, v in items.items():
            if self.machine_only(k):
                cost[k] = cost.get(k, 0.0) + v
        # What the reference compiler had researched when it built the block:
        # its modules were solved at that tech state (the rocket modules' solid
        # fuel needs flammables, which no entity in them names).
        if ref_techs:
            for mod in modules[:1]:
                techs = techs | frozenset(getattr(mod, "researched", frozenset()))
        once: dict[str, float] = {}
        for mod in modules:
            for k, v in self.buffers(mod, set(rates or {})).items():
                once[k] = once.get(k, 0.0) + v
        rates = dict(rates or {})
        if draws:
            for mod in modules:
                for k, v in mod.inputs.items():
                    if not self.gd.is_fluid(k) and k not in UNTRACKED:
                        rates[k] = rates.get(k, 0.0) - v
        return bp.Action(
            always_on=draws,
            name=f"block:{key}",
            site="base",
            cost=cost,
            once_cost=once,
            labour=seconds + PLACE_SECONDS * entities,
            rates=rates,
            power=watts,
            techs=(unlocking_techs(self.gd, recipes | set(items)) | techs) - self.base_techs,
            max_units=max_units,
            kind="block",
            params={"block": key},
        )

    def machine_only(self, item: str) -> bool:
        plan = co.handcraft(self.gd, self.goal_tech, {item: 1}, stock={})
        return bool(plan.missing)


def reference_blocks(ref: co.Compiler) -> dict[str, list[co.Module]]:
    """The default compiler's one-off modules, grouped by the block they belong to."""
    blocks: dict[str, list[co.Module]] = {"oil": [], "mall": [], "m4": [], "rocket": []}
    in_mall = False
    for mod in ref.modules:
        ms = getattr(mod, "milestone", "")
        if ms == "M7":
            blocks["oil"].append(mod)
        elif ms == "M8" and (mod.name == "mall" or in_mall):
            in_mall = True
            blocks["mall"].append(mod)
        elif ms == "M4":
            blocks["m4"].append(mod)
        elif ms == "M9":
            blocks["rocket"].append(mod)
    return blocks


#: The plan's time grid: 40 periods of 30 minutes (20 h) covers a rocket with
#: room to spare; finer periods sharpen the plan but the solve grows fast
#: (measured on the model map: 1800 s x 40 solves in about a minute).
PERIOD = 1800.0
PERIODS = 40
MIP_GAP = 0.005


def build_problem(
    compiler: co.Compiler,
    plan,
    reference: co.Compiler,
    periods: int = PERIODS,
    period: float = PERIOD,
) -> tuple[bp.Problem, Catalogue]:
    """The MILP for the rest of the run, from the compiler's state after M3."""
    cat = Catalogue(compiler, plan, reference)
    gd = compiler.gd
    base = compiler.pos
    patches = patch_sites(compiler.terrain, base)
    sites = [
        bp.Site("base", base[0], base[1]),
        bp.Site("science", base[0] + 10, base[1]),
        bp.Site("smelting", base[0] + 10, base[1] - 30),
        bp.Site("power", *(compiler.boiler or base)),
        *patches,
    ]
    # Iron and copper are the plates everything is made of; stone and coal are
    # hand-gathered or sized by the blocks that need them, crude by the oil block.
    wanted = {"iron-ore", "copper-ore"}
    actions: list[bp.Action] = []
    for site in patches:
        if site.resource in wanted:
            actions.append(cat.mine(site))
    actions += [cat.smelt(p) for p in ("iron-plate", "copper-plate", "steel-plate")]
    actions += [cat.science(p) for p in SCIENCE_UNIT]
    actions += [cat.labs(), cat.power()]
    blocks = reference_blocks(reference)
    # The oil block is the default compiler's, sized for the plan's blue rate:
    # it makes what that many blue cells draw of plastic and sulfur.
    blue = plan.pack_rates.get("chemical-science-pack", 0.2)
    blue_unit = next(x for x in actions if x.name == "science:chemical-science-pack")
    cells = blue / blue_unit.params["rate"]
    oil_out = {i: -blue_unit.rates.get(i, 0.0) * cells for i in ("plastic-bar", "sulfur")}
    # The oil block's chemistry is solved for blue science (as the default M7
    # does), so every recipe of the blue chain must be unlocked when it is built.
    oil_techs = frozenset({"oil-processing"}) | unlocking_techs(gd, [*BLUE_CHAIN, "pumpjack"])
    # A second oil block doubles the plastic: blue science, and so the late
    # research, is plastic-bound with one (the first full planned run was).
    actions.append(cat.block("oil", blocks["oil"], techs=oil_techs, rates=oil_out, max_units=2))
    actions.append(
        cat.block(
            "mall",
            blocks["mall"],
            extra_items={"roboport": 0},
            rates={"rocket-silo": 1 / 3600.0, "roboport": 1 / 900.0},
            ref_techs=True,
        )
    )
    actions.append(
        cat.block("m4", blocks["m4"], extra_items={}, techs=frozenset({"construction-robotics"}))
    )
    parts = gd.silos["rocket-silo"]["rocket_parts_required"]
    actions.append(
        cat.block(
            "rocket",
            blocks["rocket"],
            rates={"rocket-kit": parts / 1800.0},
            ref_techs=True,
            draws=True,
        )
    )
    silo_rate = 1.0 / gd.recipes["rocket-part"].energy
    actions.append(
        bp.Action(
            name="block:silo",
            site="base",
            cost={"rocket-silo": 1.0},
            labour=60.0,
            rates={"rocket-kit": -silo_rate, "rocket-part": silo_rate},
            power=gd.silos["rocket-silo"]["active_energy_usage"],
            techs=frozenset({"rocket-silo"}),
            max_units=1,
            kind="block",
            params={"block": "silo"},
        )
    )
    # The oil block needs pumpjacks on crude: it carries its own (reference).
    techs = []
    for step in plan.order:
        t = gd.techs[step.tech]
        packs = {p: (t.unit_count or 0) * a for p, a in t.unit_ingredients} if t.unit_count else {}
        techs.append(
            bp.Tech(
                name=step.tech,
                prerequisites=frozenset(t.prerequisites),
                packs=packs,
                work=step.lab_seconds,
            )
        )
    # Trigger techs: researched by doing. oil-processing is granted by the
    # pumpjacks the oil block puts on crude, so it is modelled as free once
    # oil-gathering is in (the block itself waits for the trigger).
    techs = [k if k.work > 0 else bp.Tech(k.name, k.prerequisites, {}, 0.0) for k in techs]
    a = {x.name: x for x in actions}
    goals = [
        bp.Goal(
            "M5",
            GOAL_WEIGHTS["M5"],
            units={"science:automation-science-pack": 1, "labs": 1},
            produced={"automation-science-pack": 20},
        ),
        bp.Goal(
            "M6",
            GOAL_WEIGHTS["M6"],
            units={"science:logistic-science-pack": 1},
            produced={"logistic-science-pack": 20},
        ),
        bp.Goal("M7", GOAL_WEIGHTS["M7"], units={"block:oil": 1}),
        # The default compiler's M8 checkpoint is blue science automated; the
        # mall follows it (it makes the silo, so it waits for rocket-silo).
        bp.Goal(
            "M8",
            GOAL_WEIGHTS["M8"],
            units={"science:chemical-science-pack": 1},
            produced={"chemical-science-pack": 10},
        ),
        bp.Goal("M4", GOAL_WEIGHTS["M4"], units={"block:m4": 1}),
        bp.Goal(
            "M9", GOAL_WEIGHTS["M9"], techs=frozenset({"rocket-silo"}), units={"block:rocket": 1}
        ),
        bp.Goal(
            "M10", GOAL_WEIGHTS["M10"], units={"block:silo": 1}, produced={"rocket-part": parts}
        ),
    ]
    assert all(name in a for g in goals for name in g.units)
    stock = {k: float(v) for k, v in compiler.stock.items()}
    # The bootstrap pairs and the hand-fed furnaces keep the hands in plates
    # until the first columns run: a stock, not a production line.
    for plate, extra in (("iron-plate", 400.0), ("copper-plate", 200.0), ("stone", 200.0)):
        stock[plate] = stock.get(plate, 0.0) + extra
    problem = bp.Problem(
        actions=actions,
        techs=techs,
        goals=goals,
        sites=sites,
        base=base,
        stock=stock,
        researched=frozenset(cat.base_techs),
        period=period,
        periods=periods,
    )
    return problem, cat


def mark_milestones(c: co.Compiler) -> None:
    """Tag every module the default compiler builds with its milestone (in place)."""
    original = c.build_module

    def build_module(mod, near=None, belted=False):
        mod.milestone = c._milestone
        mod.researched = frozenset(c.researched)
        return original(mod, near=near, belted=belted)

    c.build_module = build_module


class PlannedCompiler(co.Compiler):
    """The default compiler's primitives, driven by the MILP's build order."""

    def compile(self, through: str = "M10") -> m.Mission:
        order = ["M1", "M2", "M3", *MILESTONES]
        if through not in order:
            raise co.CompileError(f"unknown milestone {through!r}; known: {order}")
        wanted = order[: order.index(through) + 1]
        plan = self.factory_plan()
        for name in wanted[:3]:
            getattr(self, f"milestone_{name.lower()}")()
        self.build_plan = None
        self.plan_starts_after: str | None = None
        if len(wanted) > 3:
            self._plan = plan
            self.m5_head()
            # The MILP's clock starts here: its goal times are seconds after this
            # step (live/calibrate.lp_forecast puts them on the run's clock).
            self.plan_starts_after = self.steps[-1].id if self.steps else None
            # the reference compile feeds the MILP catalogue: keep its step order as compiled
            ref_cfg = dataclasses.replace(self.cfg, route_opt=False)
            ref = co.Compiler(terrain=self._source_terrain, gd=self.gd, config=ref_cfg)
            mark_milestones(ref)
            ref.compile(through="M10")
            period, periods, gap = self.grid
            problem, self.catalogue = build_problem(self, plan, ref, periods=periods, period=period)
            self.build_problem = problem
            self.catalogue_rates = {
                a.params["pack"]: a.params["rate"] for a in problem.actions if a.kind == "science"
            }
            self.build_plan = bp.solve(problem, mip_rel_gap=gap)
            self.notes.append(
                f"build plan: {self.build_plan.status}, goals "
                f"{ {k: v for k, v in self.build_plan.as_dict()['goal_times_s'].items()} }"
            )
            self.run_plan(plan, wanted[-1])
        self.filter_bus_chest()
        route_opt = self.optimize_routes()
        mission = m.Mission(
            name=f"speedrun-{through.lower()}",
            steps=self.steps,
            meta={
                "route_opt": route_opt,
                "planner": "lp",
                "planet": self.cfg.planet,
                "milestones": wanted,
                "layout_gaps": sorted(set(self.layout_gaps)),
                "build_plan": None if self.build_plan is None else self.build_plan.as_dict(),
                "plan_starts_after": self.plan_starts_after,
                "hand_craft": {"hand_seconds": round(self.hand_seconds, 1)},
                "modules": [mod.as_dict() for mod in self.modules],
                "notes": self.notes,
            },
        )
        mission.validate()
        return mission

    def __init__(
        self,
        terrain=None,
        gd=None,
        config=None,
        period: float = PERIOD,
        periods: int = PERIODS,
        mip_gap: float = MIP_GAP,
    ):
        super().__init__(terrain=terrain, gd=gd, config=config)
        self._source_terrain = terrain
        self.grid = (period, periods, mip_gap)
        self.queued: list[str] = []
        self.oil_modules: list[co.Module] = []
        self.built_units: dict[str, int] = {}
        self.reached: list[str] = []

    # -- research ------------------------------------------------------------

    def queue_research(self, tech: str) -> bool:
        """Queue a technology now if the game would take it; False to retry later."""
        spec = self.gd.techs[tech]
        if tech in self.researched or tech in self.queued:
            return True
        if spec.trigger:
            return False  # granted by doing: the block that does it waits for it
        if any(p not in self.researched and p not in self.queued for p in spec.prerequisites):
            return False
        self.research(tech, wait=False)
        self.queued.append(tech)
        return True

    def ensure_researched(self, techs) -> None:
        """Wait for every technology a build needs, queuing any not yet queued."""
        for tech in sorted(techs, key=self._research_rank):
            if tech in self.researched:
                continue
            spec = self.gd.techs[tech]
            for pre in spec.prerequisites:
                self.ensure_queued(pre)
            if spec.trigger:
                self.research(tech)  # waits for the trigger
                continue
            self.ensure_queued(tech)
            self.await_researched(tech, timeout=self._queue_timeout(tech))
            if tech in self.queued:
                self.queued.remove(tech)

    def behind_trigger(self, tech: str) -> bool:
        """Is `tech`, or anything it needs, a trigger tech not yet granted?"""
        if tech in self.researched:
            return False
        spec = self.gd.techs[tech]
        return bool(spec.trigger) or any(self.behind_trigger(p) for p in spec.prerequisites)

    def ensure_queued(self, tech: str) -> None:
        if tech in self.researched or tech in self.queued:
            return
        spec = self.gd.techs[tech]
        for pre in spec.prerequisites:
            self.ensure_queued(pre)
        if spec.trigger:
            self.research(tech)
            return
        self.research(tech, wait=False)
        self.queued.append(tech)

    def _research_rank(self, tech: str) -> int:
        order = [s.tech for s in self._plan.order]
        return order.index(tech) if tech in order else len(order)

    def _queue_timeout(self, tech: str) -> float:
        """Generous: the whole queue up to `tech`, at the labs standing now *and*
        at the pack rates the science cells built so far make - whichever is
        slower, times three. Labs alone timed out construction-robotics with
        its blue packs coming at 0.125/s (the third planned run)."""
        labs = max(1, self.built_units.get("labs", 0))
        speed = self.gd.labs["lab"]["speed"] * labs
        work = 0.0
        packs: dict[str, float] = {}
        ahead = self.queued[: self.queued.index(tech) + 1] if tech in self.queued else [tech]
        for t in ahead:
            spec = self.gd.techs[t]
            work += (spec.unit_count or 0) * spec.unit_time
            for pack, amount in spec.unit_ingredients:
                packs[pack] = packs.get(pack, 0.0) + (spec.unit_count or 0) * amount
        slowest = work / speed
        for pack, need in packs.items():
            rate = self.catalogue_rates.get(pack, 0.0) * self.built_units.get(f"science:{pack}", 0)
            if rate > 0:
                slowest = max(slowest, need / rate)
        return max(1800.0, 3.0 * slowest)

    def confirm_research(self) -> None:
        """Mark queued research the plan has passed as done (no step; projection only)."""

    # -- the plan --------------------------------------------------------------

    def m5_head(self) -> None:
        """What every plan starts with, as the default M5 does it: logistics on
        the hand-fed lab, the bus chest, the coal seed, the burner coal loop and
        the first wired boiler (the M3 boiler is hand-fuelled and runs dry)."""
        self._milestone = "M5"
        pack = "automation-science-pack"
        units = self.gd.techs["logistics"].unit_count or 0
        if self.first_lab is not None and units:
            self.supply({pack: units})
            self.insert(self.first_lab, pack, units)
        self.research("logistics")
        chest = self.bus_chest()
        self.ensure_fuel(100)
        self.insert(chest, co.FUEL, 100)
        self.mining_module(co.FUEL, 1.5, drill="burner-mining-drill")
        self.power_module(self.power_capacity + 2 * self.gd.generator_power("steam-engine"))

    def run_plan(self, plan, through: str) -> None:
        self._plan = plan
        self._milestone = "M5"
        self.pending = list(MILESTONES)
        actions = {a.name: a for a in self.build_problem.actions}
        deferred: list[str] = []
        for order in self.build_plan.orders:
            if order.kind == "research":
                if not self.queue_research(order.name):
                    deferred.append(order.name)
                continue
            deferred = [t for t in deferred if not self.queue_research(t)]
            action = actions[order.name]
            if action.kind == "block":
                # A block performs its own trigger (the oil block's pumpjacks
                # are what grant oil-processing) and waits for it itself.
                self.ensure_researched({t for t in action.techs if not self.behind_trigger(t)})
            else:
                self.ensure_researched(action.techs)
            self.execute(action, order.units)
            self.built_units[action.name] = self.built_units.get(action.name, 0) + order.units
            if self.check_milestones(through):
                return
        # Whatever the plan left for the end (it ran out of periods): finish
        # the milestones in order with what is built.
        while self.pending and not self.check_milestones(through, force=True):
            pass

    def execute(self, action: bp.Action, units: int) -> None:
        chest = self.bus_chest()
        kind = action.kind
        if kind == "mine":
            p = action.params
            self.mine_at(p["resource"], p["drills"] * units, (p["x"], p["y"]))
        elif kind == "smelt":
            plate, rate = action.params["plate"], action.params["rate"] * units
            n = len(self.modules)
            if plate == "steel-plate":
                mod = self.module_from_target(
                    f"smelting-{plate}-{n}",
                    plate,
                    rate,
                    inputs=frozenset({"iron-plate"}),
                    machine_overrides=self.smelter_overrides(),
                )
                mod.smelt_recipe = plate
            else:
                mod = self.plate_module(plate, rate, suffix=f"-{n}")
            self.smelter_rate[plate] = self.smelter_rate.get(plate, 0.0) + rate
            self.power_module(self.power_for([mod]))
            self.build_module(mod, near=(chest[0] + 10, chest[1] - 30))
            self.refresh_bus_plates()
        elif kind == "science":
            pack, rate = action.params["pack"], action.params["rate"] * units
            mod = self.module_from_target(
                f"{pack}-{len(self.modules)}",
                pack,
                rate,
                inputs=frozenset({*co.PLATES, "sulfur", "plastic-bar"}),
            )
            self.power_module(self.power_for([mod]))
            self.build_module(mod, near=(chest[0] + 10, chest[1]))
        elif kind == "labs":
            mod = self.module_from_lines(f"labs-{len(self.modules)}", [(None, "lab", units)])
            self.power_module(self.power_for([mod]))
            self.build_module(mod, near=(chest[0] + 10, chest[1] + 30))
        elif kind == "power":
            self.power_module(self.power_capacity + action.params["watts"] * units)
        elif kind == "block":
            for _ in range(units):
                getattr(self, f"block_{action.params['block']}")()
        else:  # pragma: no cover - the catalogue only makes the kinds above
            raise co.CompileError(f"unknown action kind {kind!r}")

    def mine_at(self, resource: str, count: int, near: tuple[float, float]) -> None:
        """`count` drills on the patch nearest `near` (the plan's choice of site)."""
        minable = self.gd.minables[resource]
        drill = "pumpjack" if minable.category == "basic-fluid" else "electric-mining-drill"
        per = self.gd.drills[drill]["mining_speed"] / minable.mining_time
        per *= max(1.0, minable.results[0].amount if minable.results else 1.0)
        tiles = self.sites.drill_sites(
            self.gd,
            resource,
            drill,
            count,
            near=near,
            full_coverage=minable.category != "basic-fluid",
            allow_short=True,
        )
        if not tiles:
            self.notes.append(f"mining {resource}: no {drill} site left near {near}")
            return
        self.acquire({self.gd.entities[drill].item: len(tiles)})
        self.extra_watts += len(tiles) * self.gd.drills[drill]["energy_usage"]
        self.power_module(self.power_for([]))
        for tile in tiles:
            self.place(drill, tile, connected=True, tag=f"drill-{resource}")
        self.layout_gaps.append(f"mining-{resource}")
        self.mining_rate[resource] = self.mining_rate.get(resource, 0.0) + len(tiles) * per
        self.refresh_bus_plates()
        self.modules.append(
            co.Module(
                name=f"mining-{resource}-{len(self.modules)}",
                entities=[],
                layout_complete=False,
                outputs={resource: len(tiles) * per},
                note=f"{len(tiles)}x {drill} on {resource} at {near}",
            )
        )

    #: What each plate's column eats off the bus.
    PLATE_FEED = {
        "iron-plate": "iron-ore",
        "copper-plate": "copper-ore",
        "steel-plate": "iron-plate",
    }

    def refresh_bus_plates(self) -> None:
        """A plate is "on the bus" (taken from the chest, not hand-smelted) only
        once its column stands *and* what it smelts flows. A column without its
        drills yet would make the run wait at the chest for plates that never
        come (the first planned run did, at m5-0822)."""
        for plate, feed in self.PLATE_FEED.items():  # iron before steel
            column = any(getattr(mod, "smelt_recipe", None) == plate for mod in self.modules)
            if feed.endswith("-ore"):
                flowing = self.mining_rate.get(feed, 0.0) > 0
            else:
                flowing = feed in self.smelter_built
            if column and flowing and self.smelter_rate.get(plate, 0.0) > 0:
                self.smelter_built[plate] = self.smelter_rate[plate]
            else:
                self.smelter_built.pop(plate, None)

    # -- the one-off blocks (the default compiler's milestone bodies) ----------

    def block_oil(self) -> None:
        plan = self._plan
        crude = plan.factory.raw_inputs.get("crude-oil", 10.0)
        self.mining_module("crude-oil", crude)
        self.wait_for([m.researched("oil-processing")], timeout=900.0, poll=15.0)
        self.researched.add("oil-processing")
        # Every recipe of the blue chain must be unlocked before the chemistry
        # is solved, or the LP imports what it cannot make (advanced circuits)
        # and builds no plastic at all (the second planned run did).
        self.ensure_researched(unlocking_techs(self.gd, BLUE_CHAIN))
        blue = plan.pack_rates.get("chemical-science-pack", 0.2)
        oil = self.fluid_module(
            "oil-and-chemistry",
            {"chemical-science-pack": blue},
            inputs=frozenset({*co.PLATES, "iron-ore", "copper-ore", "coal", "stone"}),
            categories=co.CHEMISTRY,
        )
        n = len(self.oil_modules)
        if n:
            oil.name = f"oil-and-chemistry-{n + 1}"
        self.power_module(self.power_for([oil]))
        chest = self.bus_chest()
        self.build_module(oil, near=(chest[0] - 30 * n, chest[1] - 40))
        self.oil_modules.append(oil)
        self.oil_module = self.oil_modules[0]
        # The pumpjacks the trigger needed are sized off the plan's steady
        # state; the chemistry actually built draws more crude than that.
        crude_need = sum(mod.inputs.get("crude-oil", 0.0) for mod in self.oil_modules)
        self.mining_module("crude-oil", max(crude, crude_need))

    def block_mall(self) -> None:
        self.build_mall(self._plan)

    def block_m4(self) -> None:
        self.milestone_m4_body()

    def milestone_m4_body(self) -> None:
        saved = self._milestone
        self.milestone_m4()
        self._milestone = saved

    def block_rocket(self) -> None:
        chest = self.bus_chest()
        mods = self.rocket_modules or self.plan_rocket_modules()
        self.power_module(self.power_for(mods))
        for mod in mods:
            self.build_module(mod, near=(chest[0] + 60, chest[1] + 40))

    def block_silo(self) -> None:
        self.silo_built = True  # placed by the M10 checkpoint body

    # -- milestones -------------------------------------------------------------

    def check_milestones(self, through: str, force: bool = False) -> bool:
        """Emit every milestone whose builds are now done, in order.

        Returns True once `through` has been emitted (stop compiling)."""
        while self.pending:
            ms = self.pending[0]
            if not (force or self.milestone_ready(ms)):
                return False
            self._milestone = ms
            self.emit_milestone(ms)
            self.pending.pop(0)
            self.reached.append(ms)
            if self.pending:
                self._milestone = self.pending[0]
            if ms == through:
                return True
        return True

    def milestone_ready(self, ms: str) -> bool:
        built = self.built_units
        if ms in MILESTONE_PACK:
            pack = MILESTONE_PACK[ms][0]
            ok = built.get(f"science:{pack}", 0) > 0
            if ms == "M5":
                ok = ok and built.get("labs", 0) > 0
            # The wait for packs comes right after, so every plate the pack
            # is made of must be on the bus already: the LP may order the
            # science before a smelter of the same period (model map, the
            # copper column came two builds after red science, and m5-1481
            # waited an hour at a chest no copper reached).
            return ok and all(self.smelter_built.get(p) for p in self.plates_in(pack))
        return {
            "M7": built.get("block:oil", 0) > 0,
            "M4": built.get("block:m4", 0) > 0,
            "M9": built.get("block:rocket", 0) > 0,
            "M10": built.get("block:silo", 0) > 0,
        }[ms]

    def plates_in(self, item: str) -> set[str]:
        """The smelted plates `item`'s recipe tree is made of."""
        out: set[str] = set()
        todo, seen = [item], set()
        while todo:
            name = todo.pop()
            if name in seen:
                continue
            seen.add(name)
            if name in co.PLATES:
                out.add(name)
                continue
            recipe = self.gd.recipes.get(name)
            if recipe is not None:
                todo.extend(i.name for i in recipe.ingredients)
        return out

    def emit_milestone(self, ms: str) -> None:
        chest = self.bus_chest()
        if ms in MILESTONE_PACK:
            pack, level = MILESTONE_PACK[ms]
            self.wait_for(
                [m.entity_contains(chest[0], chest[1], pack, level)], timeout=3600.0, poll=30.0
            )
            unit = self.catalogue_rates.get(pack, SCIENCE_UNIT[pack])
            rate = unit * self.built_units.get(f"science:{pack}", 1)
            self.rate_check(pack, rate)
            name = {
                "M5": "m5-red-automated",
                "M6": "m6-green-automated",
                "M8": "m8-blue-automated",
            }[ms]
            self.checkpoint(name, [m.entity_contains(chest[0], chest[1], pack, level)])
        elif ms == "M7":
            self.checkpoint(
                "m7-oil",
                [
                    m.researched("oil-processing"),
                    m.entity_recipe(*self._first_recipe_pos(self.oil_module)),
                ],
            )
        elif ms == "M4":
            pass  # milestone_m4 emits its own checkpoint
        elif ms == "M9":
            self.ensure_researched({"rocket-silo"})
            self.checkpoint(
                "m9-rocket-silo-researched",
                [m.researched("rocket-silo"), m.has_item("iron-plate", 0)],
            )
        elif ms == "M10":
            self.milestone_m10()
