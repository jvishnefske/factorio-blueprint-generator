"""Demand-propagation solver: turn (target, rate) into a plan.Plan."""

from __future__ import annotations

import difflib
import math
import re
from dataclasses import dataclass

from . import plan, techstate
from .gamedata import GameData, Machine, Recipe

EPS = 1e-9
FUEL_ITEM = "coal"
MODULE_KINDS = ("none", "prod", "speed")

_ENERGY_RE = re.compile(r"^\s*([0-9]+(?:\.[0-9]+)?)\s*([kMG]?)J\s*$")
_ENERGY_MULT = {"": 1.0, "k": 1e3, "M": 1e6, "G": 1e9}


def parse_energy(text: str) -> float:
    """Parse a game energy string like '4MJ' into joules."""
    m = _ENERGY_RE.match(text)
    if not m:
        raise ValueError(f"cannot parse energy value {text!r}")
    joules = float(m.group(1)) * _ENERGY_MULT[m.group(2)]
    if not math.isfinite(joules):  # a digit string too long for a float
        raise ValueError(f"energy value {text!r} is out of range")
    return joules


def _close_matches(name: str, candidates: list[str]) -> str:
    close = difflib.get_close_matches(name, candidates, n=3, cutoff=0.5)
    return f" (did you mean: {', '.join(close)}?)" if close else ""


def _has_north_input_port(machine: Machine) -> bool:
    top = -(machine.height - 1) / 2
    return any(
        p.dir == 0 and p.flow in ("input", "input-output") and abs(p.y - top) < 1e-6
        for p in machine.fluid_ports
    )


def _effective_outputs(recipe: Recipe, prod_mult: float) -> dict[str, float]:
    """Per-craft output amounts with productivity applied (catalyst amounts exempt)."""
    out: dict[str, float] = {}
    for res in recipe.results:
        bonus_base = res.amount - res.ignored_by_productivity
        amount = res.ignored_by_productivity + bonus_base * prod_mult
        out[res.name] = out.get(res.name, 0.0) + amount
    return out


@dataclass
class _RecipePlan:
    recipe: Recipe
    machine: Machine
    modules: list[str]
    speed_mult: float
    prod_mult: float

    @property
    def crafts_per_sec_per_machine(self) -> float:
        return self.machine.speed * self.speed_mult / self.recipe.energy


class _Solver:
    def __init__(
        self,
        gd: GameData,
        tech: techstate.TechState,
        inputs: frozenset[str],
        modules: str,
        machine_overrides: dict[str, str],
        target: str = "",
    ):
        self.gd = gd
        self.tech = tech
        self.target = target
        self.inputs = set(inputs)
        self.modules_kind = modules
        self.overrides = machine_overrides
        self.external: dict[str, float] = {}
        self.credits: dict[str, float] = {}
        self.crafts: dict[str, float] = {}  # recipe name -> crafts/sec
        self.warnings: list[str] = []
        self._item_plan: dict[str, _RecipePlan | None] = {}
        self._cycle_warned: set[str] = set()

    # -- machine & module choice ------------------------------------------

    def _best_module(self, category: str):
        candidates = [
            m
            for m in self.gd.modules.values()
            if m.category == category and self.tech.is_producible(m.name)
        ]
        return max(candidates, key=lambda m: (m.tier, m.name), default=None)

    def _modules_for(self, recipe: Recipe, machine: Machine) -> tuple[list[str], float, float]:
        if self.modules_kind == "none" or machine.module_slots == 0:
            return [], 1.0, 1.0
        chosen = None
        if (
            self.modules_kind == "prod"
            and recipe.allow_productivity
            and "productivity" in machine.allowed_effects
        ):
            chosen = self._best_module("productivity")
        if chosen is None and "speed" in machine.allowed_effects:
            chosen = self._best_module("speed")
        if chosen is None:
            return [], 1.0, 1.0
        slots = machine.module_slots
        speed_mult = max(0.2, 1.0 + slots * chosen.effect.get("speed", 0.0))
        prod_mult = 1.0 + slots * chosen.effect.get("productivity", 0.0)
        return [chosen.name] * slots, speed_mult, prod_mult

    def _machine_for(self, recipe: Recipe, needs_fluid_port: bool) -> Machine | None:
        override = self.overrides.get(recipe.name)
        if override is not None:
            machine = self.gd.machines.get(override)
            if machine is None:
                raise ValueError(
                    f"machine_overrides: unknown machine {override!r}"
                    + _close_matches(override, list(self.gd.machines))
                )
            if recipe.category not in machine.categories:
                raise ValueError(
                    f"machine_overrides: {override!r} cannot craft category "
                    f"{recipe.category!r} (recipe {recipe.name!r})"
                )
            return machine
        candidates = [
            m
            for m in self.gd.machines.values()
            if recipe.category in m.categories
            and m.fixed_recipe in (None, recipe.name)
            and self.tech.is_buildable(m.name)
            and (not needs_fluid_port or _has_north_input_port(m))
            # Burner machines must burn the fuel we supply (coal is "chemical");
            # e.g. biochambers burn nutrients and cannot be coal-fed.
            and (m.energy != "burner" or "chemical" in m.fuel_categories)
        ]
        if not candidates:
            return None
        candidates.sort(key=lambda m: (m.energy != "electric", -m.speed, -m.module_slots, m.name))
        return candidates[0]

    def _placeability(self, recipe: Recipe) -> tuple[Machine | None, str | None]:
        """Return (machine, None) if placeable, else (None, reason)."""
        fluid_ins = [i for i in recipe.ingredients if i.type == "fluid"]
        item_ins = {i.name for i in recipe.ingredients if i.type == "item"}
        if any(res.type == "fluid" for res in recipe.results):
            return None, "it produces a fluid"
        if sum(1 for res in recipe.results if res.type == "item") != 1:
            return None, "it has multiple item results"
        if len(fluid_ins) > 1:
            return None, f"it has {len(fluid_ins)} fluid ingredients (max 1)"
        machine = self._machine_for(recipe, needs_fluid_port=bool(fluid_ins))
        if machine is None:
            if fluid_ins:
                return None, (
                    f"no buildable machine crafting {recipe.category!r} has a "
                    "north-facing fluid input port"
                )
            return None, f"no buildable machine crafts category {recipe.category!r}"
        limit = 2 if fluid_ins else 3
        if machine.energy == "burner":
            limit -= 1
        if len(item_ins) > limit:
            return None, (
                f"it needs {len(item_ins)} item ingredient types but only {limit} "
                f"fit on {machine.name}"
            )
        return machine, None

    # -- recipe choice -----------------------------------------------------

    def _resolve_item(self, item: str) -> _RecipePlan | None:
        """Pick the recipe plan producing `item`, or None if it must be external."""
        if item in self._item_plan:
            return self._item_plan[item]
        candidates = [
            r for r in self.gd.producers.get(item, []) if r.name in self.tech.unlocked_recipes
        ]
        result: _RecipePlan | None = None
        if candidates:
            evaluated = [(r, *self._placeability(r)) for r in candidates]
            evaluated.sort(
                key=lambda e: (
                    e[1] is None,  # placeable first
                    e[0].results[0].name != item,  # primary result is the item
                    len(e[0].ingredients),
                    e[0].name,
                )
            )
            recipe, machine, reason = evaluated[0]
            if machine is None:
                self.warnings.append(
                    f"'{item}' treated as external input: recipe '{recipe.name}' "
                    f"is not placeable ({reason})"
                )
            else:
                modules, speed_mult, prod_mult = self._modules_for(recipe, machine)
                result = _RecipePlan(recipe, machine, modules, speed_mult, prod_mult)
        self._item_plan[item] = result
        return result

    # -- demand propagation --------------------------------------------------

    def _add_external(self, item: str, amount: float) -> None:
        self.external[item] = self.external.get(item, 0.0) + amount

    def demand(self, item: str, amount: float, path: set[str]) -> None:
        if amount <= EPS:
            return
        available = self.credits.get(item, 0.0)
        if available > EPS:
            used = min(available, amount)
            self.credits[item] = available - used
            amount -= used
            if amount <= EPS:
                return
        if (
            item in self.inputs
            or self.gd.is_fluid(item)
            or (item in self.gd.resources and item != self.target)
        ):
            self._add_external(item, amount)
            return
        if item in path:
            if item not in self._cycle_warned:
                self._cycle_warned.add(item)
                self.warnings.append(
                    f"recipe cycle re-entered at '{item}'; treating it as an external input"
                )
            self._add_external(item, amount)
            return
        rp = self._resolve_item(item)
        if rp is None:
            self._add_external(item, amount)
            return
        outputs = _effective_outputs(rp.recipe, rp.prod_mult)
        crafts = amount / outputs[item]
        self.crafts[rp.recipe.name] = self.crafts.get(rp.recipe.name, 0.0) + crafts
        for name, per_craft in outputs.items():
            if name != item:
                self.credits[name] = self.credits.get(name, 0.0) + crafts * per_craft
        path.add(item)
        for ing in rp.recipe.ingredients:
            self.demand(ing.name, crafts * ing.amount, path)
        path.discard(item)

    # -- stage assembly --------------------------------------------------------

    def build_stages(self, kit: plan.Kit) -> list[plan.Stage]:
        gd = self.gd
        fuel_value = None
        stages: list[plan.Stage] = []
        plans_by_recipe = {rp.recipe.name: rp for rp in self._item_plan.values() if rp is not None}
        for recipe_name, crafts in self.crafts.items():
            rp = plans_by_recipe[recipe_name]
            exact = crafts / rp.crafts_per_sec_per_machine
            machines = max(1, math.ceil(exact - EPS))
            inputs: dict[str, float] = {}
            for ing in rp.recipe.ingredients:
                inputs[ing.name] = inputs.get(ing.name, 0.0) + crafts * ing.amount
            outputs = {
                name: crafts * per_craft
                for name, per_craft in _effective_outputs(rp.recipe, rp.prod_mult).items()
            }
            # Each item flow is served by one inserter per machine; add machines when
            # inserter throughput, not crafting speed, is the binding constraint.
            item_flows = [
                rate
                for name, rate in list(inputs.items()) + list(outputs.items())
                if not gd.is_fluid(name)
            ]
            if item_flows and kit.inserter_items_per_sec > 0:
                machines = max(
                    machines, math.ceil(max(item_flows) / kit.inserter_items_per_sec - EPS)
                )
            stage = plan.Stage(
                recipe=recipe_name,
                machine=rp.machine.name,
                machines=machines,
                machines_exact=exact,
                crafts_per_sec=crafts,
                modules=list(rp.modules),
                inputs=inputs,
                outputs=outputs,
            )
            if rp.machine.energy == "burner":
                if fuel_value is None:
                    fuel_value = parse_energy(gd.items[FUEL_ITEM]["fuel_value"])
                stage.fuel = FUEL_ITEM
                stage.fuel_rate = rp.machine.energy_usage * exact / fuel_value
                self._add_external(FUEL_ITEM, stage.fuel_rate)
            stages.append(stage)
        return stages

    def order_stages(self, stages: list[plan.Stage], target: str) -> list[plan.Stage]:
        """Topological: producers of an item before its consumers; target stage last."""
        by_name = {s.recipe: s for s in stages}
        producers: dict[str, set[str]] = {}
        for s in stages:
            for item in s.outputs:
                producers.setdefault(item, set()).add(s.recipe)
        deps: dict[str, set[str]] = {s.recipe: set() for s in stages}
        for s in stages:
            for item in s.inputs:
                for producer in producers.get(item, ()):  # noqa: B007 - set is tiny
                    if producer != s.recipe:
                        deps[s.recipe].add(producer)

        done: set[str] = set()
        ordered: list[plan.Stage] = []
        remaining = set(deps)
        while remaining:
            ready = sorted(
                (name for name in remaining if deps[name] <= done),
                key=lambda name: (target in by_name[name].outputs, name),
            )
            if not ready:  # defensive: stage-level cycle, emit deterministically
                ready = sorted(remaining, key=lambda name: (target in by_name[name].outputs, name))
                self.warnings.append(
                    "could not fully order stages (cycle); remaining emitted in name order"
                )
            for name in ready:
                ordered.append(by_name[name])
                done.add(name)
                remaining.discard(name)
        return ordered

    def inserter_warnings(self, stages: list[plan.Stage], kit: plan.Kit) -> None:
        estimate = kit.inserter_items_per_sec
        for stage in stages:
            flows = [(name, rate) for name, rate in stage.inputs.items()]
            flows += [(name, rate) for name, rate in stage.outputs.items()]
            if stage.fuel is not None:
                flows.append((stage.fuel, stage.fuel_rate))
            for name, rate in flows:
                if self.gd.is_fluid(name):
                    continue
                per_machine = rate / stage.machines
                if per_machine > estimate + 1e-6:
                    self.warnings.append(
                        f"stage '{stage.recipe}': {name} at {per_machine:.2f}/s per machine "
                        f"exceeds inserter '{kit.inserter}' estimate {estimate:.2f}/s"
                    )


def solve(
    gd: GameData,
    tech: techstate.TechState,
    target: str,
    rate: float,
    inputs: frozenset[str] = frozenset(),
    modules: str = "none",
    machine_overrides: dict[str, str] | None = None,
) -> plan.Plan:
    """Plan production of `target` at `rate` items/sec under `tech`."""
    if modules not in MODULE_KINDS:
        raise ValueError(f"modules must be one of {MODULE_KINDS}, got {modules!r}")
    if rate <= 0:
        raise ValueError(f"rate must be positive, got {rate}")
    if gd.is_fluid(target):
        raise ValueError(f"target {target!r} is a fluid; v1 plans do not produce fluids")
    if target not in gd.items:
        raise ValueError(
            f"unknown item {target!r}" + _close_matches(target, list(gd.items) + sorted(gd.fluids))
        )
    for name in inputs:
        if name not in gd.items and name not in gd.fluids:
            raise ValueError(
                f"unknown input {name!r}" + _close_matches(name, list(gd.items) + sorted(gd.fluids))
            )

    kit = tech.kit()
    solver = _Solver(
        gd, tech, frozenset(inputs), modules, dict(machine_overrides or {}), target=target
    )
    solver.demand(target, rate, set())
    stages = solver.order_stages(solver.build_stages(kit), target)
    solver.inserter_warnings(stages, kit)

    external_inputs = {name: round(amount, 6) for name, amount in sorted(solver.external.items())}
    byproducts = {
        name: round(amount, 6)
        for name, amount in sorted(solver.credits.items())
        if amount > EPS and name != target
    }
    byproducts = {name: amount for name, amount in byproducts.items() if amount > 0}

    return plan.Plan(
        target=target,
        rate=rate,
        stages=stages,
        external_inputs=external_inputs,
        byproducts=byproducts,
        kit=kit,
        warnings=solver.warnings,
    )
