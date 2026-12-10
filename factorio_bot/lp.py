"""LP optimizer over the recipe graph (scipy.optimize.linprog, HiGHS).

Where the tree solver picks one recipe per item, the LP treats every unlocked
recipe as a column (crafts/sec >= 0) and solves the steady-state balance as a
whole. That handles what the tree cannot: multi-output recipes (oil
processing + cracking), choosing between alternative recipes by cost, and
minimizing total machines/power at a given tech phase.

`research_plan` builds the speedrun view: prerequisite closure of goal techs
-> science-pack totals -> labs + makespan (given a time budget or lab count)
-> an LP-sized factory for the pack rates -> a cheapest-first research order.

Machine and module choice per recipe is reused from the tree solver so both
optimizers agree on what a recipe column means.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field

from . import solver, techstate
from .gamedata import GameData

# Canonical pack order, used to rank "earliness" of techs for ordering.
PACK_TIERS = (
    "automation-science-pack",
    "logistic-science-pack",
    "military-science-pack",
    "chemical-science-pack",
    "production-science-pack",
    "utility-science-pack",
    "space-science-pack",
    "metallurgic-science-pack",
    "electromagnetic-science-pack",
    "agricultural-science-pack",
    "cryogenic-science-pack",
    "promethium-science-pack",
)

OBJECTIVES = ("machines", "power", "raw")


def _linprog(*args, **kwargs):
    try:
        from scipy.optimize import linprog
    except ImportError as exc:  # pragma: no cover - exercised only without scipy
        raise RuntimeError(
            "the LP optimizer needs scipy: pip install 'factorio-bot[lp]' (or scipy)"
        ) from exc
    return linprog(*args, **kwargs)


@dataclass
class LpLine:
    recipe: str
    machine: str
    modules: list[str]
    crafts_per_sec: float
    machines_exact: float
    machines: int
    power_w: float


@dataclass
class LpSolution:
    status: str
    objective: str
    objective_value: float
    lines: list[LpLine]
    raw_inputs: dict[str, float]  # external item/fluid -> units/sec consumed
    surpluses: dict[str, float]  # produced beyond demand
    total_machines: int
    total_power_w: float
    warnings: list[str] = field(default_factory=list)


@dataclass
class ResearchStep:
    tech: str
    lab_seconds: float  # units x time, at lab speed 1
    finish_time: float  # seconds from start, with the chosen lab fleet


@dataclass
class ResearchPlan:
    goal: list[str]
    order: list[ResearchStep]
    labs: int
    lab: str
    time_seconds: float
    pack_totals: dict[str, float]
    pack_rates: dict[str, float]
    factory: LpSolution
    warnings: list[str] = field(default_factory=list)


def _candidates(gd, tech, inputs, modules_kind, machine_overrides):
    """One LP column per unlocked craftable recipe, with the tree solver's
    machine/module choice (fluid-port and layout limits don't apply here)."""
    helper = solver._Solver(gd, tech, frozenset(inputs), modules_kind, machine_overrides or {})
    plans = []
    for name in sorted(tech.unlocked_recipes):
        recipe = gd.recipes[name]
        if recipe.category.startswith("recycling"):
            continue
        # Barreling is storage, not production: with free item surplus the LP
        # would "void" fluids into barrels instead of cracking them.
        if name.endswith("-barrel") or name.startswith("empty-") or name == "barrel":
            continue
        machine = helper._machine_for(recipe, needs_fluid_port=False)
        if machine is None:
            continue
        modules, speed_mult, prod_mult = helper._modules_for(recipe, machine)
        plans.append(solver._RecipePlan(recipe, machine, modules, speed_mult, prod_mult))
    return plans


def optimize_rates(
    gd: GameData,
    tech: techstate.TechState,
    targets: dict[str, float],
    inputs: frozenset[str] = frozenset(),
    modules: str = "none",
    objective: str = "machines",
    machine_overrides: dict[str, str] | None = None,
    fluid_surplus: bool = False,
    resources: frozenset[str] | None = None,
) -> LpSolution:
    """Minimum-cost steady-state recipe rates meeting `targets` (units/sec).

    Items may run a surplus (belts buffer); fluids must balance exactly unless
    `fluid_surplus` — surplus fluid backs a real plant up.

    `resources` is the set of raw materials the map hands out for free; it
    defaults to every resource in the game, which is wrong for a single-planet
    run (``gd.planet_resources("nauvis")`` is the honest set there — without it
    a Nauvis plan imports Vulcanus' sulfuric acid instead of making it).
    """
    import numpy as np

    if objective not in OBJECTIVES:
        raise ValueError(f"objective must be one of {OBJECTIVES}, got {objective!r}")
    known = set(gd.items) | gd.fluids
    for name, rate in targets.items():
        if name not in known:
            raise ValueError(f"unknown target {name!r}")
        if rate <= 0:
            raise ValueError(f"target rate for {name} must be positive")

    plans = _candidates(gd, tech, inputs, modules, machine_overrides)
    warnings: list[str] = []

    externals = set(inputs) | (gd.resources if resources is None else set(resources)) | {"water"}
    externals -= set(targets)  # a target is never an import
    produced: set[str] = set()
    for rp in plans:
        produced |= set(solver._effective_outputs(rp.recipe, rp.prod_mult))
    consumed = {ing.name for rp in plans for ing in rp.recipe.ingredients}
    auto_external: set[str] = set()
    for name in sorted((consumed | set(targets)) - produced - externals):
        if name in targets:
            raise ValueError(f"target {name!r} has no unlocked recipe under this tech state")
        externals.add(name)
        auto_external.add(name)

    balance_items = sorted((produced | consumed | set(targets)) - externals)
    index = {name: i for i, name in enumerate(balance_items)}

    n = len(plans)
    net = np.zeros((len(balance_items), n))
    raw_use = np.zeros((len(externals_sorted := sorted(externals)), n))
    raw_index = {name: i for i, name in enumerate(externals_sorted)}
    for j, rp in enumerate(plans):
        for name, amount in solver._effective_outputs(rp.recipe, rp.prod_mult).items():
            if name in index:
                net[index[name], j] += amount
        for ing in rp.recipe.ingredients:
            if ing.name in index:
                net[index[ing.name], j] -= ing.amount
            else:
                raw_use[raw_index[ing.name], j] += ing.amount

    machines_cost = np.array([1.0 / rp.crafts_per_sec_per_machine for rp in plans])
    power_cost = np.array([rp.machine.energy_usage / rp.crafts_per_sec_per_machine for rp in plans])
    raw_cost = raw_use.sum(axis=0)
    if objective == "machines":
        c = machines_cost
    elif objective == "power":
        c = power_cost + 1e-6 * machines_cost
    else:
        c = raw_cost + 1e-6 * machines_cost

    demand = np.zeros(len(balance_items))
    for name, rate in targets.items():
        demand[index[name]] = rate

    eq_rows = [i for i, name in enumerate(balance_items) if gd.is_fluid(name)]
    ub_rows = [i for i in range(len(balance_items)) if i not in eq_rows]
    if fluid_surplus:
        ub_rows, eq_rows = list(range(len(balance_items))), []

    result = _linprog(
        c,
        A_ub=-net[ub_rows] if ub_rows else None,
        b_ub=-demand[ub_rows] if ub_rows else None,
        A_eq=net[eq_rows] if eq_rows else None,
        b_eq=demand[eq_rows] if eq_rows else None,
        bounds=[(0, None)] * n,
        method="highs",
    )
    if not result.success:
        return LpSolution(
            status=f"infeasible: {result.message}",
            objective=objective,
            objective_value=math.inf,
            lines=[],
            raw_inputs={},
            surpluses={},
            total_machines=0,
            total_power_w=0.0,
            warnings=warnings,
        )

    x = result.x
    lines = []
    total_power = 0.0
    total_machines = 0
    for j, rp in enumerate(plans):
        if x[j] <= 1e-9:
            continue
        exact = x[j] / rp.crafts_per_sec_per_machine
        count = max(1, math.ceil(exact - 1e-9))
        total_machines += count
        power = rp.machine.energy_usage * exact
        total_power += power
        lines.append(
            LpLine(
                recipe=rp.recipe.name,
                machine=rp.machine.name,
                modules=list(rp.modules),
                crafts_per_sec=round(x[j], 6),
                machines_exact=round(exact, 4),
                machines=count,
                power_w=round(power, 1),
            )
        )
    lines.sort(key=lambda line: -line.machines_exact)

    net_flow = net @ x
    surpluses = {
        name: round(float(net_flow[i] - demand[i]), 6)
        for name, i in index.items()
        if net_flow[i] - demand[i] > 1e-6
    }
    raw_flow = raw_use @ x
    raw_inputs = {
        name: round(float(raw_flow[i]), 6) for name, i in raw_index.items() if raw_flow[i] > 1e-9
    }
    for name in sorted(auto_external & set(raw_inputs)):
        warnings.append(f"'{name}' has no unlocked recipe; the plan imports it externally")
    return LpSolution(
        status="optimal",
        objective=objective,
        objective_value=round(float(result.fun), 6),
        lines=lines,
        raw_inputs=raw_inputs,
        surpluses=surpluses,
        total_machines=total_machines,
        total_power_w=round(total_power, 1),
        warnings=warnings,
    )


def _tech_tier(gd: GameData, name: str) -> int:
    packs = gd.techs[name].packs
    return max((PACK_TIERS.index(p) for p in packs if p in PACK_TIERS), default=-1)


def research_plan(
    gd: GameData,
    start: techstate.TechState,
    goal: list[str],
    time_seconds: float | None = None,
    labs: int | None = None,
    lab: str = "lab",
    modules: str = "none",
    inputs: frozenset[str] = frozenset(),
    resources: frozenset[str] | None = None,
) -> ResearchPlan:
    """Speedrun sizing: what to research in which order, how many labs, and how
    many machines must run to feed them.

    Give exactly one of `time_seconds` (budget -> lab count follows) or `labs`
    (fleet size -> makespan follows). The pack factory is sized by LP at the
    goal tech state and runs for the whole makespan at constant rate.
    """
    if (time_seconds is None) == (labs is None):
        raise ValueError("give exactly one of time_seconds or labs")
    if lab not in gd.labs:
        raise ValueError(f"unknown lab {lab!r}; known: {sorted(gd.labs)}")
    for name in goal:
        if name not in gd.techs:
            raise ValueError(f"unknown tech {name!r}" + solver._close_matches(name, list(gd.techs)))

    warnings: list[str] = []
    closure: set[str] = set()
    stack = list(goal)
    while stack:
        name = stack.pop()
        if name in closure or name in start.researched:
            continue
        closure.add(name)
        stack.extend(gd.techs[name].prerequisites)

    costed: dict[str, float] = {}
    pack_totals: dict[str, float] = {}
    for name in sorted(closure):
        tech = gd.techs[name]
        if tech.unit_count is None:
            if tech.unit_ingredients:
                warnings.append(f"'{name}' is an infinite tech; excluded from the plan")
                closure.discard(name)
            else:
                # Trigger tech (researched by crafting/placing something): no
                # lab time, but it must stay in the order and the goal state.
                costed[name] = 0.0
            continue
        costed[name] = tech.unit_count * tech.unit_time
        for pack, amount in tech.unit_ingredients:
            pack_totals[pack] = pack_totals.get(pack, 0.0) + tech.unit_count * amount
    if not costed:
        raise ValueError("nothing to research: goal already covered by the start tech state")

    speed = gd.labs[lab]["speed"]
    total_lab_seconds = sum(costed.values())
    if time_seconds is not None:
        labs = max(1, math.ceil(total_lab_seconds / (speed * time_seconds) - 1e-9))
    makespan = total_lab_seconds / (speed * labs)

    pack_rates = {pack: total / makespan for pack, total in pack_totals.items()}

    # Cheapest-first within the ready set, earliest science tier first: unlocks
    # arrive as soon as possible on the way to the goal.
    order: list[ResearchStep] = []
    done = set(start.researched)
    remaining = set(costed)
    clock = 0.0
    while remaining:
        ready = [n for n in remaining if all(p in done for p in gd.techs[n].prerequisites)]
        if not ready:  # defensive: broken prerequisite data
            ready = sorted(remaining)
            warnings.append("prerequisite cycle in tech data; remaining ordered by name")
        ready.sort(key=lambda n: (_tech_tier(gd, n), costed[n], n))
        pick = ready[0]
        clock += costed[pick] / (speed * labs)
        order.append(ResearchStep(tech=pick, lab_seconds=costed[pick], finish_time=round(clock, 1)))
        done.add(pick)
        remaining.discard(pick)

    goal_state = techstate.TechState(gd=gd, researched=frozenset(done))
    factory = optimize_rates(
        gd,
        goal_state,
        targets=dict(pack_rates),
        inputs=inputs,
        modules=modules,
        resources=resources,
    )
    warnings.extend(factory.warnings)

    return ResearchPlan(
        goal=list(goal),
        order=order,
        labs=labs,
        lab=lab,
        time_seconds=round(makespan, 1),
        pack_totals={k: round(v, 1) for k, v in sorted(pack_totals.items())},
        pack_rates={k: round(v, 4) for k, v in sorted(pack_rates.items())},
        factory=factory,
        warnings=warnings,
    )
