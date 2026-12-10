import math

import pytest

from factorio_bot import gamedata, lp, solver, techstate


@pytest.fixture(scope="module")
def gd():
    return gamedata.load()


@pytest.fixture(scope="module")
def tech_all(gd):
    return techstate.TechState.from_spec(gd, "all")


@pytest.fixture(scope="module")
def tech_rg(gd):
    return techstate.TechState.from_spec(gd, "packs:red,green")


def line_for(sol, recipe):
    for line in sol.lines:
        if line.recipe == recipe:
            return line
    raise AssertionError(f"no LP line for {recipe}: {[line.recipe for line in sol.lines]}")


def test_single_chain_matches_tree_solver(gd, tech_rg):
    sol = lp.optimize_rates(
        gd, tech_rg, {"electronic-circuit": 3.0}, inputs=frozenset({"iron-plate", "copper-plate"})
    )
    tree = solver.solve(
        gd,
        tech_rg,
        "electronic-circuit",
        3.0,
        inputs=frozenset({"iron-plate", "copper-plate"}),
    )
    assert sol.status == "optimal"
    by_recipe = {s.recipe: s for s in tree.stages}
    for line in sol.lines:
        assert line.crafts_per_sec == pytest.approx(by_recipe[line.recipe].crafts_per_sec)
        assert line.machine == by_recipe[line.recipe].machine
    assert sol.raw_inputs == pytest.approx(tree.external_inputs)


def test_oil_chain_optimal_mix(gd, tech_all):
    # The tree solver cannot place multi-output recipes at all; the LP must
    # find the classic AOP + double-cracking balance.  Hand-derivable from the
    # recipe data: AOP 100 crude -> 25 heavy + 45 light + 55 gas per 5s craft,
    # heavy cracking 40->30 light per 2s, light cracking 30->20 gas per 2s:
    # gas balance 97.5 a = 45 => a = 6/13 crafts/s; machines = a/0.2 + h/0.5
    # + l/0.5 = 63/13 = 4.846.
    sol = lp.optimize_rates(
        gd, tech_all, {"petroleum-gas": 45.0}, inputs=frozenset({"crude-oil", "water"})
    )
    assert sol.status == "optimal"
    assert sol.objective_value == pytest.approx(63 / 13, abs=1e-4)
    aop = line_for(sol, "advanced-oil-processing")
    assert aop.machine == "oil-refinery"
    assert aop.crafts_per_sec == pytest.approx(6 / 13, abs=1e-6)
    line_for(sol, "heavy-oil-cracking")
    line_for(sol, "light-oil-cracking")
    # fluids balance exactly: no heavy/light surplus, nothing voided via barrels
    assert sol.surpluses == {}
    assert not any("barrel" in line.recipe for line in sol.lines)
    assert sol.raw_inputs["crude-oil"] == pytest.approx(600 / 13, abs=1e-4)


def test_fluid_surplus_flag_relaxes_balance(gd, tech_all):
    strict = lp.optimize_rates(
        gd, tech_all, {"petroleum-gas": 45.0}, inputs=frozenset({"crude-oil", "water"})
    )
    loose = lp.optimize_rates(
        gd,
        tech_all,
        {"petroleum-gas": 45.0},
        inputs=frozenset({"crude-oil", "water"}),
        fluid_surplus=True,
    )
    # Allowed to dump heavy/light oil, the LP needs fewer machines.
    assert loose.objective_value < strict.objective_value
    assert any(gd.is_fluid(name) for name in loose.surpluses)


def test_power_objective(gd, tech_rg):
    machines = lp.optimize_rates(
        gd, tech_rg, {"iron-gear-wheel": 2.0}, inputs=frozenset({"iron-plate"})
    )
    power = lp.optimize_rates(
        gd,
        tech_rg,
        {"iron-gear-wheel": 2.0},
        inputs=frozenset({"iron-plate"}),
        objective="power",
    )
    assert power.status == "optimal"
    assert power.total_power_w <= machines.total_power_w + 1e-6


def test_prod_modules_reduce_raw(gd, tech_all):
    plain = lp.optimize_rates(
        gd, tech_all, {"electronic-circuit": 10.0}, inputs=frozenset({"iron-plate", "copper-plate"})
    )
    prod = lp.optimize_rates(
        gd,
        tech_all,
        {"electronic-circuit": 10.0},
        inputs=frozenset({"iron-plate", "copper-plate"}),
        modules="prod",
    )
    assert prod.raw_inputs["iron-plate"] < plain.raw_inputs["iron-plate"]


def test_errors(gd, tech_all):
    with pytest.raises(ValueError, match="unknown target"):
        lp.optimize_rates(gd, tech_all, {"not-a-thing": 1.0})
    with pytest.raises(ValueError, match="positive"):
        lp.optimize_rates(gd, tech_all, {"iron-plate": -1.0})
    with pytest.raises(ValueError, match="objective"):
        lp.optimize_rates(gd, tech_all, {"iron-plate": 1.0}, objective="speed")
    early = techstate.TechState.from_spec(gd, "start")
    with pytest.raises(ValueError, match="no unlocked recipe"):
        lp.optimize_rates(gd, early, {"processing-unit": 1.0})


def test_research_plan_totals_and_order(gd):
    start = techstate.TechState.from_spec(gd, "start")
    plan = lp.research_plan(gd, start, ["automation-2"], labs=2)

    # pack totals must equal the data sums over the closure
    closure = set()
    stack = ["automation-2"]
    while stack:
        name = stack.pop()
        if name in closure:
            continue
        closure.add(name)
        stack.extend(gd.techs[name].prerequisites)
    expect_red = sum(
        gd.techs[t].unit_count * dict(gd.techs[t].unit_ingredients)["automation-science-pack"]
        for t in closure
        if gd.techs[t].unit_count
        and "automation-science-pack" in dict(gd.techs[t].unit_ingredients)
    )
    assert plan.pack_totals["automation-science-pack"] == pytest.approx(expect_red)

    # order respects prerequisites; triggers cost nothing; makespan matches
    done = set()
    for step in plan.order:
        assert all(p in done for p in gd.techs[step.tech].prerequisites)
        done.add(step.tech)
    assert "automation-2" in done
    lab_seconds = sum(s.lab_seconds for s in plan.order)
    assert plan.time_seconds == pytest.approx(lab_seconds / (2 * gd.labs["lab"]["speed"]), abs=0.1)
    assert plan.order[-1].finish_time == pytest.approx(plan.time_seconds, abs=0.1)

    # the pack factory actually produces both packs
    assert plan.factory.status == "optimal"
    recipes = {line.recipe for line in plan.factory.lines}
    assert {"automation-science-pack", "logistic-science-pack"} <= recipes
    assert plan.factory.total_machines > 0


def test_research_time_budget_sizes_labs(gd):
    start = techstate.TechState.from_spec(gd, "start")
    by_labs = lp.research_plan(gd, start, ["automation-2"], labs=2)
    total = sum(s.lab_seconds for s in by_labs.order)
    budget = total / 10  # want it 10x faster than 1 lab
    by_time = lp.research_plan(gd, start, ["automation-2"], time_seconds=budget)
    assert by_time.labs == math.ceil(total / budget)
    assert by_time.time_seconds <= budget + 0.1


def test_research_plan_errors(gd):
    start = techstate.TechState.from_spec(gd, "start")
    with pytest.raises(ValueError, match="exactly one"):
        lp.research_plan(gd, start, ["automation-2"])
    with pytest.raises(ValueError, match="exactly one"):
        lp.research_plan(gd, start, ["automation-2"], labs=2, time_seconds=60)
    with pytest.raises(ValueError, match="unknown tech"):
        lp.research_plan(gd, start, ["automaton-2"], labs=2)
    with pytest.raises(ValueError, match="unknown lab"):
        lp.research_plan(gd, start, ["automation-2"], labs=2, lab="librarby")
    everything = techstate.TechState.from_spec(gd, "all")
    with pytest.raises(ValueError, match="already covered"):
        lp.research_plan(gd, everything, ["automation-2"], labs=2)


def test_research_infinite_tech_excluded(gd):
    start = techstate.TechState.from_spec(gd, "start")
    plan = lp.research_plan(gd, start, ["mining-productivity-3"], labs=10)
    assert any("infinite tech" in w for w in plan.warnings)
    assert all(s.tech != "mining-productivity-3" for s in plan.order)


def test_resources_restricts_what_a_plan_may_import():
    gd = gamedata.load()
    tech = techstate.TechState.from_spec(gd, "packs:red,green,blue")
    targets = {"processing-unit": 0.1}
    # Default: every resource in the game is free, including Vulcanus' acid.
    everywhere = lp.optimize_rates(gd, tech, targets)
    assert "sulfuric-acid" in everywhere.raw_inputs
    # Restricted to what a Nauvis map actually generates, the plan has to make it.
    nauvis = lp.optimize_rates(gd, tech, targets, resources=gd.planet_resources("nauvis"))
    assert nauvis.status == "optimal"
    assert "sulfuric-acid" not in nauvis.raw_inputs
    assert set(nauvis.raw_inputs) <= gd.planet_resources("nauvis") | {"water"}
    recipes = {line.recipe for line in nauvis.lines}
    assert {"sulfur", "sulfuric-acid", "advanced-oil-processing"} <= recipes


def test_research_plan_passes_the_resource_set_through():
    gd = gamedata.load()
    start = techstate.TechState.from_spec(gd, "start")
    plan = lp.research_plan(
        gd, start, ["chemical-science-pack"], labs=4, resources=gd.planet_resources("nauvis")
    )
    assert plan.factory.status == "optimal"
    assert set(plan.factory.raw_inputs) <= gd.planet_resources("nauvis") | {"water"}
