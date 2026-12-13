"""The time-indexed build-order MILP (factorio_bot/buildplan.py), on toy problems.

Each test pins one property the speedrun front-end relies on: a plan never
builds before its technology, never mines more than a patch holds, pays for
everything out of stock, fits the character's time, and is deterministic.
"""

import math
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from factorio_bot import buildplan as bp  # noqa: E402

SITES = [
    bp.Site("base", 0, 0),
    bp.Site("near", 20, 0, "iron-ore", ore=2000, slots=4),
    bp.Site("far", 150, 0, "iron-ore", ore=1e6, slots=20),
]


def toy(**over) -> bp.Problem:
    actions = [
        bp.Action(
            "mine-near",
            "near",
            cost={"iron-plate": 10},
            labour=20,
            rates={"iron-ore": 0.5},
            ore=0.5,
            max_units=4,
        ),
        bp.Action(
            "mine-far",
            "far",
            cost={"iron-plate": 10},
            labour=20,
            rates={"iron-ore": 0.5},
            ore=0.5,
            max_units=20,
        ),
        bp.Action(
            "smelt",
            "base",
            cost={"iron-plate": 5},
            labour=10,
            rates={"iron-ore": -0.625, "iron-plate": 0.625},
            max_units=30,
            initial=1,
        ),
        bp.Action(
            "red",
            "base",
            cost={"iron-plate": 20},
            labour=30,
            rates={"iron-plate": -0.4, "red": 0.2},
            power=75e3,
            max_units=10,
        ),
        bp.Action(
            "lab",
            "base",
            cost={"iron-plate": 30},
            labour=15,
            lab_speed=1.0,
            power=60e3,
            max_units=10,
        ),
        bp.Action("steam", "base", cost={"iron-plate": 40}, labour=40, power=-900e3, max_units=5),
        bp.Action(
            "green",
            "base",
            cost={"iron-plate": 50},
            labour=30,
            rates={"iron-plate": -1, "green": 0.1},
            techs=frozenset({"logistic"}),
            power=75e3,
            max_units=10,
        ),
    ]
    techs = [
        bp.Tech("logistic", packs={"red": 75}, work=75 * 5),
        bp.Tech("t2", frozenset({"logistic"}), packs={"red": 200, "green": 200}, work=200 * 30),
    ]
    goals = [
        bp.Goal("G1", 1, techs=frozenset({"logistic"})),
        bp.Goal("rocket", 10, techs=frozenset({"t2"})),
    ]
    kw = dict(stock={"iron-plate": 100}, period=300, periods=40)
    kw.update(over)
    return bp.Problem(actions, techs, goals, SITES, **kw)


@pytest.fixture(scope="module")
def plan():
    return bp.solve(toy())


def built_by(plan, name, t):
    return sum(plan.builds[name][:t])


def test_the_toy_plan_meets_every_goal_in_order(plan):
    assert plan.status == "optimal"
    assert plan.goal_times["G1"] <= plan.goal_times["rocket"] < math.inf
    assert plan.research_done["logistic"] < plan.research_done["t2"]
    assert plan.as_dict()["research_order"] == ["logistic", "t2"]


def test_nothing_is_built_before_its_technology(plan):
    done = plan.research_done["logistic"]
    first_green = next(t for t, n in enumerate(plan.builds["green"], 1) if n)
    assert first_green > done
    # ...and research never starts before its prerequisite is done.
    assert plan.research_start["t2"] > plan.research_done["logistic"]


def test_labs_and_power_come_before_what_needs_them(plan):
    first_lab = next(t for t, n in enumerate(plan.builds["lab"], 1) if n)
    assert plan.research_start["logistic"] > first_lab
    for t in range(1, 41):
        draw = 75e3 * plan.running["red"][t - 1] + 60e3 * plan.running["lab"][t - 1]
        draw += 75e3 * plan.running["green"][t - 1]
        assert draw <= 900e3 * plan.running["steam"][t - 1] + 1e-3


def test_the_plan_pays_for_its_builds_out_of_what_it_made(plan):
    p = toy()
    stock = dict(p.stock)
    by = {a.name: a for a in p.actions}
    for t in range(1, p.periods + 1):
        for name, a in by.items():
            for item, rate in a.rates.items():
                stock[item] = stock.get(item, 0.0) + p.period * rate * plan.running[name][t - 1]
            for item, cost in a.cost.items():
                stock[item] = stock.get(item, 0.0) - cost * plan.builds[name][t - 1]
        # research packs leave stock as it progresses; ignore them here, so the
        # check is only that builds never overdraw (packs only make it tighter)
        assert all(v >= -1e-6 for k, v in stock.items() if k == "iron-plate"), (t, stock)


def test_a_small_patch_is_never_mined_past_its_ore(plan):
    mined = sum(300 * 0.5 * u for u in plan.running["mine-near"])
    assert mined <= 2000 + 1e-6
    assert sum(plan.builds["mine-near"]) <= 4


def test_the_character_has_time_for_each_period(plan):
    p = toy()
    by = {a.name: a for a in p.actions}
    for t in range(1, p.periods + 1):
        labour = sum(by[n].labour * plan.builds[n][t - 1] for n in by)
        sites = {by[n].site for n in by if plan.builds[n][t - 1]}
        trips = sum(p.trip_seconds(s) for s in sites)
        assert labour + trips <= 0.9 * 300 + 1e-6


def test_the_plan_is_deterministic(plan):
    again = bp.solve(toy())
    assert again.as_dict() == plan.as_dict()


def test_orders_queue_research_first_and_tour_the_sites(plan):
    orders = plan.orders
    kinds = [(o.period, o.kind) for o in orders]
    assert kinds == sorted(kinds, key=lambda pk: (pk[0], pk[1] != "research"))
    assert {o.name for o in orders if o.kind == "research"} == {"logistic", "t2"}
    # Every build unit appears once, in its period.
    for name, per in plan.builds.items():
        assert sum(o.units for o in orders if o.name == name) == sum(per)
    d = plan.as_dict()
    assert d["orders"][0]["period"] >= 1 and "site" in next(
        o for o in d["orders"] if o["kind"] == "build"
    )
    assert plan.walk_seconds > 0 and plan.labour_seconds > 0


def test_order_builds_visits_the_nearest_site_first():
    p = toy()
    builds = {a.name: [0] * p.periods for a in p.actions}
    builds["mine-far"][0] = 1
    builds["mine-near"][0] = 1
    builds["red"][0] = 1
    orders, walk = bp.order_builds(p, builds, {}, {})
    assert [o.site for o in orders] == ["base", "near", "far"]
    assert walk == pytest.approx(150 / bp.WALK_TILES_PER_SECOND)


def test_an_unreachable_goal_is_reported_as_never_met():
    p = toy(periods=3)
    plan = bp.solve(p)
    assert plan.goal_times["rocket"] == math.inf
    assert plan.as_dict()["goal_times_s"]["rocket"] is None


def test_an_impossible_problem_raises():
    p = toy()
    p.actions = [bp.Action("x", "base", cost={"unobtainium": 1}, initial=0, max_units=1)]
    p.goals = [bp.Goal("g", units={"x": 1})]
    p.techs = []
    plan = bp.solve(p)
    assert plan.goal_times["g"] == math.inf
    # A unit that already stands but needs a technology nobody can research:
    # no plan can satisfy that.
    p.actions = [bp.Action("x", "base", initial=1, max_units=1, techs=frozenset({"never"}))]
    p.techs = [bp.Tech("never", packs={"unobtainium": 1}, work=1)]
    with pytest.raises(bp.PlanError):
        bp.solve(p)


def test_item_goals_count_cumulative_production():
    p = toy()
    p.goals = [bp.Goal("reds", produced={"red": 50})]
    plan = bp.solve(p)
    t = int(plan.goal_times["reds"] / p.period)
    made = sum(300 * 0.2 * u for u in plan.running["red"][:t])
    assert made >= 50 - 0.01  # running units are reported to 4 decimals


def test_site_lookup_and_trip_cost():
    p = toy()
    assert p.site("far").ore == 1e6
    with pytest.raises(KeyError):
        p.site("nowhere")
    assert p.trip_seconds("near") == pytest.approx(40 / bp.WALK_TILES_PER_SECOND)
    assert bp.Order(period=1, kind="research", name="x").as_dict() == {
        "period": 1,
        "kind": "research",
        "name": "x",
    }


def test_an_always_on_module_runs_the_moment_it_stands_so_it_must_be_fed():
    p = toy()
    p.actions = [
        bp.Action(
            "smelt",
            "base",
            rates={"iron-ore": -1.0, "iron-plate": 1.0},
            initial=1,
            always_on=True,
            max_units=1,
        ),
        bp.Action("mine", "far", rates={"iron-ore": 1.0}, ore=1.0, initial=1, max_units=1),
    ]
    p.techs, p.goals = [], [bp.Goal("plates", produced={"iron-plate": 100})]
    plan = bp.solve(p)
    assert all(u == 1.0 for u in plan.running["smelt"])
    # On the small patch the ore runs out mid-plan and the smelter would
    # starve: no plan exists, rather than one that pretends it idles.
    p.actions[1] = bp.Action(
        "mine", "near", rates={"iron-ore": 1.0}, ore=1.0, initial=1, max_units=1
    )
    with pytest.raises(bp.PlanError):
        bp.solve(p)


def test_a_once_cost_is_paid_with_the_first_unit_only():
    p = toy()
    p.actions = [
        bp.Action("smelt", "base", rates={"iron-plate": 1.0}, initial=1, max_units=1),
        bp.Action(
            "cell",
            "base",
            cost={"iron-plate": 10},
            once_cost={"iron-plate": 500},
            rates={"iron-plate": -0.1, "red": 0.1},
            max_units=3,
            always_on=True,
        ),
    ]
    p.techs = []
    p.stock = {}
    p.goals = [bp.Goal("three", units={"cell": 3})]
    plan = bp.solve(p)
    first = next(t for t, n in enumerate(plan.builds["cell"], 1) if n)
    # 500 plates of buffer plus 10 per cell at 1 plate/s: not in the first period
    assert first >= 2
    assert sum(plan.builds["cell"]) == 3
    # Without the buffer the first cell goes down at once.
    p.actions[1] = bp.Action(
        "cell", "base", cost={"iron-plate": 10}, rates={"iron-plate": -0.1, "red": 0.1}, max_units=3
    )
    assert next(t for t, n in enumerate(bp.solve(p).builds["cell"], 1) if n) == 1
