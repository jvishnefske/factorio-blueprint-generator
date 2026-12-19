"""The LP build-order front-end (live/buildorder.py, ``speedrun.py --planner lp``).

Compiles run on a coarse grid (one-hour periods) so the MILP solves in
seconds; the real front-end uses half-hour periods. The properties checked are
the ones the plan must have whatever the grid: nothing built before its
technology, research queued only behind its prerequisites, ore never mined
past what a patch holds, M1-M3 untouched, and the same plan every time.
"""

import json
import math
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from factorio_bot import gamedata  # noqa: E402
from live import buildorder as bo  # noqa: E402
from live import compiler as co  # noqa: E402
from live import speedrun  # noqa: E402
from live.simworld import SimMap  # noqa: E402

GD = gamedata.load()
COARSE = dict(period=3600.0, periods=20, mip_gap=0.02)


def planned(through="M5", terrain=None, **kw):
    c = bo.PlannedCompiler(terrain=terrain or SimMap.nauvis_like(), gd=GD, **{**COARSE, **kw})
    return c, c.compile(through=through)


@pytest.fixture(scope="module")
def m5():
    return planned("M5")


def test_m1_to_m3_are_the_default_compilers():
    _, lp = planned("M3")
    default = co.Compiler(terrain=SimMap.nauvis_like(), gd=GD).compile(through="M3")
    assert [s.as_dict() for s in lp.steps] == [s.as_dict() for s in default.steps]
    assert lp.meta["build_plan"] is None


def test_the_plan_never_builds_before_its_technology(m5):
    c, mission = m5
    plan, problem = c.build_plan, c.build_problem
    actions = {a.name: a for a in problem.actions}
    for order in plan.orders:
        if order.kind != "build":
            continue
        for tech in actions[order.name].techs:
            assert tech in problem.researched or plan.research_done[tech] < order.period, (
                order.name,
                tech,
            )
    assert mission.meta["planner"] == "lp"
    assert mission.meta["build_plan"]["orders"]


def test_research_is_queued_only_behind_its_prerequisites(m5):
    _, mission = m5
    known = set(co.Config().researched) | {"steam-power", "electronics"}
    for step in mission.steps:
        if step.kind == "research":
            tech = step.params["tech"]
            for pre in GD.techs[tech].prerequisites:
                assert pre in known, (tech, pre)
            known.add(tech)
        for cond in step.expect:
            if cond.kind == "researched":
                known.add(cond.args["tech"])


def test_the_m5_checkpoint_is_the_default_one(m5):
    _, mission = m5
    names = [s.params["name"] for s in mission.steps if s.kind == "checkpoint"]
    assert names[-1] == "m5-red-automated"
    assert mission.steps[-1].milestone == "M5"


def test_the_same_map_gives_the_same_plan(m5):
    _, mission = m5
    _, again = planned("M5")
    assert again.to_json() == mission.to_json()


def test_unknown_milestone_is_refused():
    with pytest.raises(co.CompileError):
        bo.PlannedCompiler(terrain=SimMap.nauvis_like(), gd=GD).compile(through="M11")


def test_patches_carry_their_ore_and_drop_specks():
    terrain = SimMap(
        resources={
            **{(x, y): "iron-ore" for x in range(10) for y in range(10)},
            (50, 50): "iron-ore",  # a one-tile speck
            (60, 60): "crude-oil",  # one well is a site
        },
        amounts={(x, y): 100 for x in range(10) for y in range(10)},
    )
    sites = bo.patch_sites(terrain, (0.0, 0.0))
    assert [s.resource for s in sites] == ["crude-oil", "iron-ore"]
    iron = sites[1]
    assert iron.ore == 100 * 100 and iron.slots == 100 // 12
    assert (iron.x, iron.y) == (5.0, 5.0)
    assert math.isinf(sites[0].ore) and sites[0].slots == 1


def test_a_finite_patch_is_never_mined_past_its_ore():
    terrain = SimMap.nauvis_like(ore={"iron-ore": 40, "copper-ore": 40})
    c, _ = planned("M5", terrain=terrain)
    plan, problem = c.build_plan, c.build_problem
    for site in problem.sites:
        if site.resource and not math.isinf(site.ore):
            mined = sum(
                problem.period * a.ore * sum(plan.running[a.name])
                for a in problem.actions
                if a.site == site.name
            )
            assert mined <= site.ore * (1 + 1e-4), site.name  # running is rounded to 4 places


def test_unlocking_techs():
    assert bo.unlocking_techs(GD, ["logistic-science-pack"]) == {"logistic-science-pack"}
    assert bo.unlocking_techs(GD, ["iron-gear-wheel", "no-such-recipe"]) == frozenset()


def test_the_catalogue_sizes_a_science_cell_to_one_final_machine(m5):
    c, _ = m5
    red = next(a for a in c.build_problem.actions if a.name == "science:automation-science-pack")
    # one assembling machine 1 on a 5 s recipe
    assert red.params["rate"] == pytest.approx(0.1)
    assert red.once_cost and red.always_on
    blocks = {a.name for a in c.build_problem.actions if a.kind == "block"}
    assert blocks == {"block:oil", "block:mall", "block:m4", "block:rocket", "block:silo"}


def test_raw_plates_follows_machine_recipes(m5):
    c, _ = m5
    engine = c.catalogue.raw_plates("engine-unit", 1)
    assert set(engine) == {"iron-plate", "steel-plate"}
    assert c.catalogue.raw_plates("crude-oil", 5) == {}
    assert c.catalogue.raw_plates("plastic-bar", 2) == {"plastic-bar": 2}


def test_the_cli_selects_the_planner(monkeypatch, tmp_path):
    seen = {}

    def fake(self, through="M10"):
        seen["cls"] = type(self).__name__
        return co.Compiler(terrain=SimMap.nauvis_like(), gd=GD).compile(through="M1")

    monkeypatch.setattr(bo.PlannedCompiler, "compile", fake)
    out = tmp_path / "m.json"
    assert speedrun.main(["compile", "--planner", "lp", "--out", str(out)]) == 0
    assert seen["cls"] == "PlannedCompiler"
    assert json.loads(out.read_text())["steps"]


@pytest.fixture(scope="module")
def m10():
    return planned("M10")


def test_the_whole_run_compiles_with_every_checkpoint_in_the_default_order(m10):
    c, mission = m10
    names = [s.params["name"] for s in mission.steps if s.kind == "checkpoint"]
    assert names[4:] == [
        "m5-red-automated",
        "m6-green-automated",
        "m7-oil",
        "m8-blue-automated",
        "m4-blueprint-pipeline",
        "m9-rocket-silo-researched",
        "m10-rocket-launched",
    ]
    assert c.reached == bo.MILESTONES
    assert any(s.kind == "launch" for s in mission.steps)
    # The plan's blocks all ran, the silo last.
    blocks = [o.name for o in c.build_plan.orders if o.name.startswith("block:")]
    assert blocks[-1] == "block:silo" and len(set(blocks)) == 5
    # Research is queued, not waited out one by one: between queuing a tech
    # and waiting for it the run keeps building (the default compiler waits
    # for each tech the moment it queues it).
    pos = {}
    for n, step in enumerate(mission.steps):
        if step.kind == "research":
            pos.setdefault(step.params["tech"], n)
    gaps = []
    for n, step in enumerate(mission.steps):
        if step.kind == "wait" and len(step.expect) == 1 and step.expect[0].kind == "researched":
            tech = step.expect[0].args["tech"]
            if tech in pos and step.milestone not in ("M1", "M2", "M3"):
                gaps.append(n - pos[tech])
    assert gaps and sum(g > 10 for g in gaps) > len(gaps) / 2, gaps


def test_the_mission_records_where_the_plans_clock_starts(m5):
    """The MILP's goal times count from the end of the M5 head; the mission names
    that step so a forecast can be put on the run's clock (live/calibrate.py)."""
    _, mission = m5
    after = mission.meta["plan_starts_after"]
    ids = [s.id for s in mission.steps]
    assert after in ids and ids.index(after) < len(ids) - 1
    head = mission.steps[: ids.index(after) + 1]
    assert all(s.milestone in ("M1", "M2", "M3", "M5") for s in head)


def test_a_pack_milestone_waits_until_every_plate_it_is_made_of_is_on_the_bus():
    """CI slow job (test_the_lp_build_order...): the LP ordered red science
    before the copper column of the same period, so the M5 wait for 20 packs
    (m5-1481) went out with only iron on the bus and timed out after an hour.
    A pack milestone is ready only when its plates are smelted on the bus."""
    c = bo.PlannedCompiler(terrain=SimMap.nauvis_like(), gd=GD, **COARSE)
    assert c.plates_in("automation-science-pack") == {"iron-plate", "copper-plate"}
    assert c.plates_in("chemical-science-pack") == {"iron-plate", "copper-plate", "steel-plate"}
    c.built_units = {"science:automation-science-pack": 1, "labs": 1}
    c.smelter_built = {"iron-plate": 1.0}
    assert not c.milestone_ready("M5")
    c.smelter_built["copper-plate"] = 1.0
    assert c.milestone_ready("M5")
    c.built_units = {"science:automation-science-pack": 1}
    assert not c.milestone_ready("M5")  # and the labs, as before
