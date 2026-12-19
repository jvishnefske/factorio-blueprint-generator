"""Whole-mission simulator runs (``-m slow``): minutes of wall clock, no game.

These are the gate that a compiled mission is *coherent* — enough ore, enough
power, the right tech order, the right recipes — before anyone spends hours
running it live. They are marked slow because each one executes thousands of
steps over hours of modelled game time; the fast suite in test_compiler.py
covers M1-M3, which run in under a second.
"""

import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from factorio_bot import gamedata  # noqa: E402
from live import compiler as co  # noqa: E402
from live.engine import Engine  # noqa: E402
from live.simworld import SimMap, SimWorld  # noqa: E402

GD = gamedata.load()


def run(through: str):
    mission = co.compile_mission(terrain=SimMap.nauvis_like(), gd=GD, through=through)
    world = SimWorld(gd=GD, sim_map=SimMap.nauvis_like())
    engine = Engine(world, log=lambda *_: None, clock=lambda: world.time, sleep=world.advance)
    report = engine.run(mission)
    failures = [
        (r.step_id, r.kind, r.detail, [c["detail"] for c in r.checks])
        for r in report.results
        if r.status not in ("verified", "skipped")
    ]
    return mission, world, report, failures


@pytest.mark.slow
def test_m5_automates_red_science():
    """Coal loop -> steam power -> electric mining -> plates -> red packs."""
    mission, world, report, failures = run("M5")
    assert not failures, failures
    assert report.ok, report.summary()
    # Logistics v1: the packs ride a belt past the labs into the chest the
    # M5 checkpoint reads; none of them goes through the bus.
    check = next(
        s
        for s in mission.steps
        if s.kind == "checkpoint" and s.params["name"] == "m5-red-automated"
    )
    chest = world.entity_at(check.expect[0].args["x"], check.expect[0].args["y"])
    assert chest.belted
    assert chest.inputs.get("automation-science-pack", 0) >= 20
    assert world.bus.get("automation-science-pack", 0) == 0
    # The bootstrap chain the model forces: a connected burner drill on coal
    # fuels itself off the bus, the coal runs the boilers, the boilers power
    # the electric drills.
    assert world.bus.get("coal", 0) > 100
    assert any(e.name == "electric-mining-drill" for e in world.entities)
    assert world.power_capacity > 0
    assert "automation" in world.researched
    assert world.time < 4 * 3600  # red science inside four modelled hours


@pytest.mark.slow
def test_m8_reaches_blue_science_at_rate():
    """Oil, chemistry, blue science and the research that needs them."""
    mission, world, report, failures = run("M8")
    assert not failures, failures
    assert report.ok, report.summary()
    assert world.bus.get("chemical-science-pack", 0) >= 10
    assert world.fluids.get("crude-oil", 0) > 0
    assert {"plastics", "sulfur-processing", "chemical-science-pack"} <= world.researched
    assert "construction-robotics" in world.researched
    # The mall and the first roboport are up, which is what M4 and M9 need.
    assert any(e.name == "roboport" for e in world.entities)
    # ...and the mall keeps making them. This used to read the bus the moment
    # the mission ended, which only held because the old plan reached M8's end
    # late enough for spares to pile up (5 on the bus at t=56656 s). With the
    # hand-craft cell the run gets there 8083 s sooner and takes the mall's
    # first roboport as it appears, so give the factory half an hour.
    world.advance(1800)
    assert world.bus.get("roboport", 0) >= 1


@pytest.mark.slow
def test_m10_launches_a_rocket():
    """The whole run: every milestone, ending with a rocket off the ground.

    This was an xfail blamed on hand-craft stock drift. The measured causes
    (tests/test_m9_strand.py, test_simworld.py) were a monitor chest that could
    not show steel-plate (the 17th kind on a 16-slot chest), a mall making
    rocket silos until the bus held ten, a stamped module left in the projected
    stock, construction bots stopping at the first ghost they had no item for,
    and a silo whose rocket parts the model never reported.
    """
    mission, world, report, failures = run("M10")
    assert not failures, failures
    assert report.ok, report.summary()
    assert world.rockets_launched >= 1
    assert any("rocket launched" in event for event in world.events)
    assert "rocket-silo" in world.researched
    silo = next(e for e in world.entities if e.name == "rocket-silo")
    assert silo.recipe == "rocket-part"
    assert world.production.get("rocket-part", 0) >= 50


@pytest.mark.slow
def test_the_lp_build_order_launches_a_rocket_sooner_than_the_default():
    """--planner lp on the model map: every step verified, a rocket launched,
    and before the default compiler's 61538 s (live/PROGRESS.md, session 7:
    the LP plan launched at 48544 s on the same map)."""
    from live.buildorder import PlannedCompiler

    mission = PlannedCompiler(terrain=SimMap.nauvis_like(), gd=GD).compile(through="M10")
    world = SimWorld(gd=GD, sim_map=SimMap.nauvis_like())
    engine = Engine(world, log=lambda *_: None, clock=lambda: world.time, sleep=world.advance)
    report = engine.run(mission)
    failures = [r.step_id for r in report.results if r.status not in ("verified", "skipped")]
    assert not failures, failures
    assert world.rockets_launched >= 1
    assert world.time < 61538
