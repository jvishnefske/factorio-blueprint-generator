"""Unit tests for the mission compiler (live/compiler.py).

The headline tests are the end-to-end ones: M1, M2 and M3 are compiled from
the game data and then *executed* in the offline simulator, and every step has
to verify. That is what makes the compiler's arithmetic (how much ore to mine,
how much coal a furnace load needs, which tile a drill's output lands on)
checkable without hours of live play.
"""

import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from factorio_bot import gamedata, techstate  # noqa: E402
from live import compiler as co  # noqa: E402
from live.engine import Engine  # noqa: E402
from live.simworld import SimMap, SimWorld  # noqa: E402

GD = gamedata.load()


def run(through: str):
    """Compile a milestone and execute it in the simulator."""
    mission = co.compile_mission(terrain=SimMap.nauvis_like(), gd=GD, through=through)
    world = SimWorld(gd=GD, sim_map=SimMap.nauvis_like())
    engine = Engine(world, log=lambda *_: None, clock=lambda: world.time, sleep=world.advance)
    return mission, world, engine.run(mission)


# -- ground allocation --------------------------------------------------------


def test_sitebook_never_hands_out_the_same_ground_twice():
    terrain = SimMap(resources={(5, 5): "iron-ore"}, water={(-3, 0)})
    book = co.SiteBook(terrain)
    first = book.reserve(2, 2, near=(0, 0), pad=0)
    second = book.reserve(2, 2, near=(0, 0), pad=0)
    assert first != second
    tiles_a = {(first[0] + i, first[1] + j) for i in range(2) for j in range(2)}
    tiles_b = {(second[0] + i, second[1] + j) for i in range(2) for j in range(2)}
    assert not tiles_a & tiles_b


def test_sitebook_avoids_water_and_resources():
    terrain = SimMap(resources={(x, 0): "iron-ore" for x in range(-2, 3)}, water={(0, 2)})
    book = co.SiteBook(terrain)
    tile = book.reserve(1, 1, near=(0, 0), pad=0)
    assert tile not in terrain.water and tile not in terrain.resources
    assert book.blocked((0, 0)) and book.blocked((0, 2))
    assert not book.blocked((0, 0), avoid_resources=False)


def test_sitebook_reports_the_clutter_to_clear():
    terrain = SimMap(trees={(1, 1): "tree-01"}, rocks={(2, 2): "big-rock"})
    book = co.SiteBook(terrain)
    found = book.natural_in(0, 0, 4, 4)
    assert found == [((1, 1), "tree-01"), ((2, 2), "big-rock")]
    assert book.natural_in(10, 10, 2, 2) == []


def test_sitebook_refuses_when_nothing_fits():
    terrain = SimMap(water={(x, y) for x in range(-5, 6) for y in range(-5, 6)})
    book = co.SiteBook(terrain)
    with pytest.raises(co.CompileError, match="no free"):
        book.reserve(2, 2, near=(0, 0), limit=3)


def test_drill_sites_need_the_whole_footprint_on_solid_ore():
    patch = {(x, y): "iron-ore" for x in range(0, 4) for y in range(0, 2)}
    book = co.SiteBook(SimMap(resources=patch))
    sites = book.drill_sites(GD, "iron-ore", "burner-mining-drill", 2, near=(0, 0))
    assert len(sites) == 2
    for x0, y0 in sites:
        assert all((x0 + i, y0 + j) in patch for i in range(2) for j in range(2))
    with pytest.raises(co.CompileError, match="only 0/1"):
        book.drill_sites(GD, "iron-ore", "burner-mining-drill", 1, near=(0, 0))


def test_drill_sites_on_a_fluid_patch_need_only_the_one_tile():
    patch = {(0, 0): "crude-oil", (6, 0): "crude-oil"}
    book = co.SiteBook(SimMap(resources=patch))
    # A 3x3 pumpjack cannot be fully covered by a single oil tile.
    with pytest.raises(co.CompileError):
        book.drill_sites(GD, "crude-oil", "pumpjack", 1, near=(0, 0))
    sites = book.drill_sites(GD, "crude-oil", "pumpjack", 2, near=(0, 0), full_coverage=False)
    assert sorted(sites) == [(0, 0), (6, 0)]


def test_drill_sites_can_report_a_shortfall_instead_of_failing():
    book = co.SiteBook(SimMap(resources={(0, 0): "coal"}))
    sites = book.drill_sites(
        GD, "coal", "burner-mining-drill", 4, near=(0, 0), full_coverage=False, allow_short=True
    )
    assert sites == [(0, 0)]


# -- hand crafting ------------------------------------------------------------


def start_tech():
    return techstate.TechState(gd=GD, researched=frozenset())


def test_handcraft_resolves_to_mined_and_smelted_inputs():
    plan = co.handcraft(GD, start_tech(), {"stone-furnace": 2})
    assert plan.crafts == [("stone-furnace", 2)]
    assert plan.mine == {"stone": 10}
    assert plan.smelt == {} and plan.missing == {}


def test_handcraft_recurses_and_stops_at_plates():
    tech = techstate.TechState(gd=GD, researched=frozenset({"steam-power", "electronics"}))
    plan = co.handcraft(GD, tech, {"lab": 1})
    recipes = [name for name, _ in plan.crafts]
    # Deepest first: the cable and circuits before the lab itself.
    assert recipes.index("copper-cable") < recipes.index("electronic-circuit")
    assert recipes.index("electronic-circuit") < recipes.index("lab")
    assert set(plan.smelt) <= {"iron-plate", "copper-plate"}
    assert plan.smelt["iron-plate"] > 0 and plan.smelt["copper-plate"] > 0
    assert plan.mine == {} and plan.missing == {}


def test_handcraft_spends_stock_first():
    plan = co.handcraft(GD, start_tech(), {"stone-furnace": 2}, stock={"stone": 7})
    assert plan.mine == {"stone": 3}
    nothing = co.handcraft(GD, start_tech(), {"stone-furnace": 1}, stock={"stone-furnace": 4})
    assert nothing.crafts == [] and nothing.mine == {}


def test_handcraft_reports_what_it_cannot_make_by_hand():
    plan = co.handcraft(GD, start_tech(), {"electronic-circuit": 1})
    # Locked until electronics is triggered, so there is no hand route yet.
    assert plan.missing == {"electronic-circuit": 1}


def test_handcraft_banks_the_overshoot_of_a_multi_output_recipe():
    tech = techstate.TechState(gd=GD, researched=frozenset({"electronics", "steam-power"}))
    plan = co.handcraft(GD, tech, {"copper-cable": 3})
    # The recipe makes 2 at a time, so two crafts cover 3 and one is left over.
    assert plan.crafts == [("copper-cable", 2)]
    assert plan.smelt == {"copper-plate": 2}


def test_smelting_ore_walks_the_plate_chain():
    assert co.smelting_ore(GD, {"iron-plate": 10}) == {"iron-ore": 10}
    assert co.smelting_ore(GD, {"copper-plate": 7}) == {"copper-ore": 7}
    # Steel is five iron plates, which are themselves five iron ore.
    assert co.smelting_ore(GD, {"steel-plate": 2}) == {"iron-ore": 10}
    assert co.smelting_ore(GD, {}) == {}


def test_fuel_arithmetic_comes_from_the_fuel_value():
    comp = co.Compiler(terrain=SimMap.nauvis_like(), gd=GD)
    # A stone furnace at 90 kW smelting 50 plates x 3.2 s burns 14.4 MJ = 3.6
    # coal; round up and keep a spare.
    assert comp.fuel_for(50 * 3.2, 90_000) == 6
    assert comp.fuel_for(0, 90_000) == 2  # never less than a couple
    assert comp.drill_rate("burner-mining-drill", "iron-plate") == 0.25
    with pytest.raises(co.CompileError):
        comp.drill_rate("burner-mining-drill", "electronic-circuit")


# -- geometry helpers ---------------------------------------------------------


def test_drill_output_tile_and_furnace_site():
    comp = co.Compiler(terrain=SimMap.nauvis_like(), gd=GD)
    out = comp._drill_output_tile((19, -4))
    assert out == (19, -5)
    site = comp._furnace_site_for(out)
    tiles = [(site[0] + i, site[1] + j) for i in range(2) for j in range(2)]
    assert out in tiles


# -- compiled missions --------------------------------------------------------


def test_m1_mission_shape():
    mission = co.compile_mission(terrain=SimMap.nauvis_like(), gd=GD, through="M1")
    mission.validate()
    kinds = {s.kind for s in mission.steps}
    # The M1 exit test has to exercise every primitive the later milestones use.
    assert {"walk", "mine", "craft", "place", "insert", "take", "rotate"} <= kinds
    assert all(s.milestone == "M1" for s in mission.steps)
    assert all(s.expect for s in mission.steps)
    # The furnace recipe read-back is in there (configuration, from memory).
    assert any(c.kind == "entity_recipe" for s in mission.steps for c in s.expect), (
        "no recipe read-back in M1"
    )


def test_m1_runs_in_the_simulator():
    mission, world, report = run("M1")
    assert report.ok, report.summary()
    assert report.counts["verified"] == len(mission)
    assert world.inventory.get("iron-plate", 0) >= 8
    assert world.time < 300  # a couple of minutes of game time


def test_m2_reaches_a_hundred_plates():
    mission, world, report = run("M2")
    assert report.ok, report.summary()
    assert world.inventory.get("iron-plate", 0) >= 100
    # Burner drills feeding stone furnaces, all hand-fuelled.
    drills = [e for e in world.entities if e.name == "burner-mining-drill"]
    furnaces = [e for e in world.entities if e.name == "stone-furnace"]
    assert len(drills) >= 2 and len(furnaces) >= 4
    assert any(e.recipe == "iron-plate" for e in furnaces)
    assert mission.meta["milestones"] == ["M1", "M2"]


def test_m3_powers_a_lab_and_finishes_the_first_research():
    mission, world, report = run("M3")
    assert report.ok, report.summary()
    assert {"steam-power", "electronics", "automation-science-pack"} <= world.researched
    assert "automation" in world.researched
    assert "electric-mining-drill" in world.researched
    # The steam chain is standing and the lab ran off it.
    assert any(e.name == "steam-engine" for e in world.entities)
    assert any(e.name == "offshore-pump" for e in world.entities)
    assert world.nominal_power() >= 900_000


def test_trigger_techs_are_waited_for_not_queued():
    mission = co.compile_mission(terrain=SimMap.nauvis_like(), gd=GD, through="M3")
    queued = {s.params["tech"] for s in mission.steps if s.kind == "research"}
    # 2.0 grants these for doing something; they are never queued in a lab.
    assert not queued & {"steam-power", "electronics", "automation-science-pack"}
    assert "automation" in queued
    waited = {
        c.args["tech"]
        for s in mission.steps
        if s.kind == "wait"
        for c in s.expect
        if c.kind == "researched"
    }
    assert {"steam-power", "electronics", "automation-science-pack"} <= waited


def test_compile_rejects_an_unknown_milestone():
    with pytest.raises(co.CompileError, match="unknown milestone"):
        co.compile_mission(terrain=SimMap.nauvis_like(), gd=GD, through="M11")


def test_compiler_does_not_mutate_the_map_it_was_given():
    terrain = SimMap.nauvis_like()
    before = dict(terrain.trees)
    co.compile_mission(terrain=terrain, gd=GD, through="M2")
    assert terrain.trees == before


def test_mission_meta_records_the_plan_and_the_gaps():
    mission = co.compile_mission(terrain=SimMap.nauvis_like(), gd=GD, through="M3")
    meta = mission.meta
    assert meta["planet"] == "nauvis"
    assert meta["factory_machines"] > 0
    assert meta["lab_hours"] > 0
    assert "rocket-silo" in meta["research_techs"]
    assert isinstance(meta["layout_gaps"], list)
    assert any("research plan" in note for note in meta["notes"])


def test_m10_compiles_all_the_way_to_a_launch():
    """The whole run compiles: every milestone builder, ending in a launch."""
    mission = co.compile_mission(terrain=SimMap.nauvis_like(), gd=GD, through="M10")
    mission.validate()
    assert mission.meta["milestones"] == [
        "M1",
        "M2",
        "M3",
        "M5",
        "M6",
        "M7",
        "M8",
        "M4",
        "M9",
        "M10",
    ]
    kinds = {s.kind for s in mission.steps}
    assert {"place", "set_recipe", "research", "wait", "launch", "stamp"} <= kinds
    # The finish line: a silo, its recipe, the 50 parts and the launch.
    launches = [s for s in mission.steps if s.kind == "launch"]
    assert len(launches) == 1
    assert launches[0].params["cargo"] == co.LAUNCH_CARGO
    assert any(c.kind == "rockets_launched" for c in launches[0].expect)
    parts = GD.silos["rocket-silo"]["rocket_parts_required"]
    assert any(
        c.kind == "entity_contains"
        and c.args["item"] == "rocket-part"
        and c.args["at_least"] == parts
        for s in mission.steps
        for c in s.expect
    )
    assert any(s.params.get("recipe") == "rocket-part" for s in mission.steps)
    # Oil and chemistry are built, and flagged as logistics the layout engine
    # cannot route.
    assert "oil-and-chemistry" in mission.meta["layout_gaps"]
    assert any(m["name"] == "oil-and-chemistry" for m in mission.meta["modules"])
    # Research runs through the LP's order and reaches the silo technology.
    researched = {s.params["tech"] for s in mission.steps if s.kind == "research"}
    assert "rocket-silo" in researched
    assert "construction-robotics" in researched
    # Every step still carries a read-back.
    assert all(s.expect for s in mission.steps)
    assert len(mission.steps) > 1000


def test_m10_blueprint_pipeline_comes_after_blue_science():
    """R4's gate: no blueprint stamp before construction-robotics is researched."""
    mission = co.compile_mission(terrain=SimMap.nauvis_like(), gd=GD, through="M10")
    ids = [s.id for s in mission.steps]
    stamp = next(i for i, s in enumerate(mission.steps) if s.kind == "stamp")
    robotics = next(
        i
        for i, s in enumerate(mission.steps)
        if s.kind == "research" and s.params["tech"] == "construction-robotics"
    )
    assert robotics < stamp, f"stamp at {ids[stamp]} precedes construction-robotics"


def test_smeltery_is_sized_for_the_whole_plan_not_per_pack():
    """One smelting column, sized from the LP's ore intake.

    A per-pack smeltery starves: all modules draw from the same pool, so the
    first consumer takes the plates and the later science never flows (that is
    exactly what an earlier simulator run showed).
    """
    comp = co.Compiler(terrain=SimMap.nauvis_like(), gd=GD)
    mission = comp.compile(through="M6")
    iron = [m for m in mission.meta["modules"] if m["name"].startswith("smelting-iron-plate")]
    assert len(iron) == 1, "more than one iron smeltery was built"
    # The research plan needs about 4.9 iron ore/s; the smeltery carries that
    # plus a hand-crafting allowance, and the installed rate is tracked so a
    # later consumer only adds the shortfall.
    assert 6.0 < comp.smelter_rate["iron-plate"] < 12.0
    assert 3.5 < comp.smelter_rate["copper-plate"] < 6.0
    # The ore mining tracks the smelting it has to feed.
    assert comp.mining_rate["iron-ore"] >= comp.smelter_rate["iron-plate"] * 0.9
    note = next(n for n in mission.meta["notes"] if "of iron-plate" in n)
    assert "smeltery: +" in note
