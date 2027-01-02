"""Unit tests for the mission compiler (live/compiler.py).

The headline tests are the end-to-end ones: M1, M2 and M3 are compiled from
the game data and then *executed* in the offline simulator, and every step has
to verify. That is what makes the compiler's arithmetic (how much ore to mine,
how much coal a furnace load needs, which tile a drill's output lands on)
checkable without hours of live play.
"""

import math
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from factorio_bot import gamedata, techstate  # noqa: E402
from live import compiler as co  # noqa: E402
from live.engine import Engine  # noqa: E402
from live.mission import Step  # noqa: E402
from live.simworld import (  # noqa: E402
    FACING,
    SimMap,
    SimWorld,
    footprint,
    offshore_pump_can_build,
    offshore_pump_directions,
    rotate_offset,
    walled_in,
)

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
    # A pumpjack reaches only the well under its centre: the well is the
    # middle tile of its 3x3 body (top-left one tile up and left of it).
    assert sorted(sites) == [(-1, -1), (5, -1)]


def test_drill_sites_can_report_a_shortfall_instead_of_failing():
    book = co.SiteBook(SimMap(resources={(0, 0): "coal"}))
    sites = book.drill_sites(
        GD, "coal", "burner-mining-drill", 4, near=(0, 0), full_coverage=False, allow_short=True
    )
    assert sites == [(-1, -1)]  # the one tile is in the middle of its reach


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


# -- the steam plant, turned to face the water ----------------------------------

#: Fluid connections from the 2.0.77 prototypes (base/prototypes/entity/
#: entities.lua ``pipe_connections``), for an entity facing north: where the
#: connection sits relative to the entity's centre, and the way it points.
PORTS = {
    "pump": [((0.0, 0.0), (0, 1))],
    "boiler-water": [((-1.0, 0.5), (-1, 0)), ((1.0, 0.5), (1, 0))],
    "boiler-steam": [((0.0, -0.5), (0, -1))],
    "engine": [((0.0, 2.0), (0, 1)), ((0.0, -2.0), (0, -1))],
}


def links(kind, centre, direction):
    """(tile a connection is on, tile it reaches into), turned with the entity."""
    out = []
    for (px, py), (wx, wy) in PORTS[kind]:
        for _ in range(direction // 4):
            px, py, wx, wy = -py, px, -wy, wx
        tile = (math.floor(centre[0] + px), math.floor(centre[1] + py))
        out.append((tile, (tile[0] + wx, tile[1] + wy)))
    return out


def lake(direction: int, depth: int = 6, half_width: int = 12) -> set[tuple[int, int]]:
    """A straight shore through the origin with the water on side `direction`."""
    return {
        rotate_offset(j, -k, direction)
        for k in range(1, depth + 1)
        for j in range(-half_width, half_width + 1)
    }


def plant_pieces(plant: dict) -> dict[str, tuple[str, tuple[float, float], int]]:
    """name -> (entity, centre, direction), computed the way Compiler.place does."""
    spec = {
        "pump": ("offshore-pump", plant["pump"], plant["pump_dir"]),
        "pipe": ("pipe", plant["pipe"], 0),
        "boiler": ("boiler", plant["boiler"], plant["boiler_dir"]),
        "engine": ("steam-engine", plant["engine"], plant["engine_dir"]),
        "lab": ("lab", plant["lab"], 0),
        "pole0": ("small-electric-pole", plant["poles"][0], 0),
        "pole1": ("small-electric-pole", plant["poles"][1], 0),
    }
    return {
        key: (name, GD.entity_center(name, tile[0], tile[1], facing), facing)
        for key, (name, tile, facing) in spec.items()
    }


@pytest.mark.parametrize("direction", [0, 4, 8, 12])
def test_the_steam_plant_turns_to_face_the_water(direction):
    water = lake(direction)
    comp = co.Compiler(terrain=SimMap(water=water), gd=GD)
    comp.pos = (0.5, 0.5)
    pump, facing = comp._shore_site()
    assert (pump, facing) == ((0, 0), direction)
    assert offshore_pump_can_build(water, pump, facing)
    plant = comp.steam_plant_layout(pump, facing)
    assert set(plant) == {
        "pump",
        "pump_dir",
        "pipe",
        "boiler",
        "boiler_dir",
        "engine",
        "engine_dir",
        "poles",
        "lab",
        "bbox",
    }
    assert plant["pump"] == pump and plant["pump_dir"] == direction
    assert plant["boiler_dir"] == (direction + 8) % 16
    assert plant["engine_dir"] == (4 if direction in (4, 12) else 0)

    pieces = plant_pieces(plant)
    tiles = {
        key: set(footprint(GD, name, cx, cy, facing))
        for key, (name, (cx, cy), facing) in pieces.items()
    }
    # the top-left tiles the layout names are the turned footprints' corners
    for key, tile in (("boiler", plant["boiler"]), ("engine", plant["engine"])):
        assert min(tiles[key]) == tile
    assert len(tiles["boiler"]) == 6 and len(tiles["engine"]) == 15 and len(tiles["lab"]) == 9
    # nothing in the water, nothing on top of anything else, all inside the block
    x0, y0, w, h = plant["bbox"]
    assert {w, h} == {co.Compiler.STEAM_PLANT_W, co.Compiler.STEAM_PLANT_H}
    seen: set = set()
    for key, covered in tiles.items():
        assert not covered & water, f"{key} is in the water"
        assert not covered & seen, f"{key} overlaps another piece"
        assert all(x0 <= x < x0 + w and y0 <= y < y0 + h for x, y in covered), key
        seen |= covered
    # the block is what _shore_site reserved, so nothing else is built on it
    block = {(x0 + i, y0 + j) for i in range(w) for j in range(h)}
    assert block <= comp.sites.reserved and not block & water

    # water: the pump hands it to the tile behind it (away from the lake),
    # which is the pipe, which is what one of the boiler's water ends reaches
    fx, fy = FACING[direction]
    assert plant["pipe"] == (pump[0] - fx, pump[1] - fy)
    assert links("pump", pieces["pump"][1], direction) == [(pump, plant["pipe"])]
    boiler_water = links("boiler-water", pieces["boiler"][1], plant["boiler_dir"])
    assert all(tile in tiles["boiler"] for tile, _reach in boiler_water)
    assert plant["pipe"] in [reach for _tile, reach in boiler_water]
    # steam: the boiler's outlet and one end of the engine face each other
    [(steam_tile, steam_reach)] = links("boiler-steam", pieces["boiler"][1], plant["boiler_dir"])
    engine_ends = links("engine", pieces["engine"][1], plant["engine_dir"])
    assert all(tile in tiles["engine"] for tile, _reach in engine_ends)
    assert (steam_reach, steam_tile) in engine_ends
    # power: one pole's supply area touches both the engine and the lab
    reach = GD.poles["small-electric-pole"]["supply_area"]

    def covers(pole, covered):
        px, py = pieces[pole][1]
        return any(
            abs(tx + 0.5 - px) <= reach and abs(ty + 0.5 - py) <= reach for tx, ty in covered
        )

    assert any(covers(p, tiles["engine"]) and covers(p, tiles["lab"]) for p in ("pole0", "pole1"))


def test_the_north_facing_plant_is_the_drawing_itself():
    plant = co.Compiler(terrain=SimMap(water=lake(0)), gd=GD).steam_plant_layout((10, 20))
    assert plant == {
        "pump": (10, 20),
        "pump_dir": 0,
        "pipe": (10, 21),
        "boiler": (11, 21),
        "boiler_dir": 8,
        "engine": (11, 23),
        "engine_dir": 0,
        "poles": [(14, 25), (14, 23)],
        "lab": (16, 24),
        "bbox": (10, 20, 9, 8),
    }


def test_a_corner_tile_the_game_could_face_two_ways_is_never_the_pump_site():
    """The pump turns toward the water by itself; where two directions are
    valid the game picks, not the player (measured live) - so such a tile is
    out, however close it is."""
    water = {(x, y) for x in range(-10, 11) for y in range(-10, 11) if x < 0 or y > 0}
    assert offshore_pump_directions(water, (0, 0)) == [8, 12]
    comp = co.Compiler(terrain=SimMap(water=water), gd=GD)
    comp.pos = (0.5, 0.5)
    pump, facing = comp._shore_site()
    assert pump != (0, 0)
    assert offshore_pump_directions(water, pump) == [facing]
    assert (pump, facing) == ((0, -1), 12)


def test_a_diagonal_coast_has_no_pump_tile_so_the_site_is_a_straight_shore_further_off():
    """Water touching a tile is not enough: on a staircase coast every land
    tile has a dry tile inside the 3x2 block in front of it, in every
    direction. The nearest coast here is such a staircase; the pump goes on
    the straight shore 40 tiles away instead of on the diagonal one."""
    staircase = {(x, y) for x in range(-60, 61) for y in range(-60, 61) if x + y < 0}
    # (the square it is cut from has straight edges, 60 tiles out: further than the lake)
    assert not any(
        offshore_pump_directions(staircase, (x, y))
        for x in range(-50, 51)
        for y in range(-50, 51)
        if (x, y) not in staircase
    )
    straight = {(x, y + 40) for x, y in lake(8)}
    water = staircase | straight
    comp = co.Compiler(terrain=SimMap(water=water), gd=GD)
    comp.pos = (0.5, 0.5)
    pump, facing = comp._shore_site()
    assert (pump, facing) == ((0, 40), 8)
    assert offshore_pump_directions(water, pump) == [8]


def test_no_shore_site_is_a_compile_error_not_a_guess():
    # a pond too small to face (2x2) and a lake with no free land behind it
    pond = {(0, 0), (1, 0), (0, 1), (1, 1)}
    with pytest.raises(co.CompileError, match="3x2 block of water"):
        co.Compiler(terrain=SimMap(water=pond), gd=GD)._shore_site()
    water = lake(0)
    ore = {(x, y): "iron-ore" for x in range(-30, 31) for y in range(-20, 21)}
    ore = {tile: name for tile, name in ore.items() if tile not in water}
    comp = co.Compiler(terrain=SimMap(water=water, resources=ore), gd=GD)
    with pytest.raises(co.CompileError, match="room for a steam plant"):
        comp._shore_site()


def test_the_m3_mission_places_the_pump_facing_the_lake_and_the_engine_turned():
    """nauvis_like's lake is west of the base: an east shore, a pump facing west."""
    terrain = SimMap.nauvis_like()
    mission = co.compile_mission(terrain=terrain, gd=GD, through="M3")
    placed = {
        s.params["entity"]: s.params
        for s in mission.steps
        if s.kind == "place" and s.milestone == "M3"
    }
    pump = placed["offshore-pump"]
    tile = (math.floor(pump["x"]), math.floor(pump["y"]))
    assert pump["direction"] == 12
    assert offshore_pump_directions(terrain.water, tile) == [12]
    assert placed["boiler"]["direction"] == 4 and placed["steam-engine"]["direction"] == 4
    # centres of the turned footprints: boiler on (integer, half), engine on halves
    assert placed["boiler"]["x"] % 1 == 0 and placed["boiler"]["y"] % 1 == 0.5
    assert placed["steam-engine"]["x"] % 1 == 0.5 and placed["steam-engine"]["y"] % 1 == 0.5


def test_power_module_grows_the_plant_away_from_the_water():
    """The legacy pool (belt_logistics off): more boilers and engines, behind
    the first plant. With belts, a belt-fed row instead (test_beltnet)."""
    comp = co.Compiler(terrain=SimMap.nauvis_like(), gd=GD, config=co.Config(belt_logistics=False))
    comp.researched.update({"steam-power", "electronics"})
    comp.power_module(3.0e6)
    plant = comp.power_plant
    assert plant["dir"] == 12 and comp.power_capacity >= 3.0e6
    # (getting the parts by hand places furnaces too; the plant's own steps
    # carry the "power" tag in their id)
    placed = [s.params for s in comp.steps if s.kind == "place" and s.id.endswith("-power")]
    assert placed[0]["entity"] == "offshore-pump" and placed[0]["direction"] == 12
    first = comp.steam_plant_layout(plant["shore"], plant["dir"])["bbox"]
    block = {(first[0] + i, first[1] + j) for i in range(first[2]) for j in range(first[3])}
    seen: set = set()
    for params in placed[1:]:
        assert params["entity"] in ("boiler", "steam-engine")
        covered = set(footprint(GD, params["entity"], params["x"], params["y"]))
        assert not covered & comp.terrain.water and not covered & block and not covered & seen
        seen |= covered
        assert params["x"] > plant["shore"][0]  # the lake is to the west
    before = plant["next"]
    comp.power_module(6.0e6)
    assert comp.power_plant["shore"] == plant["shore"] and comp.power_plant["next"] > before


# -- compiled missions --------------------------------------------------------


# -- where the character stands ------------------------------------------------


def test_a_standing_spot_is_never_inside_a_building():
    """Live, 2026-12-12 (lab on the seed-424242 map): the boiler at (-33, -27.5)
    was to be fuelled coming from the coal patch in the east. Three tiles east
    of the boiler is the steam engine, the walk aimed into it and ended 2.1
    tiles short, three times."""
    c = co.Compiler(terrain=SimMap(resources={}, water=set()), gd=GD)
    c.built = {(x, y) for x in range(-32, -27) for y in range(-29, -26)}  # the engine
    c.built |= {(x, y) for x in range(-34, -32) for y in range(-29, -26)}  # the boiler
    c.pos = (102.9, -23.5)
    c.walk_to(-33.0, -27.5, reach=7.0, tol=2.0, stand_off=3.0)
    walk = c.steps[-1]
    spot = (walk.params["x"], walk.params["y"])
    assert c.can_stand(*spot)
    assert 3.0 - 1e-6 <= math.hypot(spot[0] + 33.0, spot[1] + 27.5) <= 7.0
    assert c.pos == spot


def test_a_standing_spot_is_never_walled_in_by_what_was_built():
    """run-20261212-112517, m5-0361-walk: to place the drill at (39.5, 115.5)
    coming from (32.61, 109.61), the planner picked (37.25, 111.6) - free
    ground, but closed in on all four sides by drills it had just placed.
    The game's character got to (39.05, 110.95) and no further, four times."""
    c = co.Compiler(terrain=SimMap(resources={}, water=set()), gd=GD)
    for x, y in [(37.5, 109.5), (34.5, 110.5), (39.5, 112.5), (36.5, 113.5)]:
        c.built |= set(footprint(GD, "electric-mining-drill", x, y))
    c.pos = (32.61, 109.61)
    c.walk_to(39.5, 115.5, reach=7.0, tol=1.0, stand_off=4.5)
    spot = (c.steps[-1].params["x"], c.steps[-1].params["y"])
    assert spot != (37.25, 111.6)
    assert c.can_reach(*spot) and not walled_in(c.walk_blocked, spot, (32.61, 109.61))
    assert 4.5 - 1e-6 <= math.hypot(spot[0] - 39.5, spot[1] - 115.5) <= 7.0


def test_no_reachable_ground_falls_back_to_the_nearest_open_spot_with_a_note():
    ring = {(x, y) for x in range(-9, 10) for y in range(-9, 10)} - {
        (x, y) for x in range(-8, 9) for y in range(-8, 9)
    }
    c = co.Compiler(terrain=SimMap(resources={}, water=ring), gd=GD)
    c.built = {(x, y) for x in range(-1, 2) for y in range(-1, 2)}
    c.pos = (30.0, 0.0)
    spot = c.standing_spot((0.0, 0.0), (2.0, 0.0), 2.0, 5.0)
    assert c.can_stand(*spot) and not c.can_reach(*spot)
    assert any("no ground reachable on foot" in n for n in c.notes)


def test_open_ground_keeps_the_straight_line_spot():
    c = co.Compiler(terrain=SimMap(resources={}, water=set()), gd=GD)
    c.pos = (10.0, 0.0)
    c.walk_to(0.0, 0.0, reach=5.0, stand_off=3.0)
    assert c.steps[-1].params == {"x": 3.0, "y": 0.0}


def test_water_rocks_and_buildings_are_not_standing_ground_but_trees_are():
    terrain = SimMap(
        resources={}, water={(0, 0)}, trees={(4, 0): "tree-01"}, rocks={(8, 0): "big-rock"}
    )
    c = co.Compiler(terrain=terrain, gd=GD)
    c.built = {(12, 0)}
    assert not c.can_stand(0.5, 0.5)
    assert not c.can_stand(1.2, 0.5)  # the character's box reaches into the water tile
    assert c.can_stand(1.5, 0.5)
    assert c.can_stand(4.5, 0.5)
    assert not c.can_stand(8.5, 0.5)
    assert not c.can_stand(12.5, 0.5)


def test_a_spot_with_no_open_ground_around_falls_back_to_the_straight_line():
    water = {(x, y) for x in range(-12, 13) for y in range(-12, 13)}
    c = co.Compiler(terrain=SimMap(resources={}, water=water), gd=GD)
    c.pos = (20.0, 0.0)
    assert c.standing_spot((0.0, 0.0), (3.0, 0.0), 3.0, 7.0) == (3.0, 0.0)


def test_the_m3_mission_never_walks_to_a_tile_under_something_it_built():
    mission = co.compile_mission(terrain=SimMap.nauvis_like(), gd=GD, through="M3")
    built: set[tuple[int, int]] = set()
    for step in mission.steps:
        if step.kind == "place":
            built |= set(
                footprint(
                    GD,
                    step.params["entity"],
                    step.params["x"],
                    step.params["y"],
                    step.params.get("direction", 0),
                )
            )
        elif step.kind == "walk":
            tile = (math.floor(step.params["x"]), math.floor(step.params["y"]))
            assert tile not in built, f"{step.id} walks onto a building at {tile}"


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


def test_harvest_shares_the_order_across_the_pairs_instead_of_filling_one():
    """Both drills run at once. Filling the first pair to a full stack before
    the second got anything made a 108-plate order a 100-plate wait on one
    drill (four such waits of ~300 s in the first live M3)."""
    comp = co.Compiler(terrain=SimMap.nauvis_like(), gd=GD)
    comp.pairs = [((1.0, 1.0), (3.0, 3.0), "iron-plate"), ((8.0, 1.0), (10.0, 3.0), "iron-plate")]
    comp.stock["coal"] = 100
    comp.harvest("iron-plate", 108)
    waits = [s for s in comp.steps if s.kind == "wait"]
    wanted = sorted(c.args["at_least"] for s in waits for c in s.expect)
    assert wanted == [54, 54]
    comp.steps.clear()
    comp.harvest("iron-plate", 400)  # a stack is the most a furnace holds
    wanted = sorted(c.args["at_least"] for s in comp.steps if s.kind == "wait" for c in s.expect)
    assert wanted == [100, 100, 100, 100]


def test_m3_starts_the_lab_on_a_first_batch_and_makes_the_rest_while_it_works():
    """The lab is fed 20 packs, both techs are queued, and only then the other
    20 (35 needed + 5 spare) are harvested for, crafted and inserted: the
    research no longer starts after all the science is made."""
    mission = co.compile_mission(terrain=SimMap.nauvis_like(), gd=GD, through="M3")
    steps = [s for s in mission.steps if s.milestone == "M3"]
    pack = "automation-science-pack"
    into_lab = [
        (i, s.params["count"])
        for i, s in enumerate(steps)
        if s.kind == "insert" and s.params["item"] == pack
    ]
    assert [count for _, count in into_lab] == [20, 20]
    queued = [i for i, s in enumerate(steps) if s.kind == "research"]
    assert len(queued) == 2
    # first batch in, then both techs queued, then the second batch is made
    assert into_lab[0][0] < queued[0] < queued[1] < into_lab[1][0]
    crafts = [i for i, s in enumerate(steps) if s.kind == "craft" and s.params["item"] == pack]
    assert crafts[-1] > queued[1]
    needed = sum(GD.techs[t].unit_count for t in co.M3_TECHS)
    assert sum(count for _, count in into_lab) == needed + co.Compiler.PACK_SPARE


def test_m5_brings_its_own_packs_for_logistics():
    """M3 makes only the 35+5 packs its own techs need; the 20 for logistics
    used to be the surplus of a 60-pack batch. Without this the M5 sim stalls
    on 'logistics not researched' (the slow M5 test caught it)."""
    mission = co.compile_mission(terrain=SimMap.nauvis_like(), gd=GD, through="M5")
    steps = mission.steps
    pack = "automation-science-pack"
    logistics = next(
        i for i, s in enumerate(steps) if s.kind == "research" and s.params["tech"] == "logistics"
    )
    fed = [
        s
        for s in steps[:logistics]
        if s.milestone == "M5" and s.kind == "insert" and s.params["item"] == pack
    ]
    assert [s.params["count"] for s in fed] == [GD.techs["logistics"].unit_count]


def test_no_plain_coal_insert_can_overflow_a_burners_fuel_slot():
    """A burner's fuel slot holds one stack (50 coal). The harvest rounds
    charged each pair's furnace its burn plus a spare, the furnace burnt less
    while it idled, and model-map M5 stalled at m5-0873-insert with 50 coal in
    the first iron furnace. A count insert is only safe while everything ever
    put into that burner (none burnt) fits the stack; past that it is topped
    up to a level, checked by coal being in it, not by the hand's delta."""
    mission = co.compile_mission(terrain=SimMap.nauvis_like(), gd=GD, through="M5")
    stack = int(GD.items["coal"]["stack_size"])
    burners = {
        (s.params["x"], s.params["y"])
        for s in mission.steps
        if s.kind == "place"
        and s.params["entity"] in ("stone-furnace", "burner-mining-drill", "boiler")
    }
    put: dict = {}
    fills = 0
    for s in mission.steps:
        pos = (s.params.get("x"), s.params.get("y"))
        if s.kind == "place" and pos in burners:
            put[pos] = 0
        if s.kind != "insert" or s.params["item"] != "coal" or pos not in burners:
            continue
        if s.params.get("fill_to") is not None:
            fills += 1
            assert s.params["fill_to"] <= stack, s.id
            assert not [c for c in s.expect if c.kind == "item_delta"], s.id
            put[pos] = max(put[pos], s.params["fill_to"])
            continue
        put[pos] += s.params["count"]
        assert put[pos] <= stack, (s.id, put[pos])
    assert fills > 0
    # M1-M3 keep their plain counts: checkpoints of live runs still resume.
    early = [s for s in mission.steps if s.milestone in ("M1", "M2", "M3") and s.kind == "insert"]
    assert early
    assert not [s.id for s in early if "fill_to" in s.params]


def test_m3_queues_both_researches_before_waiting_for_either():
    """A tech clicked while another runs joins the game's research queue, so
    the second one does not wait for an autosave to confirm the first."""
    mission = co.compile_mission(terrain=SimMap.nauvis_like(), gd=GD, through="M3")
    kinds = [
        (
            s.kind,
            s.params.get("tech")
            or next((c.args["tech"] for c in s.expect if c.kind == "researched"), None),
        )
        for s in mission.steps
        if s.kind in ("research", "wait") and s.milestone == "M3"
    ]
    kinds = [k for k in kinds if k[1] in ("automation", "electric-mining-drill")]
    assert kinds == [
        ("research", "automation"),
        ("research", "electric-mining-drill"),
        ("wait", "automation"),
        ("wait", "electric-mining-drill"),
    ]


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
    # The bus smeltery: red science's own belted column (smelting-*-red,
    # campaign C3b) feeds only red science, and the hands' column
    # (smelting-*-hand, C4 m5-2819) only the chest the run takes from;
    # neither feeds the shared pool.
    iron = [
        m
        for m in mission.meta["modules"]
        if m["name"].startswith("smelting-iron-plate") and not m["name"].endswith(("-red", "-hand"))
    ]
    assert len(iron) == 1, "more than one iron smeltery was built"
    red = [m["name"] for m in mission.meta["modules"] if m["name"].endswith("-red")]
    assert sorted(red) == ["smelting-copper-plate-red", "smelting-iron-plate-red"]
    # The research plan needs about 5 iron ore/s; the smeltery carries that,
    # and the installed rate is tracked so a later consumer only adds the
    # shortfall. The hands' allowance (HAND_ALLOWANCE) is the hand columns'
    # own, not the bus's: counted on both, M5 built 1.1/s more of each plate
    # and ran past four modelled hours.
    assert {m["name"] for m in mission.meta["modules"]} >= {
        "smelting-iron-plate-hand",
        "smelting-copper-plate-hand",
    }
    assert comp.hand_plates == {"iron-plate", "copper-plate"}
    assert 6.0 < comp.smelter_rate["iron-plate"] < 12.0
    copper_ore = comp.factory_plan().factory.raw_inputs["copper-ore"]
    assert copper_ore <= comp.smelter_rate["copper-plate"] <= copper_ore * (1 + comp.MARGIN)
    # The ore mining tracks the smelting it has to feed.
    assert comp.mining_rate["iron-ore"] >= comp.smelter_rate["iron-plate"] * 0.9
    note = next(n for n in mission.meta["notes"] if "of iron-plate" in n)
    assert "smeltery: +" in note


def test_hand_mining_spends_the_compilers_map_so_the_next_order_goes_to_fresh_ore():
    """The compiler never spent the ore its hands mined: on the real map with
    finite ore the next copper order named (38, 108), emptied by the one
    before, and the simulator (like the game) went to the nearest ore left,
    out of reach (m5-0663)."""
    tiles = {(x, 0): "stone" for x in range(3, 9)}
    c = co.Compiler(
        terrain=SimMap(resources=tiles, amounts={t: 10 for t in tiles}),
        gd=GD,
        config=co.Config(),
    )
    c.pos = (0.5, 0.5)
    c.mine_resource("stone", 10)
    c.mine_resource("stone", 10)
    mined = [s.params["x"] for s in c.steps if s.kind == "mine_resource"]
    assert mined == [3.5, 4.5]
    assert c.terrain.resource_at((3, 0)) is None and c.terrain.amount((5, 0)) == 10


def test_hand_mining_never_names_ore_under_a_building_or_out_of_reach():
    tiles = {(x, y): "stone" for x in range(0, 6) for y in range(0, 2)}
    c = co.Compiler(terrain=SimMap(resources=tiles), gd=GD, config=co.Config())
    c.pos = (-3.0, 0.5)
    c.built.update({(0, 0), (1, 0), (0, 1), (1, 1)})
    assert c.mining_tile("stone") == (2, 0)
    # All of it built over: nothing to mine.
    c.built.update(tiles)
    with pytest.raises(co.CompileError, match="no stone"):
        c.mining_tile("stone")


def test_hand_mining_keeps_out_of_a_placed_drills_mining_area():
    """Offline C3b (m5-4055): an electric drill mines a 5x5 square, a tile
    past its 3x3 body; the hands named such a tile, the drill had emptied it,
    and the game (and the simulator) went to ore out of reach instead."""
    tiles = {(x, 0): "copper-ore" for x in range(12)}
    c = co.Compiler(terrain=SimMap(resources=tiles), gd=GD, config=co.Config())
    c.stock["electric-mining-drill"] = 1
    c.pos = (0.5, 3.5)
    c.place("electric-mining-drill", (1, -1), direction=4)  # body x 1..3, area x 0..4
    assert c.mining_tile("copper-ore") == (5, 0)
    c.pos = (4.5, 3.5)
    c.mine_resource("copper-ore", 3)
    assert c.steps[-1].params["x"] == 5.5


def test_hand_mining_skips_ore_walled_in_by_buildings():
    """The nearest free copper tile can be a gap between electric drills: no
    ground within reach of it can be walked to, so a farther tile is used."""
    tiles = {(10, 0): "copper-ore", (20, 0): "copper-ore"}
    c = co.Compiler(terrain=SimMap(resources=tiles), gd=GD, config=co.Config())
    c.built.update(
        (10 + dx, dy) for dx in range(-3, 4) for dy in range(-3, 4) if max(abs(dx), abs(dy)) >= 1
    )
    c.pos = (14.6, 0.5)
    assert c.mining_tile("copper-ore") == (20, 0)
    # Nothing reachable at all: the nearest stands, and a note says so.
    c.terrain.resources.pop((20, 0))
    assert c.mining_tile("copper-ore") == (10, 0)
    assert any("ore in reach on foot" in n for n in c.notes)


def test_hand_mining_goes_where_the_order_fits_on_finite_ore():
    """m5-0657 (offline, finite ore): the nearest free copper tile held 14 ore
    and the order was 67; everything else in reach was under drills."""
    tiles = {(0, 0): "copper-ore", (10, 0): "copper-ore", (11, 0): "copper-ore"}
    c = co.Compiler(
        terrain=SimMap(resources=tiles, amounts={(0, 0): 14, (10, 0): 40, (11, 0): 40}),
        gd=GD,
        config=co.Config(),
    )
    c.pos = (-1.5, 0.5)
    assert c.mining_tile("copper-ore", 10) == (0, 0)
    assert c.mining_tile("copper-ore", 67) == (10, 0)
    # More than the whole map: the nearest reachable tile, with a note.
    assert c.mining_tile("copper-ore", 500) == (0, 0)
    assert any("has 500 ore" in n for n in c.notes)


def test_later_power_grows_behind_the_first_row_not_along_new_shore():
    """The model map's lake has room for few rows (M8 ran out of shore with
    one new row per milestone): later rows are laid behind a row already
    built, on its pump's pipe column, and only then on new shore."""
    comp = co.Compiler(terrain=SimMap.nauvis_like(), gd=GD)
    comp.compile(through="M8")
    assert comp.power_rows
    assert max(p["rows"] for p in comp.power_rows) > 1
    pumps = [s for s in comp.steps if s.kind == "place" and s.params["entity"] == "offshore-pump"]
    assert len(pumps) == 1 + len(comp.power_rows)  # M3's plant + one per row plant
    assert sum(len(p["boilers"]) for p in comp.power_rows) * 1.8e6 + 0.9e6 >= 0.99 * (
        comp.power_capacity
    )


def test_a_chop_aims_at_the_tree_when_its_tile_centre_misses_the_tree():
    """Live m5-0397-chop (every run since iter 6; oracle on a copy of
    run-20261214-072119 at tick 1325234: the tree still stands): the chop
    aimed at the tile centre (-30.5, -42.5), outside the box of the tree at
    (-30.69, -43.0) (y -43.40..-42.60), mined nothing, and its own check
    (no tree within 0.45 of the aim) passed, so the plan counted 4 wood
    that never came and m5-0562's third pole craft starved."""
    db = {
        "trees": [
            # The live tree: its tile centre misses it.
            {
                "x": -30.6875,
                "y": -43.0,
                "x0": -31.0859,
                "y0": -43.3984,
                "x1": -30.2890,
                "y1": -42.6016,
            },
            # m1-0002's tree: its tile centre hits it, so that step is unchanged.
            {
                "x": 19.1875,
                "y": -42.375,
                "x0": 18.789,
                "y0": -42.7734,
                "x1": 19.5859,
                "y1": -41.9766,
            },
        ]
    }
    terrain = SimMap.from_oracle(db)
    assert terrain.aim((-31, -43)) == (-30.6875, -43.0)
    assert terrain.aim((19, -43)) == (19.5, -42.5)
    comp = co.Compiler(terrain=terrain, gd=GD)
    comp.pos = (-30.0, -40.0)
    comp.chop_wood(8)
    aims = [(s.params["x"], s.params["y"]) for s in comp.steps if s.kind == "mine"]
    assert (-30.6875, -43.0) in aims
    assert (19.5, -42.5) in aims
    # The simulator refuses what the game refused: beside the tree is nothing.
    world = SimWorld(gd=GD, sim_map=SimMap.from_oracle(db))
    world.x, world.y = -30.5, -41.0
    miss = Step(id="a", kind="mine", params={"x": -30.5, "y": -42.5, "tol": 0.45})
    assert "nothing to mine" in world.do_mine(miss)
    hit = Step(id="b", kind="mine", params={"x": -30.6875, "y": -43.0, "tol": 0.45})
    assert "mined" in world.do_mine(hit)
    assert world.inventory.get("wood", 0) == 4


def test_a_chop_aims_clear_of_the_tree_drawn_in_front_of_it():
    """Live m5-0724-chop (run-20261214-090852, frame 41:10): the cursor on the
    trunk of the tree-04 at (116.94, -11.31) was inside the selection box of
    the tree-04 in front of it at (116.375, -9.625) (a tree's box reaches 2.2
    tiles above its trunk). The game selected that one (out of reach), 3 x
    90 s of mining got no wood, and the check (no *tree-01* there) passed
    because the map dump names no tree."""

    def tree(x, y):
        return {
            "x": x,
            "y": y,
            "x0": x - 0.3984,
            "y0": y - 0.3984,
            "x1": x + 0.3984,
            "y1": y + 0.3984,
        }

    db = {"trees": [tree(116.9375, -11.3125), tree(116.375, -9.625)]}
    terrain = SimMap.from_oracle(db)
    back, front = (116, -12), (116, -10)
    ax, ay = terrain.aim(back)
    # Inside its own selection box, clear of the front tree's by the margin.
    assert 116.9375 - 0.9 < ax < 116.9375 + 0.9
    assert -11.3125 - 2.2 < ay < -11.3125 + 0.6
    assert not (116.375 - 1.05 <= ax <= 116.375 + 1.05 and -9.625 - 2.35 <= ay <= -9.625 + 0.75)
    assert terrain.selected((ax, ay)) == back
    assert terrain.selected((116.9375, -11.3125)) == front  # what the old aim hit
    assert terrain.aim(front) == (116.5, -9.5)  # its tile centre, as live m5-0728 mined it

    comp = co.Compiler(terrain=terrain, gd=GD)
    comp.pos = (117.4, -13.1)
    comp.chop_wood(4)
    (chop,) = [s for s in comp.steps if s.kind == "mine"]
    assert (chop.params["tx"], chop.params["ty"]) == (116.9375, -11.3125)
    assert (chop.params["x"], chop.params["y"]) == (ax, ay)
    gone = chop.expect[0]
    assert gone.kind == "no_entity_at"
    assert "name" not in gone.args
    assert (gone.args["x"], gone.args["y"]) == (116.9375, -11.3125)

    # The simulator refuses what the game refused, and mines the new aim.
    world = SimWorld(gd=GD, sim_map=SimMap.from_oracle(db))
    world.x, world.y = 117.4, -13.1
    old = Step(id="a", kind="mine", params={"x": 116.9375, "y": -11.3125, "tol": 0.45})
    assert "is selected there" in world.do_mine(old)
    assert world.inventory.get("wood", 0) == 0
    new = Step(id="b", kind="mine", params=dict(chop.params))
    assert "mined" in world.do_mine(new)
    assert world.inventory.get("wood", 0) == 4
    assert back not in world.map.trees
    assert front in world.map.trees


def test_a_ring_of_belts_is_no_wall_but_no_place_to_stand():
    """CI of PR #26/#27 (model map, m5-4311-walk): a stand spot between two
    belt columns and two underground ends counted as walled in. The game's
    character walks across belts (their collision mask has no "player"
    layer), and the live navigator reads those masks and does. Standing on
    a belt stays out: it carries the character away."""
    c = co.Compiler(terrain=SimMap(resources={}, water=set()), gd=GD)
    ring = {(x, y) for x in range(-3, 4) for y in range(-3, 4)} - {
        (x, y) for x in range(-2, 3) for y in range(-2, 3)
    }
    for x, y in sorted(ring):
        c.place("transport-belt", (x, y), direction=4)
    c.pos = (10.5, 10.5)
    assert c.can_reach(0.5, 0.5)
    assert not c.can_stand(-2.5, 0.5)  # on the ring itself
    # A wall of chests is still a wall.
    c2 = co.Compiler(terrain=SimMap(resources={}, water=set()), gd=GD)
    c2.built |= ring
    c2.pos = (10.5, 10.5)
    assert not c2.can_reach(0.5, 0.5)


def test_a_tree_whose_box_reaches_into_a_tile_is_cleared_before_building_there():
    """Live m5-0848-belt-coal (run-20261214-095729, frame 46:09): the game
    refused the coal belt at (101.5, -19.5) with "Dead grey trunk is in the
    way". The trunk stood at (100.69, -18.94), so the map filed it under tile
    (100, -19), but its collision box (oracle: x 100.09..101.29, y
    -19.54..-18.34) reaches into the belt's tile (101, -20). clear_block only
    looked at the trees filed under the block's own tiles and mined nothing;
    the simulator, checking the same way, placed the belt."""
    trunk = {
        "name": "dead-grey-trunk",
        "x": 100.6875,
        "y": -18.9375,
        "x0": 100.08984375,
        "y0": -19.53515625,
        "x1": 101.28515625,
        "y1": -18.33984375,
    }
    # Beside it, a tree whose box only grazes the tile's edge (inside the 0.1
    # a belt's own box stops short of its tile) is not in the way.
    graze = {"x": 102.45, "y": -18.45, "x0": 102.05, "y0": -18.85, "x1": 102.85, "y1": -18.05}
    db = {"trees": [trunk, graze]}
    terrain = SimMap.from_oracle(db)
    assert terrain.covering((101, -20)) == [(100, -19)]
    assert terrain.covering((100, -19)) == [(100, -19)]
    assert terrain.covering((102, -20)) == []

    comp = co.Compiler(terrain=terrain, gd=GD)
    comp.pos = (104.9, -18.6)
    comp.clear_block(101, -20, 1, 1)
    (clear,) = [s for s in comp.steps if s.kind == "mine"]
    assert clear.expect[0].args["x"] == 100.6875
    assert clear.expect[0].args["y"] == -18.9375
    # Live m5-0847-clear (run-20261214-113419): aimed at the tile centre
    # (100.5, -18.5) with tol 0.45, the action looked for the trunk within
    # 0.45 of the aim; it stands 0.48 off, so "nothing to mine" x 3. The step
    # names the trunk, and the simulator refuses the old one.
    assert (clear.params["tx"], clear.params["ty"]) == (100.6875, -18.9375)
    world = SimWorld(gd=GD, sim_map=SimMap.from_oracle(db))
    world.x, world.y = 101.6, -17.9
    old = Step(id="o", kind="mine", params={"x": 100.5, "y": -18.5, "tol": 0.45})
    assert "further off" in world.do_mine(old)

    # The simulator refuses what the game refused, until the trunk is mined.
    world = SimWorld(gd=GD, sim_map=SimMap.from_oracle(db), inventory={"transport-belt": 1})
    world.x, world.y = 104.9, -18.6
    belt = Step(
        id="b",
        kind="place",
        params={"entity": "transport-belt", "x": 101.5, "y": -19.5, "direction": 12},
    )
    assert "blocked by a dead-grey-trunk" in world.do_place(belt)
    assert world.inventory["transport-belt"] == 1
    world.x, world.y = 101.6, -17.9
    assert "mined" in world.do_mine(Step(id="m", kind="mine", params=dict(clear.params)))
    world.x, world.y = 104.9, -18.6
    assert "placed transport-belt" in world.do_place(belt)


# -- enemy nests: no site within reach of one (card t_d60a8ff2) -----------------------


def test_ore_within_reach_of_a_nest_is_not_ore_the_plan_may_use():
    from live.simworld import NEST_CLEARANCE

    near = {(x, y): "coal" for x in range(0, 6) for y in range(0, 6)}
    far = {(x, y): "coal" for x in range(200, 206) for y in range(0, 6)}
    terrain = SimMap(resources={**near, **far}, amounts=dict.fromkeys([*near, *far], 100))
    assert len(terrain.patch("coal")) == 72 and terrain.nest_distance(0, 0) == math.inf
    assert not terrain.in_nest_range((0, 0))
    terrain.nests.append((-30.0, 3.0))
    assert NEST_CLEARANCE == 64.0 and terrain.in_nest_range((0, 0))
    assert terrain.patch("coal") == sorted(far)
    assert terrain.patch_amount("coal") == 3600
    assert terrain.nearest("coal", 0.0, 0.0) == (200, 0)
    assert terrain.nest_distance(-30.0, 43.0) == 40.0
    # the resource itself is still on the map (a drill already there still mines it)
    assert terrain.resource_at((0, 0)) == "coal" and terrain.amount((0, 0)) == 100.0
    # a drill site is never handed out beside the nest, however near the asker stands
    book = co.SiteBook(terrain)
    sites = book.drill_sites(GD, "coal", "electric-mining-drill", 1, near=(0.0, 0.0))
    assert sites[0][0] >= 200


def test_the_maps_nests_come_from_the_oracle_dump_and_reach_the_compilers_copy():
    db = {
        "resources": [{"name": "coal", "x": 0.5, "y": 0.5, "amount": 10}],
        "nests": [{"name": "biter-spawner", "x": 10.5, "y": -3.5}],
    }
    terrain = SimMap.from_oracle(db)
    assert terrain.nests == [(10.5, -3.5)] and terrain.patch("coal") == []
    assert SimMap.from_oracle({"resources": db["resources"]}).patch("coal") == [(0, 0)]
    comp = co.Compiler(terrain, GD)
    assert comp.terrain.nests == [(10.5, -3.5)] and comp.terrain.nests is not terrain.nests
    assert comp.terrain.nest_clearance == terrain.nest_clearance
