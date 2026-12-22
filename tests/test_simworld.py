"""Unit tests for the offline world model (live/simworld.py).

These check the model against numbers the game data implies (plate every
3.2 s in a stone furnace, 900 kW per steam engine, 0.25 ore/s under a burner
drill, 50 rocket parts per rocket), and against the rules that bit a live run
(a drill refuses to go down off its resource, blueprint import is locked until
construction-robotics).
"""

import json
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from factorio_bot import gamedata  # noqa: E402
from factorio_bot.blueprint import Entity, assemble, encode  # noqa: E402
from live import mission as m  # noqa: E402
from live import simworld as sw  # noqa: E402
from live.engine import BackendError, Engine  # noqa: E402

GD = gamedata.load()


def step(kind, **params) -> m.Step:
    return m.Step(id="s", kind=kind, params=params, expect=[m.has_item("nothing", 1)])


def act(world: sw.SimWorld, kind: str, **params) -> str:
    return getattr(world, f"do_{kind}")(step(kind, **params))


def clear(world: sw.SimWorld, x0, y0, x1, y1) -> None:
    """Mine away the natural clutter in a box, as a mission's clearing steps do."""
    for tile in [t for t in list(world.map.trees) if x0 <= t[0] <= x1 and y0 <= t[1] <= y1]:
        del world.map.trees[tile]
    for tile in [t for t in list(world.map.rocks) if x0 <= t[0] <= x1 and y0 <= t[1] <= y1]:
        del world.map.rocks[tile]


# -- map and geometry ----------------------------------------------------------


def test_nauvis_like_map_is_deterministic_and_has_the_five_resources():
    one, two = sw.SimMap.nauvis_like(), sw.SimMap.nauvis_like()
    assert one.resources == two.resources and one.trees == two.trees
    assert sw.SimMap.nauvis_like(seed=7).trees != one.trees
    kinds = set(one.resources.values())
    assert {"iron-ore", "copper-ore", "coal", "stone", "crude-oil"} <= kinds
    assert one.water and one.trees and one.rocks
    # Natural clutter never sits on a resource tile or in water.
    assert not set(one.trees) & set(one.resources)
    assert not set(one.rocks) & one.water


def test_map_queries():
    world_map = sw.SimMap.nauvis_like()
    assert world_map.resource_at(world_map.patch("iron-ore")[0]) == "iron-ore"
    assert world_map.resource_at((9999, 9999)) is None
    near = world_map.nearest("iron-ore", 0, 0)
    far = world_map.nearest("iron-ore", 100, 0)
    assert near != far and near is not None
    assert world_map.nearest("holmium-ore", 0, 0) is None


def test_map_from_oracle_dump():
    db = {
        "resources": [{"name": "iron-ore", "x": 12.5, "y": -3.5}],
        "water": [{"x": -5.5, "y": 2.5}],
        "trees": [{"name": "tree-04", "x": 1.5, "y": 1.5}],
        "rocks": [{"name": "huge-rock", "x": 4.5, "y": 4.5}],
    }
    world_map = sw.SimMap.from_oracle(db)
    assert world_map.resource_at((12, -4)) == "iron-ore"
    assert (-6, 2) in world_map.water
    assert world_map.trees[(1, 1)] == "tree-04"
    assert world_map.rocks[(4, 4)] == "huge-rock"


def test_footprint_and_alignment():
    assert sw.footprint(GD, "stone-furnace", 12.0, 4.0) == [(11, 3), (11, 4), (12, 3), (12, 4)]
    assert sw.footprint(GD, "transport-belt", 3.5, 2.5) == [(3, 2)]
    assert len(sw.footprint(GD, "rocket-silo", 4.5, 4.5)) == 81
    with pytest.raises(ValueError, match="off its 2x2 grid"):
        sw.footprint(GD, "stone-furnace", 12.5, 4.0)
    with pytest.raises(ValueError, match="off its 3x2 grid"):
        sw.footprint(GD, "boiler", 10.0, 4.0)


# -- hand actions --------------------------------------------------------------


def test_walk_moves_and_costs_time():
    world = sw.SimWorld()
    detail = act(world, "walk", x=9.0, y=0.0)
    assert (world.x, world.y) == (9.0, 0.0)
    assert "walked 9.0 tiles" in detail
    # 9 tiles at the character's 9 tiles/sec running speed.
    assert world.time == pytest.approx(1.0, abs=0.01)


# -- where the character can walk ------------------------------------------------

#: The four drills of run-20261212-112517 that walled in the target of
#: m5-0361-walk, (37.25, 111.6); the character got as far as (39.05, 110.95).
POCKET_DRILLS = [(37.5, 109.5), (34.5, 110.5), (39.5, 112.5), (36.5, 113.5)]
POCKET_FIXTURE = Path(__file__).parent / "data" / "walled-in-m5-0361-2.0.77.json"


def drill_tiles(centres) -> set[tuple[int, int]]:
    return {t for x, y in centres for t in sw.footprint(GD, "electric-mining-drill", x, y)}


def test_four_drills_edge_to_edge_wall_in_the_tiles_between_them():
    built = drill_tiles(POCKET_DRILLS)
    assert {(36, 111), (37, 111)}.isdisjoint(built)  # free ground, but a pocket

    def blocked(tile):
        return tile in built

    assert sw.walled_in(blocked, (37.25, 111.6), (32.61, 109.61))
    assert sw.walled_in(blocked, (36.5, 111.5), (60.0, 111.5))
    assert sw.walled_in(blocked, (37.5, 109.5), (32.61, 109.61))  # on a drill
    assert not sw.walled_in(blocked, (34.3, 112.5), (32.61, 109.61))
    # Take one drill away and the pocket opens.
    built = drill_tiles(POCKET_DRILLS[:3])
    assert not sw.walled_in(blocked, (37.25, 111.6), (32.61, 109.61))


def test_a_closed_room_is_a_pocket_and_one_longer_than_the_radius_is_not():
    def room(half: int) -> set[tuple[int, int]]:
        sides = {(x, y) for x in range(-half, half + 1) for y in (-1, 1)}
        return sides | {(-half, 0), (half, 0)}

    small = room(10)
    assert sw.walled_in(lambda t: t in small, (0.5, 0.5), (100.0, 100.0))
    assert not sw.walled_in(lambda t: t in small, (0.5, 0.5), (8.5, 0.5))  # same room
    # The flood stops at POCKET_RADIUS: a closed room that long counts as
    # open ground (no planner step encloses one that big), which keeps a
    # query on open ground to a bounded number of tiles.
    big = room(sw.POCKET_RADIUS + 2)
    assert not sw.walled_in(lambda t: t in big, (0.5, 0.5), (100.0, 100.0))
    gap = small - {(10, 0)}
    assert not sw.walled_in(lambda t: t in gap, (0.5, 0.5), (100.0, 100.0))


def test_walled_in_agrees_with_the_game_on_every_point_a_character_fits():
    """The oracle's own answer around m5-0361-walk (a copy of the run's last
    autosave): `can_place_entity{name="character"}` on a 0.25-tile grid, and
    the drills' collision boxes. A point the character fits on is reachable
    in the game when the fitting points connect it to the open ground; the
    tile model has to say the same for every one of them."""
    raw = json.loads(POCKET_FIXTURE.read_text())
    assert set(POCKET_DRILLS) <= {(x, y) for x, y, _box in raw["drills"]}
    built = drill_tiles((x, y) for x, y, _box in raw["drills"])
    rows, x0, y0, d = raw["rows"], raw["x0"], raw["y0"], raw["step"]
    fits = {(i, j) for j, row in enumerate(rows) for i, c in enumerate(row) if c == "."}
    outside = (len(rows[0]) - 1, 0)  # the open north-east corner
    assert outside in fits
    reached, todo = {outside}, [outside]
    while todo:
        i, j = todo.pop()
        for n in ((i + 1, j), (i - 1, j), (i, j + 1), (i, j - 1)):
            if n in fits and n not in reached:
                reached.add(n)
                todo.append(n)
    pocket = fits - reached
    assert (round((37.25 - x0) / d), round((111.5 - y0) / d)) in pocket
    origin = (x0 + outside[0] * d, y0 + outside[1] * d)
    disagree = [
        (x0 + i * d, y0 + j * d)
        for i, j in fits
        if sw.walled_in(lambda t: t in built, (x0 + i * d, y0 + j * d), origin)
        != ((i, j) in pocket)
    ]
    assert not disagree, disagree[:10]


def test_simworld_refuses_the_walk_the_game_could_not_finish():
    world = sw.SimWorld(sim_map=sw.SimMap(resources={}, water=set()))
    for x, y in POCKET_DRILLS:
        world.entities.append(sw.SimEntity(name="electric-mining-drill", x=x, y=y))
    world.x, world.y = 32.61, 109.61
    refused = act(world, "walk", x=37.25, y=111.6)
    assert "cannot be reached on foot" in refused
    assert (world.x, world.y) == (32.61, 109.61) and world.time == 0.0
    assert "walked" in act(world, "walk", x=34.3, y=112.5)
    assert (world.x, world.y) == (34.3, 112.5)


def test_hand_craft_consumes_real_ingredients():
    world = sw.SimWorld(inventory={"stone": 12})
    detail = act(world, "craft", item="stone-furnace", count=2)
    assert "crafted 2x stone-furnace" in detail
    assert world.inventory["stone-furnace"] == 2
    assert world.inventory["stone"] == 2  # 5 stone each
    assert world.time == pytest.approx(1.0, abs=1e-6)  # 0.5 s per craft
    assert world.production["stone-furnace"] == 2


def test_hand_craft_reports_shortage_without_consuming():
    world = sw.SimWorld(inventory={"stone": 4})
    detail = act(world, "craft", item="stone-furnace", count=1)
    assert "short of stone" in detail
    assert world.inventory == {"stone": 4}


def test_hand_craft_refuses_machine_only_and_locked_recipes():
    world = sw.SimWorld(inventory={"iron-ore": 10})
    with pytest.raises(BackendError, match="not hand-craftable"):
        act(world, "craft", item="iron-plate", count=1)
    world = sw.SimWorld(inventory={"iron-plate": 10, "copper-cable": 10})
    with pytest.raises(BackendError, match="not unlocked"):
        act(world, "craft", item="fast-inserter", count=1)
    with pytest.raises(BackendError, match="does not produce"):
        act(world, "craft", item="stone", count=1, recipe="iron-gear-wheel")


def test_mine_resource_needs_reach_and_yields_the_real_amount():
    world = sw.SimWorld()
    tile = world.map.nearest("iron-ore", 0, 0)
    assert "out of reach" in act(world, "mine_resource", resource="iron-ore", count=5)
    world.x, world.y = tile[0] + 0.5, tile[1] + 0.5
    detail = act(world, "mine_resource", resource="iron-ore", count=5)
    assert world.inventory["iron-ore"] == 5
    assert "mined 5x iron-ore" in detail
    # 1 s mining_time at the character's 0.5 mining speed = 2 s per ore.
    assert world.time == pytest.approx(10.0, abs=1e-6)
    with pytest.raises(BackendError, match="no holmium-ore on this map"):
        act(world, "mine_resource", resource="holmium-ore", count=1)


def test_mine_tree_and_rock_yield_wood_and_stone():
    world = sw.SimWorld()
    tree = next(iter(world.map.trees))
    world.x, world.y = tree[0] + 0.5, tree[1] + 0.5
    act(world, "mine", x=tree[0] + 0.5, y=tree[1] + 0.5)
    assert world.inventory["wood"] == 4
    rock = next(iter(world.map.rocks))
    act(world, "mine", x=rock[0] + 0.5, y=rock[1] + 0.5)
    assert world.inventory["stone"] == 20
    assert "nothing to mine" in act(world, "mine", x=1000.0, y=1000.0)


def test_place_checks_item_range_alignment_and_terrain():
    world = sw.SimWorld(inventory={"stone-furnace": 1})
    assert "out of build range" in act(world, "place", entity="stone-furnace", x=60.0, y=60.0)
    assert "no wooden-chest in the inventory" in act(
        world, "place", entity="wooden-chest", x=2.0, y=2.0
    )
    water = max(sorted(world.map.water))
    world.x, world.y = water[0], water[1]
    assert "is water" in act(
        world, "place", entity="stone-furnace", x=float(water[0]), y=float(water[1])
    )
    world.x, world.y = 0.0, 0.0
    clear(world, -4, -4, 4, 4)
    assert "placed stone-furnace" in act(world, "place", entity="stone-furnace", x=2.0, y=2.0)
    world.inventory["wooden-chest"] = 1
    assert "stone-furnace already occupies" in act(
        world, "place", entity="wooden-chest", x=1.5, y=1.5
    )


def test_place_is_blocked_by_trees():
    world = sw.SimWorld(inventory={"stone-furnace": 1})
    tree = next(t for t in world.map.trees if abs(t[0]) < 20 and abs(t[1]) < 20)
    world.x, world.y = tree[0], tree[1]
    detail = act(world, "place", entity="stone-furnace", x=float(tree[0]), y=float(tree[1]))
    assert "blocked by a tree" in detail


def test_drill_cannot_be_placed_off_its_resource():
    """The 2.0 rule that silently ate a live placement (live/STATE.md R2)."""
    world = sw.SimWorld(inventory={"burner-mining-drill": 2})
    clear(world, -6, -6, 6, 6)
    assert "cannot be placed off a basic-solid resource" in act(
        world, "place", entity="burner-mining-drill", x=2.0, y=2.0
    )
    assert world.inventory["burner-mining-drill"] == 2  # nothing consumed
    tile = world.map.nearest("iron-ore", 0, 0)
    center = GD.entity_center("burner-mining-drill", tile[0], tile[1])
    world.x, world.y = center
    assert "placed burner-mining-drill" in act(
        world, "place", entity="burner-mining-drill", x=center[0], y=center[1]
    )


def test_offshore_pump_must_face_a_3x2_block_of_water():
    world = sw.SimWorld(inventory={"offshore-pump": 3})
    clear(world, -6, -6, 6, 6)
    # The pump sits on a 1x1 grid (the prototype's own tile size), so its
    # center is a tile center.
    assert GD.entity_size("offshore-pump") == (1, 1)
    assert "to be water" in act(world, "place", entity="offshore-pump", x=2.5, y=2.5)
    # The model lake's east shore: land east of x = -55, water rows -10..11.
    shore = max(sorted(world.map.water))
    assert shore == (-55, 11)
    world.x, world.y = shore[0] + 1.5, shore[1] - 0.5
    # Touching the water is not enough: the lake's last row has land south of
    # it, so the 3-wide block in front of the pump is not all water...
    corner = act(world, "place", entity="offshore-pump", x=-53.5, y=11.5, direction=12)
    assert "facing west" in corner and "(-55, 12)" in corner
    # ...and one row up the pump has to face the lake, not north along the shore.
    assert "facing north" in act(world, "place", entity="offshore-pump", x=-53.5, y=10.5)
    assert world.inventory["offshore-pump"] == 3  # a refused placement costs nothing
    assert "placed offshore-pump" in act(
        world, "place", entity="offshore-pump", x=-53.5, y=10.5, direction=12
    )


def pump_truth():
    """What the real game answered (tests/data/offshore-pump-rule-2.0.77.json)."""
    raw = json.loads((ROOT / "tests" / "data" / "offshore-pump-rule-2.0.77.json").read_text())
    water = {(x, y) for x, y in raw["water"]}
    return raw, water


def test_the_pump_rule_reproduces_the_games_own_answer_on_the_real_lake():
    """Every tile and direction of the oracle's window, against can_place_entity.

    The window is 27x41 tiles of the seed-424242 lake; the fixture keeps the
    answers for its interior (a pump on the border looks at tiles the dump
    did not cover).
    """
    raw, water = pump_truth()
    x0, y0, x1, y1 = raw["interior"]
    predicted = {
        (x, y, d)
        for x in range(x0, x1 + 1)
        for y in range(y0, y1 + 1)
        for d in sw.offshore_pump_directions(water, (x, y))
    }
    truth = {(x, y, d) for x, y, d in raw["ok"]}
    assert len(truth) == 22 and {d for _x, _y, d in truth} == {0, 8, 12}
    assert predicted == truth


def test_the_pump_rule_is_the_3x2_block_in_front_turned_with_the_pump():
    assert sw.offshore_pump_water_tiles((0, 0), 0) == [
        (-1, -1),
        (0, -1),
        (1, -1),
        (-1, -2),
        (0, -2),
        (1, -2),
    ]
    for direction, (fx, fy) in sw.FACING.items():
        tiles = set(sw.offshore_pump_water_tiles((10, 20), direction))
        sx, sy = -fy, fx  # across the facing
        assert tiles == {
            (10 + k * fx + j * sx, 20 + k * fy + j * sy) for k in (1, 2) for j in (-1, 0, 1)
        }
        assert sw.offshore_pump_can_build(tiles, (10, 20), direction)
        assert sw.offshore_pump_directions(tiles, (10, 20)) == [direction]
        # one dry tile anywhere in the block, or a pump standing in water: no
        assert not any(sw.offshore_pump_can_build(tiles - {t}, (10, 20), direction) for t in tiles)
        assert not sw.offshore_pump_can_build(tiles | {(10, 20)}, (10, 20), direction)
    assert not sw.offshore_pump_can_build({(0, -1)}, (0, 0), 2)  # not a direction


def test_simworld_refuses_the_pump_the_game_refused_live():
    """m3-0090-power of the first M3 run: 'Cannot build on Sand'.

    The old planner put the pump on (-36, -24) facing north because the two
    tiles north of it are water; the game wants all six, and (-35, -25) is
    sand. One tile over the same lake takes a pump facing west.
    """
    _raw, water = pump_truth()
    assert {(-36, -25), (-36, -26)} <= water and (-35, -25) not in water
    world = sw.SimWorld(sim_map=sw.SimMap(water=set(water)), inventory={"offshore-pump": 1})
    world.x, world.y = -31.0, -24.0
    refused = act(world, "place", entity="offshore-pump", x=-35.5, y=-23.5, direction=0)
    assert "facing north" in refused and "(-35, -25)" in refused
    assert world.inventory["offshore-pump"] == 1 and not world.entities
    assert "to be water" in act(world, "place", entity="offshore-pump", x=-34.5, y=-25.5)
    assert "placed offshore-pump" in act(
        world, "place", entity="offshore-pump", x=-34.5, y=-25.5, direction=12
    )


def test_a_turned_boiler_and_engine_occupy_the_turned_footprint():
    """What the game does with one R press, measured live: a boiler stands 2
    wide and 3 tall centred on (integer, half); an engine lies 5 wide, 3 tall."""
    assert GD.entity_size("boiler", 4) == GD.entity_size("boiler", 12) == (2, 3)
    assert GD.entity_size("boiler", 8) == GD.entity_size("boiler") == (3, 2)
    assert GD.entity_size("steam-engine", 4) == (5, 3)
    assert GD.entity_center("boiler", -33, -33, 4) == (-32.0, -31.5)
    assert GD.entity_center("steam-engine", -32, -29, 4) == (-29.5, -27.5)
    boiler = sw.footprint(GD, "boiler", -32.0, -31.5, 4)
    assert sorted(boiler) == [(x, y) for x in (-33, -32) for y in (-33, -32, -31)]
    assert sorted(sw.footprint(GD, "boiler", -32.0, -31.5, 12)) == sorted(boiler)
    engine = sw.footprint(GD, "steam-engine", -29.5, -27.5, 4)
    assert sorted(engine) == [(x, y) for x in range(-32, -27) for y in range(-29, -26)]
    assert len(sw.footprint(GD, "lab", 1.5, 1.5, 4)) == 9  # square: nothing to turn
    with pytest.raises(ValueError, match="off its 3x2 grid"):
        sw.footprint(GD, "boiler", -32.0, -31.5, 0)

    world = sw.SimWorld(
        sim_map=sw.SimMap(), inventory={"boiler": 1, "steam-engine": 1, "wooden-chest": 2}
    )
    world.x, world.y = 4.0, 4.0
    assert "placed boiler" in act(world, "place", entity="boiler", x=1.0, y=1.5, direction=4)
    assert world.occupied().keys() == {(x, y) for x in (0, 1) for y in (0, 1, 2)}
    # (1, 2) is under the turned boiler; (2, 0) would be under an unturned one.
    assert "boiler already occupies (1, 2)" in act(
        world, "place", entity="wooden-chest", x=1.5, y=2.5
    )
    assert "placed wooden-chest" in act(world, "place", entity="wooden-chest", x=2.5, y=0.5)
    assert "placed steam-engine" in act(
        world, "place", entity="steam-engine", x=5.5, y=2.5, direction=4
    )
    engine_tiles = {t for t, e in world.occupied().items() if e.name == "steam-engine"}
    assert engine_tiles == {(x, y) for x in range(3, 8) for y in (1, 2, 3)}


def test_rotate_mine_back_and_inventory_recovery():
    world = sw.SimWorld(inventory={"burner-mining-drill": 1, "coal": 5})
    tile = world.map.nearest("iron-ore", 0, 0)
    center = GD.entity_center("burner-mining-drill", tile[0], tile[1])
    world.x, world.y = center
    act(world, "place", entity="burner-mining-drill", x=center[0], y=center[1])
    assert "now faces 4" in act(world, "rotate", x=center[0], y=center[1])
    assert world.entity_at(*center).direction == 4
    assert "nothing at" in act(world, "rotate", x=500.0, y=500.0)
    act(world, "insert", x=center[0], y=center[1], item="coal", count=5)
    act(world, "mine", x=center[0], y=center[1])
    assert world.inventory["burner-mining-drill"] == 1
    assert world.inventory["coal"] >= 4  # the unburned fuel came back with the entity
    assert world.entity_at(*center) is None


def test_insert_take_and_fuel_routing():
    world = sw.SimWorld(inventory={"stone-furnace": 1, "coal": 10, "iron-ore": 8})
    clear(world, -6, -6, 6, 6)
    world.x, world.y = 2.0, 2.0
    act(world, "place", entity="stone-furnace", x=2.0, y=2.0)
    act(world, "insert", x=2.0, y=2.0, item="coal", count=4)
    act(world, "insert", x=2.0, y=2.0, item="iron-ore", count=8)
    furnace = world.entity_at(2.0, 2.0)
    assert furnace.fuel["coal"] == pytest.approx(4, abs=0.1)  # fuel goes to the fuel slot
    assert furnace.inputs["iron-ore"] == pytest.approx(8, abs=0.2)
    assert furnace.recipe == "iron-plate"  # set by what was inserted (R2)
    world.advance(30)
    assert "took" in act(world, "take", x=2.0, y=2.0, item="iron-plate")
    assert world.inventory["iron-plate"] >= 8
    assert "nothing at" in act(world, "insert", x=90.0, y=90.0, item="coal")
    assert "no wood in the inventory" in act(world, "insert", x=2.0, y=2.0, item="wood")
    assert "holds no uranium-235" in act(world, "take", x=2.0, y=2.0, item="uranium-235")


def test_set_recipe_validates_the_machine_and_the_tech():
    world = sw.SimWorld(inventory={"stone-furnace": 1, "wooden-chest": 1}, researched=set())
    clear(world, -8, -8, 8, 8)
    world.x, world.y = 2.0, 2.0
    act(world, "place", entity="stone-furnace", x=2.0, y=2.0)
    assert "set to copper-plate" in act(world, "set_recipe", x=2.0, y=2.0, recipe="copper-plate")
    assert world.entity_at(2.0, 2.0).recipe == "copper-plate"
    assert "cannot craft" in act(world, "set_recipe", x=2.0, y=2.0, recipe="iron-gear-wheel")
    act(world, "place", entity="wooden-chest", x=5.5, y=5.5)
    assert "no recipe to set" in act(world, "set_recipe", x=5.5, y=5.5, recipe="iron-plate")
    assert "nothing at" in act(world, "set_recipe", x=80.0, y=80.0, recipe="iron-plate")
    with pytest.raises(BackendError, match="unknown recipe"):
        act(world, "set_recipe", x=2.0, y=2.0, recipe="unobtainium")


def test_set_recipe_refuses_locked_recipes():
    world = sw.SimWorld(inventory={"assembling-machine-1": 1}, researched={"automation"})
    clear(world, -8, -8, 8, 8)
    world.x, world.y = 2.5, 2.5
    act(world, "place", entity="assembling-machine-1", x=2.5, y=2.5)
    assert "is not unlocked yet" in act(
        world, "set_recipe", x=2.5, y=2.5, recipe="logistic-science-pack"
    )


# -- running factory -----------------------------------------------------------


def test_burner_drill_mines_at_the_data_rate_and_burns_coal():
    world = sw.SimWorld(inventory={"burner-mining-drill": 1, "coal": 10})
    tile = world.map.nearest("iron-ore", 0, 0)
    center = GD.entity_center("burner-mining-drill", tile[0], tile[1])
    world.x, world.y = center
    act(world, "place", entity="burner-mining-drill", x=center[0], y=center[1])
    drill = world.entity_at(*center)
    world.advance(40)
    assert drill.status == sw.NO_FUEL
    act(world, "insert", x=center[0], y=center[1], item="coal", count=10)
    world.advance(40)
    # 0.25 mining speed / 1 s mining time = 0.25 ore/s.
    assert drill.outputs["iron-ore"] == pytest.approx(10.0, rel=0.02)
    # 150 kW for 40 s = 6 MJ = 1.5 coal.
    assert drill.fuel["coal"] == pytest.approx(8.5, rel=0.02)
    assert drill.status == sw.WORKING


def test_unconnected_drill_feeds_the_entity_it_points_at():
    world = sw.SimWorld(inventory={"burner-mining-drill": 1, "stone-furnace": 1, "coal": 10})
    tile = world.map.nearest("iron-ore", 0, 0)
    center = GD.entity_center("burner-mining-drill", tile[0], tile[1])
    offset = GD.drills["burner-mining-drill"]["output_offset"]
    world.x, world.y = center
    act(world, "place", entity="burner-mining-drill", x=center[0], y=center[1])
    # The drill drops its ore on the tile at its output offset; a 2x2 furnace
    # whose footprint covers that tile picks it up.
    out_tile = (int(center[0] + offset[0]), int(center[1] + offset[1] - 1))
    fx, fy = GD.entity_center("stone-furnace", out_tile[0] - 1, out_tile[1] - 1)
    act(world, "place", entity="stone-furnace", x=fx, y=fy)
    act(world, "insert", x=center[0], y=center[1], item="coal", count=5)
    act(world, "insert", x=fx, y=fy, item="coal", count=5)
    world.advance(60)
    furnace = world.entity_at(fx, fy)
    assert furnace.recipe == "iron-plate"
    assert furnace.outputs.get("iron-plate", 0) > 5
    assert world.entity_at(*center).outputs == {}  # everything went into the furnace


def test_steam_chain_makes_900kw_per_engine():
    world = sw.SimWorld(inventory={"offshore-pump": 1, "boiler": 1, "steam-engine": 1, "coal": 50})
    shore = max(sorted(world.map.water))
    clear(world, shore[0], shore[1] - 4, shore[0] + 20, shore[1] + 4)
    # The lake is west of this shore, so the pump faces west (12), one row in
    # from the lake's corner where all three tiles in front of it are water.
    for name, tile, facing in (
        ("offshore-pump", (shore[0] + 1, shore[1] - 1), 12),
        ("boiler", (shore[0] + 4, shore[1]), 0),
        ("steam-engine", (shore[0] + 8, shore[1]), 0),
    ):
        center = GD.entity_center(name, *tile)
        world.x, world.y = center
        assert "placed" in act(
            world, "place", entity=name, x=center[0], y=center[1], direction=facing
        )
    # A hand-placed engine delivers only where a pole covers it (the game's
    # rule, C4): one on the engine's centre.
    engine = GD.entity_center("steam-engine", shore[0] + 8, shore[1])
    world.entities.append(sw.SimEntity("small-electric-pole", *engine))
    boiler = GD.entity_center("boiler", shore[0] + 4, shore[1])
    act(world, "insert", x=boiler[0], y=boiler[1], item="coal", count=50)
    world.advance(10)
    assert world.nominal_power() == pytest.approx(900_000, rel=0.01)
    assert world.fluids["water"] > 0
    # With nothing drawing power, the plant idles instead of burning coal.
    assert world.power_demand == 0 and world.entity_at(*boiler).fuel["coal"] == 50

    # Put a load on it: the demand is served and the coal burn matches it.
    # The labs are wired (the idealised grid): hand-placed ones this far from
    # any pole would draw nothing, which test_a_hand_placed_assembler_* covers.
    for i in range(4):
        world.entities.append(sw.SimEntity(name="lab", x=200.5 + 4 * i, y=200.5, connected=True))
    # A tech long enough to keep four labs busy for the whole minute, with
    # packs: an idle lab only draws its drain.
    world.research_queue.append("heavy-armor")
    world.bus["automation-science-pack"] = 100
    world.advance(60)
    assert world.power_demand == pytest.approx(4 * 60_000)
    assert world.power_ratio == 1.0
    assert world.entity_at(*boiler).status == sw.WORKING
    # 240 kW for 60 s = 14.4 MJ = 3.6 coal, not the boiler's full 1.8 MW.
    burned = 50 - world.entity_at(*boiler).fuel["coal"]
    assert 3.0 < burned < 6.0


def test_power_is_shared_pro_rata_when_demand_exceeds_supply():
    world = sw.SimWorld(researched={"automation"})
    world.entities.append(sw.SimEntity(name="solar-panel", x=0.5, y=0.5))
    for i in range(10):
        world.entities.append(
            sw.SimEntity(
                name="assembling-machine-1",
                x=10.5 + 4 * i,
                y=10.5,
                recipe="iron-gear-wheel",
                connected=True,
            )
        )
    world.bus["iron-plate"] = 1000
    world.advance(60)
    # One 60 kW panel against ten 75 kW machines.
    assert world.power_capacity == 60_000
    assert world.power_demand == 750_000
    assert world.power_ratio == pytest.approx(0.08)
    assert all(e.status == sw.WORKING for e in world.entities[1:])
    # Every machine runs, at 8% of its speed: 10 machines x 0.5 crafts/s x 0.08
    # over a minute is about 24 gears.
    assert world.bus["iron-gear-wheel"] == pytest.approx(24, rel=0.3)


def test_electric_machines_stall_without_power():
    world = sw.SimWorld(researched={"automation"})
    machine = sw.SimEntity(
        name="assembling-machine-1", x=0.5, y=0.5, recipe="iron-gear-wheel", connected=True
    )
    world.entities.append(machine)
    world.bus["iron-plate"] = 100
    world.advance(5)
    assert machine.status == sw.NO_POWER
    assert world.bus["iron-plate"] == 100


def test_connected_machines_use_the_bus_and_a_chest_is_its_window():
    world = sw.SimWorld(researched={"automation"})
    world.entities.append(sw.SimEntity(name="solar-panel", x=0.5, y=0.5))
    world.entities.append(
        sw.SimEntity(
            name="assembling-machine-1",
            x=10.5,
            y=10.5,
            recipe="iron-gear-wheel",
            connected=True,
        )
    )
    chest = sw.SimEntity(name="steel-chest", x=20.5, y=20.5, connected=True)
    world.entities.append(chest)
    world.bus["iron-plate"] = 100
    world.advance(10)
    assert world.bus["iron-gear-wheel"] > 0
    view = world.observe()
    window = view.entity_at(20.5, 20.5)
    assert window.contents["iron-plate"] < 100
    assert window.contents["iron-gear-wheel"] >= 1
    assert m.evaluate(m.entity_contains(20.5, 20.5, "iron-gear-wheel", 1), view)


def test_insert_into_a_connected_chest_fills_the_bus():
    world = sw.SimWorld(inventory={"steel-chest": 1, "coal": 20})
    clear(world, -6, -6, 6, 6)
    world.x, world.y = 2.5, 2.5
    act(world, "place", entity="steel-chest", x=2.5, y=2.5, connected=True)
    act(world, "insert", x=2.5, y=2.5, item="coal", count=20)
    assert world.bus["coal"] == 20
    assert "took 5x coal" in act(world, "take", x=2.5, y=2.5, item="coal", count=5)
    assert world.bus["coal"] == 15


def test_research_requires_prerequisites_and_packs():
    world = sw.SimWorld(researched=set())
    assert "missing prerequisites" in act(world, "research", tech="automation")
    # A trigger tech cannot be queued: the run has to do the thing.
    detail = act(world, "research", tech="steam-power")
    assert "needs its trigger: craft-item iron-plate x50" in detail
    assert "steam-power" not in world.researched
    world.production["iron-plate"] = 50
    assert "granted by its trigger" in act(world, "research", tech="steam-power")
    assert "already researched" in act(world, "research", tech="steam-power")
    with pytest.raises(BackendError, match="unknown technology"):
        act(world, "research", tech="warp-drive")


def test_trigger_techs_fire_from_what_the_run_actually_did():
    world = sw.SimWorld(researched=set())
    # 2.0's early gates: 50 iron plates unlock steam power, 10 copper plates
    # unlock electronics, and crafting a lab unlocks the red science pack.
    world.production.update({"iron-plate": 49, "copper-plate": 10})
    assert set(world.check_triggers()) == {"electronics"}
    assert "steam-power" not in world.researched
    world.production["iron-plate"] = 50
    assert "steam-power" in world.check_triggers()
    assert "pipe" in world._unlocked_recipes() and "lab" in world._unlocked_recipes()
    world.production["lab"] = 1
    assert "automation-science-pack" in world.check_triggers()
    assert "automation-science-pack" in world._unlocked_recipes()
    assert world.check_triggers() == []  # nothing fires twice
    assert not world.trigger_satisfied("automation")  # no trigger at all


def test_oil_processing_triggers_when_a_pumpjack_touches_crude():
    world = sw.SimWorld(researched={"oil-gathering"})
    tile = world.map.nearest("crude-oil", 0, 0)
    center = GD.entity_center("pumpjack", tile[0], tile[1])
    world.entities.append(sw.SimEntity(name="pumpjack", x=center[0], y=center[1], connected=True))
    world.entities.append(sw.SimEntity(name="solar-panel", x=-40.5, y=-40.5))
    world.advance(10)
    assert "crude-oil" in world.mined
    assert "oil-processing" in world.researched
    assert world.fluids.get("crude-oil", 0) > 0  # crude is a fluid, not an item


def test_labs_consume_packs_and_finish_research():
    world = sw.SimWorld(researched={"steam-power", "electronics", "automation-science-pack"})
    world.entities.append(sw.SimEntity(name="solar-panel", x=-10.5, y=-10.5))
    lab = sw.SimEntity(name="lab", x=0.5, y=0.5, connected=True)
    world.entities.append(lab)
    world.bus["automation-science-pack"] = 50
    assert "queued research automation" in act(world, "research", tech="automation")
    world.advance(5)
    assert lab.status == sw.NO_POWER or lab.status == sw.WORKING
    world.entities.append(sw.SimEntity(name="solar-panel", x=-20.5, y=-20.5))
    world.advance(120)  # automation: 10 units x 10 s
    assert "automation" in world.researched
    # 10 packs went into the research; the rest is on the bus or buffered in
    # the lab (its inserters keep a few recipes' worth in front of it).
    buffered = lab.inputs.get("automation-science-pack", 0)
    assert world.bus["automation-science-pack"] + buffered == pytest.approx(40, abs=0.6)
    assert any("researched automation" in e for e in world.events)


def test_lab_stalls_without_packs():
    world = sw.SimWorld(researched={"steam-power", "electronics", "automation-science-pack"})
    world.entities.append(sw.SimEntity(name="solar-panel", x=-10.5, y=-10.5))
    lab = sw.SimEntity(name="lab", x=0.5, y=0.5, connected=True)
    world.entities.append(lab)
    act(world, "research", tech="automation")
    world.advance(10)
    assert lab.status == sw.NO_INGREDIENTS
    assert "automation" not in world.researched


def test_silo_builds_fifty_parts_then_launches():
    world = sw.SimWorld(researched={"rocket-silo"})
    silo = sw.SimEntity(name="rocket-silo", x=4.5, y=4.5, recipe="rocket-part", connected=True)
    world.entities.append(silo)
    for i in range(80):  # 80 panels x 60 kW ~ the silo's 3.99 MW active draw
        world.entities.append(sw.SimEntity(name="solar-panel", x=100.5 + 3 * i, y=100.5))
    world.bus.update({"processing-unit": 100, "low-density-structure": 100, "rocket-fuel": 100})
    world.inventory["space-platform-starter-pack"] = 1
    world.x, world.y = 4.5, 4.5
    assert "rocket has 0/50 parts" in act(world, "launch", x=4.5, y=4.5)
    world.advance(300)
    assert silo.rocket_parts == 50
    assert silo.status == sw.OUTPUT_FULL  # a full rocket stops building parts
    # M10 waits on the parts as the silo's contents (it timed out beside a
    # finished rocket while the model kept them out of the view).
    assert m.evaluate(m.entity_contains(4.5, 4.5, "rocket-part", 50, tol=4.5), world.observe())
    detail = act(world, "launch", x=4.5, y=4.5, cargo="space-platform-starter-pack")
    assert "rocket launched" in detail
    assert world.rockets_launched == 1
    assert silo.rocket_parts == 0
    assert world.inventory.get("space-platform-starter-pack", 0) == 0
    assert world.observe().rockets_launched == 1
    assert m.evaluate(m.rockets_launched(1), world.observe())


def test_launch_needs_a_silo_and_its_cargo():
    world = sw.SimWorld(researched={"rocket-silo"})
    assert "no rocket silo" in act(world, "launch", x=0.0, y=0.0)
    silo = sw.SimEntity(name="rocket-silo", x=4.5, y=4.5, rocket_parts=50)
    world.entities.append(silo)
    assert "no space-platform-starter-pack to launch" in act(
        world, "launch", x=4.5, y=4.5, cargo="space-platform-starter-pack"
    )
    silo.inputs["space-platform-starter-pack"] = 1
    assert "rocket launched" in act(
        world, "launch", x=4.5, y=4.5, cargo="space-platform-starter-pack"
    )


# -- blueprints ----------------------------------------------------------------


def furnace_blueprint() -> str:
    return encode(
        assemble(
            [Entity(name="stone-furnace", x=0, y=0), Entity(name="stone-furnace", x=2, y=0)],
            label="t",
            icons=["stone-furnace"],
        )
    )


def test_stamp_is_locked_until_construction_robotics():
    world = sw.SimWorld(researched=set())
    detail = act(world, "stamp", blueprint=furnace_blueprint(), x=0.0, y=0.0)
    assert "locked until construction-robotics" in detail
    assert world.entities == []


def test_stamped_ghosts_are_built_by_bots_from_stock():
    world = sw.SimWorld(
        researched={"construction-robotics"}, inventory={"roboport": 1, "stone-furnace": 2}
    )
    clear(world, -10, 40, 20, 60)
    center = GD.entity_center("roboport", 0, 42)
    world.x, world.y = center
    act(world, "place", entity="roboport", x=center[0], y=center[1])
    assert "stamped 2 ghosts" in act(world, "stamp", blueprint=furnace_blueprint(), x=1.0, y=50.0)
    view = world.observe()
    assert view.entity_at(1.0, 50.0).name == "stone-furnace-ghost"
    assert view.entity_at(1.0, 50.0, name="stone-furnace") is None
    world.advance(20)
    built = [e for e in world.entities if e.name == "stone-furnace" and not e.ghost]
    assert len(built) == 2
    assert world.inventory.get("stone-furnace", 0) == 0
    assert all(e.connected for e in built)  # a module blueprint carries its logistics


def test_ghosts_stay_ghosts_without_items_or_a_roboport():
    world = sw.SimWorld(researched={"construction-robotics"}, inventory={})
    act(world, "stamp", blueprint=furnace_blueprint(), x=1.0, y=50.0)
    world.advance(30)
    assert all(e.ghost for e in world.entities)  # no roboport
    world.entities.append(sw.SimEntity(name="roboport", x=2.0, y=44.0))
    world.advance(30)
    assert all(e.ghost for e in world.entities if e.name == "stone-furnace")  # no items


# -- integration with the engine ----------------------------------------------


def test_engine_drives_the_world_including_wait_steps():
    world = sw.SimWorld(inventory={"stone-furnace": 1, "coal": 5, "iron-ore": 8})
    clear(world, -6, -6, 6, 6)
    steps = [
        m.Step(id="walk", kind="walk", params={"x": 2.0, "y": 2.0}, expect=[m.near(2.0, 2.0)]),
        m.Step(
            id="place",
            kind="place",
            params={"entity": "stone-furnace", "x": 2.0, "y": 2.0},
            expect=[m.entity_at("stone-furnace", 2.0, 2.0)],
        ),
        m.Step(
            id="fuel",
            kind="insert",
            params={"x": 2.0, "y": 2.0, "item": "coal", "count": 5},
            expect=[m.entity_contains(2.0, 2.0, "coal", 5), m.item_delta("coal", at_most=-5)],
        ),
        m.Step(
            id="feed",
            kind="insert",
            params={"x": 2.0, "y": 2.0, "item": "iron-ore", "count": 8},
            expect=[m.entity_recipe(2.0, 2.0, "iron-plate")],
        ),
        m.Step(
            id="smelt",
            kind="wait",
            params={"poll": 2.0},
            expect=[m.entity_contains(2.0, 2.0, "iron-plate", 8)],
            timeout=120.0,
        ),
        m.Step(
            id="collect",
            kind="take",
            params={"x": 2.0, "y": 2.0, "item": "iron-plate", "count": 8},
            expect=[m.has_item("iron-plate", 8)],
        ),
    ]
    mission = m.Mission(name="first-plates", steps=steps)
    engine = Engine(world, log=lambda *_: None, clock=lambda: world.time, sleep=world.advance)
    report = engine.run(mission)
    assert report.ok, report.summary()
    assert world.inventory["iron-plate"] == 8
    # 8 plates at 3.2 s each, plus the hand actions.
    assert 25 < world.time < 60
    assert report.results[-1].delta["inventory"]["iron-plate"] == 8


def test_observe_reports_natural_entities_until_they_are_mined():
    world = sw.SimWorld()
    tree = next(iter(world.map.trees))
    view = world.observe()
    assert view.entity_at(tree[0] + 0.5, tree[1] + 0.5) is not None
    world.x, world.y = tree[0] + 0.5, tree[1] + 0.5
    act(world, "mine", x=tree[0] + 0.5, y=tree[1] + 0.5)
    assert m.evaluate(m.no_entity_at(tree[0] + 0.5, tree[1] + 0.5, tol=0.4), world.observe())


def test_clearest_direction_avoids_obstacles():
    world_map = sw.SimMap(
        trees={(x, 1): "tree-01" for x in range(-2, 3)},
        rocks={(1, y): "big-rock" for y in range(1, 6)},
    )
    key, count = world_map.clearest_direction(0, 0, length=10, width=2)
    # South and east are cluttered; north and west are clear.
    assert key in ("w", "a")
    assert count == 0
    empty = sw.SimMap()
    assert empty.clearest_direction()[1] == 0


def test_from_oracle_treats_crash_site_wrecks_as_blocking():
    db = {
        "resources": [],
        "crash_site": [{"name": "crash-site-spaceship", "x": -5.5, "y": -6.5}],
    }
    world_map = sw.SimMap.from_oracle(db)
    assert world_map.rocks[(-6, -7)] == "crash-site-spaceship"


def test_hand_craft_queues_missing_intermediates():
    """The crafting GUI makes the sub-recipes you are short of."""
    world = sw.SimWorld(
        inventory={"iron-plate": 10, "copper-plate": 10},
        researched={"steam-power", "electronics"},
    )
    # An inserter needs a circuit and a gear; neither is in the inventory, but
    # both are hand-craftable from the plates that are. The inserter is the
    # second result of its own search (the compiler names the slot).
    detail = act(world, "craft", item="inserter", count=1, slot=[1, 0])
    assert "crafted 1x inserter" in detail
    assert world.inventory["inserter"] == 1
    assert world.inventory["iron-plate"] < 10 and world.inventory["copper-plate"] < 10


def test_hand_craft_reports_the_base_material_it_lacks():
    world = sw.SimWorld(inventory={"iron-plate": 1}, researched={"steam-power", "electronics"})
    detail = act(world, "craft", item="inserter", count=5)
    assert "short of" in detail and "plate" in detail
    assert "inserter" not in world.inventory


# -- hand-fed assembling machines (the hand-craft policy's assembler cell) ------


def cell_world(pole_at=(3.5, 1.5), panel_at=(5.5, 1.5)):
    """An assembler at (1.5, 1.5), a small pole, and a solar panel on the pole."""
    world = sw.SimWorld(
        inventory={"assembling-machine-1": 1, "iron-plate": 400, "copper-plate": 50},
        researched={"automation", "electronics"},
    )
    clear(world, -10, -10, 30, 30)
    world.x, world.y = 1.5, 5.5
    act(world, "place", entity="assembling-machine-1", x=1.5, y=1.5)
    world.entities.append(sw.SimEntity(name="small-electric-pole", x=pole_at[0], y=pole_at[1]))
    world.entities.append(sw.SimEntity(name="solar-panel", x=panel_at[0], y=panel_at[1]))
    return world


def test_a_hand_placed_assembler_crafts_at_its_speed_when_a_pole_powers_it():
    world = cell_world()
    act(world, "set_recipe", x=1.5, y=1.5, recipe="iron-gear-wheel")
    assert "inserted 100x iron-plate" in act(
        world, "insert", x=1.5, y=1.5, item="iron-plate", count=100
    )
    world.advance(20)
    machine = world.entity_at(1.5, 1.5)
    assert world.powered(machine) and machine.status == sw.WORKING
    # assembling-machine-1 is crafting speed 0.5: a 0.5 s gear takes 1 s, so
    # 20 s makes 20 gears from 40 plates (a 60 kW panel against 75 kW: ~80%).
    assert 14 <= machine.outputs["iron-gear-wheel"] <= 20
    assert "took" in act(world, "take", x=1.5, y=1.5, item="iron-gear-wheel", count=10)


def test_a_hand_placed_assembler_without_a_pole_never_runs():
    world = cell_world(pole_at=(20.5, 20.5))  # the pole covers neither
    act(world, "set_recipe", x=1.5, y=1.5, recipe="iron-gear-wheel")
    act(world, "insert", x=1.5, y=1.5, item="iron-plate", count=100)
    world.advance(30)
    machine = world.entity_at(1.5, 1.5)
    assert machine.status == sw.NO_POWER
    assert "iron-gear-wheel" not in machine.outputs
    assert world.power_demand == 0


def test_a_pole_network_with_no_generator_on_it_powers_nothing():
    # The pole covers the machine, but the panel is beyond any pole: no power.
    world = cell_world(pole_at=(3.5, 1.5), panel_at=(25.5, 25.5))
    act(world, "set_recipe", x=1.5, y=1.5, recipe="iron-gear-wheel")
    act(world, "insert", x=1.5, y=1.5, item="iron-plate", count=100)
    world.advance(10)
    assert world.entity_at(1.5, 1.5).status == sw.NO_POWER
    # A second pole within wire reach of the first, on the panel, joins them.
    world.entities.append(sw.SimEntity(name="small-electric-pole", x=10.5, y=1.5))
    world.entities.append(sw.SimEntity(name="solar-panel", x=12.5, y=1.5))
    world.advance(10)
    assert world.entity_at(1.5, 1.5).status == sw.WORKING


def test_a_hand_fed_assembler_takes_only_its_ingredients_one_stack_each():
    world = cell_world()
    assert "has no recipe" in act(world, "insert", x=1.5, y=1.5, item="iron-plate", count=10)
    assert world.inventory["iron-plate"] == 400
    act(world, "set_recipe", x=1.5, y=1.5, recipe="iron-gear-wheel")
    assert "not an ingredient" in act(world, "insert", x=1.5, y=1.5, item="copper-plate", count=10)
    # One stack of iron plates (100) goes in; the rest stays in the hand.
    assert "inserted 100x" in act(world, "insert", x=1.5, y=1.5, item="iron-plate", count=300)
    assert world.inventory["iron-plate"] == 300
    assert "slot is full" in act(world, "insert", x=1.5, y=1.5, item="iron-plate", count=5)


def test_a_hand_fed_assembler_stops_when_its_output_slot_holds_a_stack():
    world = cell_world()
    world.entities.append(sw.SimEntity(name="solar-panel", x=1.5, y=5.5))
    world.entities.append(sw.SimEntity(name="solar-panel", x=1.5, y=-2.5))
    act(world, "set_recipe", x=1.5, y=1.5, recipe="copper-cable")
    machine = world.entity_at(1.5, 1.5)
    machine.inputs["copper-plate"] = 150.0  # more than one stack's worth of cable
    world.advance(400)
    stack = GD.items["copper-cable"]["stack_size"]
    assert machine.outputs["copper-cable"] == stack
    assert machine.status == sw.OUTPUT_FULL


def test_changing_a_hand_fed_machines_recipe_hands_its_contents_back():
    world = cell_world()
    act(world, "set_recipe", x=1.5, y=1.5, recipe="iron-gear-wheel")
    act(world, "insert", x=1.5, y=1.5, item="iron-plate", count=100)
    world.advance(4)
    machine = world.entity_at(1.5, 1.5)
    made = int(machine.outputs.get("iron-gear-wheel", 0))
    left = int(machine.inputs["iron-plate"])
    act(world, "set_recipe", x=1.5, y=1.5, recipe="copper-cable")
    assert machine.inputs == {} and machine.outputs == {}
    assert world.inventory["iron-plate"] == 300 + left
    assert world.inventory.get("iron-gear-wheel", 0) == made


def test_an_exactly_loaded_machine_finishes_its_last_craft():
    world = cell_world()
    world.entities.append(sw.SimEntity(name="solar-panel", x=1.5, y=5.5))
    act(world, "set_recipe", x=1.5, y=1.5, recipe="iron-gear-wheel")
    act(world, "insert", x=1.5, y=1.5, item="iron-plate", count=6)
    world.advance(60)
    machine = world.entity_at(1.5, 1.5)
    assert machine.outputs["iron-gear-wheel"] == 3 and machine.inputs == {}


def test_an_idle_machine_draws_only_its_drain():
    world = cell_world()
    act(world, "set_recipe", x=1.5, y=1.5, recipe="iron-gear-wheel")
    world.advance(5)  # a recipe and nothing to make
    assert world.power_demand == pytest.approx(75_000 * sw.IDLE_DRAIN)
    act(world, "insert", x=1.5, y=1.5, item="iron-plate", count=100)
    world.advance(5)
    assert world.power_demand == pytest.approx(75_000)


def test_hand_crafting_time_is_counted():
    world = sw.SimWorld(inventory={"iron-plate": 20})
    act(world, "craft", item="iron-gear-wheel", count=10)
    assert world.hand_craft_seconds == pytest.approx(10 * GD.recipes["iron-gear-wheel"].energy)


# -- the M9 strand (offline, model map): mall limits, the chest window, bots ---


def mall_world(recipe="iron-gear-wheel", limit=None):
    """A powered, wired assembler on `recipe`, configured the way a mission does."""
    world = sw.SimWorld(researched={"automation"}, inventory={"assembling-machine-1": 1})
    world.entities.append(sw.SimEntity(name="solar-panel", x=40.5, y=40.5))
    clear(world, -6, -6, 6, 6)
    world.x, world.y = 2.5, 2.5
    act(world, "place", entity="assembling-machine-1", x=0.5, y=0.5, connected=True)
    params = {"x": 0.5, "y": 0.5, "recipe": recipe}
    if limit is not None:
        params["limit"] = limit
    act(world, "set_recipe", **params)
    return world, world.entity_at(0.5, 0.5)


def test_a_limited_machine_stops_at_its_limit_and_restocks_after_a_take():
    world, machine = mall_world(limit={"iron-gear-wheel": 5})
    world.bus["iron-plate"] = 500
    world.advance(120)
    # Unlimited, it would make gears until the bus held ten stacks.
    assert world.bus["iron-gear-wheel"] == 5
    assert machine.status == sw.OUTPUT_FULL
    # ...and it does not park more than one craft's ingredients while it waits.
    assert machine.inputs.get("iron-plate", 0.0) <= 2.0
    world.bus["iron-gear-wheel"] -= 3
    world.advance(60)
    assert world.bus["iron-gear-wheel"] == 5


def test_an_unlimited_wired_machine_still_fills_the_bus():
    world, machine = mall_world()
    world.bus["iron-plate"] = 500
    world.advance(120)
    assert world.bus["iron-gear-wheel"] > 5
    assert machine.limits == {}


def test_a_limit_on_something_the_recipe_does_not_make_is_refused():
    with pytest.raises(BackendError, match="not made by"):
        mall_world(limit={"copper-cable": 5})


def window_world(filters=None):
    world = sw.SimWorld(inventory={"wooden-chest": 1})
    clear(world, -6, -6, 6, 6)
    world.x, world.y = 2.5, 2.5
    params = {"entity": "wooden-chest", "x": 2.5, "y": 2.5, "connected": True}
    if filters is not None:
        params["filters"] = filters
    detail = act(world, "place", **params)
    # Seventeen kinds on the bus, steel-plate last in name order: the bus the
    # model map's M9 had (18 kinds, steel 17th).
    kinds = sorted(i for i, v in GD.items.items() if v.get("stack_size", 0) >= 50)
    for item in [k for k in kinds if k < "steel-plate"][:16]:
        world.bus[item] = 10
    world.bus["steel-plate"] = 40
    return world, detail


def test_an_unfiltered_chest_cannot_show_more_kinds_than_it_has_slots():
    world, _ = window_world()
    view = world.observe()
    assert not m.evaluate(m.entity_contains(2.5, 2.5, "steel-plate", 16), view)


def test_a_filtered_chest_shows_its_items_however_many_kinds_the_bus_carries():
    world, _ = window_world(filters=["iron-plate", "steel-plate"])
    world.bus["iron-plate"] = 7
    view = world.observe()
    assert m.evaluate(m.entity_contains(2.5, 2.5, "steel-plate", 16), view)
    assert view.entity_at(2.5, 2.5).contents == {"iron-plate": 7, "steel-plate": 40}
    assert "took 16x steel-plate" in act(world, "take", x=2.5, y=2.5, item="steel-plate", count=16)
    assert "is filtered to" in act(world, "take", x=2.5, y=2.5, item="coal", count=1)


def test_a_chest_refuses_more_filters_than_slots():
    world = sw.SimWorld(inventory={"wooden-chest": 1})
    clear(world, -6, -6, 6, 6)
    world.x, world.y = 2.5, 2.5
    filters = [f"item-{i}" for i in range(17)]
    detail = act(
        world, "place", entity="wooden-chest", x=2.5, y=2.5, connected=True, filters=filters
    )
    assert "16 slots" in detail and world.entities == []


def test_bots_skip_a_ghost_they_have_nothing_for_and_build_the_rest():
    furnaces = encode(
        assemble(
            [
                Entity(name="steel-furnace", x=0, y=0),
                Entity(name="stone-furnace", x=2, y=0),
                Entity(name="stone-furnace", x=4, y=0),
            ],
            label="t",
            icons=["stone-furnace"],
        )
    )
    world = sw.SimWorld(
        researched={"construction-robotics"},
        inventory={"roboport": 1, "stone-furnace": 2},
    )
    clear(world, -10, 40, 20, 60)
    center = GD.entity_center("roboport", 0, 42)
    world.x, world.y = center
    act(world, "place", entity="roboport", x=center[0], y=center[1])
    act(world, "stamp", blueprint=furnaces, x=1.0, y=50.0)
    world.advance(30)
    built = sorted(e.name for e in world.entities if e.name != "roboport" and not e.ghost)
    ghosts = [e.name for e in world.entities if e.ghost]
    # The steel furnace is first in the queue and nothing can build it; the
    # bots still build both stone furnaces (the old model stopped at it).
    assert built == ["stone-furnace", "stone-furnace"]
    assert ghosts == ["steel-furnace"]
    # Idle bots bank no credit while they wait for the missing item.
    assert world._ghost_credit <= 1.0 + 1e-9
    world.inventory["steel-furnace"] = 1
    world.advance(5)
    assert not any(e.ghost for e in world.entities)


# -- finite ore (the m5-0381 stall: a bootstrap drill's tiles ran out) ----------


def test_the_oracle_amounts_come_through_and_oil_stays_unbounded():
    db = {
        "resources": [
            {"name": "iron-ore", "x": 12.5, "y": -3.5, "amount": 519},
            {"name": "crude-oil", "x": 60.5, "y": 60.5, "amount": 523060},
            {"name": "stone", "x": 1.5, "y": 1.5},
        ]
    }
    world_map = sw.SimMap.from_oracle(db)
    assert world_map.amount((12, -4)) == 519
    assert world_map.amount((60, 60)) == float("inf")
    assert world_map.amount((1, 1)) == float("inf")
    assert world_map.amount((99, 99)) == 0
    assert world_map.patch_amount("iron-ore") == 519


def test_the_model_map_is_unbounded_unless_asked_and_richer_in_the_middle():
    assert sw.SimMap.nauvis_like().amounts == {}
    finite = sw.SimMap.nauvis_like(ore={"iron-ore": 600})
    centre, rim = finite.amount((28, -4)), finite.amount((28 + 15, -4))
    assert centre == 900 and rim == 300
    assert finite.amount(finite.nearest("coal", 0, 0)) == float("inf")  # not asked for
    assert 0 < finite.patch_amount("iron-ore") < float("inf")


def test_take_spends_a_tile_and_an_exhausted_tile_is_no_longer_ore():
    world_map = sw.SimMap(resources={(0, 0): "iron-ore", (1, 0): "iron-ore"}, amounts={(0, 0): 5})
    assert world_map.take((0, 0), 3) == 3 and world_map.amount((0, 0)) == 2
    assert world_map.take((0, 0), 10) == 2
    assert world_map.resource_at((0, 0)) is None and world_map.patch("iron-ore") == [(1, 0)]
    assert world_map.take((0, 0), 1) == 0
    assert world_map.take((1, 0), 1000) == 1000  # no amount: unbounded


def test_mining_area_is_the_drills_reach_not_its_body():
    assert len(sw.mining_area("electric-mining-drill", 0.5, 0.5)) == 25
    assert sorted(sw.mining_area("burner-mining-drill", 1.0, 1.0)) == [
        (0, 0),
        (0, 1),
        (1, 0),
        (1, 1),
    ]
    assert len(sw.mining_area("pumpjack", 0.5, 0.5)) == 1
    # An unknown drill falls back to its own footprint.
    assert len(sw.mining_area("big-mining-drill", 0.5, 0.5, GD)) == 169


def test_a_drill_stops_when_the_ore_under_it_runs_out():
    tiles = {(x, y): "iron-ore" for x in range(-4, 6) for y in range(-4, 6)}
    world = sw.SimWorld(
        sim_map=sw.SimMap(resources=tiles, amounts={t: 2 for t in tiles}),
        inventory={"burner-mining-drill": 1, "coal": 20},
    )
    world.x, world.y = 3.0, 3.0
    act(world, "place", entity="burner-mining-drill", x=1.0, y=1.0)
    act(world, "insert", x=1.0, y=1.0, item="coal", count=20)
    drill = world.entity_at(1.0, 1.0)
    world.advance(60)  # 0.25 ore/s would be 15 ore; its four tiles hold 8
    assert drill.outputs["iron-ore"] == 8
    assert drill.status == sw.NO_RESOURCE
    assert all(world.map.resource_at(t) is None for t in sw.mining_area(drill.name, 1.0, 1.0))
    assert world.map.resource_at((4, 4)) == "iron-ore"  # untouched beyond its area


def test_hand_mining_spends_tiles_in_reach_then_reports_exhaustion():
    tiles = {(0, 0): "stone", (1, 0): "stone", (30, 0): "stone"}
    world = sw.SimWorld(
        sim_map=sw.SimMap(resources=tiles, amounts={(0, 0): 3, (1, 0): 4, (30, 0): 50})
    )
    world.x, world.y = 0.5, 1.5
    assert "mined 5x stone" in act(world, "mine_resource", resource="stone", count=5)
    assert world.map.resource_at((0, 0)) is None and world.map.amount((1, 0)) == 2
    assert "mined 2x stone" in act(world, "mine_resource", resource="stone", count=10)
    assert world.inventory["stone"] == 7
    assert "out of reach" in act(world, "mine_resource", resource="stone", count=1)


def test_ore_under_a_building_cannot_be_hand_mined():
    """The game's cursor selects the building over its ore, and the held button
    picks the building up. The compiled M5 hand-mined coal under its own burner
    drill (m5-0538): the model let it, the game would not."""
    tiles = {(x, y): "coal" for x in range(0, 4) for y in range(0, 2)}
    world = sw.SimWorld(
        sim_map=sw.SimMap(resources=tiles, amounts={t: 10 for t in tiles}),
        inventory={"burner-mining-drill": 1},
    )
    world.x, world.y = 2.0, 2.5
    act(world, "place", entity="burner-mining-drill", x=1.0, y=1.0)  # covers x 0..1
    detail = act(world, "mine_resource", resource="coal", count=3, x=0.5, y=0.5)
    assert "under burner-mining-drill" in detail and "coal" not in world.inventory
    # Without a named tile, and when one runs dry, only the free tiles are spent.
    assert "mined 25x coal" in act(world, "mine_resource", resource="coal", count=25)
    assert all(world.map.amount(t) == 10 for t in [(0, 0), (1, 0), (0, 1), (1, 1)])
    assert world.map.amount((2, 0)) < 10 or world.map.amount((2, 1)) < 10
    assert sw.SimMap(resources=tiles).nearest("coal", 0, 0, exclude=set(tiles)) is None


def test_queuing_research_keeps_the_running_ones_progress_and_takes_queued_prerequisites():
    world = sw.SimWorld(researched={"automation-science-pack", "electronics", "automation"})
    world.entities.append(sw.SimEntity(name="lab", x=0.5, y=0.5, connected=True))
    world.entities.append(sw.SimEntity(name="solar-panel", x=10.5, y=10.5))
    world.bus["automation-science-pack"] = 500
    assert "missing prerequisites" in act(world, "research", tech="automation-2")
    assert "queued" in act(world, "research", tech="steel-processing")
    world.advance(30)
    progress = world.research_units
    assert progress > 0
    # Queuing behind it leaves its progress alone (the old model reset it).
    assert "queued" in act(world, "research", tech="logistic-science-pack")
    assert world.research_units >= progress
    # automation-2's prerequisites are queued ahead now: the game's queue takes it.
    assert "queued" in act(world, "research", tech="automation-2")
    assert world.research_queue == ["steel-processing", "logistic-science-pack", "automation-2"]


def test_a_pumpjack_needs_the_well_under_its_centre():
    """resource searching radius 0.49: the well must be the middle tile. The
    compiler used to put the well at the top-left corner, which on the real
    map's single-tile wells left every pumpjack mining nothing."""
    world = sw.SimWorld(
        sim_map=sw.SimMap(resources={(10, 10): "crude-oil"}),
        inventory={"pumpjack": 2},
        researched={"oil-gathering"},
    )
    world.x, world.y = 14.0, 14.0
    corner = act(world, "place", entity="pumpjack", x=11.5, y=11.5)  # well at top-left
    assert "cannot be placed off" in corner
    assert "placed" in act(world, "place", entity="pumpjack", x=10.5, y=10.5)


def test_a_drill_mines_the_ore_under_its_body_not_what_its_reach_touches():
    tiles = {(x, y): "iron-ore" for x in range(-1, 2) for y in range(-1, 2)}
    tiles[(-2, -2)] = "stone"  # in the 5x5 reach, first in row order
    world = sw.SimWorld(
        sim_map=sw.SimMap(resources=tiles),
        inventory={"electric-mining-drill": 1},
        researched={"electric-mining-drill"},
    )
    world.entities.append(sw.SimEntity(name="solar-panel", x=40.5, y=40.5))
    world.x, world.y = 4.0, 4.0
    act(world, "place", entity="electric-mining-drill", x=0.5, y=0.5, connected=True)
    world.advance(20)
    assert world.bus.get("iron-ore", 0) > 0 and "stone" not in world.bus


def test_a_fill_to_insert_tops_a_boiler_up_to_the_level_and_no_further():
    """The model of actions.do_insert's `fill_to` (live m5-0454: the plan
    could not know what the boiler burnt, so the top-up reads it)."""
    world = sw.SimWorld(gd=GD, inventory={"coal": 30})
    boiler = sw.SimEntity(name="boiler", x=0.5, y=0.0, fuel={"coal": 35.0})
    world.entities.append(boiler)
    assert "inserted 5x coal" in act(
        world, "insert", x=0.5, y=0.0, item="coal", count=30, fill_to=40
    )
    assert boiler.fuel["coal"] == 40.0 and world.inventory["coal"] == 25
    assert "already holds coal=40" in act(
        world, "insert", x=0.5, y=0.0, item="coal", count=30, fill_to=40
    )
    assert world.inventory["coal"] == 25
    boiler.fuel = {}
    act(world, "insert", x=0.5, y=0.0, item="coal", count=20, fill_to=40)
    assert boiler.fuel["coal"] == 20.0  # never more than the step's count


def test_a_machine_holding_a_hair_under_one_crafts_worth_still_crafts():
    """Inputs are fractional rates, so 60 can arrive as 59.99999999999999.

    Floored, that is no craft: the M10 starter pack's assembler stood full and
    idle for 13 000 s on 59.99999999999999 foundations.
    """
    world = sw.SimWorld(researched={"automation"})
    world.entities.append(sw.SimEntity(name="solar-panel", x=0.5, y=0.5))
    machine = sw.SimEntity(
        name="assembling-machine-1", x=10.5, y=10.5, recipe="iron-gear-wheel", connected=True
    )
    machine.inputs["iron-plate"] = 2 - 2e-15
    world.entities.append(machine)
    world.advance(30)
    assert world.production.get("iron-gear-wheel", 0) >= 1


def test_a_burners_fuel_slot_holds_one_stack():
    """The game's burners have one fuel slot of one stack: a hand insert moves
    what fits and the rest stays in the hand (live m5-1037: the boiler held 5
    coal, 45 of 50 went in). The simulator took any count before."""
    world = sw.SimWorld(gd=GD, inventory={"coal": 60})
    furnace = sw.SimEntity(name="stone-furnace", x=0.0, y=0.0, fuel={"coal": 47.4})
    world.entities.append(furnace)
    assert "inserted 3x coal" in act(world, "insert", x=0.0, y=0.0, item="coal", count=5)
    assert furnace.fuel["coal"] == pytest.approx(50.4)
    assert world.inventory["coal"] == 57
    assert "fuel slot is full" in act(world, "insert", x=0.0, y=0.0, item="coal", count=5)
    assert world.inventory["coal"] == 57
    # Wood in the one slot leaves no room for coal.
    drill = sw.SimEntity(name="burner-mining-drill", x=10.0, y=0.0, fuel={"wood": 2.0})
    world.entities.append(drill)
    assert "fuel slot is full" in act(world, "insert", x=10.0, y=0.0, item="coal", count=5)
    # An empty slot takes a full stack and no more.
    boiler = sw.SimEntity(name="boiler", x=20.5, y=0.0)
    world.entities.append(boiler)
    act(world, "insert", x=20.5, y=0.0, item="coal", count=57)
    assert boiler.fuel["coal"] == 50.0
    assert world.inventory["coal"] == 7


def test_the_character_walks_across_belts_but_not_through_chests():
    """CI of PR #26/#27, model-map m5-4311-walk: the simulator called a spot
    between belts walled in; in the game the character walks over belts,
    undergrounds and splitters (no "player" layer in their collision mask)."""
    ring = {(x, y) for x in range(-3, 4) for y in range(-3, 4)} - {
        (x, y) for x in range(-2, 3) for y in range(-2, 3)
    }
    belts = sw.SimWorld(gd=GD, sim_map=sw.SimMap())
    for i, (x, y) in enumerate(sorted(ring)):
        name = ("transport-belt", "underground-belt", "fast-transport-belt")[i % 3]
        belts.entities.append(sw.SimEntity(name=name, x=x + 0.5, y=y + 0.5))
    belts.x, belts.y = 10.5, 10.5
    walk = m.Step(id="w", kind="walk", params={"x": 0.5, "y": 0.5})
    assert "walked" in belts.do_walk(walk)
    chests = sw.SimWorld(gd=GD, sim_map=sw.SimMap())
    for x, y in sorted(ring):
        chests.entities.append(sw.SimEntity(name="wooden-chest", x=x + 0.5, y=y + 0.5))
    chests.x, chests.y = 10.5, 10.5
    assert "cannot be reached" in chests.do_walk(walk)
    assert sw.walk_over("splitter")
    assert sw.walk_over("pipe-to-ground")
    assert not sw.walk_over("pipe")
    assert not sw.walk_over("inserter")
