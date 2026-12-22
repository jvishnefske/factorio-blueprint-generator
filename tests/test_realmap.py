"""The compiler against the real seed-424242 map (an oracle dump, slimmed).

The model map in live/simworld.py is tidy: round patches, sparse trees. The
real one is not, and the first default run could not even compile M2 on it -
two drills packed side by side left no tile for the first one's furnace. This
fixture is the oracle's own answer for the map every live run starts on
(``tests/data/map-424242-r200.json.gz``: resources, water, trees and rocks
within 200 tiles of spawn), so that class of bug is caught without a game.
"""

import gzip
import json
import math
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from factorio_bot import gamedata  # noqa: E402
from live import compiler as co  # noqa: E402
from live.engine import Engine  # noqa: E402
from live.simworld import (  # noqa: E402
    SimMap,
    SimWorld,
    footprint,
    mining_area,
    offshore_pump_can_build,
    offshore_pump_directions,
)

FIXTURE = ROOT / "tests" / "data" / "map-424242-r200.json.gz"
#: Per-tile solid ore on the same fresh map (the oracle's ``amount``, tick 32).
ORE_FIXTURE = ROOT / "tests" / "data" / "map-424242-r200-ore.json.gz"
GD = gamedata.load()
#: What the character really holds on a fresh --create map (read from memory).
START = {"burner-mining-drill": 1, "stone-furnace": 1, "wood": 1}


def real_map(finite: bool = False) -> SimMap:
    """The real map; `finite` adds its per-tile ore (unbounded without it)."""
    raw = json.loads(gzip.decompress(FIXTURE.read_bytes()))
    amounts = {}
    if finite:
        ore = json.loads(gzip.decompress(ORE_FIXTURE.read_bytes()))
        amounts = {(x, y): amount for _name, x, y, amount in ore["amounts"]}
    return SimMap(
        resources={(x, y): name for name, x, y in raw["resources"]},
        water={(x, y) for x, y in raw["water"]},
        trees={(x, y): "tree-01" for x, y in raw["trees"]},
        rocks={(x, y): name for name, x, y in raw["rocks"]},
        amounts=amounts,
    )


def compile_real(through: str, finite: bool = False):
    config = co.Config(start_inventory=dict(START))
    terrain = real_map(finite)
    return co.Compiler(terrain=terrain, gd=GD, config=config).compile(through=through)


def test_fixture_is_the_map_the_live_runs_use():
    terrain = real_map()
    kinds = {name for name in terrain.resources.values()}
    assert {"iron-ore", "copper-ore", "coal", "stone", "crude-oil"} <= kinds
    assert len(terrain.trees) > 5000 and len(terrain.water) > 1000


@pytest.mark.parametrize("through", ["M2", "M3"])
def test_the_early_milestones_compile_on_the_real_map(through):
    mission = compile_real(through)
    mission.validate()
    assert mission.milestones()[-1] == through


def test_every_bootstrap_drill_has_a_furnace_over_its_output_and_nothing_overlaps():
    """The M2 pairs: each furnace covers its drill's output tile, and no two
    buildings share a tile (which is what failed to compile before)."""
    mission = compile_real("M2")
    placed = [s for s in mission.steps if s.kind == "place" and s.milestone == "M2"]
    drills = [s for s in placed if s.params["entity"] == "burner-mining-drill"]
    furnaces = [s for s in placed if s.params["entity"] == "stone-furnace"]
    assert len(drills) == 2
    tiles_of = {
        s.id: set(footprint(GD, s.params["entity"], s.params["x"], s.params["y"])) for s in placed
    }
    seen: set = set()
    for sid, tiles in tiles_of.items():
        assert not (tiles & seen), f"{sid} overlaps an earlier building"
        seen |= tiles
    ox, oy = GD.drills["burner-mining-drill"]["output_offset"]
    for drill in drills:
        out = (int((drill.params["x"] + ox) // 1), int((drill.params["y"] + oy) // 1))
        assert any(out in tiles_of[f.id] for f in furnaces), f"{drill.id} feeds no furnace"


def test_the_ore_fixture_is_the_same_map():
    terrain = real_map(finite=True)
    assert set(terrain.amounts) <= set(terrain.resources)
    iron = [t for t, name in terrain.resources.items() if name == "iron-ore"]
    assert all(t in terrain.amounts for t in iron)
    # The starting iron patch: 651 tiles, 339288 ore (oracle, tick 32).
    assert sum(terrain.amounts[t] for t in iron) == 339288


def test_the_bootstrap_pairs_stand_on_enough_ore_for_the_plates_they_smelt():
    """Live, m5-0381 waited 4 x 960 s at a burner drill with no ore left: the
    M2 pairs went on the nearest iron, the patch edge, where (66, 17) held
    711 ore and (65, 19) 842. Until the electric smeltery is up in M5 the
    pairs smelt every plate the hands use (~1200 each on this map), so with
    finite ore the same plan stalled offline at m5-0702. A pair's site has to
    hold `pair_min_ore`."""
    mission = compile_real("M2", finite=True)
    terrain = real_map(finite=True)
    drills = [
        s
        for s in mission.steps
        if s.kind == "place" and s.milestone == "M2" and s.params["entity"] == "burner-mining-drill"
    ]
    assert len(drills) == 2
    for drill in drills:
        area = mining_area("burner-mining-drill", drill.params["x"], drill.params["y"])
        ore = sum(terrain.amount(t) for t in area if terrain.resources.get(t) == "iron-ore")
        assert ore >= co.Config().pair_min_ore, (drill.id, drill.params, ore)


def test_with_unbounded_ore_the_pairs_stay_where_they_were():
    """No amounts (the model map, this fixture without its ore) -> every site
    qualifies, and M2 picks the nearest pair sites as before."""
    mission = compile_real("M2")
    drills = [
        (s.params["x"], s.params["y"])
        for s in mission.steps
        if s.kind == "place" and s.milestone == "M2" and s.params["entity"] == "burner-mining-drill"
    ]
    assert drills == [(66.0, 17.0), (65.0, 19.0)]


def test_a_patch_too_poor_for_the_minimum_gets_its_richest_sites():
    config = co.Config(start_inventory=dict(START), pair_min_ore=10**7)
    compiler = co.Compiler(terrain=real_map(finite=True), gd=GD, config=config)
    mission = compiler.compile(through="M2")
    terrain = real_map(finite=True)
    ore = []
    for s in mission.steps:
        if (
            s.kind == "place"
            and s.params["entity"] == "burner-mining-drill"
            and s.milestone == "M2"
        ):
            area = mining_area("burner-mining-drill", s.params["x"], s.params["y"])
            ore.append(sum(terrain.amount(t) for t in area))
    # The patch's richest 2x2 holds 4496 (oracle); both pairs sit near the top.
    assert len(ore) == 2 and min(ore) > 4300, ore


@pytest.mark.parametrize("finite", [False, True])
def test_no_hand_mining_under_a_building_the_mission_placed(finite):
    """The game mines the building, not its ore, under the cursor. The old
    compiler sent the hands to the nearest ore tile, built over or not: 12 of
    M5's 126 mine_resource steps (coal under the m5-0444 burner drill, copper
    under two electric drills)."""
    mission = compile_real("M5", finite=finite)
    built: dict = {}
    under = []
    for s in mission.steps:
        if s.kind == "place":
            tiles = footprint(
                GD, s.params["entity"], s.params["x"], s.params["y"], s.params.get("direction", 0)
            )
            built.update(dict.fromkeys(tiles, s.id))
        elif s.kind == "mine_resource":
            tile = (int(s.params["x"] // 1), int(s.params["y"] // 1))
            if tile in built:
                under.append((s.id, built[tile]))
    assert not under, under[:5]


def test_m2_on_the_real_map_executes_in_the_simulator(tmp_path):
    mission = compile_real("M2")
    world = SimWorld(gd=GD, sim_map=real_map(), log=lambda *_: None)
    world.inventory.clear()
    world.inventory.update(START)
    engine = Engine(world, log=lambda *_: None, clock=lambda: world.time, sleep=world.advance)
    report = engine.run(mission)
    bad = [(r.step_id, r.detail) for r in report.results if r.status != "verified"]
    assert not bad, bad[:5]
    assert world.inventory.get("iron-plate", 0) >= 100


@pytest.mark.slow
def test_m5_on_the_real_map_executes_in_the_simulator():
    """run-20261212-112517 stopped at m5-0361-walk: the target was walled in
    by four drills the mission had just placed. The simulator now refuses a
    walk the character cannot finish (it failed this mission at exactly that
    step before the planner was fixed); the whole of M5 has to run."""
    mission = compile_real("M5")
    world = SimWorld(gd=GD, sim_map=real_map(), inventory=dict(START))
    engine = Engine(world, log=lambda *_: None, clock=lambda: world.time, sleep=world.advance)
    report = engine.run(mission)
    bad = [(r.step_id, r.detail) for r in report.results if r.status not in ("verified", "skipped")]
    assert not bad, bad[:5]
    # This used to name m5-0361-walk. The hand-craft cell and building the
    # plant before the electric drills renumber M5 and put those drills
    # elsewhere, so the four-drill pocket itself is now covered by
    # tests/test_simworld.py and tests/test_compiler.py; what stays here is
    # that the whole of M5 runs, well past the 360 steps the live run made.
    assert sum(1 for s in mission.steps if s.milestone == "M5") > 361


@pytest.mark.slow
def test_m5_on_the_real_map_with_finite_ore_executes_in_the_simulator():
    """The same, with the map's real per-tile ore: the bootstrap pairs used to
    run dry and the plan waited at m5-0702 for plates that never came."""
    mission = compile_real("M5", finite=True)
    world = SimWorld(gd=GD, sim_map=real_map(finite=True), inventory=dict(START))
    engine = Engine(world, log=lambda *_: None, clock=lambda: world.time, sleep=world.advance)
    report = engine.run(mission)
    bad = [(r.step_id, r.detail) for r in report.results if r.status not in ("verified", "skipped")]
    assert not bad, bad[:5]


# -- the first steam plant, on the real shoreline --------------------------------


def m3_plant():
    mission = compile_real("M3")
    placed = {}
    for step in mission.steps:
        if step.kind == "place" and step.milestone == "M3":
            placed.setdefault(step.params["entity"], []).append(step)
    return mission, placed


def test_the_site_the_first_live_m3_run_chose_is_one_the_game_refuses():
    """m3-0090-power: place offshore-pump at (-35.5, -23.5) facing north ->
    'Cannot build on Sand'. Two water tiles north of the pump was the old
    rule; the game wants the 3x2 block, and (-35, -25) is sand."""
    water = real_map().water
    assert {(-36, -25), (-36, -26)} <= water
    assert not offshore_pump_can_build(water, (-36, -24), 0)
    assert offshore_pump_directions(water, (-36, -24)) == []
    # what the oracle said is buildable right next to it
    assert offshore_pump_directions(water, (-35, -26)) == [12]
    assert offshore_pump_directions(water, (-40, -22)) == [0]
    assert offshore_pump_directions(water, (-39, -33)) == [8, 12]


def test_the_pump_stands_where_the_game_lets_it_facing_the_only_way_it_can():
    terrain = real_map()
    _mission, placed = m3_plant()
    pump = placed["offshore-pump"][0].params
    px, py = int(pump["x"] // 1), int(pump["y"] // 1)
    assert (pump["x"], pump["y"]) == (px + 0.5, py + 0.5)  # a 1x1 building
    assert offshore_pump_can_build(terrain.water, (px, py), pump["direction"])
    # The game turns the pump by itself, so the tile must leave it no choice.
    assert offshore_pump_directions(terrain.water, (px, py)) == [pump["direction"]]
    # The lake is west of the base on this map.
    assert ((px, py), pump["direction"]) == ((-35, -26), 12)


def test_the_steam_plant_is_the_layout_turned_to_the_pump_and_stands_on_free_land():
    """Every M3 building is where steam_plant_layout says, with the centre of
    its *turned* footprint in the step (test_compiler.py checks, for all four
    directions, that this layout joins up by the prototypes' fluid ports)."""
    terrain = real_map()
    _mission, placed = m3_plant()
    pump = placed["offshore-pump"][0].params
    tile = (int(pump["x"] // 1), int(pump["y"] // 1))
    plant = co.Compiler(terrain=terrain, gd=GD).steam_plant_layout(tile, pump["direction"])
    want = {
        "offshore-pump": [(plant["pump"], plant["pump_dir"])],
        "pipe": [(plant["pipe"], 0)],
        "boiler": [(plant["boiler"], plant["boiler_dir"])],
        "steam-engine": [(plant["engine"], plant["engine_dir"])],
        "lab": [(plant["lab"], 0)],
        "small-electric-pole": [(t, 0) for t in plant["poles"]],
    }
    x0, y0, w, h = plant["bbox"]
    seen: set = set()
    for name, pieces in want.items():
        assert len(placed[name]) == len(pieces)
        for step, (top_left, facing) in zip(placed[name], pieces, strict=True):
            params = step.params
            assert params["direction"] == facing
            assert (params["x"], params["y"]) == GD.entity_center(name, *top_left, facing)
            tiles = set(footprint(GD, name, params["x"], params["y"], facing))
            assert not (tiles & terrain.water), f"{step.id} is in the water"
            assert not (tiles & set(terrain.resources)), f"{step.id} is on ore"
            assert not (tiles & seen), f"{step.id} overlaps another building"
            assert all(x0 <= x < x0 + w and y0 <= y < y0 + h for x, y in tiles)
            seen |= tiles
    # west-facing pump: the boiler stands 2x3 and the engine lies 5x3
    assert placed["boiler"][0].params["direction"] == 4
    assert placed["steam-engine"][0].params["direction"] == 4
    assert len({x for x, _y in footprint(GD, "boiler", *xy(placed["boiler"][0]), 4)}) == 2
    assert (
        len({x for x, _y in footprint(GD, "steam-engine", *xy(placed["steam-engine"][0]), 4)}) == 5
    )


def test_m3_runs_in_the_simulator_on_the_real_map():
    """The offline model accepts the plant where it stands (it refuses a pump
    that does not face 3x2 of water, and turned footprints that overlap)."""
    mission = compile_real("M3")
    world = SimWorld(gd=GD, sim_map=real_map(), inventory=dict(START))
    engine = Engine(world, log=lambda *_: None, clock=lambda: world.time, sleep=world.advance)
    report = engine.run(mission)
    bad = [(r.step_id, r.detail) for r in report.results if r.status not in ("verified", "skipped")]
    assert not bad, bad[:5]
    assert world.nominal_power() >= 900_000 and "automation" in world.researched


def test_one_pole_powers_both_the_engine_and_the_lab():
    _mission, placed = m3_plant()
    reach = GD.poles["small-electric-pole"]["supply_area"]
    engine_step = placed["steam-engine"][0]
    engine = set(footprint(GD, "steam-engine", *xy(engine_step), engine_step.params["direction"]))
    lab = set(footprint(GD, "lab", *xy(placed["lab"][0])))

    def covers(pole, tiles):
        px, py = xy(pole)
        return any(abs(tx + 0.5 - px) <= reach and abs(ty + 0.5 - py) <= reach for tx, ty in tiles)

    poles = placed["small-electric-pole"]
    assert any(covers(p, engine) and covers(p, lab) for p in poles)


def xy(step):
    return (step.params["x"], step.params["y"])


def test_the_hand_fed_boiler_is_topped_up_before_the_cell_works_and_m3_is_unchanged():
    """Live m5-0454 (run-20261214-041136): the M3 boiler's 40 coal ran out
    under the cell's idle drain, which the plan never charged. Each wait on
    the cell (and on research) while the boiler is the only power is now
    preceded by a `fill_to` top-up; M1-M3, which resume from checkpoints,
    keep their steps."""
    mission = compile_real("M5")
    fills = [s for s in mission.steps if s.params.get("fill_to")]
    assert fills and all(s.milestone == "M5" and s.params["item"] == "coal" for s in fills)
    assert all(s.params["fill_to"] <= 50 for s in fills)  # one coal stack: the fuel slot
    machines = {(s.params["x"], s.params["y"]) for s in mission.steps if s.kind == "set_recipe"}
    first_cell_wait = next(
        i
        for i, s in enumerate(mission.steps)
        if s.kind == "wait"
        and any(
            c.kind == "entity_contains" and (c.args["x"], c.args["y"]) in machines for c in s.expect
        )
    )
    assert any(mission.steps.index(f) < first_cell_wait for f in fills)


def test_every_wait_on_an_entity_is_made_from_within_sight_of_it():
    """Live m5-0558 (run-20261214-044820): a cell wait was issued from the
    stone patch 140 tiles from the assembler, and the live snapshot (24
    tiles) answered "no entity within 0.6" four times. The sim sees every
    entity, so the plan itself has to put the character within sight."""
    mission = compile_real("M5")
    here = None
    for step in mission.steps:
        if step.kind == "walk":
            here = (step.params["x"], step.params["y"])
        if step.kind != "wait" or here is None:
            continue
        for cond in step.expect:
            if cond.kind != "near" and "x" in cond.args and "y" in cond.args:
                far = math.hypot(cond.args["x"] - here[0], cond.args["y"] - here[1])
                assert far <= co.Compiler.VIEW, (step.id, round(far, 1))


def test_no_two_coal_feed_columns_mine_the_same_ore():
    """C4 iter 8 (calibrated x10 sim, m5-4345, every boiler dry): each power
    row's coal column went nearest its row, the second one on top of the
    first one's mining area and the first on the patch edge (~54000 coal
    for two drills). Columns now keep clear of ore other drills mine and
    stand on what their row burns over cfg.feed_horizon_s, growing longer
    where one column of the planned length cannot."""
    mission = compile_real("M5", finite=True)
    terrain = real_map(finite=True)
    drills = sorted(
        (
            (int(step.id.split("-")[1]), (step.params["x"], step.params["y"]))
            for step in mission.steps
            if step.kind == "place"
            and step.params["entity"] == "electric-mining-drill"
            and "-feed-coal" in step.id
        ),
        key=lambda item: item[0],
    )
    columns: list[list[tuple[float, float]]] = []
    last = None
    for seq, pos in drills:
        # A column's drills are compiled one after another (routeopt may reorder steps).
        if last is not None and seq - last <= 2 and columns[-1][-1][0] == pos[0]:
            columns[-1].append(pos)
        else:
            columns.append([pos])
        last = seq
    assert len(columns) >= 2
    areas = [
        {t for x, y in col for t in mining_area("electric-mining-drill", x, y)} for col in columns
    ]
    for a in range(len(areas)):
        for b in range(a + 1, len(areas)):
            shared = {t for t in areas[a] & areas[b] if terrain.resources.get(t) == "coal"}
            assert not shared, (columns[a], columns[b])
    first = sum(terrain.amount(t) for t in areas[0] if terrain.resources.get(t) == "coal")
    assert first > 150_000, (columns[0], first)


def test_inserter_crafts_name_the_second_search_result_and_m3_has_no_slots():
    """Live m5-0556: the first result of "inserter" is the burner inserter.
    The compiler names the slot; M1-M3 crafts are all first results, so the
    M3 checkpoint's steps are unchanged."""
    mission = compile_real("M5", finite=True)
    crafts = [s for s in mission.steps if s.kind == "craft"]
    inserters = [s for s in crafts if (s.params.get("recipe") or s.params["item"]) == "inserter"]
    assert inserters
    assert all(s.params.get("slot") == [1, 0] for s in inserters)
    assert not [s.id for s in crafts if s.milestone in ("M1", "M2", "M3") and "slot" in s.params]


def test_inserter_recipes_name_the_second_picker_result():
    """Live m5-1551: the assembler picker's first "inserter" result is the
    burner inserter. Every set_recipe for inserter names slot (1, 0), and the
    M3 checkpoint's steps are unchanged."""
    mission = compile_real("M5", finite=True)
    recipes = [s for s in mission.steps if s.kind == "set_recipe"]
    inserters = [s for s in recipes if s.params["recipe"] == "inserter"]
    assert inserters
    assert all(s.params.get("slot") == [1, 0] for s in inserters)
    early = [s.id for s in recipes if s.milestone in ("M1", "M2", "M3") and "slot" in s.params]
    assert not early


def test_no_placement_walls_in_the_character_that_placed_it():
    """Live run-20261214-075355, m5-0608: a power-row pole went into the
    one-tile gap between two engine columns while the character stood in
    that gap; the poles above and below sealed it and m5-0609-walk failed
    from inside four times. After every placement, the spot it was made
    from must still lead out (not a pocket)."""
    from live.simworld import walk_over, walled_in

    mission = compile_real("M5", finite=True)
    built: set[tuple[int, int]] = set()
    pos = (0.0, 0.0)
    trapped = []
    for step in mission.steps:
        p = step.params
        if step.kind == "walk":
            pos = (p["x"], p["y"])
        elif step.kind == "place":
            if walk_over(p["entity"]):
                # The character walks across belts (no "player" collision
                # layer in 2.0.77), so a belt is no wall of a pocket.
                continue
            w, h = GD.entity_size(p["entity"], p.get("direction", 0))
            x0, y0 = math.floor(p["x"] - w / 2 + 0.01), math.floor(p["y"] - h / 2 + 0.01)
            built.update((x0 + i, y0 + j) for i in range(w) for j in range(h))
            if step.milestone == "M5" and walled_in(lambda t: t in built, pos, (1e9, 1e9)):
                trapped.append((step.id, pos))
        elif step.kind == "mine":
            built.discard((math.floor(p["x"]), math.floor(p["y"])))
    assert not trapped, trapped[:5]
