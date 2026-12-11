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
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from factorio_bot import gamedata  # noqa: E402
from live import compiler as co  # noqa: E402
from live.engine import Engine  # noqa: E402
from live.simworld import SimMap, SimWorld, footprint  # noqa: E402

FIXTURE = ROOT / "tests" / "data" / "map-424242-r200.json.gz"
GD = gamedata.load()
#: What the character really holds on a fresh --create map (read from memory).
START = {"burner-mining-drill": 1, "stone-furnace": 1, "wood": 1}


def real_map() -> SimMap:
    raw = json.loads(gzip.decompress(FIXTURE.read_bytes()))
    return SimMap(
        resources={(x, y): name for name, x, y in raw["resources"]},
        water={(x, y) for x, y in raw["water"]},
        trees={(x, y): "tree-01" for x, y in raw["trees"]},
        rocks={(x, y): name for name, x, y in raw["rocks"]},
    )


def compile_real(through: str):
    config = co.Config(start_inventory=dict(START))
    return co.Compiler(terrain=real_map(), gd=GD, config=config).compile(through=through)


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


# -- the first steam plant, on the real shoreline --------------------------------


def m3_plant():
    mission = compile_real("M3")
    placed = {}
    for step in mission.steps:
        if step.kind == "place" and step.milestone == "M3":
            placed.setdefault(step.params["entity"], []).append(step)
    return mission, placed


def test_the_steam_plant_is_connected_by_the_prototypes_fluid_ports():
    """Pump -> pipe -> boiler -> engine, by the 2.0.77 connection positions.

    pump (1x1, north): output to the tile south of it. Boiler (3x2) facing
    south: water ports at the west/east ends of its north row, steam out of
    the middle of its south side. Engine (3x5 vertical): ports at both ends.
    The first plan had no pipe and gaps between all three.
    """
    _mission, placed = m3_plant()
    pump = placed["offshore-pump"][0].params
    pipe = placed["pipe"][0].params
    boiler = placed["boiler"][0].params
    engine = placed["steam-engine"][0].params
    # pump output: one tile south of the pump
    assert (pipe["x"], pipe["y"]) == (pump["x"], pump["y"] + 1)
    # boiler turned south (8): west water port is the tile at (cx-2, cy-0.5)
    assert boiler["direction"] == 8
    assert (boiler["x"] - 2, boiler["y"] - 0.5) == (pipe["x"], pipe["y"])
    # boiler steam outlet: the tile at (cx, cy+1.5), which is the engine's
    # northmost tile (its north port is at (ex, ey-2))
    assert (boiler["x"], boiler["y"] + 1.5) == (engine["x"], engine["y"] - 2)


def test_the_steam_plant_stands_on_land_with_water_north_of_the_pump():
    terrain = real_map()
    _mission, placed = m3_plant()
    pump = placed["offshore-pump"][0].params
    px, py = int(pump["x"] // 1), int(pump["y"] // 1)
    assert (pump["x"], pump["y"]) == (px + 0.5, py + 0.5)  # a 1x1 building
    assert (px, py - 1) in terrain.water and (px, py - 2) in terrain.water
    seen: set = set()
    for name in ("offshore-pump", "pipe", "boiler", "steam-engine", "lab", "small-electric-pole"):
        for step in placed[name]:
            tiles = set(footprint(GD, name, step.params["x"], step.params["y"]))
            assert not (tiles & terrain.water), f"{step.id} is in the water"
            assert not (tiles & seen), f"{step.id} overlaps another building"
            seen |= tiles


def test_one_pole_powers_both_the_engine_and_the_lab():
    _mission, placed = m3_plant()
    reach = GD.poles["small-electric-pole"]["supply_area"]
    engine = set(footprint(GD, "steam-engine", *xy(placed["steam-engine"][0])))
    lab = set(footprint(GD, "lab", *xy(placed["lab"][0])))

    def covers(pole, tiles):
        px, py = xy(pole)
        return any(abs(tx + 0.5 - px) <= reach and abs(ty + 0.5 - py) <= reach for tx, ty in tiles)

    poles = placed["small-electric-pole"]
    assert any(covers(p, engine) and covers(p, lab) for p in poles)


def xy(step):
    return (step.params["x"], step.params["y"])
