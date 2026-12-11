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
