"""The site plan both the macro-world and the SimWorld replay read."""

import pytest

from az import sites, world


@pytest.fixture(scope="module")
def plan():
    return sites.plan_sites(world.real_map(True))


def test_every_site_exists_and_nothing_overlaps(plan):
    assert len(plan.iron_pairs) == sites.MAX_IRON_PAIRS
    assert len(plan.copper_pairs) == sites.MAX_COPPER_PAIRS
    assert len(plan.smelters) == sites.MAX_SMELTERS
    assert 1 <= len(plan.lab_tiles) <= sites.MAX_LABS
    tiles = []
    for d, f in (*plan.iron_pairs, *plan.copper_pairs):
        tiles += [(d[0] + i, d[1] + j) for i in range(2) for j in range(2)]
        tiles += [(f[0] + i, f[1] + j) for i in range(2) for j in range(2)]
    for s in plan.smelters:
        tiles += [(s[0] + i, s[1] + j) for i in range(2) for j in range(2)]
    assert len(tiles) == len(set(tiles))
    assert set(tiles) <= plan.reserved


def test_hands_never_mine_under_a_planned_building(plan):
    built = set()
    for d, f in (*plan.iron_pairs, *plan.copper_pairs):
        built |= {(d[0] + i, d[1] + j) for i in range(2) for j in range(2)}
        built |= {(f[0] + i, f[1] + j) for i in range(2) for j in range(2)}
    for res, tile in plan.mine_tile.items():
        assert tile not in built, res
    real = world.real_map(True)
    for res, tile in plan.mine_tile.items():
        assert real.resource_at(tile) == res


def test_anchors_are_one_per_location_and_distances_are_euclidean(plan):
    assert len(plan.anchors) == len(sites.LOC_NAMES)
    assert plan.dist(sites.HUB, sites.HUB) == 0.0
    assert plan.dist(sites.SPAWN, sites.HUB) == pytest.approx(
        (plan.anchors[sites.HUB][0] ** 2 + plan.anchors[sites.HUB][1] ** 2) ** 0.5
    )
    assert plan.dist(sites.COAL, sites.POWER) == plan.dist(sites.POWER, sites.COAL)


def test_the_plant_layout_has_a_pump_engine_and_two_poles(plan):
    assert {"pump", "pipe", "boiler", "engine", "poles", "lab", "bbox"} <= set(plan.plant)
    assert len(plan.plant["poles"]) == 2
    assert plan.clear_s["power"] >= 0.0


def test_the_fresh_start_kit_and_the_map_fixture():
    assert world.START == {"burner-mining-drill": 1, "stone-furnace": 1, "wood": 1}
    infinite, finite = world.real_map(False), world.real_map(True)
    assert not infinite.amounts and finite.amounts
    assert len(infinite.trees) > 5000
