"""The pole planner: pure geometry, checked on the real state of the M5 run at m5-2211."""

import json
import math
from pathlib import Path

import pytest

from factorio_bot import gamedata
from live import lan
from live import netpower as NP

DATA = Path(__file__).parent / "data" / "power-m5-2211.json"
GD = gamedata.load()


class Ent:
    def __init__(self, e):
        self.name, self.cls, self.x, self.y, self.direction = (
            e["name"],
            e["cls"],
            e["x"],
            e["y"],
            e["d"],
        )


def footprint(e, shrink=0.0):
    w, h = GD.entity_size(e.name)
    if e.direction in (4, 12):
        w, h = h, w
    return (e.x - w / 2 + shrink, e.y - h / 2 + shrink, e.x + w / 2 - shrink, e.y + h / 2 - shrink)


@pytest.fixture(scope="module")
def m5():
    raw = json.loads(DATA.read_text())
    ents = [Ent(e) for e in raw["entities"]]
    electric = {
        n
        for n, i in GD.entities.items()
        if i.energy == "electric" and n not in ("small-electric-pole", "steam-engine")
    }
    water = {tuple(w) for w in raw["water"]}
    blocked = NP.blocked_tiles(ents, lan.building_size(GD), water)
    return {
        "reach": raw["reach"],
        "supply": raw["supply"],
        "poles": [(e.x, e.y) for e in ents if e.name == "small-electric-pole"],
        "sources": [footprint(e) for e in ents if e.name == "steam-engine"],
        "consumers": [footprint(e, 0.1) for e in ents if e.name in electric],
        "blocked": blocked,
        "ents": ents,
        "expect": raw["expect"],
    }


def plan_for(m5, max_poles=200, blocked=None):
    taken = blocked if blocked is not None else m5["blocked"]
    return NP.plan_bridges(
        m5["poles"],
        m5["sources"],
        m5["consumers"],
        m5["reach"],
        m5["supply"],
        lambda tx, ty: (tx, ty) in taken,
        max_poles,
    )


def test_the_prototype_numbers_are_the_ones_the_planner_uses(m5):
    small = GD.raw["poles"]["small-electric-pole"]
    assert (m5["reach"], m5["supply"]) == (small["wire_reach"], small["supply_area"])


def test_the_real_state_has_two_wire_groups_and_only_the_plant_is_powered(m5):
    groups = NP.wire_groups(m5["poles"], m5["reach"])
    assert sorted(len(g) for g in groups) == [5, 53]
    plan = plan_for(m5)
    assert plan.groups_before == 2 and plan.uncovered_consumers == 25


def test_the_plan_joins_everything_with_a_few_dozen_poles(m5):
    plan = plan_for(m5)
    assert plan.ok and plan.reason == "" and plan.unjoined == []
    assert plan.groups_after == 1 and plan.uncovered_left == 0
    assert len(plan.new_poles) == m5["expect"]["new_poles"] == 42
    assert plan.cover_poles == m5["expect"]["cover"] == 9
    assert len(plan.new_poles) == len(set(plan.new_poles))


def test_every_new_pole_stands_on_a_free_tile_and_the_network_is_one_piece(m5):
    plan = plan_for(m5)
    for x, y in plan.new_poles:
        assert (x % 1, y % 1) == (0.5, 0.5)
        assert (math.floor(x), math.floor(y)) not in m5["blocked"]
    everything = m5["poles"] + plan.new_poles
    assert len(NP.wire_groups(everything, m5["reach"])) == 1
    assert all(NP.covered(everything, m5["consumers"], m5["supply"]))
    assert any(NP.covered(everything, m5["sources"], m5["supply"]))  # a generator is wired in


def test_the_plants_five_poles_get_wired_to_the_factorys_fifty_three(m5):
    """The plan's own poles are two groups 11.4 tiles apart. A pole within wire reach of the
    plant's group, and a path of new poles to the factory's group, closes the gap."""
    plan = plan_for(m5)
    groups = NP.wire_groups(m5["poles"], m5["reach"])
    plant = [m5["poles"][i] for i in min(groups, key=len)]
    assert any(math.dist(p, q) <= m5["reach"] for p in plan.new_poles for q in plant), (
        "a new pole must reach the plant's group"
    )


def test_a_small_budget_is_reported_with_numbers_not_looped_on(m5):
    plan = plan_for(m5, max_poles=12)
    assert not plan.ok and plan.unjoined
    assert len(plan.new_poles) <= 12
    assert any("at most" in why for _p, _n, why in plan.unjoined)
    assert plan_for(m5, max_poles=0).new_poles == []


def test_a_wall_of_obstacles_around_the_plant_is_routed_around_or_reported(m5):
    ring = set(m5["blocked"])
    plan = plan_for(m5)
    for x, y in plan.new_poles[:3]:  # take away the first three choices
        ring.add((math.floor(x), math.floor(y)))
    other = plan_for(m5, blocked=ring)
    assert other.ok
    assert not set(plan.new_poles[:3]) & set(other.new_poles)


def test_nothing_to_wire_to_without_a_generator(m5):
    plan = NP.plan_bridges(m5["poles"], [], m5["consumers"], 7.5, 2.5, lambda tx, ty: False, 50)
    assert not plan.ok and "generator" in plan.reason and plan.new_poles == []


def test_already_connected_networks_need_no_poles():
    poles = [(0.5, 0.5), (5.5, 0.5), (10.5, 0.5)]
    engine = [(-2.0, -1.0, 0.0, 1.0)]
    drill = [(9.0, -1.0, 12.0, 2.0)]
    plan = NP.plan_bridges(poles, engine, drill, 7.5, 2.5, lambda tx, ty: False, 10)
    assert plan.ok and plan.new_poles == [] and plan.groups_before == plan.groups_after == 1


def test_a_group_with_no_consumer_is_not_worth_joining():
    poles = [(0.5, 0.5), (40.5, 0.5)]
    engine = [(-2.0, -1.0, 0.0, 1.0)]
    plan = NP.plan_bridges(poles, engine, [], 7.5, 2.5, lambda tx, ty: False, 10)
    assert plan.ok and plan.new_poles == []


def test_route_lays_the_fewest_poles_and_respects_the_reach():
    chain = NP.route((0.5, 0.5), [(30.5, 0.5)], 7.5, lambda tx, ty: False, 20)
    assert chain is not None and len(chain) == 4  # 30 tiles at 7.45 per hop: 4 poles
    points = [(0.5, 0.5), *chain, (30.5, 0.5)]
    assert all(math.dist(a, b) <= 7.5 for a, b in zip(points, points[1:], strict=False))
    assert NP.route((0.5, 0.5), [(5.5, 0.5)], 7.5, lambda tx, ty: False, 5) == []
    assert NP.route((0.5, 0.5), [], 7.5, lambda tx, ty: False, 5) is None
    assert NP.route((0.5, 0.5), [(30.5, 0.5)], 7.5, lambda tx, ty: False, 2) is None


def test_route_goes_around_a_lake():
    lake = {(x, y) for x in range(8, 14) for y in range(-6, 7)}
    chain = NP.route((0.5, 0.5), [(21.5, 0.5)], 7.5, lambda tx, ty: (tx, ty) in lake, 20)
    assert chain is not None and chain
    assert all((math.floor(x), math.floor(y)) not in lake for x, y in chain)
    wall = {(x, y) for x in range(8, 18) for y in range(-60, 61)}  # wider than a wire
    assert NP.route((0.5, 0.5), [(21.5, 0.5)], 7.5, lambda tx, ty: (tx, ty) in wall, 20) is None


def test_cover_poles_beside_consumers_with_none_in_reach():
    drills = [(10.0, 0.0, 13.0, 3.0), (14.0, 0.0, 17.0, 3.0), (60.0, 0.0, 63.0, 3.0)]
    poles, left = NP.cover_poles([], drills, 2.5, lambda tx, ty: False, (0.0, 0.0), 10)
    assert left == 0 and len(poles) == 2  # one pole between the first two, one for the far drill
    assert all(NP.covered(poles, drills, 2.5))
    none, left = NP.cover_poles([], drills, 2.5, lambda tx, ty: True, (0.0, 0.0), 10)
    assert none == [] and left == 3  # nowhere to stand
    capped, left = NP.cover_poles([], drills, 2.5, lambda tx, ty: False, (0.0, 0.0), 1)
    assert len(capped) == 1 and left == 1


def test_blocked_tiles_follow_collision_boxes_not_selection_boxes():
    class T:
        name, cls, x, y, direction = "tree-03", "Tree", 3.5, 3.5, None

    class F:
        name, cls, x, y, direction = "stone-furnace", "Furnace", 10.0, 10.0, 4

    class Ore:
        name, cls, x, y, direction = "iron-ore", "ResourceEntity", 20.5, 20.5, None

    class Wreck:
        name, cls, x, y, direction = (
            "crash-site-spaceship-wreck-big-1",
            "SimpleEntity",
            30.5,
            30.5,
            0,
        )

    got = NP.blocked_tiles([T, F, Ore, Wreck], lan.building_size(GD), {(40, 40)})
    assert (3, 3) in got and (4, 3) not in got  # a tree: 0.8 wide, a pole is 0.3
    assert {(9, 9), (9, 10), (10, 9), (10, 10)} <= got  # the furnace's whole 2x2
    assert (20, 20) not in got and (30, 30) not in got  # ore and wrecks never stop a pole
    assert (40, 40) in got  # water
    assert not NP.boxes_touch((0, 0, 1, 1), (1, 0, 2, 1))  # touching edges is not overlap
