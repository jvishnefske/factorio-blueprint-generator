"""Logistics v1 (campaign C3): belts traced from what is built, not a shared pool.

live/beltnet.py derives who can hand items to whom from belts, undergrounds,
splitters, inserters and drill outputs; live/simworld.py moves items only along
those links for entities placed ``belted``. Every test here fails on the old
model, where a non-``connected`` machine got nothing but what the hands put in.
"""

import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from factorio_bot import gamedata  # noqa: E402
from live import beltnet  # noqa: E402
from live import mission as m  # noqa: E402
from live import simworld as sw  # noqa: E402

GD = gamedata.load()
N, E, S, W = 0, 4, 8, 12


def ent(name, tile, direction=0, **kw) -> sw.SimEntity:
    """An entity whose top-left footprint tile is `tile`."""
    cx, cy = GD.entity_center(name, tile[0], tile[1], direction)
    return sw.SimEntity(name=name, x=cx, y=cy, direction=direction, belted=True, **kw)


def belts(x0, x1, y, direction=E) -> list[sw.SimEntity]:
    step = 1 if x1 >= x0 else -1
    return [ent("transport-belt", (x, y), direction) for x in range(x0, x1 + step, step)]


def trace(entities) -> beltnet.BeltNet:
    return beltnet.trace(GD, entities, lambda e: sw.footprint(GD, e.name, e.x, e.y, e.direction))


# -- the tracer ---------------------------------------------------------------


def test_an_inserter_picks_up_on_the_side_it_faces_and_drops_on_the_other():
    src = ent("wooden-chest", (0, 0))
    dst = ent("wooden-chest", (4, 4))
    line = belts(0, 4, 2)
    load = ent("inserter", (0, 1), N)  # picks the chest (0,0), drops on (0,2)
    unload = ent("inserter", (4, 3), N)  # picks the belt (4,2), drops into (4,4)
    net = trace([src, dst, *line, load, unload])
    assert not net.problems
    (out,) = net.feeds[id(src)]
    (inp,) = net.draws[id(dst)]
    assert out.tile == (0, 2) and inp.tile == (4, 2) and out.net == inp.net
    assert net.reaches((0, 2), (4, 2)) and not net.reaches((4, 2), (0, 2))
    assert net.size[out.net] == 5 and net.capacity(out.net) == 40


def test_a_belt_running_the_wrong_way_does_not_reach_the_consumer():
    line = belts(4, 0, 2, W)
    net = trace(line)
    assert not net.reaches((0, 2), (4, 2))
    assert net.reaches((4, 2), (0, 2))


def test_long_handed_inserters_reach_two_tiles():
    chest = ent("wooden-chest", (0, 0))
    net = trace([chest, ent("long-handed-inserter", (0, 2), N), *belts(0, 1, 4)])
    assert net.feeds[id(chest)][0].tile == (0, 4)


def test_an_inserter_with_nothing_on_one_side_is_reported():
    net = trace([ent("inserter", (0, 1), N), *belts(0, 2, 2)])
    assert any("picks up from (0, 0), where nothing stands" in p for p in net.problems)


def test_undergrounds_pair_by_placement_order_like_the_game():
    first = ent("underground-belt", (0, 0), E, kind="input")
    second = ent("underground-belt", (4, 0), E, kind="output")
    net = trace([*belts(-2, -1, 0), first, second, *belts(5, 6, 0)])
    assert not net.problems
    assert net.reaches((-2, 0), (6, 0))
    assert (2, 0) not in net.net_of  # nothing on the surface between them
    # Out of range (max_distance 5): two entrances, nothing gets across.
    far = ent("underground-belt", (7, 0), E, kind="output")
    net = trace([first, far])
    assert not net.reaches((0, 0), (7, 0))
    assert any("meant as the output" in p for p in net.problems)


def test_a_splitter_joins_both_of_its_lanes():
    split = ent("splitter", (0, 1), S)  # 2 wide, tiles (0,1) and (1,1)
    net = trace([ent("transport-belt", (0, 0), S), split, *belts(1, 1, 2, S)])
    assert net.reaches((0, 0), (1, 2))


def test_a_drill_drops_on_the_tile_its_output_faces_turned_with_it():
    assert beltnet.rotate((0, -1.85), E) == pytest.approx((1.85, 0))
    assert beltnet.rotate((0, -1.85), S) == pytest.approx((0, 1.85))
    drill = ent("electric-mining-drill", (0, 0), E)  # 3x3 at (0..2, 0..2), output east
    net = trace([drill, ent("transport-belt", (3, 1), S)])
    assert net.feeds[id(drill)][0].tile == (3, 1)


# -- the simulator --------------------------------------------------------------


def powered_world(entities, poles=((1, 1), (5, 3), (5, 7), (7, 9))) -> sw.SimWorld:
    """A world with these entities, solar for power and live poles over them."""
    world = sw.SimWorld(gd=GD, sim_map=sw.SimMap(), inventory={})
    world.entities.extend(entities)
    for i in range(4):
        world.entities.append(sw.SimEntity("solar-panel", 30.5 + 3 * i, 30.5))
    for tile in poles:
        world.entities.append(
            sw.SimEntity("small-electric-pole", tile[0] + 0.5, tile[1] + 0.5, connected=True)
        )
    return world


def gear_line(reverse_feed=False):
    """chest -> inserter -> belt -> inserter -> assembler -> inserter -> belt -> chest."""
    src = ent("wooden-chest", (0, 0))
    src.inputs["iron-plate"] = 100.0
    feed = belts(4, 0, 2, W) if reverse_feed else belts(0, 4, 2)
    asm = ent("assembling-machine-1", (3, 4), recipe="iron-gear-wheel")
    dst = ent("wooden-chest", (6, 10))
    parts = [
        src,
        ent("inserter", (0, 1), N),
        *feed,
        ent("inserter", (4, 3), N),
        asm,
        ent("inserter", (4, 7), N),
        *belts(4, 6, 8),
        ent("inserter", (6, 9), N),
        dst,
    ]
    return parts, src, asm, dst


def test_items_flow_along_the_built_belts_and_nowhere_else():
    parts, src, asm, dst = gear_line()
    world = powered_world(parts)
    assert world.belt_problems() == []
    world.advance(120.0)
    gears = dst.inputs.get("iron-gear-wheel", 0)
    assert gears >= 10
    # Every plate is accounted for: in the chest, on belts, in the machine, as gears.
    on_belts = sum(sum(p.values()) for p in world.belt_pools.values())
    held = src.inputs.get("iron-plate", 0) + asm.inputs.get("iron-plate", 0)
    made = gears + asm.outputs.get("iron-gear-wheel", 0)
    made += sum(p.get("iron-gear-wheel", 0) for p in world.belt_pools.values())
    plates_on_belts = sum(p.get("iron-plate", 0) for p in world.belt_pools.values())
    assert held + plates_on_belts + 2 * made == pytest.approx(100.0, abs=2.0)
    assert on_belts <= sum(world._belts.capacity(k) for k in world._belts.size)
    # The bus played no part.
    assert world.bus == {}


def test_a_belt_running_away_from_the_machine_starves_it():
    parts, _src, asm, dst = gear_line(reverse_feed=True)
    world = powered_world(parts)
    world.advance(120.0)
    assert asm.inputs.get("iron-plate", 0) == 0
    assert "iron-gear-wheel" not in dst.inputs


def test_inserters_without_power_move_nothing():
    parts, src, _asm, dst = gear_line()
    world = powered_world(parts, poles=())
    world.advance(60.0)
    assert src.inputs["iron-plate"] == 100.0
    assert dst.inputs == {}


def test_a_belt_carries_at_most_its_rated_items_per_second():
    # Ten chests unload onto one belt: the inserters could do 10 x 2.3 = 23/s,
    # a yellow belt takes 15/s, so the belt is the limit.
    chests = [ent("wooden-chest", (x, 0)) for x in range(10)]
    for c in chests:
        c.inputs["iron-plate"] = 1000.0
    loaders = [ent("inserter", (x, 1), N) for x in range(10)]
    line = belts(0, 39, 2)
    world = powered_world([*chests, *loaders, *line], poles=[(x, 3) for x in range(0, 40, 4)])
    world.advance(10.0)
    on_belt = sum(world.belt_pools[(0, 2)].values())
    assert 15.0 * 10.0 * 0.95 <= on_belt <= 15.0 * 10.0 + 1e-6


def test_a_belted_lab_researches_from_packs_on_its_belt():
    src = ent("wooden-chest", (0, 0))
    src.inputs["automation-science-pack"] = 10.0
    lab = ent("lab", (3, 4))
    parts = [src, ent("inserter", (0, 1), N), *belts(0, 4, 2), ent("inserter", (4, 3), N), lab]
    world = powered_world(parts)
    world.research_queue = ["automation"]
    world.advance(60.0)
    assert world.research_units > 0
    assert src.inputs.get("automation-science-pack", 0) < 10


def test_placing_belted_reads_the_mission_params():
    world = sw.SimWorld(gd=GD, sim_map=sw.SimMap(), inventory={"underground-belt": 1})
    step = m.Step(
        id="s",
        kind="place",
        params={
            "entity": "underground-belt",
            "x": 1.5,
            "y": 0.5,
            "direction": E,
            "belted": True,
            "type": "input",
        },
        expect=[m.has_item("x", 1)],
    )
    world.do_place(step)
    placed = world.entities[-1]
    assert placed.belted and placed.kind == "input"


# -- the compiled M5 (real map) ---------------------------------------------------


@pytest.fixture(scope="module")
def m5():
    sys.path.insert(0, str(ROOT / "tests"))
    from test_realmap import compile_real

    return compile_real("M5", finite=True)


def built_world(mission, milestone=None) -> sw.SimWorld:
    """Every entity the mission places (up to `milestone`), standing at once."""
    world = sw.SimWorld(gd=GD, sim_map=sw.SimMap(), inventory={})
    for s in mission.steps:
        if s.kind != "place" or (milestone and s.milestone != milestone):
            continue
        p = s.params
        world.entities.append(
            sw.SimEntity(
                name=p["entity"],
                x=p["x"],
                y=p["y"],
                direction=p.get("direction", 0),
                connected=bool(p.get("connected")),
                belted=bool(p.get("belted")),
                kind=p.get("type"),
                filters=tuple(p["filters"]) if p.get("filters") else None,
            )
        )
    return world


def test_m5_red_packs_ride_a_belt_from_the_assemblers_to_the_lab_chest(m5):
    world = built_world(m5)
    assert world.belt_problems() == []
    net = world._belts
    by_id = {id(e): e for e in world.entities}
    makers = [
        by_id[i]
        for i, links in net.feeds.items()
        if by_id[i].name.startswith("assembling-machine") and links
    ]
    labs = [e for e in world.entities if e.name == "lab" and e.belted]
    assert len(labs) == 12
    # The chest the M5 wait reads.
    wait = next(
        s for s in m5.steps if s.kind == "checkpoint" and s.params["name"] == "m5-red-automated"
    )
    cond = wait.expect[0]
    chest = world.entity_at(cond.args["x"], cond.args["y"])
    assert chest is not None and chest.belted and not chest.connected
    (into_chest,) = net.draws[id(chest)]
    feeds = [link.tile for e in makers for link in net.feeds[id(e)] if link.tile]
    assert any(net.reaches(t, into_chest.tile) for t in feeds)
    red_net = into_chest.net
    for lab in labs:
        links = net.draws[id(lab)]
        assert any(any(net.reaches(t, link.tile) for t in feeds) for link in links)
        # The tapped packs come on belts of their own: they cannot jam the red one.
        assert sum(1 for link in links if link.net == red_net) == 1
        assert len({link.net for link in links}) == len(links)
    # No tap may put anything on the red belt (a tap there jammed it, m8-7281).
    taps = [e for e in world.entities if e.belted and e.connected]
    assert len(taps) == 4  # iron, copper into red science; green, blue into the labs
    for tap in taps:
        for link in net.feeds[id(tap)]:
            assert link.net != red_net


def test_m5_belted_machines_are_powered_by_poles_wired_to_the_plant(m5):
    # Only what is really wired: drop the legacy connected entities, whose
    # poles the model powers by fiat.
    world = built_world(m5)
    world.entities = [e for e in world.entities if not e.connected or e.name in GD.generators]
    covered = world.pole_covered()
    belted = [e for e in world.entities if e.belted and world.electric_consumer(e)]
    assert belted
    dead = [(e.name, e.x, e.y) for e in belted if id(e) not in covered]
    assert not dead, dead[:5]


def test_m5_taps_are_the_only_bus_links_and_are_recorded_as_gaps():
    sys.path.insert(0, str(ROOT / "tests"))
    from test_realmap import GD as RGD
    from test_realmap import START, real_map

    from live import compiler as co

    comp = co.Compiler(
        terrain=real_map(True), gd=RGD, config=co.Config(start_inventory=dict(START))
    )
    mission = comp.compile(through="M5")
    taps = [
        s
        for s in mission.steps
        if s.kind == "place" and s.params.get("belted") and s.params.get("connected")
    ]
    items = sorted(i for s in taps for i in s.params["filters"])
    assert "iron-plate" in items and "copper-plate" in items
    assert any("tapped from the bus" in g for g in comp.layout_gaps)
    assert comp.routes and comp.routes[0]["item"] == "automation-science-pack"


def test_belt_logistics_off_keeps_the_legacy_pool():
    sys.path.insert(0, str(ROOT / "tests"))
    from test_realmap import GD as RGD
    from test_realmap import START, real_map

    from live import compiler as co

    config = co.Config(start_inventory=dict(START), belt_logistics=False)
    mission = co.Compiler(terrain=real_map(True), gd=RGD, config=config).compile(through="M5")
    assert not any(s.params.get("belted") for s in mission.steps if s.kind == "place")


def test_a_wire_chain_brings_its_own_poles_and_leaves_the_modules_alone():
    """The chain used to top the stock up to one pole per hop, spending the
    poles the module had already acquired (model map, m5-3050: no pole left)."""
    from live import compiler as co

    comp = co.Compiler(terrain=sw.SimMap(), gd=GD, config=co.Config())
    comp._milestone = "M5"
    comp.wired_poles = [(0.5, 0.5)]
    comp.stock = {co.CELL_POLE: 4, "wood": 50, "copper-cable": 50, "copper-plate": 50}
    comp._wire_chain([(30.5, 0.5)])
    placed = [s for s in comp.steps if s.kind == "place"]
    assert len(placed) >= 3
    assert all(abs(s.params["x"] - 0.5) <= 30 for s in placed)
    assert comp.stock.get(co.CELL_POLE, 0) == 4
