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
from live import beltnet, beltroute  # noqa: E402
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
    assert out.tile == (0, 2)
    assert inp.tile == (4, 2)
    assert out.net == inp.net
    assert net.reaches((0, 2), (4, 2))
    assert not net.reaches((4, 2), (0, 2))
    assert net.size[out.net] == 5
    assert net.capacity(out.net) == 40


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


def furnace_line(with_coal: bool):
    """ore (and coal) chest -> inserter -> belt -> inserter -> stone furnace."""
    src = ent("wooden-chest", (0, 0))
    src.inputs["iron-ore"] = 40.0
    if with_coal:
        src.inputs["coal"] = 10.0
    furnace = ent("stone-furnace", (3, 4), recipe="iron-plate")
    parts = [src, ent("inserter", (0, 1), N), *belts(0, 3, 2), ent("inserter", (3, 3), N), furnace]
    return parts, furnace


def test_a_belted_furnace_burns_the_coal_its_inserter_brings():
    """Campaign C3b: a belted stone furnace has no bus to pull coal from; its
    inserter loads the fuel slot from the belt, as the game's inserters do.
    The old model only ever moved recipe ingredients, so it never smelted."""
    parts, furnace = furnace_line(with_coal=True)
    world = powered_world(parts, poles=((1, 1), (5, 3)))
    assert world.belt_problems() == []
    world.advance(60.0)
    assert furnace.outputs.get("iron-plate", 0) >= 5
    assert 0 < sum(furnace.fuel.values()) <= sw.BELT_FUEL_ITEMS + 1e-9
    assert world.bus == {}


def test_a_belted_furnace_without_coal_on_its_belt_stays_cold():
    parts, furnace = furnace_line(with_coal=False)
    world = powered_world(parts, poles=((1, 1), (5, 3)))
    world.bus["coal"] = 100.0  # a belted furnace cannot reach the bus
    world.advance(60.0)
    assert furnace.outputs.get("iron-plate", 0) == 0
    assert furnace.status == sw.NO_FUEL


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
    assert placed.belted
    assert placed.kind == "input"


def boiler_line(feed: bool):
    """coal chest -> inserter -> belt -> inserter -> boiler (facing south)."""
    src = ent("wooden-chest", (0, 0))
    src.inputs["coal"] = 20.0
    boiler = ent("boiler", (3, 4), S)
    parts = [src, ent("inserter", (0, 1), N), *belts(0, 4, 2), boiler]
    if feed:
        parts.append(ent("inserter", (4, 3), N))
    return parts, boiler


def test_a_belted_boiler_burns_the_coal_its_inserter_brings():
    """C4 m5-0753: the plant's later boilers were fuelled off the shared pool
    in the model and by nobody in the game. A belted boiler now gets coal
    only from an inserter off its belt (the old model never loaded one)."""
    parts, boiler = boiler_line(feed=True)
    world = powered_world(parts, poles=((1, 1), (5, 3)))
    assert world.belt_problems() == []
    world.advance(30.0)
    assert 0 < sum(boiler.fuel.values()) <= sw.BELT_FUEL_ITEMS + 1e-9
    assert world.bus == {}


def test_a_belted_boiler_with_no_inserter_gets_no_coal_from_the_pool():
    parts, boiler = boiler_line(feed=False)
    world = powered_world(parts, poles=((1, 1), (5, 3)))
    world.bus["coal"] = 100.0
    world.advance(30.0)
    assert boiler.fuel == {}
    assert world.bus["coal"] == 100.0


def test_a_hand_placed_engine_no_pole_covers_makes_no_power():
    """The game's rule for every electric entity, generators included: the
    first row's engines would have powered the model from wherever they
    stood, wired or not."""
    for covered in (False, True):
        world = sw.SimWorld(gd=GD, sim_map=sw.SimMap(), inventory={})
        engine = sw.SimEntity("steam-engine", 1.5, 2.5)
        lab = sw.SimEntity("lab", 6.5, 6.5)
        world.entities.extend([engine, lab])
        if covered:
            world.entities.append(sw.SimEntity("small-electric-pole", 3.5, 3.5))
            world.entities.append(sw.SimEntity("small-electric-pole", 5.5, 8.5))
        world.fluids["steam"] = 1.0e6
        world.research_queue = ["automation"]
        lab.inputs["automation-science-pack"] = 10.0
        world.advance(5.0)
        assert (world.power_capacity > 0) is covered, covered
        assert (engine.status == sw.NO_POWER) is not covered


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
    assert chest is not None
    assert chest.belted
    assert not chest.connected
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
    assert len(taps) == 2  # green, blue into the labs (C3b belts red science's plates)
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


def test_m5_taps_are_the_only_bus_links_and_are_recorded_as_gaps(
    monkeypatch: pytest.MonkeyPatch,
):
    monkeypatch.syspath_prepend(str(ROOT / "tests"))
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
    # Live a tap is a chest nobody fills: red science's plates must not be one.
    assert items == ["chemical-science-pack", "logistic-science-pack"]
    assert [g for g in comp.layout_gaps if "tapped" in g] == [
        "labs: chemical-science-pack, logistic-science-pack tapped from the bus"
    ]
    assert not any(g.startswith("red-science") for g in comp.layout_gaps)
    routed = {(r["from"], r["item"]) for r in comp.routes}
    assert ("red-science", "automation-science-pack") in routed
    assert ("smelting-iron-plate-red", "iron-plate") in routed
    assert ("smelting-copper-plate-red", "copper-plate") in routed
    assert ("drills-iron-ore", "iron-ore") in routed
    assert ("drills-copper-ore", "copper-ore") in routed
    assert ("smelting-iron-plate-hand", "iron-plate") in routed
    assert ("smelting-copper-plate-hand", "copper-plate") in routed
    coal = [r["to"] for r in comp.routes if r["item"] == "coal"]
    # Two red columns and two hand columns (iron and copper each).
    assert sum(1 for to in coal if to.startswith("smelting-")) == 4
    assert all(to.startswith(("smelting-", "power-row-")) for to in coal)


def test_m5_red_science_runs_on_belts_from_the_drills(m5):
    """Campaign C3b: every plate red science uses is mined, smelted and
    carried by belts the mission builds. Each red-science assembler that
    takes plates draws them off a belt a belted furnace feeds; each such
    furnace draws ore and coal off belts belted drills feed. The old M5 put
    a chest on the bus at both plate lanes instead (a chest nobody fills
    live), and no belted furnace or drill existed."""
    world = built_world(m5, milestone="M5")
    for s in m5.steps:
        if s.kind == "set_recipe" and s.milestone == "M5":
            world.entity_at(s.params["x"], s.params["y"]).recipe = s.params["recipe"]
    assert world.belt_problems() == []
    net = world._belts
    by_id = {id(e): e for e in world.entities}

    def feeding(kind):
        return [
            link.tile
            for i, links in net.feeds.items()
            if by_id[i].name == kind and by_id[i].belted
            for link in links
            if link.tile
        ]

    drills, furnaces = feeding("electric-mining-drill"), feeding("stone-furnace")
    assert len(drills) >= 4  # iron x2, copper, coal x2
    assert furnaces

    def fed_from(ent, sources):
        return [
            link
            for link in net.draws.get(id(ent), [])
            if link.tile and any(net.reaches(t, link.tile) for t in sources)
        ]

    belted_furnaces = [e for e in world.entities if e.name == "stone-furnace" and e.belted]
    assert belted_furnaces
    for furnace in belted_furnaces:
        assert fed_from(furnace, drills), (furnace.x, furnace.y)
    plate_users = [
        e
        for e in world.entities
        if e.belted and e.recipe in ("iron-gear-wheel", "automation-science-pack")
    ]
    assert plate_users
    for asm in plate_users:
        assert fed_from(asm, furnaces), (asm.recipe, asm.x, asm.y)


def test_m5_every_plate_the_hands_take_comes_off_a_belt_drills_and_furnaces_feed(m5):
    """C4 m5-2819 (run-20261214-165427): the run took its crafting plates out
    of the monitor chest, a `connected` chest the simulator fills from the
    shared pool and nothing fills live; it waited 1800 s on 0 iron plates.
    Every M5 plate take now reads a plain chest an inserter fills off a belt
    that belted furnaces feed, and those furnaces draw off belted drills."""
    world = built_world(m5, milestone="M5")
    assert world.belt_problems() == []
    net = world._belts
    by_id = {id(e): e for e in world.entities}

    def feeding(kind):
        return [
            link.tile
            for i, links in net.feeds.items()
            if by_id[i].name == kind and by_id[i].belted
            for link in links
            if link.tile
        ]

    drills, furnaces = feeding("electric-mining-drill"), feeding("stone-furnace")
    takes = [
        s
        for s in m5.steps
        if s.kind == "take"
        and s.milestone == "M5"
        and s.params["item"] in ("iron-plate", "copper-plate")
    ]
    chests = {(s.params["x"], s.params["y"]) for s in takes}
    containers = [
        c for c in chests if "chest" in (world.entity_at(*c) or sw.SimEntity("", 0, 0)).name
    ]
    assert len(containers) == 2, chests
    for x, y in containers:
        chest = world.entity_at(x, y)
        assert chest.belted, (chest.name, x, y)
        assert not chest.connected, (chest.name, x, y)
        (into,) = net.draws[id(chest)]
        assert any(net.reaches(t, into.tile) for t in furnaces), (x, y)
    for furnace in world.entities:
        if furnace.name != "stone-furnace" or not furnace.belted:
            continue
        links = net.draws.get(id(furnace), [])
        assert any(any(net.reaches(t, link.tile) for t in drills) for link in links)


def test_a_wire_chain_keeps_off_the_tile_a_lane_comes_in_by():
    """A pole chained to a coal column stood on the tile in front of the
    copper column's ore port, so the ore belt could not reach it."""
    from live import compiler as co

    comp = co.Compiler(terrain=sw.SimMap(), gd=GD, config=co.Config())
    comp._milestone = "M5"
    comp.wired_poles = [(0.5, 0.5)]
    comp.stock = {co.CELL_POLE: 10, "wood": 50, "copper-cable": 50, "copper-plate": 50}
    free = co.Compiler(terrain=sw.SimMap(), gd=GD, config=co.Config())
    free._milestone = "M5"
    free.wired_poles = [(0.5, 0.5)]
    free.stock = {co.CELL_POLE: 10, "wood": 50, "copper-cable": 50, "copper-plate": 50}
    free._wire_chain([(30.5, 0.5)])
    used = {
        (int(s.params["x"] // 1), int(s.params["y"] // 1))
        for s in free.steps
        if s.id.endswith("wire-pole")
    }
    assert used
    comp.port_fronts = set(used)
    comp._wire_chain([(30.5, 0.5)])
    placed = {
        (int(s.params["x"] // 1), int(s.params["y"] // 1))
        for s in comp.steps
        if s.id.endswith("wire-pole")
    }
    assert placed
    assert not (placed & used)


def test_a_drill_column_drops_every_drill_onto_one_collector():
    """Sites.drill_column: drills facing east at (x0, y0 + 3k), collector
    down x0 + 3 to one tile past the last output, poles in x0 - 1."""
    from live import compiler as co

    ore = {(x, y): "iron-ore" for x in range(10) for y in range(20)}
    sites = co.SiteBook(terrain=sw.SimMap(resources=ore))
    x0, y0 = sites.drill_column(GD, "iron-ore", "electric-mining-drill", 3, near=(0, 0))
    drills = [ent("electric-mining-drill", (x0, y0 + 3 * k), E) for k in range(3)]
    collector = [ent("transport-belt", (x0 + 3, y0 + j), S) for j in range(1, 8)]
    net = trace([*drills, *collector])
    for d in drills:
        (link,) = net.feeds[id(d)]
        assert net.reaches(link.tile, (x0 + 3, y0 + 7))
    assert (x0 + 3, y0 + 8) in sites.reserved  # where the onward belt starts
    assert (x0 - 1, y0 + 1) in sites.reserved
    # A second column keeps off the first one's tiles.
    first = set(sites.reserved)
    x1, y1 = sites.drill_column(GD, "iron-ore", "electric-mining-drill", 3, near=(0, 0))
    assert not {(x1 + i, y1 + j) for i in range(3) for j in range(9)} & first


def test_a_drill_column_that_does_not_fit_is_refused():
    from live import compiler as co

    ore = {(x, y): "iron-ore" for x in range(3) for y in range(5)}
    sites = co.SiteBook(terrain=sw.SimMap(resources=ore))
    with pytest.raises(co.CompileError):
        sites.drill_column(GD, "iron-ore", "electric-mining-drill", 2, near=(0, 0))


def test_a_drill_column_stands_on_the_ore_it_needs_not_the_nearest_edge():
    """C4 iter 8, calibrated x10 sim m5-4345: a power row's coal drills went
    nearest the row, on the patch edge, and the next row's column overlapped
    the first one's mining area; every boiler ran dry. The column now needs
    `need` ore on tiles no other drill mines (`exclude`)."""
    from live import compiler as co

    # A poor strip (10 ore a tile) at the near end, rich ground (1000) past it.
    ore = {(x, y): "coal" for x in range(6) for y in range(30)}
    amounts = {(x, y): (10 if y < 10 else 1000) for x, y in ore}
    terrain = sw.SimMap(resources=ore, amounts=amounts)
    near = co.SiteBook(terrain=terrain).drill_column(
        GD, "coal", "electric-mining-drill", 2, near=(0, 0)
    )
    assert near[1] < 3  # nearest, no ore asked for
    sites = co.SiteBook(terrain=terrain)
    x0, y0 = sites.drill_column(GD, "coal", "electric-mining-drill", 2, near=(0, 0), need=30_000)
    assert y0 >= 9, (x0, y0)
    # Ore another drill mines is not shared: the same ask moves further on.
    taken = {(x, y) for x in range(-2, 8) for y in range(y0 - 1, y0 + 8)}
    x1, y1 = co.SiteBook(terrain=terrain).drill_column(
        GD, "coal", "electric-mining-drill", 2, near=(0, 0), need=30_000, exclude=taken
    )
    assert y1 >= y0 + 7, (y0, y1)
    # Nothing holds that much: the richest column, not the nearest.
    x2, y2 = co.SiteBook(terrain=terrain).drill_column(
        GD, "coal", "electric-mining-drill", 2, near=(0, 0), need=1e9
    )
    assert y2 >= 9, (x2, y2)


def test_the_median_of_three_points_is_nearer_than_any_corner():
    from live import compiler as co

    pts = [(0.0, 0.0), (100.0, 0.0), (50.0, 80.0)]
    mx, my = co._median(pts)

    def total(x, y):
        return sum(((x - a) ** 2 + (y - b) ** 2) ** 0.5 for a, b in pts)

    assert total(mx, my) < min(total(*p) for p in pts) - 10


def test_belt_logistics_off_keeps_the_legacy_pool(monkeypatch: pytest.MonkeyPatch):
    monkeypatch.syspath_prepend(str(ROOT / "tests"))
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


def test_m5_grows_the_plant_with_a_belt_fed_boiler_row(m5, monkeypatch: pytest.MonkeyPatch):
    """C4 m5-0753 (run-20261214-051756, oracle at tick 1685108): M5's
    extension boilers and engines were placed `connected` - scattered, no
    pipe, no wire, coal from the model's pool - and live all three boilers
    sat unfuelled with every machine unpowered. The extension is now a real
    row: its own pump, piped boilers, engines on poles wired to the plant,
    and an inserter into every boiler off a belt that coal drills feed."""
    monkeypatch.syspath_prepend(str(ROOT / "tests"))
    from test_realmap import real_map

    power = {"offshore-pump", "boiler", "steam-engine"}
    m5_places = [s for s in m5.steps if s.milestone == "M5" and s.kind == "place"]
    new = [s for s in m5_places if s.params["entity"] in power]
    assert {s.params["entity"] for s in new} == power
    assert not [s.id for s in new if s.params.get("connected")]
    pump = next(s for s in new if s.params["entity"] == "offshore-pump")
    tile = (int(pump.params["x"] // 1), int(pump.params["y"] // 1))
    assert sw.offshore_pump_directions(real_map().water, tile) == [pump.params["direction"]]

    world = built_world(m5)
    assert world.belt_problems() == []
    net = world._belts
    # Only what is really wired: drop the legacy connected entities, whose
    # poles the model powers by fiat.
    world.entities = [e for e in world.entities if not e.connected]
    covered = world.pole_covered()
    engines = [e for e in world.entities if e.name == "steam-engine"]
    assert len(engines) >= 3
    assert all(id(e) in covered for e in engines)
    coal_drills = [
        e
        for e in world.entities
        if e.name == "electric-mining-drill" and e.belted and id(e) in covered
    ]
    drops = [link.tile for d in coal_drills for link in net.feeds.get(id(d), []) if link.tile]
    boilers = [e for e in world.entities if e.name == "boiler" and e.belted]
    assert len(boilers) == sum(1 for s in new if s.params["entity"] == "boiler")
    for boiler in boilers:
        (link,) = net.draws[id(boiler)]
        assert link.via is not None
        assert id(link.via) in covered
        assert any(net.reaches(t, link.tile) for t in drops), (boiler.x, boiler.y)
    # Each new boiler gets coal by hand once, to start the row and its drills.
    boots = {
        (s.params["x"], s.params["y"])
        for s in m5.steps
        if s.kind == "insert" and s.params["item"] == "coal"
    }
    assert all((b.x, b.y) in boots for b in boilers)
    # ...up to a level, not "all 50 leave the hand": the belt's inserter may
    # have fed the boiler first, and its fuel slot holds one stack (live
    # m5-1037, run-20261214-124344: 5 coal in it, 45 went in, the step
    # failed 3 x 4 times on "coal delta -45 > -50").
    for s in m5.steps:
        if s.kind == "insert" and (s.params["x"], s.params["y"]) in {(b.x, b.y) for b in boilers}:
            assert s.params.get("fill_to") == co_row_boot(), s.id
            assert not [c for c in s.expect if c.kind == "item_delta"], s.id


def co_row_boot() -> int:
    from live import compiler as co

    return co.Compiler.ROW_BOOT_COAL


@pytest.mark.parametrize("direction", [0, 4, 8, 12])
def test_a_boiler_row_turned_any_way_keeps_its_pieces_apart_and_inside(direction):
    from live import compiler as co

    comp = co.Compiler(terrain=sw.SimMap(), gd=GD, config=co.Config())
    row = comp.power_row_layout((10, 10), direction, 3)
    x0, y0, w, h = row["bbox"]
    taken: dict = {}

    def put(name, tile, d=0):
        for t in sw.footprint(GD, name, *GD.entity_center(name, tile[0], tile[1], d), d):
            assert x0 <= t[0] < x0 + w, (name, t)
            assert y0 <= t[1] < y0 + h, (name, t)
            assert t not in taken, (name, t, taken.get(t))
            taken[t] = name

    put("offshore-pump", row["pump"], direction)
    for t in row["pipes"]:
        put("pipe", t)
    for t in row["boilers"]:
        put("boiler", t, row["boiler_dir"])
    for t in row["engines"]:
        put("steam-engine", t, row["engine_dir"])
    for t in row["belts"]:
        put("transport-belt", t, row["belt_dir"])
    for t in row["inserters"]:
        put("inserter", t, row["inserter_dir"])
    for t in row["poles"]:
        put("small-electric-pole", t)
    # Built as placed, each inserter takes off the belt into its boiler.
    ents = (
        [ent("boiler", t, row["boiler_dir"]) for t in row["boilers"]]
        + [ent("transport-belt", t, row["belt_dir"]) for t in row["belts"]]
        + [ent("inserter", t, row["inserter_dir"]) for t in row["inserters"]]
    )
    net = trace(ents)
    assert net.problems == []
    head = net.net_of[row["head"]]
    for b in ents[:3]:
        (link,) = net.draws[id(b)]
        assert link.net == head


def test_a_route_into_one_port_leaves_the_other_ports_approach_free():
    """The model map, once the power row moved the coal drills: the coal
    lane's belt ran across the tile in front of the ore port, and the ore
    route then had nowhere to arrive (goal blocked, a CompileError)."""
    from live import compiler as co

    comp = co.Compiler(terrain=sw.SimMap(resources={}, water=set()), gd=GD, config=co.Config())
    comp.acquire = lambda counts: None  # the route alone, not its crafting
    dst = co.Module(
        name="m", entities=[], in_ports={"coal": (0, 0), "iron-ore": (2, 0)}, port_dir=S
    )
    pieces = comp.route_into((6, -1), dst, "coal", "drills-coal")
    tiles = beltroute.belt_tiles(pieces)
    assert (0, -1) in tiles
    assert (2, -1) not in tiles
    comp.route_into((6, -3), dst, "iron-ore", "drills-iron-ore")  # still arrives


def test_a_map_with_no_room_for_the_hand_columns_compiles_without_them_as_a_gap():
    """On the model map the hand columns' drills take ore a later column
    needs (M5 compiles with them, M10 does not): the compile starts over without
    the hand columns, keeps methods a caller patched on, and says so."""
    from live import compiler as co

    comp = co.Compiler(terrain=sw.SimMap.nauvis_like(), gd=GD)
    calls = []
    original = comp.build_module

    def build_module(mod, near=None, belted=False):
        calls.append(mod.name)
        return original(mod, near=near, belted=belted)

    comp.build_module = build_module
    mission = comp.compile(through="M10")
    assert not comp.plate_chests
    assert not comp.cfg.hand_columns
    assert any(g.startswith("no room for the hand columns") for g in comp.layout_gaps)
    assert any(g.startswith("no room for the hand columns") for g in mission.meta["layout_gaps"])
    assert calls
    assert not any(name.endswith("-hand") for name in calls[calls.index("red-science") :])
