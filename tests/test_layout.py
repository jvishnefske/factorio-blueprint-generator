"""Layout tests built from hand-constructed Plan/Stage/Kit objects."""

from __future__ import annotations

import math

import pytest

from factorio_bot import blueprint, gamedata, layout
from factorio_bot.plan import Kit, Plan, Stage


@pytest.fixture(scope="module")
def gd():
    return gamedata.load()


def make_kit() -> Kit:
    """Yellow-belt tier logistics kit."""
    return Kit(
        belt="transport-belt",
        underground="underground-belt",
        splitter="splitter",
        inserter="fast-inserter",
        long_inserter="long-handed-inserter",
        pole="medium-electric-pole",
        pipe="pipe",
        pipe_to_ground="pipe-to-ground",
        requester_chest="requester-chest",
        provider_chest="passive-provider-chest",
        belt_items_per_sec=15.0,
        underground_max_gap=4,
        pipe_to_ground_max_gap=9,
    )


def check(gd, entities, bp_string):
    """Round-trip the string, re-validate, and check footprint parity."""
    decoded = blueprint.decode(bp_string)
    assert len(decoded["blueprint"]["entities"]) == len(entities)
    layout.validate(entities, gd)
    for ent in entities:
        layout._tiles(gd, ent)  # raises LayoutError on parity violations


def tiles_of(gd, entities, name=None):
    out = []
    for ent in entities:
        if name is None or ent.name == name:
            out += layout._tiles(gd, ent)
    return out


def at_tile(entities, x, y):
    """Entities whose 1x1 center sits on tile (x, y)."""
    return [e for e in entities if e.x == x + 0.5 and e.y == y + 0.5]


def gear_plan(machines=2, iron=4.5, out=2.25):
    stage = Stage(
        recipe="iron-gear-wheel",
        machine="assembling-machine-2",
        machines=machines,
        machines_exact=float(machines),
        crafts_per_sec=out,
        inputs={"iron-plate": iron},
        outputs={"iron-gear-wheel": out},
    )
    return Plan(
        target="iron-gear-wheel",
        rate=out,
        stages=[stage],
        external_inputs={"iron-plate": iron},
        byproducts={},
        kit=make_kit(),
    )


def circuit_plan():
    s1 = Stage(
        recipe="copper-cable",
        machine="assembling-machine-2",
        machines=1,
        machines_exact=1.0,
        crafts_per_sec=1.5,
        inputs={"copper-plate": 1.5},
        outputs={"copper-cable": 3.0},
    )
    s2 = Stage(
        recipe="electronic-circuit",
        machine="assembling-machine-2",
        machines=2,
        machines_exact=2.0,
        crafts_per_sec=1.0,
        inputs={"copper-cable": 3.0, "iron-plate": 1.0},
        outputs={"electronic-circuit": 1.0},
    )
    return Plan(
        target="electronic-circuit",
        rate=1.0,
        stages=[s1, s2],
        external_inputs={"copper-plate": 1.5, "iron-plate": 1.0},
        byproducts={},
        kit=make_kit(),
    )


# --- single stage, one ingredient -------------------------------------------


def test_single_stage_gear(gd):
    plan = gear_plan()
    bp, report = layout.build_blueprint(gd, plan, mode="belts")
    entities = layout.layout_belts(gd, plan)
    check(gd, entities, bp)

    machines = [e for e in entities if e.name == "assembling-machine-2"]
    assert len(machines) == 2
    assert all(e.recipe == "iron-gear-wheel" for e in machines)
    assert all(e.direction == 0 for e in machines)
    assert report["counts"]["assembling-machine-2"] == 2
    # 2 belt-A feeders + 2 output inserters, no belt C
    assert report["counts"]["fast-inserter"] == 4
    assert "long-handed-inserter" not in report["counts"]


def test_gear_report_io(gd):
    _, report = layout.build_blueprint(gd, plan := gear_plan(), mode="belts")
    assert report["io"]["inputs"]["iron-plate"] == {"kind": "belt", "tile": [-2, -2]}
    # block: A=1 north=2 machines=3..5 south=6 out=7; target tail = 7 + 2
    assert report["io"]["output"] == {
        "item": "iron-gear-wheel",
        "kind": "belt",
        "tile": [-4, 9],
    }
    assert report["label"] == f"iron-gear-wheel x{plan.rate:g}/s"
    w, h = report["footprint"]
    assert w >= 10 and h >= 10


def test_gear_geometry(gd):
    entities = layout.layout_belts(gd, gear_plan())
    # input belt row flows east at y=1; output row flows west at y=7
    assert [e.direction for e in at_tile(entities, 0, 1)] == [blueprint.E]
    assert [e.direction for e in at_tile(entities, 0, 7)] == [blueprint.W]
    # tap curve: the iron-plate lane turns east into the A row
    curve = at_tile(entities, -2, 1)
    assert curve and curve[0].name == "transport-belt" and curve[0].direction == blueprint.E
    # poles on gap columns in both inserter rows
    for pos in [(3, 2), (7, 2), (3, 6), (7, 6), (3, -1)]:
        assert any(e.name == "medium-electric-pole" for e in at_tile(entities, *pos))


# --- two chained stages ------------------------------------------------------


def test_two_chained_stages(gd):
    plan = circuit_plan()
    bp, report = layout.build_blueprint(gd, plan, mode="belts")
    entities = layout.layout_belts(gd, plan)
    check(gd, entities, bp)

    # 4 lanes: copper-plate -2, iron-plate -4, then a break column, so
    # copper-cable -8 and circuit -10 (yellow kit groups 2 lanes per corridor)
    south_cols = {
        layout._tiles(gd, e)[0][0]
        for e in entities
        if e.name == "transport-belt" and e.direction == blueprint.S and e.x < 0
    }
    assert {-2, -4, -8, -10} <= south_cols
    # intermediate copper-cable lane: producer merge at stage-1 output row (7)
    merge_row = [e for e in entities if e.y == 7.5 and e.x < 0 and e.direction == blueprint.W]
    assert merge_row, "expected a westward merge route on the stage-1 output row"
    # consumer tap: the copper-cable lane curves east into stage 2's belt A row (11)
    curve = at_tile(entities, -8, 11)
    assert curve and curve[0].direction == blueprint.E
    assert report["io"]["inputs"]["copper-plate"]["tile"] == [-2, -2]
    assert report["io"]["inputs"]["iron-plate"]["tile"] == [-4, -2]
    assert report["io"]["output"]["tile"] == [-10, 20]
    assert report["counts"]["assembling-machine-2"] == 3


# --- three belted items / too many items -------------------------------------


def test_three_item_stage_places_long_inserter(gd):
    stage = Stage(
        recipe="advanced-circuit",
        machine="assembling-machine-2",
        machines=2,
        machines_exact=2.0,
        crafts_per_sec=0.5,
        inputs={"electronic-circuit": 1.0, "plastic-bar": 1.0, "copper-cable": 2.0},
        outputs={"advanced-circuit": 0.5},
    )
    plan = Plan(
        target="advanced-circuit",
        rate=0.5,
        stages=[stage],
        external_inputs={"electronic-circuit": 1.0, "plastic-bar": 1.0, "copper-cable": 2.0},
        byproducts={},
        kit=make_kit(),
    )
    bp, report = layout.build_blueprint(gd, plan, mode="belts")
    entities = layout.layout_belts(gd, plan)
    check(gd, entities, bp)
    # one long B-feeder and one long output inserter per machine
    assert report["counts"]["long-handed-inserter"] == 4
    # belt B row exists at y=0 (items tie-broken by name: plastic-bar is item 3)
    assert at_tile(entities, 0, 0)[0].name == "transport-belt"


def test_more_than_three_items_raises(gd):
    stage = Stage(
        recipe="electronic-circuit",
        machine="assembling-machine-2",
        machines=1,
        machines_exact=1.0,
        crafts_per_sec=1.0,
        inputs={"iron-plate": 1.0, "copper-plate": 1.0, "steel-plate": 1.0, "stone": 1.0},
        outputs={"electronic-circuit": 1.0},
    )
    plan = Plan(
        target="electronic-circuit",
        rate=1.0,
        stages=[stage],
        external_inputs={"iron-plate": 1.0, "copper-plate": 1.0, "steel-plate": 1.0, "stone": 1.0},
        byproducts={},
        kit=make_kit(),
    )
    with pytest.raises(layout.LayoutError):
        layout.layout_belts(gd, plan)


# --- fluid stage -------------------------------------------------------------


def fluid_plan():
    stage = Stage(
        recipe="processing-unit",
        machine="assembling-machine-2",
        machines=2,
        machines_exact=2.0,
        crafts_per_sec=0.1,
        inputs={"electronic-circuit": 2.0, "advanced-circuit": 0.2, "sulfuric-acid": 0.5},
        outputs={"processing-unit": 0.1},
    )
    return Plan(
        target="processing-unit",
        rate=0.1,
        stages=[stage],
        external_inputs={"electronic-circuit": 2.0, "advanced-circuit": 0.2, "sulfuric-acid": 0.5},
        byproducts={},
        kit=make_kit(),
    )


def test_fluid_stage(gd):
    plan = fluid_plan()
    bp, report = layout.build_blueprint(gd, plan, mode="belts")
    entities = layout.layout_belts(gd, plan)
    check(gd, entities, bp)

    # pipe run row across the machine span (y=1, x=0..6)
    for x in range(0, 7):
        assert any(e.name == "pipe" for e in at_tile(entities, x, 1)), f"run pipe at x={x}"
    # stub pipes at each machine's fluid-port column (am2 input port x=0 -> center)
    m = gd.machines["assembling-machine-2"]
    port_x = next(p.x for p in m.fluid_ports if p.flow == "input" and p.dir == 0)
    stub_cols = [i * (m.width + 1) + (m.width - 1) // 2 + int(port_x) for i in range(2)]
    assert stub_cols == [1, 5]
    for col in stub_cols:
        assert any(e.name == "pipe" for e in at_tile(entities, col, 2)), f"stub at x={col}"
    # sulfuric-acid pipe lane in the bus at x=-8 (third lane, after the break)
    lane_pipes = [e for e in entities if e.name == "pipe" and e.x == -7.5]
    assert {e.y - 0.5 for e in lane_pipes} == {-2, -1, 0, 1}
    # pipe-to-ground pair crossing the bus: entrance faces W (12), exit faces E (4)
    ptg = [e for e in entities if e.name == "pipe-to-ground"]
    assert {e.direction for e in ptg} == {blueprint.W, blueprint.E}
    assert report["io"]["inputs"]["sulfuric-acid"] == {"kind": "pipe", "tile": [-8, -2]}


# --- row splitting -----------------------------------------------------------


def test_row_splitting_30_machines(gd):
    plan = gear_plan(machines=30, iron=10.0, out=5.0)
    bp, report = layout.build_blueprint(gd, plan, mode="belts")
    entities = layout.layout_belts(gd, plan)
    check(gd, entities, bp)

    machines = [e for e in entities if e.name == "assembling-machine-2"]
    assert len(machines) == 30
    # three blocks of 10 machines each (block tops y=0, 10, 20)
    tops = sorted({layout._tiles(gd, e)[0][1] for e in machines})
    assert tops == [3, 13, 23]
    for top in tops:
        row = [e for e in machines if layout._tiles(gd, e)[0][1] == top]
        assert len(row) == 10 <= 12
    # all chunk outputs merge into the single target lane at x=-4
    lane_ys = {
        e.y - 0.5
        for e in entities
        if e.name == "transport-belt" and e.x == -3.5 and e.direction == blueprint.S
    }
    assert lane_ys == set(range(7, 30))
    # two splitter taps + one final curve on the iron-plate lane
    assert report["counts"]["splitter"] == 2


def test_belt_capacity_splits_rows(gd):
    # 4 machines but 30 items/sec of input: splits into 2 chunks of 15/s each
    plan = gear_plan(machines=4, iron=30.0, out=10.0)
    entities = layout.layout_belts(gd, plan)
    machines = [e for e in entities if e.name == "assembling-machine-2"]
    tops = {layout._tiles(gd, e)[0][1] for e in machines}
    assert len(tops) == 2


# --- burner stage ------------------------------------------------------------


def test_burner_stage_fuel_on_belt(gd):
    stage = Stage(
        recipe="iron-plate",
        machine="stone-furnace",
        machines=4,
        machines_exact=4.0,
        crafts_per_sec=1.25,
        inputs={"iron-ore": 2.0},
        outputs={"iron-plate": 2.0},
        fuel="coal",
        fuel_rate=0.5,
    )
    plan = Plan(
        target="iron-plate",
        rate=2.0,
        stages=[stage],
        external_inputs={"iron-ore": 2.0, "coal": 0.5},
        byproducts={},
        kit=make_kit(),
    )
    bp, report = layout.build_blueprint(gd, plan, mode="belts")
    entities = layout.layout_belts(gd, plan)
    check(gd, entities, bp)

    furnaces = [e for e in entities if e.name == "stone-furnace"]
    assert len(furnaces) == 4
    assert all(e.recipe is None for e in furnaces)  # furnaces carry no recipe
    # coal is the lower-rate item: belt C, fed from its own bus lane at x=-2
    curve = at_tile(entities, -2, 6)  # C row = y0+4+h = 6 for h=2
    assert curve and curve[0].direction == blueprint.E
    assert report["io"]["inputs"]["coal"]["tile"] == [-2, -2]
    assert report["io"]["inputs"]["iron-ore"]["tile"] == [-4, -2]
    # belt C exists => output inserters are long-handed
    assert report["counts"]["long-handed-inserter"] == 4


# --- bots mode ---------------------------------------------------------------


def test_bots_mode(gd):
    plan = gear_plan()
    bp, report = layout.build_blueprint(gd, plan, mode="bots")
    entities = layout.layout_bots(gd, plan)
    check(gd, entities, bp)

    requesters = [e for e in entities if e.name == "requester-chest"]
    providers = [e for e in entities if e.name == "passive-provider-chest"]
    assert len(requesters) == 2 and len(providers) == 2
    want = math.ceil(30 * 4.5 / 2)
    for chest in requesters:
        filt = chest.extra["request_filters"]["sections"][0]["filters"][0]
        assert filt["name"] == "iron-plate"
        assert filt["count"] == want
    # no bus, no belts
    assert not any(e.name == "transport-belt" for e in entities)
    assert min(t[0] for t in tiles_of(gd, entities)) >= 0
    assert report["io"]["inputs"]["iron-plate"]["kind"] == "requester"
    assert len(report["io"]["inputs"]["iron-plate"]["chests"]) == 2
    assert report["io"]["inputs"]["iron-plate"]["count_per_chest"] == want
    assert report["io"]["output"]["kind"] == "provider"
    assert len(report["io"]["output"]["chests"]) == 2


def test_bots_mode_fluid_and_roboports(gd):
    plan = fluid_plan()
    bp, report = layout.build_blueprint(gd, plan, mode="bots", roboports=True)
    entities = layout.layout_bots(gd, plan, roboports=True)
    check(gd, entities, bp)

    assert any(e.name == "roboport" for e in entities)
    # fluid still arrives by pipe lane; items by requester
    assert report["io"]["inputs"]["sulfuric-acid"]["kind"] == "pipe"
    assert report["io"]["inputs"]["electronic-circuit"]["kind"] == "requester"
    assert not any(e.name == "transport-belt" for e in entities)
    # pipe run and port stubs still present
    assert any(e.name == "pipe" and e.x >= 0 for e in entities)


# --- wide-bus routing regression ----------------------------------------------


def test_merge_crosses_wide_active_bus(gd):
    """A producer merge must cross 4 lanes that are all active at its row.

    With lanes packed every 2 columns a route can never resurface (an
    underground exit needs the next tile free for the chained entrance), so
    this layout was impossible with yellow belts (gap 4) before break columns
    were added after every lane group.
    """
    s1 = Stage(
        recipe="iron-gear-wheel",
        machine="assembling-machine-2",
        machines=1,
        machines_exact=1.0,
        crafts_per_sec=1.0,
        inputs={"iron-plate": 2.0},
        outputs={"iron-gear-wheel": 1.0},
    )
    s2 = Stage(
        recipe="advanced-circuit",
        machine="assembling-machine-2",
        machines=2,
        machines_exact=2.0,
        crafts_per_sec=1.0,
        inputs={"copper-cable": 2.0, "electronic-circuit": 1.0, "plastic-bar": 1.0},
        outputs={"advanced-circuit": 1.0},
    )
    s3 = Stage(
        recipe="engine-unit",
        machine="assembling-machine-2",
        machines=2,
        machines_exact=2.0,
        crafts_per_sec=1.0,
        inputs={"iron-gear-wheel": 1.0, "advanced-circuit": 1.0, "iron-plate": 2.0},
        outputs={"engine-unit": 1.0},
    )
    plan = Plan(
        target="engine-unit",
        rate=1.0,
        stages=[s1, s2, s3],
        external_inputs={
            "copper-cable": 2.0,
            "electronic-circuit": 1.0,
            "iron-plate": 4.0,
            "plastic-bar": 1.0,
        },
        byproducts={},
        kit=make_kit(),
    )
    bp, report = layout.build_blueprint(gd, plan, mode="belts")
    entities = layout.layout_belts(gd, plan)
    check(gd, entities, bp)

    # externals at -2, -4, -8, -10 (break after every 2 lanes with yellow kit);
    # the gear lane lands at -14 behind four lanes active at the merge row
    assert report["io"]["inputs"]["iron-plate"]["tile"] == [-8, -2]
    assert report["io"]["inputs"]["plastic-bar"]["tile"] == [-10, -2]
    assert report["io"]["output"]["tile"][0] == -20
    # the stage-1 merge (row 7) chains west through the break corridors
    merge_ug = [
        e
        for e in entities
        if e.name == "underground-belt" and e.y == 7.5 and e.direction == blueprint.W
    ]
    assert len(merge_ug) >= 4, "expected a chained underground crossing on the merge row"
    # iron-plate has two consumers: one splitter tap plus a final curve
    assert any(e.name == "splitter" for e in entities)


# --- pole coverage regressions -----------------------------------------------
# Gap-column poles sit only east of each machine; when the pole supply radius
# is smaller than the machine pitch, machine 0's westmost column has no pole
# in reach and needs block-local coverage repair poles.


def small_pole_kit() -> Kit:
    kit = make_kit()
    kit.pole = "small-electric-pole"  # supply 2.5: covers only +/-2 columns
    return kit


def covered_everywhere(gd, entities, pole_name):
    pd = gd.poles[pole_name]
    supply = pd["supply_area"]
    poles = [(e.x, e.y) for e in entities if e.name == pole_name]
    needy = [
        e
        for e in entities
        if e.name in gd.inserters
        or (e.name in gd.machines and gd.machines[e.name].energy == "electric")
    ]
    for ent in needy:
        for tx, ty in layout._tiles(gd, ent):
            assert any(
                abs(px - tx - 0.5) <= supply and abs(py - ty - 0.5) <= supply for px, py in poles
            ), f"{ent.name} tile ({tx},{ty}) uncovered"


def test_small_poles_burner_2x2_stage(gd):
    stage = Stage(
        recipe="iron-plate",
        machine="stone-furnace",
        machines=3,
        machines_exact=3.0,
        crafts_per_sec=1.0,
        inputs={"iron-ore": 1.5},
        outputs={"iron-plate": 1.5},
        fuel="coal",
        fuel_rate=0.3,
    )
    plan = Plan(
        target="iron-plate",
        rate=1.5,
        stages=[stage],
        external_inputs={"iron-ore": 1.5, "coal": 0.3},
        byproducts={},
        kit=small_pole_kit(),
    )
    bp, _ = layout.build_blueprint(gd, plan, mode="belts")
    entities = layout.layout_belts(gd, plan)
    check(gd, entities, bp)
    covered_everywhere(gd, entities, "small-electric-pole")


def test_small_poles_three_wide_machine(gd):
    # regression: machine column 0 is 3 tiles west of the first gap pole,
    # outside the small pole's 2.5 supply radius
    plan = gear_plan()
    plan.kit = small_pole_kit()
    bp, _ = layout.build_blueprint(gd, plan, mode="belts")
    entities = layout.layout_belts(gd, plan)
    check(gd, entities, bp)
    covered_everywhere(gd, entities, "small-electric-pole")


def test_small_poles_fluid_stage(gd):
    plan = fluid_plan()
    plan.kit = small_pole_kit()
    bp, _ = layout.build_blueprint(gd, plan, mode="belts")
    entities = layout.layout_belts(gd, plan)
    check(gd, entities, bp)
    covered_everywhere(gd, entities, "small-electric-pole")


def test_medium_poles_four_wide_machine(gd):
    # regression: 4-wide electromagnetic plants put machine column 0 four
    # tiles west of the first gap pole, outside the medium pole's 3.5 supply
    stage = Stage(
        recipe="advanced-circuit",
        machine="electromagnetic-plant",
        machines=3,
        machines_exact=3.0,
        crafts_per_sec=0.5,
        inputs={"electronic-circuit": 1.0, "plastic-bar": 1.0, "copper-cable": 2.0},
        outputs={"advanced-circuit": 0.5},
    )
    plan = Plan(
        target="advanced-circuit",
        rate=0.5,
        stages=[stage],
        external_inputs={"electronic-circuit": 1.0, "plastic-bar": 1.0, "copper-cable": 2.0},
        byproducts={},
        kit=make_kit(),
    )
    bp, _ = layout.build_blueprint(gd, plan, mode="belts")
    entities = layout.layout_belts(gd, plan)
    check(gd, entities, bp)
    covered_everywhere(gd, entities, "medium-electric-pole")


def test_small_poles_bots_mode(gd):
    plan = gear_plan()
    plan.kit = small_pole_kit()
    bp, _ = layout.build_blueprint(gd, plan, mode="bots")
    entities = layout.layout_bots(gd, plan)
    check(gd, entities, bp)
    covered_everywhere(gd, entities, "small-electric-pole")


# --- odds and ends -----------------------------------------------------------


def test_unknown_mode_raises(gd):
    with pytest.raises(layout.LayoutError):
        layout.build_blueprint(gd, gear_plan(), mode="trains")


def test_inserter_helper_convention(gd):
    kit = make_kit()
    north = layout.inserter(kit, 0, 0, "north")
    south = layout.inserter(kit, 0, 0, "south")
    long_ins = layout.inserter(kit, 0, 0, "north", long=True)
    assert north.direction == blueprint.N and south.direction == blueprint.S
    assert long_ins.name == "long-handed-inserter"
    with pytest.raises(layout.LayoutError):
        layout.inserter(kit, 0, 0, "east")
