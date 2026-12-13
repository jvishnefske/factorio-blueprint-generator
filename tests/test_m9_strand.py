"""What stranded M9 on the model map, pinned compiler-side (live/compiler.py).

The xfail on test_m10_launches_a_rocket blamed hand-craft stock drift. The
measured causes were three, none of them arithmetic in the shopping list:

1. The monitor chest is the run's window on the bus, one stack per kind, and a
   16-slot wooden chest showed the first 16 kinds in name order. M9's bus had
   18, so ``steel-plate`` (17th) could never be seen: the wait for 16 steel
   timed out with 1000 on the bus. The compiler now filters the chest to
   every item the mission reads from it.
2. The mall made one-off hardware without end: rocket silos (1000 steel each)
   and platform foundations until the bus held ten stacks, plus four crafts'
   worth of ingredients in every machine. Its machines now get output limits
   of one set of hardware.
3. A stamped module's items were never taken out of the projected stock, so
   the M4 demo's furnaces stayed "in hand" and a later hand-fed smelter was
   placed from stock that was not there - leaving two unbuildable ghosts at
   the head of the bots' queue.

The simulator side (limits, filters, ghost skipping) is in test_simworld.py.
"""

import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from factorio_bot import gamedata  # noqa: E402
from factorio_bot.blueprint import Entity  # noqa: E402
from live import compiler as co  # noqa: E402
from live import mission as m  # noqa: E402
from live.simworld import SimMap  # noqa: E402

GD = gamedata.load()


@pytest.fixture(scope="module")
def m10():
    c = co.Compiler(terrain=SimMap.nauvis_like(), gd=GD)
    return c, c.compile(through="M10")


def chest_reads(c: co.Compiler, mission: m.Mission) -> set[str]:
    cx, cy = c._bus_chest
    items = set()
    for step in mission.steps:
        if step.kind == "take" and (step.params["x"], step.params["y"]) == (cx, cy):
            items.add(step.params["item"])
        for cond in (*step.expect, *step.require):
            if cond.kind == "entity_contains" and (cond.args["x"], cond.args["y"]) == (cx, cy):
                items.add(cond.args["item"])
    return items


def test_the_monitor_chest_is_filtered_to_every_item_the_run_reads_from_it(m10):
    c, mission = m10
    place = next(
        s
        for s in mission.steps
        if s.kind == "place" and (s.params["x"], s.params["y"]) == c._bus_chest
    )
    filters = place.params.get("filters")
    assert filters is not None
    assert set(filters) == chest_reads(c, mission)
    # The late items are the ones the unfiltered window could not show.
    assert {"steel-plate", "rocket-silo", "space-platform-starter-pack"} <= set(filters)
    assert len(filters) <= GD.entities[c.cfg.monitor_chest].inventory_size
    # The filter list survives the JSON round trip a live run goes through.
    again = m.Mission.from_dict(mission.as_dict())
    assert next(s for s in again.steps if s.id == place.id).params["filters"] == filters


def test_a_chest_with_more_reads_than_slots_is_a_compile_error():
    c = co.Compiler(terrain=SimMap.nauvis_like(), gd=GD)
    c.compile(through="M5")
    cx, cy = c._bus_chest
    for i in range(20):
        c.emit(
            "take",
            {"x": cx, "y": cy, "item": f"item-{i}", "count": 1},
            [m.has_item(f"item-{i}", 1)],
        )
    with pytest.raises(co.CompileError, match="slots"):
        c.filter_bus_chest()


def test_no_bus_chest_means_no_filter():
    c = co.Compiler(terrain=SimMap.nauvis_like(), gd=GD)
    c.compile(through="M1")
    assert c.filter_bus_chest() == []


def test_the_mall_makes_one_set_of_hardware_and_restocks_it(m10):
    c, mission = m10
    mall = next(mod for mod in c.modules if mod.name == "mall")
    limits = mall.output_limits
    # M10 retires the one-offs once it has taken them (a second silo would eat
    # the rocket's processing units); they started at one each.
    assert limits["rocket-silo"] == 0
    assert limits["space-platform-starter-pack"] == 0
    first = {}
    for st in mission.steps:
        if st.kind == "set_recipe" and st.params.get("limit"):
            for item, n in st.params["limit"].items():
                first.setdefault(item, n)
    assert first["rocket-silo"] == 1 and first["space-platform-starter-pack"] == 1
    retired = [
        st.params["limit"]
        for st in mission.steps
        if st.milestone == "M10" and st.kind == "set_recipe" and st.params.get("limit")
    ]
    assert {"rocket-silo": 0} in retired and {"space-platform-starter-pack": 0} in retired
    assert limits["roboport"] == 2
    # One starter pack's worth of foundations, not ten stacks of them.
    assert limits["space-platform-foundation"] == 60
    # Every mall machine with a recipe carries its product's limit.
    ox, oy = mall.origin
    by_pos = {
        (s.params["x"], s.params["y"]): s.params for s in mission.steps if s.kind == "set_recipe"
    }
    for ent in mall.entities:
        if not ent.recipe:
            continue
        params = by_pos[(ent.x + ox, ent.y + oy)]
        products = {r.name for r in GD.recipes[ent.recipe].results}
        assert set(params.get("limit", {})) == products & set(limits), ent.recipe
    assert "mall-output-limits" in mission.meta["layout_gaps"]
    assert mall.as_dict()["output_limits"] == limits


def test_other_modules_stay_unlimited(m10):
    c, mission = m10
    for mod in c.modules:
        if mod.name != "mall":
            assert mod.output_limits == {}, mod.name
            assert "output_limits" not in mod.as_dict()


def test_one_off_limits_walk_down_the_modules_own_recipes():
    c = co.Compiler(terrain=SimMap.nauvis_like(), gd=GD)
    mod = co.Module(
        name="t",
        entities=[
            Entity(name="assembling-machine-2", x=1.5, y=1.5, recipe="electronic-circuit"),
            Entity(name="assembling-machine-2", x=4.5, y=1.5, recipe="copper-cable"),
        ],
    )
    # 10 circuits need 30 cable, made here too; plates come from outside.
    assert c.one_off_limits(mod, {"electronic-circuit": 10}) == {
        "electronic-circuit": 10,
        "copper-cable": 30,
    }
    assert c.recipe_limit(mod, "copper-cable") is None  # no limits set yet
    mod.output_limits = {"copper-cable": 30}
    assert c.recipe_limit(mod, "copper-cable") == {"copper-cable": 30}
    assert c.recipe_limit(mod, "electronic-circuit") is None


def test_a_stamped_module_spends_its_items_from_the_projection():
    c = co.Compiler(terrain=SimMap.nauvis_like(), gd=GD)
    c.stock["stone-furnace"] = 10
    demo = co.Module(
        name="bp-demo",
        entities=[Entity(name="stone-furnace", x=1.0 + 2 * i, y=1.0) for i in range(10)],
    )
    demo.origin = (40, 40)
    c._stamp_module(demo)
    assert c.stock["stone-furnace"] == 0


def test_a_stamped_limited_module_gets_its_limits_by_hand():
    c = co.Compiler(terrain=SimMap.nauvis_like(), gd=GD)
    mod = co.Module(
        name="t",
        entities=[Entity(name="assembling-machine-2", x=1.5, y=1.5, recipe="iron-gear-wheel")],
        output_limits={"iron-gear-wheel": 50},
    )
    mod.origin = (40, 40)
    c._stamp_module(mod)
    limited = [s for s in c.steps if s.kind == "set_recipe"]
    assert [s.params["limit"] for s in limited] == [{"iron-gear-wheel": 50}]
    assert (limited[0].params["x"], limited[0].params["y"]) == (41.5, 41.5)


def pair_takes(c, mission, milestones):
    furnaces = {pair[1]: pair[2] for pair in c.pairs}
    return sum(
        s.params["count"]
        for s in mission.steps
        if s.kind == "take"
        and s.milestone in milestones
        and furnaces.get((s.params["x"], s.params["y"])) == s.params["item"]
    )


def test_an_exhausted_bootstrap_pair_is_not_harvested_once_the_bus_has_its_plate():
    """With finite ore the M2 pairs run dry (m5-0381 live; m6-3313 offline,
    waiting at an exhausted pair beside 1000 plates on the bus)."""
    terrain = SimMap.nauvis_like(ore={"iron-ore": 40})
    c = co.Compiler(terrain=terrain, gd=GD)
    mission = c.compile(through="M8")
    # Before the bus exists (M2-M5) the pairs are the only iron there is, and
    # they are still over-asked: that is the live m5-0381 blocker, not fixed
    # here. Once the bus makes iron, an exhausted pair is never visited again.
    assert pair_takes(c, mission, ("M6", "M7", "M8")) == 0
    assert not c.pairs_have_ore("iron-plate", 1)
    assert not c.pairs_have_ore("copper-plate", 1)  # no copper pair at all


def test_unbounded_pairs_are_still_harvested_as_before():
    c = co.Compiler(terrain=SimMap.nauvis_like(), gd=GD)
    mission = c.compile(through="M6")
    assert pair_takes(c, mission, ("M6",)) > 0
    assert c.pairs_have_ore("iron-plate", 10**9)
