"""The hand-craft restriction (live/compiler.Config.hand_craft_limit).

Once `automation` is researched, a shopping item whose hand crafting would take
longer than the limit is made in a hand-fed assembler cell instead of by the
character. Before that, hand crafting is unrestricted (there is nothing else).
"""

import math
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from factorio_bot import gamedata  # noqa: E402
from live import compiler as co  # noqa: E402
from live import speedrun  # noqa: E402
from live.engine import Engine  # noqa: E402
from live.mission import Mission  # noqa: E402
from live.simworld import SimMap, SimWorld, footprint  # noqa: E402

GD = gamedata.load()


def craft_seconds(step) -> float:
    recipe = GD.recipes[step.params.get("recipe") or step.params["item"]]
    per = recipe.result_amount(step.params["item"]) or 1
    return math.ceil(step.params["count"] / per) * recipe.energy


def compiled(through: str, **cfg) -> tuple[co.Compiler, Mission]:
    c = co.Compiler(terrain=SimMap.nauvis_like(), gd=GD, config=co.Config(**cfg))
    return c, c.compile(through=through)


@pytest.fixture(scope="module")
def m5():
    return compiled("M5")


@pytest.fixture(scope="module")
def m5_off():
    return compiled("M5", hand_craft_limit=None)


def test_after_automation_no_hand_craft_exceeds_the_limit(m5):
    """The policy's contract. On the old compiler M5 hand-crafted 20 red packs
    in one step (100 s), 294 belts (147 s with their gears) and 12 labs
    (256 s); every one of those is a cell order now."""
    _c, mission = m5
    limit = co.Config().hand_craft_limit
    long = [
        (s.id, s.params["item"], s.params["count"], craft_seconds(s))
        for s in mission.steps
        if s.kind == "craft" and s.milestone == "M5" and craft_seconds(s) > limit
    ]
    assert not long, long


def test_long_items_are_set_as_assembler_recipes_instead(m5):
    c, mission = m5
    cells = {mc["pos"] for mc in c.cell}
    assert 1 <= len(cells) <= co.Config().cell_machines
    recipes = {
        s.params["recipe"]
        for s in mission.steps
        if s.kind == "set_recipe" and (s.params["x"], s.params["y"]) in cells
    }
    # Intermediates and the long items the run actually asks for.
    assert {"automation-science-pack", "transport-belt", "electronic-circuit"} <= recipes
    assert mission.meta["hand_craft"]["limit_s"] == co.Config().hand_craft_limit
    assert mission.meta["hand_craft"]["orders"]
    # Every order's output is waited for and taken out of a cell machine.
    takes = [
        s for s in mission.steps if s.kind == "take" and (s.params["x"], s.params["y"]) in cells
    ]
    assert {s.params["item"] for s in takes} >= recipes - {"assembling-machine-1"}


def test_with_the_policy_off_the_old_plan_hand_crafts_long_items(m5_off):
    c, mission = m5_off
    assert not c.cell and mission.meta["hand_craft"]["limit_s"] is None
    worst = max(
        craft_seconds(s) for s in mission.steps if s.kind == "craft" and s.milestone == "M5"
    )
    assert worst > co.Config().hand_craft_limit


def test_before_automation_hand_crafting_is_unrestricted():
    """M1-M3 are planned exactly as before: nothing to make machines with."""
    _c, on = compiled("M3")
    _c, off = compiled("M3", hand_craft_limit=None)
    assert [s.as_dict() for s in on.steps] == [s.as_dict() for s in off.steps]
    # ...and M3 itself still hand-crafts long items (its red science packs).
    assert max(craft_seconds(s) for s in on.steps if s.kind == "craft") > 25


def test_hand_craft_seconds_is_the_whole_recipe_tree():
    c = co.Compiler(terrain=SimMap.nauvis_like(), gd=GD, config=co.Config())
    c.researched |= {"automation", "logistics"}
    # 10 belts: 5 crafts of 0.5 s, and the 5 gears they need at 0.5 s each.
    assert c.hand_craft_seconds("transport-belt", 10, {}) == pytest.approx(5.0)
    # Gears in stock are not crafted again.
    assert c.hand_craft_seconds("transport-belt", 10, {"iron-gear-wheel": 5}) == pytest.approx(2.5)


def test_a_machine_load_respects_one_stack_per_slot():
    c = co.Compiler(terrain=SimMap.nauvis_like(), gd=GD, config=co.Config())
    assert c.cell_round_cap("lab") == 10  # the lab's own stack is 10
    assert c.cell_round_cap("copper-cable") == 100  # 200 cable out of 100 plates
    assert c.cell_round_cap("iron-gear-wheel") == 50  # 100 plates in


def m3_then(order: dict[str, int], **cfg) -> tuple[co.Compiler, Mission]:
    """M3 on the model map, then one supply() of `order` as M5 would."""
    c = co.Compiler(terrain=SimMap.nauvis_like(), gd=GD, config=co.Config(**cfg))
    c.compile(through="M3")
    c._milestone = "M5"
    c.supply(order)
    mission = Mission(name="m3-then", steps=c.steps)
    mission.validate()
    return c, mission


def run(mission: Mission) -> tuple[SimWorld, list]:
    world = SimWorld(gd=GD, sim_map=SimMap.nauvis_like())
    engine = Engine(world, log=lambda *_: None, clock=lambda: world.time, sleep=world.advance)
    report = engine.run(mission)
    bad = [(r.step_id, r.detail) for r in report.results if r.status != "verified"]
    return world, bad


def test_a_long_order_after_automation_runs_in_a_powered_cell_in_the_simulator():
    """The whole path, executed: the cell is built, wired to the steam plant's
    poles, configured, hand-fed, and emptied; the simulator refuses an
    unpowered machine, a wrong ingredient or an overfull slot, so this
    passing means the game's rules were met."""
    c, mission = m3_then({"transport-belt": 200})
    world, bad = run(mission)
    assert not bad, bad[:5]
    assert world.inventory.get("transport-belt", 0) >= 200
    machines = [e for e in world.entities if e.name == "assembling-machine-1"]
    assert machines and all(world.powered(e) for e in world.entities if e in machines)
    assert {e.recipe for e in machines} >= {"transport-belt"}
    # The belts were not hand-crafted: only what stayed under the limit was.
    m5_crafts = [s for s in mission.steps if s.kind == "craft" and s.milestone == "M5"]
    assert all(craft_seconds(s) <= co.Config().hand_craft_limit for s in m5_crafts)
    assert not any(s.params["item"] == "transport-belt" for s in m5_crafts)


def test_an_order_reloading_its_machines_does_not_spend_what_another_order_made():
    """m8-10034 (model M8, CI slow job): a power row asked for 64 pipes and 16
    steam engines in one list. Both went to the cell; the pipe order was
    emptied first, and the steam-engine order's second round (10 of 16 fit a
    machine) topped its pipes up from the projected stock, which now held the
    64 just made: 30 went into the engine machine and the row ran out of pipe
    on its 35th piece. Each order of a list keeps what the others made."""
    c, mission = m3_then({"pipe": 64, "steam-engine": 16})
    assert {"pipe", "steam-engine"} <= {o["item"] for o in c.cell_log}
    assert c.stock.get("pipe", 0) >= 64
    assert c.stock.get("steam-engine", 0) >= 16
    world, bad = run(mission)
    assert not bad, bad[:5]
    assert world.inventory.get("pipe", 0) >= 64
    assert world.inventory.get("steam-engine", 0) >= 16


def test_the_cell_stands_on_its_own_ground_next_to_the_plant(m5):
    c, mission = m5
    placed = [s for s in mission.steps if s.kind == "place"]
    tiles: dict = {}
    for s in placed:
        for t in footprint(
            GD, s.params["entity"], s.params["x"], s.params["y"], s.params["direction"]
        ):
            assert t not in tiles, f"{s.id} overlaps {tiles[t]}"
            tiles[t] = s.id
    reach = GD.poles["small-electric-pole"]["wire_reach"]
    poles = c.poles
    # Every pole the cell added is in wire reach of an earlier one.
    cell_poles = [(s.params["x"], s.params["y"]) for s in placed if s.id.endswith("cell-pole")]
    assert cell_poles
    for p in cell_poles:
        earlier = poles[: poles.index(p)]
        assert any(math.hypot(p[0] - q[0], p[1] - q[1]) <= reach for q in earlier)


def test_without_automation_the_same_order_is_hand_crafted():
    c = co.Compiler(terrain=SimMap.nauvis_like(), gd=GD, config=co.Config())
    c.researched |= {"electronics", "logistics"}
    c.supply({"transport-belt": 200})
    crafts = [s for s in c.steps if s.kind == "craft"]
    assert any(s.params["item"] == "transport-belt" and s.params["count"] >= 200 for s in crafts)
    assert not c.cell


# -- the command line ----------------------------------------------------------


def parsed(monkeypatch, argv):
    seen = {}
    monkeypatch.setattr(speedrun, "cmd_compile", lambda args: seen.setdefault("args", args) and 0)
    speedrun.main(["compile", *argv])
    return seen["args"]


def test_the_limit_is_on_by_default_and_the_flags_set_or_clear_it(monkeypatch):
    assert parsed(monkeypatch, []).hand_craft_limit == co.Config().hand_craft_limit
    assert parsed(monkeypatch, ["--hand-craft-limit", "40"]).hand_craft_limit == 40.0
    assert parsed(monkeypatch, ["--no-hand-craft-limit"]).hand_craft_limit is None


def test_the_compiled_mission_records_the_setting(monkeypatch):
    for argv, want in (([], co.Config().hand_craft_limit), (["--no-hand-craft-limit"], None)):
        args = parsed(monkeypatch, ["--through", "M1", *argv])
        mission = speedrun.build_mission(args)
        assert mission.meta["hand_craft"]["limit_s"] == want


def test_an_order_bigger_than_one_load_runs_in_rounds_and_frees_every_machine():
    """201 cable crafts on two machines: 100 + 100, then 1 - the last round
    leaves one machine with nothing, and it must come back free (it used to
    stay claimed by the finished order)."""
    c, mission = m3_then({"copper-cable": 402}, cell_machines=2)
    assert len(c.cell) == 2
    assert all(mc["order"] is None for mc in c.cell) and not c.cell_orders
    cells = {mc["pos"] for mc in c.cell}
    takes = [
        s for s in mission.steps if s.kind == "take" and (s.params["x"], s.params["y"]) in cells
    ]
    assert sum(s.params["count"] for s in takes) >= 402 and len(takes) == 3
    world, bad = run(mission)
    assert not bad, bad[:5]
    assert world.inventory.get("copper-cable", 0) >= 402


def bare_compiler(**cfg) -> co.Compiler:
    c = co.Compiler(terrain=SimMap(resources={}, water=set(), trees={}, rocks={}), gd=GD)
    c.cfg = co.Config(**cfg)
    c.researched |= {"automation", "electronics", "logistics"}
    return c


def test_a_pole_line_hops_within_wire_reach_to_the_target():
    c = bare_compiler()
    c.poles = [(0.5, 0.5)]
    c.stock["small-electric-pole"] = 10
    c.link_pole((24.5, 0.5))
    reach = GD.poles["small-electric-pole"]["wire_reach"]
    placed = [(s.params["x"], s.params["y"]) for s in c.steps if s.kind == "place"]
    assert len(placed) == 3  # 24 tiles at 7.5 a hop
    chain = [(0.5, 0.5), *placed, (24.5, 0.5)]
    assert all(math.dist(a, b) <= reach for a, b in zip(chain, chain[1:], strict=False))


def test_the_first_boiler_is_topped_up_before_the_cell_would_run_it_dry():
    c = bare_compiler()
    c.boiler = (3.0, 3.5)
    c.stock["coal"] = 50
    c.boiler_joules = 12 * 4e6
    c.cell_power(5 * 4e6)  # 12 - 5 = 7 coal left: below the 10-coal reserve
    inserts = [s for s in c.steps if s.kind == "insert"]
    assert [(s.params["item"], s.params["count"]) for s in inserts] == [("coal", 23)]
    assert c.boiler_joules == pytest.approx(30 * 4e6)
    c.cell_power(1e6)  # plenty left: nothing to do
    assert len([s for s in c.steps if s.kind == "insert"]) == 1
    c.grid_fed = True  # once the wired plant runs, the ledger stops
    c.cell_power(1e12)
    assert len([s for s in c.steps if s.kind == "insert"]) == 1


def test_no_pole_network_means_no_cell_and_hand_crafting():
    c = bare_compiler()
    assert c.machine_items({"transport-belt": 400}) == {}
    c.poles = [(0.5, 0.5)]
    assert c.machine_items({"transport-belt": 400}) == {"transport-belt": 400}
    assert c.machine_items({"transport-belt": 10}) == {}  # 5 s: under the limit
    c.cfg = co.Config(hand_craft_limit=None)
    assert c.machine_items({"transport-belt": 400}) == {}


def test_an_order_waiting_for_machines_keeps_its_ingredients():
    """With every machine busy, claiming one empties an older order and loads
    its next round; that round must fetch its own gears, not take the ones
    the waiting order already holds (model-map M6, offline)."""
    c, mission = m3_then({"assembling-machine-1": 12, "transport-belt": 300}, cell_machines=1)
    world, bad = run(mission)
    assert not bad, bad[:5]
    assert world.inventory.get("transport-belt", 0) >= 300
    assert world.inventory.get("assembling-machine-1", 0) >= 12
