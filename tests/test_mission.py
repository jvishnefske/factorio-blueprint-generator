"""Unit tests for the mission IR (live/mission.py): conditions and validation."""

import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from live import mission as m  # noqa: E402


def view(**kw) -> m.WorldView:
    return m.WorldView(**kw)


def ent(name, x, y, **kw) -> m.EntitySpec:
    return m.EntitySpec(name=name, x=x, y=y, **kw)


# -- conditions ---------------------------------------------------------------


def test_has_item():
    world = view(inventory={"iron-plate": 12})
    assert m.evaluate(m.has_item("iron-plate", 12), world).verdict is m.Verdict.PASS
    assert m.evaluate(m.has_item("iron-plate", 13), world).verdict is m.Verdict.FAIL
    assert m.evaluate(m.has_item("coal", 1), world).verdict is m.Verdict.FAIL


def test_item_delta_needs_a_before_view():
    before = view(inventory={"stone": 7})
    after = view(inventory={"stone": 2, "stone-furnace": 1})
    cond = m.item_delta("stone", at_most=-5)
    assert m.evaluate(cond, after, before).verdict is m.Verdict.PASS
    # No before-view: unknown, never a pass.
    assert m.evaluate(cond, after).verdict is m.Verdict.UNKNOWN
    assert m.evaluate(m.item_delta("stone", at_least=1), after, before).verdict is m.Verdict.FAIL
    gained = m.item_delta("stone-furnace", at_least=1)
    assert m.evaluate(gained, after, before).verdict is m.Verdict.PASS


def test_item_delta_bounds_both_ways():
    before = view(inventory={"coal": 10})
    after = view(inventory={"coal": 4})
    assert m.evaluate(m.item_delta("coal", at_least=-6, at_most=-6), after, before)
    assert not m.evaluate(m.item_delta("coal", at_least=-5), after, before)


def test_entity_at_matches_name_direction_recipe():
    world = view(entities=[ent("stone-furnace", 12.0, 4.0, direction=0, recipe="iron-plate")])
    assert m.evaluate(m.entity_at("stone-furnace", 12.0, 4.0), world)
    assert m.evaluate(m.entity_at("stone-furnace", 12.3, 4.2, tol=0.6), world)
    assert not m.evaluate(m.entity_at("stone-furnace", 14.0, 4.0), world)
    assert m.evaluate(m.entity_at("stone-furnace", 12.0, 4.0, direction=0), world)
    assert not m.evaluate(m.entity_at("stone-furnace", 12.0, 4.0, direction=4), world)
    assert m.evaluate(m.entity_at("stone-furnace", 12.0, 4.0, recipe="iron-plate"), world)
    assert not m.evaluate(m.entity_at("stone-furnace", 12.0, 4.0, recipe="copper-plate"), world)


def test_entity_at_reports_the_wrong_neighbour():
    world = view(entities=[ent("wooden-chest", 3.5, 3.5)])
    check = m.evaluate(m.entity_at("stone-furnace", 3.5, 3.5), world)
    assert check.verdict is m.Verdict.FAIL
    assert "found wooden-chest instead" in check.detail


def test_entity_at_direction_unobservable_is_unknown():
    world = view(entities=[ent("stone-furnace", 1.0, 1.0, direction=None)])
    check = m.evaluate(m.entity_at("stone-furnace", 1.0, 1.0, direction=4), world)
    assert check.verdict is m.Verdict.UNKNOWN


def test_no_entity_at():
    world = view(entities=[ent("wooden-chest", 5.5, 5.5)])
    assert m.evaluate(m.no_entity_at(9.5, 9.5), world)
    assert not m.evaluate(m.no_entity_at(5.5, 5.5), world)
    assert m.evaluate(m.no_entity_at(5.5, 5.5, name="stone-furnace"), world)


def test_a_furnace_that_finished_its_ore_has_adopted_the_recipe_if_it_holds_the_product():
    """Fast mode: 8 ore are smelted before the bot looks, and a furnace drops
    its recipe once its ore is used up (run-20261212-200208, m1-0021)."""
    done = view(entities=[ent("stone-furnace", 2.0, 2.0, recipe=None, contents={"iron-plate": 8})])
    with_product = m.entity_recipe(2.0, 2.0, "iron-plate", product="iron-plate")
    check = m.evaluate(with_product, done)
    assert check and "finished iron-plate" in check.detail
    assert with_product.args["product"] == "iron-plate"
    # without the product argument the old, strict reading stands
    assert not m.evaluate(m.entity_recipe(2.0, 2.0, "iron-plate"), done)
    assert "product" not in m.entity_recipe(2.0, 2.0, "iron-plate").args
    # an idle furnace that holds none of it has not adopted anything
    idle = view(entities=[ent("stone-furnace", 2.0, 2.0, recipe=None, contents={"coal": 1})])
    assert not m.evaluate(with_product, idle)
    unknown = view(entities=[ent("stone-furnace", 2.0, 2.0, recipe=None, contents=None)])
    assert not m.evaluate(with_product, unknown)
    # a furnace on another recipe is a miss, whatever it holds
    other = view(
        entities=[ent("stone-furnace", 2.0, 2.0, recipe="copper-plate", contents={"iron-plate": 3})]
    )
    assert not m.evaluate(with_product, other)


def test_ore_a_furnace_already_smelted_counts_as_fed_when_the_product_is_named():
    smelted = view(
        entities=[ent("stone-furnace", 2.0, 2.0, contents={"copper-plate": 3}, fuel={"coal": 2})]
    )
    fed = m.entity_contains(2.0, 2.0, "copper-ore", 1, product="copper-plate")
    check = m.evaluate(fed, smelted)
    assert check and "copper-plate=3 made of it" in check.detail
    assert not m.evaluate(m.entity_contains(2.0, 2.0, "copper-ore", 1), smelted)  # strict
    assert "product" not in m.entity_contains(2.0, 2.0, "copper-ore", 1).args
    # ore plus plates add up; neither is a miss with the numbers in it
    half = view(
        entities=[ent("stone-furnace", 2.0, 2.0, contents={"copper-ore": 1, "copper-plate": 1})]
    )
    assert m.evaluate(m.entity_contains(2.0, 2.0, "copper-ore", 2, product="copper-plate"), half)
    empty = view(entities=[ent("stone-furnace", 2.0, 2.0, contents={}, fuel={"coal": 1})])
    miss = m.evaluate(fed, empty)
    assert not miss and "copper-ore=0 and copper-plate=0" in miss.detail


def test_entity_recipe_and_contents():
    world = view(
        entities=[
            ent(
                "stone-furnace",
                2.0,
                2.0,
                recipe="iron-plate",
                contents={"iron-ore": 8},
                fuel={"coal": 2},
            ),
            ent("wooden-chest", 6.5, 6.5, contents=None),
        ]
    )
    assert m.evaluate(m.entity_recipe(2.0, 2.0, "iron-plate"), world)
    assert not m.evaluate(m.entity_recipe(2.0, 2.0, "copper-plate"), world)
    assert m.evaluate(m.entity_recipe(40.0, 40.0, "iron-plate"), world).verdict is m.Verdict.FAIL
    assert m.evaluate(m.entity_contains(2.0, 2.0, "iron-ore", 8), world)
    assert m.evaluate(m.entity_contains(2.0, 2.0, "coal", 2), world)  # fuel pool counts
    assert not m.evaluate(m.entity_contains(2.0, 2.0, "iron-ore", 9), world)
    # An entity whose inventory could not be decoded is UNKNOWN, not a pass.
    unknown = m.evaluate(m.entity_contains(6.5, 6.5, "iron-plate", 1), world)
    assert unknown.verdict is m.Verdict.UNKNOWN
    missing = m.evaluate(m.entity_contains(99.0, 99.0, "iron-plate", 1), world)
    assert missing.verdict is m.Verdict.FAIL


def test_research_conditions_are_unknown_without_a_reader():
    blind = view()
    assert m.evaluate(m.researched("automation"), blind).verdict is m.Verdict.UNKNOWN
    assert m.evaluate(m.researching("automation"), blind).verdict is m.Verdict.UNKNOWN
    known = view(researched=frozenset({"automation"}), researching="logistics")
    assert m.evaluate(m.researched("automation"), known)
    assert not m.evaluate(m.researched("logistics"), known)
    assert m.evaluate(m.researching("logistics"), known)
    assert m.evaluate(m.researching("automation"), known)  # already done counts
    assert not m.evaluate(m.researching("steel-processing"), known)


def test_near_and_launch_and_production():
    world = view(x=10.0, y=10.0)
    assert m.evaluate(m.near(10.5, 10.5, tol=1.0), world)
    assert not m.evaluate(m.near(14.0, 10.0, tol=1.0), world)
    assert m.evaluate(m.rockets_launched(1), world).verdict is m.Verdict.UNKNOWN
    assert m.evaluate(m.rockets_launched(1), view(rockets_launched=1))
    assert not m.evaluate(m.rockets_launched(2), view(rockets_launched=1))
    assert m.evaluate(m.produced("iron-plate", 100), view()).verdict is m.Verdict.UNKNOWN
    assert m.evaluate(m.produced("iron-plate", 100), view(production={"iron-plate": 100.0}))
    assert not m.evaluate(m.produced("iron-plate", 101), view(production={"iron-plate": 100.0}))


def test_unknown_condition_kind_and_malformed_args():
    assert m.evaluate(m.Condition("teleport", {}), view()).verdict is m.Verdict.UNKNOWN
    bad = m.Condition("has_item", {"item": "coal"})  # missing at_least
    assert m.evaluate(bad, view()).verdict is m.Verdict.UNKNOWN


def test_evaluate_all_worst_verdict_wins():
    world = view(inventory={"coal": 5})
    passing = [m.has_item("coal", 1)]
    assert m.evaluate_all(passing, world)[0] is m.Verdict.PASS
    mixed = [m.has_item("coal", 1), m.researched("automation")]
    assert m.evaluate_all(mixed, world)[0] is m.Verdict.UNKNOWN
    failing = [m.has_item("coal", 1), m.researched("automation"), m.has_item("iron-plate", 1)]
    assert m.evaluate_all(failing, world)[0] is m.Verdict.FAIL
    # No conditions at all verifies nothing.
    assert m.evaluate_all([], world)[0] is m.Verdict.UNKNOWN


def test_check_truthiness_and_dicts():
    assert bool(m.Check(m.Verdict.PASS))
    assert not bool(m.Check(m.Verdict.UNKNOWN))
    assert m.Check(m.Verdict.FAIL, "nope").as_dict() == {"verdict": "fail", "detail": "nope"}


# -- steps and missions -------------------------------------------------------


def simple_step(**kw) -> m.Step:
    base = {
        "id": "s1",
        "kind": "craft",
        "params": {"item": "stone-furnace", "count": 1},
        "expect": [m.has_item("stone-furnace", 1)],
    }
    base.update(kw)
    return m.Step(**base)


def test_validate_accepts_a_well_formed_mission():
    mission = m.Mission(name="t", steps=[simple_step()])
    mission.validate()
    assert len(mission) == 1
    assert list(mission)[0].id == "s1"


def test_validate_rejects_duplicate_ids():
    mission = m.Mission(name="t", steps=[simple_step(), simple_step()])
    with pytest.raises(m.MissionError, match="duplicate"):
        mission.validate()


def test_validate_rejects_unknown_kind_and_missing_params():
    with pytest.raises(m.MissionError, match="unknown step kind"):
        m.Mission(name="t", steps=[simple_step(kind="teleport")]).validate()
    with pytest.raises(m.MissionError, match="needs param"):
        m.Mission(name="t", steps=[simple_step(params={"item": "coal"})]).validate()


def test_validate_rejects_a_step_that_verifies_nothing():
    with pytest.raises(m.MissionError, match="nothing would be verified"):
        m.Mission(name="t", steps=[simple_step(expect=[])]).validate()


def test_validate_rejects_bad_conditions_and_policies():
    with pytest.raises(m.MissionError, match="unknown condition"):
        m.Mission(name="t", steps=[simple_step(expect=[m.Condition("glow", {})])]).validate()
    bad_arg = m.Condition("entity_at", {"name": "lab", "x": 1})
    with pytest.raises(m.MissionError, match="needs arg"):
        m.Mission(name="t", steps=[simple_step(expect=[bad_arg])]).validate()
    with pytest.raises(m.MissionError, match="unknown on_fail"):
        m.Mission(name="t", steps=[simple_step(on_fail="panic")]).validate()


def test_mission_json_round_trip(tmp_path):
    steps = [
        simple_step(milestone="M2", note="craft the furnace"),
        m.Step(
            id="s2",
            kind="place",
            params={"entity": "stone-furnace", "x": 12.0, "y": 4.0, "direction": 0},
            require=[m.has_item("stone-furnace", 1)],
            expect=[m.entity_at("stone-furnace", 12.0, 4.0)],
            retries=4,
            timeout=30.0,
            on_fail="continue",
            milestone="M2",
        ),
    ]
    mission = m.Mission(name="first-plates", steps=steps, meta={"seed": 424242})
    mission.validate()
    again = m.Mission.from_json(mission.to_json())
    assert again.as_dict() == mission.as_dict()
    path = mission.save(tmp_path / "sub" / "mission.json")
    assert m.Mission.load(path).as_dict() == mission.as_dict()
    assert again.steps[1].retries == 4
    assert again.steps[1].on_fail == "continue"


def test_milestones_slicing_and_index():
    steps = [
        simple_step(id="a", milestone="M1"),
        simple_step(id="b", milestone="M2"),
        simple_step(id="c", milestone="M2"),
        simple_step(id="d"),
    ]
    mission = m.Mission(name="t", steps=steps)
    assert mission.milestones() == ["M1", "M2"]
    assert [s.id for s in mission.slice("M2").steps] == ["b", "c"]
    assert mission.index_of("c") == 2
    with pytest.raises(KeyError):
        mission.index_of("nope")


def test_describe_mentions_steps_and_expectations():
    mission = m.Mission(name="t", steps=[simple_step(milestone="M2")])
    text = mission.describe()
    assert "mission t (1 steps)" in text
    assert "-- M2 --" in text
    assert "craft(" in text and "expect has_item(" in text


def test_describe_abbreviates_blueprint_strings():
    step = m.Step(
        id="s",
        kind="stamp",
        params={"blueprint": "0" * 497, "x": 1.0, "y": 2.0},
        expect=[m.entity_at("stone-furnace", 1.0, 2.0)],
    )
    assert "blueprint=497ch" in step.describe()


def test_with_params_is_a_copy():
    step = simple_step()
    other = step.with_params(count=5)
    assert step.params["count"] == 1 and other.params["count"] == 5


def test_concat_rejects_clashing_ids():
    one = m.Mission(name="a", steps=[simple_step()])
    two = m.Mission(name="b", steps=[simple_step(id="s2")])
    joined = m.concat("joined", [one, two], meta={"k": 1})
    assert [s.id for s in joined.steps] == ["s1", "s2"]
    assert joined.meta == {"k": 1}
    with pytest.raises(m.MissionError):
        m.concat("bad", [one, one])


def test_worldview_as_dict_round_trips_observability():
    world = m.WorldView(
        x=1.0,
        y=2.0,
        tick=99,
        inventory={"coal": 3},
        entities=[ent("lab", 5.5, 5.5)],
        researched=frozenset({"automation"}),
    )
    data = world.as_dict()
    assert data["researched"] == ["automation"]
    assert data["rockets_launched"] is None
    assert data["entities"][0]["name"] == "lab"
    assert m.WorldView().as_dict()["researched"] is None


def test_production_delta_is_a_rate_check():
    before = view(production={"automation-science-pack": 100.0})
    after = view(production={"automation-science-pack": 280.0})
    cond = m.production_delta("automation-science-pack", 150)
    assert m.evaluate(cond, after, before)
    assert not m.evaluate(cond, view(production={"automation-science-pack": 200.0}), before)
    # Unobservable production, or no baseline, is unknown - never a pass.
    assert m.evaluate(cond, after, view()).verdict is m.Verdict.UNKNOWN
    assert m.evaluate(cond, view(), before).verdict is m.Verdict.UNKNOWN
    assert m.evaluate(cond, after).verdict is m.Verdict.UNKNOWN


def test_holds_counts_fuel_once_whether_the_pools_overlap_or_not():
    """Live, contents already includes the fuel; the sim keeps them apart.
    Summed, a live boiler with 34 coal read 68 (run-20261214-044820)."""
    live = m.WorldView(
        entities=[
            m.EntitySpec(name="boiler", x=0.5, y=0.0, contents={"coal": 34}, fuel={"coal": 34})
        ]
    )
    sim = m.WorldView(
        entities=[m.EntitySpec(name="boiler", x=0.5, y=0.0, contents={}, fuel={"coal": 34})]
    )
    assert live.holds(0.5, 0.0, "coal") == sim.holds(0.5, 0.0, "coal") == 34
    assert live.holds(9.0, 9.0, "coal") is None
    blind = m.WorldView(entities=[m.EntitySpec(name="boiler", x=0.5, y=0.0)])
    assert blind.holds(0.5, 0.0, "coal") is None


def test_no_entity_at_without_a_name_ignores_stumps_and_the_character():
    """A felled tree leaves a stump; the chop check names no tree (the map
    dump does not know which), so the stump must not count as the tree, and
    a still-standing tree-04 must fail it (live m5-0724 passed a check for a
    tree-01 while its tree-04 stood)."""
    standing = view(entities=[ent("tree-04", 116.9375, -11.3125, direction=None)])
    assert not m.evaluate(m.no_entity_at(116.9375, -11.3125, 0.45), standing)
    assert m.evaluate(m.no_entity_at(116.9375, -11.3125, 0.45, "tree-01"), standing)
    felled = view(
        entities=[
            ent("tree-04-stump", 116.9375, -11.3125, direction=None),
            ent("character", 117.0, -11.0, direction=None),
        ]
    )
    assert m.evaluate(m.no_entity_at(116.9375, -11.3125, 0.45), felled)
