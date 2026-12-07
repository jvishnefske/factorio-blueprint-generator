"""Tests for factorio_bot.techstate against the real game data."""

import pytest

from factorio_bot import gamedata
from factorio_bot.techstate import TechState, inserter_throughput


@pytest.fixture(scope="module")
def gd():
    return gamedata.load()


# -- "start" ---------------------------------------------------------------


def test_start_nothing_researched(gd):
    ts = TechState.from_spec(gd, "start")
    assert ts.researched == frozenset()
    expected = {n for n, r in gd.recipes.items() if r.enabled and not r.hidden}
    assert ts.unlocked_recipes == expected
    assert "iron-gear-wheel" in ts.unlocked_recipes
    assert "transport-belt" in ts.unlocked_recipes
    # In 2.0 game data, electronic-circuit is unlocked by the 'electronics'
    # trigger tech, not enabled at start.
    assert gd.recipes["electronic-circuit"].enabled is False
    assert "electronic-circuit" not in ts.unlocked_recipes
    # long-handed-inserter is not enabled at start (unlocked by 'automation').
    assert gd.recipes["long-handed-inserter"].enabled is False
    assert "long-handed-inserter" not in ts.unlocked_recipes


def test_start_buildability(gd):
    ts = TechState.from_spec(gd, "start")
    assert ts.is_buildable("transport-belt")
    assert ts.is_buildable("stone-furnace")
    assert ts.is_buildable("burner-inserter")
    # The electric inserter and small pole come from the 'electronics' trigger
    # tech, which "start" has not researched.
    assert not ts.is_buildable("inserter")
    assert not ts.is_buildable("small-electric-pole")
    assert not ts.is_buildable("long-handed-inserter")
    assert not ts.is_buildable("no-such-entity")


def test_start_kit_raises(gd):
    # No electric inserter and no pole are buildable at "start", so there is
    # no usable kit (DESIGN: raise if no belt/pole/inserter buildable).
    ts = TechState.from_spec(gd, "start")
    with pytest.raises(ValueError):
        ts.kit()


# -- "all" ------------------------------------------------------------------


def test_all_researched(gd):
    ts = TechState.from_spec(gd, "all")
    assert ts.researched == frozenset(gd.techs)
    assert "advanced-oil-processing" in ts.unlocked_recipes
    for n, r in gd.recipes.items():
        if r.hidden:
            assert n not in ts.unlocked_recipes


def test_all_kit(gd):
    kit = TechState.from_spec(gd, "all").kit()
    assert kit.belt == "turbo-transport-belt"
    assert kit.underground == "turbo-underground-belt"
    assert kit.splitter == "turbo-splitter"
    assert kit.belt_items_per_sec == 60.0
    assert kit.underground_max_gap == 10  # max_distance 11, gap between ends
    assert kit.inserter == "stack-inserter"
    assert kit.long_inserter == "long-handed-inserter"
    assert kit.pole == "medium-electric-pole"
    assert kit.pipe == "pipe"
    assert kit.pipe_to_ground == "pipe-to-ground"
    assert kit.pipe_to_ground_max_gap == 9
    assert kit.requester_chest == "requester-chest"
    assert kit.provider_chest == "passive-provider-chest"


# -- "packs:" ----------------------------------------------------------------


def test_packs_red_green_recipes(gd):
    ts = TechState.from_spec(gd, "packs:red,green")
    # steel smelting is a red-only tech
    assert "steel-plate" in ts.unlocked_recipes
    # advanced oil processing needs chemical science packs
    assert "advanced-oil-processing" not in ts.unlocked_recipes
    assert "advanced-oil-processing" not in ts.researched
    # electric furnace needs chemical science too
    assert "electric-furnace" not in ts.unlocked_recipes
    # Trigger techs (empty pack list) are researched when their prerequisites are.
    for trigger in ("electronics", "steam-power", "oil-processing"):
        assert gd.techs[trigger].packs == ()
        assert trigger in ts.researched
    # The chemical-science-pack *tech* itself only costs red+green, so its
    # recipe is unlocked even though blue-cost techs are not researched.
    assert "chemical-science-pack" in ts.unlocked_recipes


def test_packs_aliases_equal_full_names(gd):
    by_alias = TechState.from_spec(gd, "packs:red,green")
    by_name = TechState.from_spec(gd, "packs:automation-science-pack,logistic-science-pack")
    assert by_alias.researched == by_name.researched
    spaced = TechState.from_spec(gd, "packs: red , green ")
    assert spaced.researched == by_alias.researched


def test_packs_red_green_kit(gd):
    kit = TechState.from_spec(gd, "packs:red,green").kit()
    assert kit.belt == "fast-transport-belt"
    assert kit.belt_items_per_sec == 30.0
    assert kit.underground == "fast-underground-belt"
    assert kit.underground_max_gap == 6
    assert kit.splitter == "fast-splitter"
    assert kit.inserter == "bulk-inserter"  # red+green tech, beats fast-inserter
    assert kit.long_inserter == "long-handed-inserter"
    assert kit.pole == "medium-electric-pole"
    assert kit.requester_chest is None  # logistic-system needs space science
    assert kit.provider_chest is None  # robotics needs chemical science


def test_packs_unknown_pack(gd):
    with pytest.raises(ValueError, match="pink"):
        TechState.from_spec(gd, "packs:pink")


# -- tech-name specs ----------------------------------------------------------


def test_tech_names_closed_over_prerequisites(gd):
    ts = TechState.from_spec(gd, "automation,logistics")
    assert {
        "automation",
        "logistics",
        "automation-science-pack",
        "steam-power",
        "electronics",
    } <= ts.researched
    assert "electronic-circuit" in ts.unlocked_recipes
    assert "long-handed-inserter" in ts.unlocked_recipes
    assert "fast-inserter" not in ts.unlocked_recipes


def test_tech_names_kit(gd):
    kit = TechState.from_spec(gd, "automation,logistics").kit()
    assert kit.belt == "transport-belt"
    assert kit.belt_items_per_sec == 15.0
    assert kit.underground == "underground-belt"
    assert kit.underground_max_gap == 4
    assert kit.splitter == "splitter"
    assert kit.inserter == "inserter"
    assert kit.long_inserter == "long-handed-inserter"
    assert kit.pole == "small-electric-pole"


def test_unknown_tech_lists_close_matches(gd):
    with pytest.raises(ValueError, match="automation-science-pack"):
        TechState.from_spec(gd, "automation-sciense-pack")


# -- helpers -------------------------------------------------------------------


def test_inserter_throughput_estimates(gd):
    # inserter: rotation 0.014 -> ceil(0.5/0.014)=36 ticks -> 60/72 cycles/sec
    assert inserter_throughput(gd, "inserter") == pytest.approx(60 / 72)
    # fast: rotation 0.04 -> ceil(12.5)=13 -> 60/26
    assert inserter_throughput(gd, "fast-inserter") == pytest.approx(60 / 26)
    # bulk: same cycle, hand size 3
    assert inserter_throughput(gd, "bulk-inserter") == pytest.approx(3 * 60 / 26)
    assert inserter_throughput(gd, "stack-inserter") == pytest.approx(3 * 60 / 26)
