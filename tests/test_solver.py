"""Tests for factorio_bot.solver against the real game data.

Ratio expectations below are hand-computed from the game data (recipe energy,
machine crafting speed, ingredient/result amounts) noted in comments.
"""

import pytest

from factorio_bot import gamedata
from factorio_bot.solver import parse_energy, solve
from factorio_bot.techstate import TechState


@pytest.fixture(scope="module")
def gd():
    return gamedata.load()


@pytest.fixture(scope="module")
def tech_all(gd):
    return TechState.from_spec(gd, "all")


@pytest.fixture(scope="module")
def tech_rg(gd):
    return TechState.from_spec(gd, "packs:red,green")


@pytest.fixture(scope="module")
def tech_early(gd):
    return TechState.from_spec(gd, "automation,logistics")


def stage_for(p, recipe):
    matches = [s for s in p.stages if s.recipe == recipe]
    assert len(matches) == 1, f"expected exactly one '{recipe}' stage"
    return matches[0]


def assert_topological(p):
    """Every stage producing item X appears before any stage consuming X."""
    produced_at = {}
    for idx, stage in enumerate(p.stages):
        for item in stage.outputs:
            produced_at.setdefault(item, idx)
    for idx, stage in enumerate(p.stages):
        for item in stage.inputs:
            if item in produced_at:
                assert produced_at[item] < idx, (
                    f"'{item}' consumed by stage {idx} ('{stage.recipe}') before being produced"
                )


# -- electronic circuit ratios (hand-computed) ----------------------------------


def test_electronic_circuit_ratios(gd, tech_rg):
    # EC: 1 iron-plate + 3 copper-cable -> 1 EC, energy 0.5
    # cable: 1 copper-plate -> 2 cable, energy 0.5
    # am2 speed 0.75 -> crafts/sec/machine = 0.75/0.5 = 1.5
    # EC @ 3/s -> 3 crafts/s -> 2 machines; cable 9/s -> 4.5 crafts/s -> 3 machines
    p = solve(
        gd,
        tech_rg,
        "electronic-circuit",
        3.0,
        inputs=frozenset({"iron-plate", "copper-plate"}),
    )
    assert [s.recipe for s in p.stages] == ["copper-cable", "electronic-circuit"]

    cable = stage_for(p, "copper-cable")
    assert cable.machine == "assembling-machine-2"
    assert cable.machines == 3
    assert cable.machines_exact == pytest.approx(3.0)
    assert cable.crafts_per_sec == pytest.approx(4.5)
    assert cable.inputs == pytest.approx({"copper-plate": 4.5})
    assert cable.outputs == pytest.approx({"copper-cable": 9.0})
    assert cable.modules == []
    assert cable.fuel is None

    ec = stage_for(p, "electronic-circuit")
    assert ec.machine == "assembling-machine-2"
    assert ec.machines == 2
    assert ec.machines_exact == pytest.approx(2.0)
    assert ec.crafts_per_sec == pytest.approx(3.0)
    assert ec.inputs == pytest.approx({"iron-plate": 3.0, "copper-cable": 9.0})
    assert ec.outputs == pytest.approx({"electronic-circuit": 3.0})

    assert p.external_inputs == {"copper-plate": 4.5, "iron-plate": 3.0}
    assert p.byproducts == {}
    assert p.warnings == []
    assert p.kit.inserter == "bulk-inserter"
    assert_topological(p)


# -- burner smelting -------------------------------------------------------------


def test_burner_iron_gear(gd, tech_early):
    # gear: 2 iron-plate -> 1 gear @ energy 0.5; am1 speed 0.5 -> 1 craft/s/machine
    # plate: energy 3.2; stone-furnace speed 1 -> 0.3125 crafts/s/machine
    # 2 plate/s -> 6.4 furnaces -> 7; coal burns only while crafting:
    # 90kW * 6.4 / 4MJ = 0.144/s
    p = solve(gd, tech_early, "iron-gear-wheel", 1.0, inputs=frozenset({"iron-ore"}))
    assert [s.recipe for s in p.stages] == ["iron-plate", "iron-gear-wheel"]

    smelt = stage_for(p, "iron-plate")
    assert smelt.machine == "stone-furnace"
    assert smelt.machines == 7
    assert smelt.machines_exact == pytest.approx(6.4)
    assert smelt.fuel == "coal"
    expected_fuel = gd.machines["stone-furnace"].energy_usage * smelt.machines_exact / 4e6
    assert smelt.fuel_rate == pytest.approx(expected_fuel)
    assert smelt.fuel_rate == pytest.approx(0.144)
    assert smelt.inputs == pytest.approx({"iron-ore": 2.0})
    assert "coal" not in smelt.inputs  # fuel is not a recipe input

    gear = stage_for(p, "iron-gear-wheel")
    assert gear.machine == "assembling-machine-1"
    # 1 machine by crafting speed, but the 2 iron/s input flow needs
    # ceil(2 / 0.833) = 3 machines with basic-inserter throughput.
    assert gear.machines == 3
    assert gear.machines_exact == pytest.approx(1.0)
    assert gear.fuel is None

    assert p.external_inputs == {"coal": 0.144, "iron-ore": 2.0}
    assert_topological(p)


def test_unproducible_item_becomes_external(gd, tech_early):
    # iron-ore has producers in the data, but none are unlocked this early.
    p = solve(gd, tech_early, "iron-gear-wheel", 1.0)
    assert p.external_inputs["iron-ore"] == pytest.approx(2.0)


# -- fluids ------------------------------------------------------------------------


def test_fluid_input_processing_unit(gd, tech_all):
    # PU: 20 EC + 2 AC + 5 sulfuric-acid, energy 10.
    # electromagnetic-plant has no north-facing fluid input port, so the
    # machine must be assembling-machine-3: 1.25/10 = 0.125 crafts/s -> 8 machines.
    p = solve(
        gd,
        tech_all,
        "processing-unit",
        1.0,
        inputs=frozenset({"electronic-circuit", "advanced-circuit"}),
    )
    pu = stage_for(p, "processing-unit")
    assert pu.machine == "assembling-machine-3"
    assert pu.machines == 8
    assert pu.machines_exact == pytest.approx(8.0)
    assert pu.inputs["sulfuric-acid"] == pytest.approx(5.0)

    # The fluid is an external input and is never produced by a stage.
    assert p.external_inputs["sulfuric-acid"] == pytest.approx(5.0)
    for stage in p.stages:
        for out in stage.outputs:
            assert not gd.is_fluid(out)
    assert p.external_inputs["electronic-circuit"] == pytest.approx(20.0)
    assert p.external_inputs["advanced-circuit"] == pytest.approx(2.0)


def test_fluid_target_rejected(gd, tech_all):
    with pytest.raises(ValueError, match="fluid"):
        solve(gd, tech_all, "sulfuric-acid", 1.0)


def test_unplaceable_only_recipe_warns(gd, tech_rg):
    # Under red+green the only unlocked sulfur recipe uses two fluid
    # ingredients (water + petroleum gas), which is unplaceable in v1.
    p = solve(gd, tech_rg, "sulfur", 1.0)
    assert p.stages == []
    assert p.external_inputs == {"sulfur": 1.0}
    assert any("sulfur" in w and "not placeable" in w for w in p.warnings)


# -- modules -----------------------------------------------------------------------


def test_prod_modules_reduce_inputs(gd, tech_all):
    # Under "all", electronics runs on the electromagnetic-plant (speed 2,
    # 5 slots).  5x productivity-module-3: prod_mult 1.5, speed_mult 0.25.
    # EC @ 3/s -> 2 crafts/s (x1.5 outputs) -> iron 2/s; cable demand 6/s ->
    # 2 crafts/s -> copper 2/s.
    base = solve(
        gd,
        tech_all,
        "electronic-circuit",
        3.0,
        inputs=frozenset({"iron-plate", "copper-plate"}),
    )
    prod = solve(
        gd,
        tech_all,
        "electronic-circuit",
        3.0,
        inputs=frozenset({"iron-plate", "copper-plate"}),
        modules="prod",
    )
    assert base.external_inputs == {"copper-plate": 4.5, "iron-plate": 3.0}
    assert prod.external_inputs == {"copper-plate": 2.0, "iron-plate": 2.0}

    ec = stage_for(prod, "electronic-circuit")
    assert ec.machine == "electromagnetic-plant"
    assert ec.modules == ["productivity-module-3"] * 5
    assert ec.crafts_per_sec == pytest.approx(2.0)
    assert ec.outputs == pytest.approx({"electronic-circuit": 3.0})
    # per-machine crafts/s = 2 * max(0.2, 1 - 5*0.15) / 0.5 = 1.0 -> 2 machines
    assert ec.machines_exact == pytest.approx(2.0)
    assert ec.machines == 2

    # Target rate is met exactly; nothing spills into byproducts.
    assert prod.byproducts == {}


def test_speed_modules_no_warning_at_full_research(gd, tech_all):
    # cable on electromagnetic-plant with 5x speed-module-3: speed_mult 3.5,
    # 14 crafts/s/machine.  14 cable/s -> 7 crafts/s -> 0.5 machines -> 1.
    # Full research gives stack-inserter hand 12 (cap ~27.7/s), so the
    # per-machine flows (copper 7/s in, cable 14/s out) fit: no cap, no warning.
    p = solve(
        gd,
        tech_all,
        "copper-cable",
        14.0,
        inputs=frozenset({"copper-plate"}),
        modules="speed",
    )
    cable = stage_for(p, "copper-cable")
    assert cable.modules == ["speed-module-3"] * 5
    assert cable.machines_exact == pytest.approx(0.5)
    assert cable.machines == 1
    assert p.kit.inserter_items_per_sec == pytest.approx(60 / 26 * 12)
    assert not any("exceeds inserter" in w for w in p.warnings)


def test_inserter_cap_adds_machines_at_low_tech(gd, tech_early):
    # 10 gears/s on am1 needs 10 machines by crafting speed, but the basic
    # electric inserter moves only 60/72 = 0.833/s (hand 1): the 20 iron/s
    # input flow forces ceil(20/0.833) = 24 machines and no warning remains.
    p = solve(gd, tech_early, "iron-gear-wheel", 10.0, inputs=frozenset({"iron-plate"}))
    gear = stage_for(p, "iron-gear-wheel")
    assert p.kit.inserter == "inserter"
    assert p.kit.inserter_items_per_sec == pytest.approx(60 / 72)
    assert gear.machines_exact == pytest.approx(10.0)
    assert gear.machines == 24
    assert not any("exceeds inserter" in w for w in p.warnings)


def test_invalid_modules_kind(gd, tech_all):
    with pytest.raises(ValueError, match="modules"):
        solve(gd, tech_all, "electronic-circuit", 1.0, modules="quality")


# -- byproducts, merging, cycles -----------------------------------------------------


def test_multi_output_recipe_is_external(gd, tech_all):
    # uranium-processing yields U-235 + U-238; v1 stages belt exactly one
    # output, so U-235 becomes an external input with a clear warning.
    p = solve(gd, tech_all, "uranium-235", 0.007, inputs=frozenset({"uranium-ore"}))
    assert p.stages == []
    assert p.external_inputs["uranium-235"] == pytest.approx(0.007)
    assert any("multiple item results" in w for w in p.warnings)


def test_demand_merges_into_one_stage(gd, tech_early):
    # inserter = 1 EC + 1 gear + 1 iron-plate.  Iron plate demand merges:
    # 1 direct + 2 via gear + 1 via EC = 4/s in a single smelting stage.
    p = solve(gd, tech_early, "inserter", 1.0, inputs=frozenset({"iron-ore", "copper-ore"}))
    assert [s.recipe for s in p.stages].count("iron-plate") == 1
    smelt = stage_for(p, "iron-plate")
    assert smelt.outputs == pytest.approx({"iron-plate": 4.0})
    assert smelt.machines == 13  # 4/0.3125 = 12.8
    assert p.external_inputs["iron-ore"] == pytest.approx(4.0)
    assert p.external_inputs["copper-ore"] == pytest.approx(1.5)
    # coal for both furnace stages, active machines only: (12.8 + 4.8) * 90kW / 4MJ
    assert p.external_inputs["coal"] == pytest.approx(17.6 * 90000 / 4e6)
    assert_topological(p)
    assert p.stages[-1].recipe == "inserter"


def test_unminable_ore_is_external(gd, tech_all):
    # iron-ore's only recipes (asteroid crushing) are multi-output, hence
    # unplaceable: the ore must come in from outside, with a warning.
    p = solve(gd, tech_all, "iron-ore", 5.0)
    assert p.stages == []
    assert p.external_inputs["iron-ore"] == pytest.approx(5.0)
    assert any("not placeable" in w for w in p.warnings)


# -- machine overrides -----------------------------------------------------------------


def test_machine_override(gd, tech_rg):
    p = solve(
        gd,
        tech_rg,
        "electronic-circuit",
        3.0,
        inputs=frozenset({"iron-plate", "copper-plate"}),
        machine_overrides={"electronic-circuit": "assembling-machine-1"},
    )
    ec = stage_for(p, "electronic-circuit")
    assert ec.machine == "assembling-machine-1"
    assert ec.machines == 3  # 3 crafts/s / (0.5/0.5)
    # the other stage keeps the default choice
    assert stage_for(p, "copper-cable").machine == "assembling-machine-2"


def test_machine_override_unknown_machine(gd, tech_rg):
    with pytest.raises(ValueError, match="assembling-machine-9"):
        solve(
            gd,
            tech_rg,
            "electronic-circuit",
            1.0,
            machine_overrides={"electronic-circuit": "assembling-machine-9"},
        )


def test_machine_override_wrong_category(gd, tech_rg):
    with pytest.raises(ValueError, match="category"):
        solve(
            gd,
            tech_rg,
            "electronic-circuit",
            1.0,
            machine_overrides={"iron-plate": "assembling-machine-2"},
        )


# -- validation & misc -------------------------------------------------------------------


def test_unknown_item_raises_with_close_match(gd, tech_all):
    with pytest.raises(ValueError, match="electronic-circuit"):
        solve(gd, tech_all, "electronic-circut", 1.0)


def test_unknown_input_raises(gd, tech_all):
    with pytest.raises(ValueError, match="iron-plate"):
        solve(gd, tech_all, "electronic-circuit", 1.0, inputs=frozenset({"iron-plte"}))


def test_nonpositive_rate_raises(gd, tech_all):
    with pytest.raises(ValueError, match="rate"):
        solve(gd, tech_all, "electronic-circuit", 0.0)


def test_unknown_tech_spec_raises(gd):
    with pytest.raises(ValueError):
        TechState.from_spec(gd, "automaton")


def test_external_inputs_rounded_to_six_decimals(gd, tech_rg):
    p = solve(gd, tech_rg, "copper-cable", 1 / 3, inputs=frozenset({"copper-plate"}))
    assert p.external_inputs == {"copper-plate": 0.166667}


def test_parse_energy():
    assert parse_energy("4MJ") == 4e6
    assert parse_energy("500kJ") == 5e5
    assert parse_energy("1.5GJ") == 1.5e9
    assert parse_energy("20J") == 20.0
    with pytest.raises(ValueError):
        parse_energy("4MW")
    # REGRESSION (fuzz): an overflowing digit string parsed as inf joules
    with pytest.raises(ValueError, match="out of range"):
        parse_energy("9" * 400 + "J")


def test_plan_carries_request_and_kit(gd, tech_rg):
    p = solve(
        gd,
        tech_rg,
        "electronic-circuit",
        3.0,
        inputs=frozenset({"iron-plate", "copper-plate"}),
    )
    assert p.target == "electronic-circuit"
    assert p.rate == 3.0
    assert p.kit.belt == "fast-transport-belt"


def test_resources_default_external(gd, tech_all):
    # Coal is minable; even though coal-synthesis is placeable at full tech,
    # raw resources default to external inputs.
    p = solve(gd, tech_all, "plastic-bar", 1.0)
    assert [s.recipe for s in p.stages] == ["plastic-bar"]
    assert p.stages[0].machine == "chemical-plant"
    assert p.external_inputs == pytest.approx({"coal": 0.5, "petroleum-gas": 10.0})
    assert p.warnings == []


def test_burner_fuel_category_excludes_biochamber(gd, tech_all):
    # Biochambers burn nutrients, not coal: never chosen despite higher speed.
    chosen = {s.recipe: s.machine for s in solve(gd, tech_all, "processing-unit", 0.5).stages}
    assert "biochamber" not in chosen.values()
