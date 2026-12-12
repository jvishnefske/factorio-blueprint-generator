import pytest

from factorio_bot import gamedata


def test_load_core_counts():
    gd = gamedata.load()
    assert len(gd.recipes) > 600
    assert len(gd.techs) > 250
    assert "electronic-circuit" in gd.recipes
    assert "assembling-machine-2" in gd.machines
    assert "water" in gd.fluids


def test_recipe_shape():
    gd = gamedata.load()
    ec = gd.recipes["electronic-circuit"]
    assert ec.category == "electronics"
    assert {i.name for i in ec.ingredients} == {"iron-plate", "copper-cable"}
    assert ec.result_amount("electronic-circuit") == 1
    assert ec.allow_productivity


def test_machine_geometry_and_ports():
    gd = gamedata.load()
    am2 = gd.machines["assembling-machine-2"]
    assert (am2.width, am2.height) == (3, 3)
    inputs = [p for p in am2.fluid_ports if p.flow == "input"]
    assert inputs and inputs[0].dir == 0 and inputs[0].y == -1
    assert am2.energy_usage == 150_000
    furnace = gd.machines["stone-furnace"]
    assert furnace.energy == "burner"
    assert (furnace.width, furnace.height) == (2, 2)


def test_producers_exclude_recycling():
    gd = gamedata.load()
    for recipes in gd.producers.values():
        for r in recipes:
            assert not r.category.startswith("recycling")
            assert not r.hidden


def test_item_for_entity():
    gd = gamedata.load()
    assert gd.item_for_entity["assembling-machine-2"] == "assembling-machine-2"
    assert gd.item_for_entity["transport-belt"] == "transport-belt"


def test_kit_tables_present():
    gd = gamedata.load()
    assert gd.belts["transport-belt"]["items_per_sec"] == 15
    assert gd.undergrounds["underground-belt"]["max_distance"] == 5
    assert gd.poles["medium-electric-pole"]["supply_area"] == 3.5
    assert gd.chests["requester-chest"]["logistic_mode"] == "requester"
    assert gd.pipes["pipe_to_ground"]["pipe-to-ground"]["max_distance"] == 10


def test_character_capabilities():
    gd = gamedata.load()
    char = gd.character
    assert char.mining_speed == 0.5
    assert char.inventory_size == 80
    assert char.build_distance == 10
    assert "crafting" in char.crafting_categories
    assert "electronics" in char.crafting_categories
    # Smelting and chemistry are machine-only: the character cannot hand-craft them.
    assert "smelting" not in char.crafting_categories
    assert gd.hand_craftable("stone-furnace")
    assert gd.hand_craftable("electronic-circuit")
    assert not gd.hand_craftable("iron-plate")
    assert not gd.hand_craftable("plastic-bar")
    assert not gd.hand_craftable("nope-not-a-recipe")


def test_fuels_and_fluid_thermodynamics():
    gd = gamedata.load()
    assert gd.fuel_value("coal") == 4e6
    assert gd.fuel_value("wood") == 2e6
    assert gd.fuel_value("rocket-fuel") == 100e6
    assert gd.fuel_value("iron-plate") == 0
    assert gd.fuel_category("coal") == "chemical"
    assert gd.fuel_category("iron-plate") is None
    # Derived from prototypes alone, these must reproduce the known vanilla values.
    assert gd.generator_power("steam-engine") == 900_000
    assert gd.boiler_output_per_sec("boiler") == 60
    assert gd.generator_power("not-a-generator") == 0.0
    assert gd.boiler_output_per_sec("not-a-boiler") == 0.0


def test_minables_cover_resources_trees_and_rocks():
    gd = gamedata.load()
    ore = gd.minables["iron-ore"]
    assert ore.section == "resource" and ore.category == "basic-solid"
    assert ore.mining_time == 1 and ore.amount("iron-ore") == 1
    assert gd.minables["crude-oil"].category == "basic-fluid"
    assert gd.mining_yield("tree-01", "wood") == 4
    assert gd.mining_yield("big-rock", "stone") == 20
    # huge-rock yields a min/max range, averaged by the extractor
    assert gd.mining_yield("huge-rock", "coal") == 37
    assert gd.mining_yield("iron-ore", "copper-ore") == 0
    assert gd.mining_yield("not-an-entity", "stone") == 0


def test_entity_table_has_footprints_and_placing_items():
    gd = gamedata.load()
    silo = gd.entities["rocket-silo"]
    assert (silo.width, silo.height) == (9, 9)
    assert silo.item == "rocket-silo" and silo.section == "rocket-silo"
    assert gd.entity_size("boiler") == (3, 2)
    assert gd.entity_size("steam-engine") == (3, 5)
    assert gd.entity_size("lab") == (3, 3)
    assert gd.entity_size("transport-belt") == (1, 1)
    assert gd.entity_size("character") == (1, 1)  # not placeable: default
    # Facing east or west the footprint turns with the entity.
    assert gd.entity_size("boiler", 4) == gd.entity_size("boiler", 12) == (2, 3)
    assert gd.entity_size("boiler", 8) == (3, 2)
    assert gd.entity_size("steam-engine", 4) == (5, 3)
    assert gd.entity_size("lab", 4) == (3, 3)
    chest = gd.entities["wooden-chest"]
    assert chest.inventory_size == 16
    drill = gd.entities["burner-mining-drill"]
    assert drill.energy == "burner" and "chemical" in drill.fuel_categories


def test_power_and_silo_tables():
    gd = gamedata.load()
    assert gd.drills["burner-mining-drill"]["mining_speed"] == 0.25
    assert gd.drills["electric-mining-drill"]["mining_speed"] == 0.5
    assert gd.drills["electric-mining-drill"]["resource_categories"] == ["basic-solid"]
    assert gd.boilers["boiler"]["output_fluid"] == "steam"
    assert gd.generators["steam-engine"]["fluid"] == "steam"
    assert gd.offshore_pumps["offshore-pump"]["pumping_speed"] == 20
    assert gd.solar_panels["solar-panel"]["production"] == 60_000
    silo = gd.silos["rocket-silo"]
    assert silo["rocket_parts_required"] == 50
    assert silo["fixed_recipe"] == "rocket-part"


def test_planet_resources():
    gd = gamedata.load()
    nauvis = gd.planet_resources("nauvis")
    assert nauvis == frozenset(
        {"iron-ore", "copper-ore", "coal", "stone", "crude-oil", "uranium-ore"}
    )
    # Resources that only exist on other planets must not leak into Nauvis.
    assert "calcite" not in nauvis and "scrap" not in nauvis
    assert gd.planet_resources("vulcanus") == frozenset({"calcite"})
    with pytest.raises(ValueError, match="unknown planet"):
        gd.planet_resources("mars")


def test_entity_center_follows_footprint_parity():
    gd = gamedata.load()
    # 2x2: center on a tile corner. 3x2 boiler: x on a tile center, y on a corner.
    assert gd.entity_center("stone-furnace", 10, 4) == (11.0, 5.0)
    assert gd.entity_center("boiler", 10, 4) == (11.5, 5.0)
    assert gd.entity_center("boiler", 10, 4, 8) == (11.5, 5.0)
    assert gd.entity_center("boiler", 10, 4, 4) == (11.0, 5.5)  # 2 wide, 3 tall
    assert gd.entity_center("steam-engine", 10, 4, 4) == (12.5, 5.5)  # 5 wide, 3 tall
    assert gd.entity_center("lab", 10, 4) == (11.5, 5.5)
    assert gd.entity_center("transport-belt", 10, 4) == (10.5, 4.5)
    assert gd.entity_center("rocket-silo", 0, 0) == (4.5, 4.5)
