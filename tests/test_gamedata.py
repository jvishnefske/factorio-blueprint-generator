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
