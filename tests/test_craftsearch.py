"""live/craftsearch.py: where a recipe sits among the crafting-search results."""

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from factorio_bot import gamedata, techstate  # noqa: E402
from live import craftsearch as cs  # noqa: E402
from live.mission import Step  # noqa: E402
from live.simworld import SimWorld  # noqa: E402

GD = gamedata.load()


def unlocked(*techs: str) -> set[str]:
    return techstate.TechState(gd=GD, researched=frozenset(techs)).unlocked_recipes


AFTER_M3 = ("automation", "electronics", "logistics", "steam-power", "electric-mining-drill")


def test_inserter_is_the_second_result_of_its_own_search():
    """What the live m5-0556 frame showed: burner inserter, inserter,
    long-handed inserter, one row."""
    tech = unlocked(*AFTER_M3)
    assert cs.layout("inserter", tech) == {
        (0, 0): "burner-inserter",
        (1, 0): "inserter",
        (2, 0): "long-handed-inserter",
    }
    assert cs.result_slot("inserter", tech) == (1, 0)
    assert cs.result_slot("burner-inserter", tech) == (0, 0)
    assert cs.result_slot("long-handed-inserter", tech) == (0, 0)  # the whole name must match


def test_most_searches_find_their_recipe_first():
    tech = unlocked(*AFTER_M3)
    for recipe in ("pipe", "iron-gear-wheel", "stone-furnace", "transport-belt", "lab", "boiler"):
        assert cs.result_slot(recipe, tech) == (0, 0), recipe


def test_a_locked_recipe_is_not_among_the_results():
    assert "long-handed-inserter" not in cs.layout("inserter", unlocked()).values()
    assert cs.result_slot("fast-inserter", unlocked(*AFTER_M3)) is None
    assert cs.result_slot("no-such-recipe", unlocked()) is None


def test_a_new_subgroup_starts_a_new_row():
    tech = unlocked(*AFTER_M3)
    # "pipe" and "small electric pole" share a subgroup; a "e" search spans
    # many subgroups, so rows must advance whenever the subgroup changes.
    shown = cs.layout("e", tech)
    t = cs.table()
    for (col, row), name in shown.items():
        if col > 0:
            left = shown[(col - 1, row)]
            assert t[left]["key"][2] == t[name]["key"][2]
    assert max(c for c, _ in shown) < cs.GRID_COLUMNS


def test_the_simulator_crafts_what_the_clicked_result_is():
    """Without the slot, the sim now does what the game did at m5-0556."""
    world = SimWorld(
        gd=GD,
        inventory={"iron-plate": 10, "iron-gear-wheel": 4, "electronic-circuit": 4},
        researched=set(AFTER_M3),
    )
    world.do_craft(Step(id="c1", kind="craft", params={"item": "inserter", "count": 2}))
    assert world.inventory.get("inserter", 0) == 0
    assert world.inventory.get("burner-inserter", 0) == 2
    world.do_craft(
        Step(id="c2", kind="craft", params={"item": "inserter", "count": 2, "slot": [1, 0]})
    )
    assert world.inventory.get("inserter", 0) == 2


def test_the_picker_lists_only_what_the_machine_crafts():
    """Live m5-1551 (run-20261214-151557, 48:58): an assembler's picker shows
    "inserter"'s three results in the crafting grid's order; a stone furnace
    recipe never shows in an assembler's picker."""
    am1 = GD.machines["assembling-machine-1"].categories
    cat = lambda r: GD.recipes[r].category  # noqa: E731
    shown = cs.picker_unlocked(unlocked(*AFTER_M3), am1, cat)
    assert cs.layout("inserter", shown) == {
        (0, 0): "burner-inserter",
        (1, 0): "inserter",
        (2, 0): "long-handed-inserter",
    }
    assert "iron-plate" not in shown
    assert "iron-plate" in cs.picker_unlocked(
        unlocked(), GD.machines["stone-furnace"].categories, cat
    )


def _assembler(recipe_params: dict) -> str | None:
    world = SimWorld(gd=GD, inventory={"assembling-machine-1": 1}, researched=set(AFTER_M3))
    place = {"entity": "assembling-machine-1", "x": 1.5, "y": 1.5, "direction": 0}
    world.do_place(Step(id="p", kind="place", params=place))
    world.do_set_recipe(
        Step(id="r", kind="set_recipe", params={"x": 1.5, "y": 1.5, **recipe_params})
    )
    return world.entity_at(1.5, 1.5).recipe


def test_the_simulator_sets_what_the_clicked_picker_result_is():
    """Without the slot, the sim now does what the game did at m5-1551."""
    assert _assembler({"recipe": "inserter"}) == "burner-inserter"
    assert _assembler({"recipe": "inserter", "slot": [1, 0]}) == "inserter"
    assert _assembler({"recipe": "iron-gear-wheel"}) == "iron-gear-wheel"


def test_the_search_types_the_name_as_the_game_spells_it():
    """Live m5-1653 (run-20261214-164200, 9:31): the picker showed "Nothing
    found" for "long handed inserter"; the name is "Long-handed inserter"."""
    tech = unlocked(*AFTER_M3)
    assert cs.query("long-handed-inserter") == "long-handed inserter"
    assert cs.query("iron-gear-wheel") == "iron gear wheel"
    assert cs.query("battery-equipment") == "battery equipment"  # unresolved locale
    assert cs.layout("long handed inserter", tech) == {}
    assert cs.layout(cs.query("long-handed-inserter"), tech) == {(0, 0): "long-handed-inserter"}
