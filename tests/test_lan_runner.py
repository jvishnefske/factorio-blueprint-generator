"""Pure parts of the LAN runner (the real run is live; see live/LAN.md)."""

from factorio_bot import gamedata
from live import lan, livenav


def test_trees_and_rocks_are_not_buildings_for_the_obstacle_grid():
    size_of = lan.building_size(gamedata.load())
    assert size_of("stone-furnace") == (2, 2)
    assert size_of("wooden-chest") == (1, 1)
    # the game data says (1, 1) for these: not a building, so livenav's class guess applies
    assert size_of("tree-03") is None and size_of("big-rock") is None
    assert size_of("no-such-entity") is None


def test_a_tree_blocks_a_thin_box_not_a_whole_tile():
    size_of = lan.building_size(gamedata.load())

    class Tree:
        name, cls, x, y, direction = "tree-03", "Tree", 9.375, -68.25, None

    box = livenav.collision_box(Tree, size_of)
    assert box[2] - box[0] < 0.5 and box[3] - box[1] < 0.5
    cells = livenav.blocked_from_entities([Tree], lambda e: True, size_of)
    assert cells == {(9, -69)}
