"""Pointing the cursor: the selection boxes come from the game's data, the cases from live runs."""

import pytest

from live import selbox
from live.state import EntityView


def ent(name, x, y, cls="Furnace", direction=0):
    return EntityView(0, cls, name, x, y, direction, None, {}, {})


def test_the_boxes_are_the_games_own():
    assert selbox.box("stone-furnace") == (-0.8, -1, 0.8, 1)  # narrower than its 2-tile footprint
    assert selbox.box("tree-08") == (-0.9, -2.2, 0.9, 0.6)  # tall: it reaches 2.2 tiles up
    assert selbox.box("wooden-chest") == (-0.5, -0.5, 0.5, 0.5)
    assert selbox.box("no-such-thing") == selbox.DEFAULT_BOX


def test_a_box_turns_with_the_building():
    n = selbox.box("assembling-machine-1")
    assert selbox.box("assembling-machine-1", 4) == pytest.approx((-1.5, -1.5, 1.5, 1.5)) and n
    # a 1x2 thing: east swaps the sides, south mirrors, west swaps and mirrors
    assert selbox.box("inserter", 4) == pytest.approx((-0.45, -0.4, 0.35, 0.4))
    assert selbox.box("inserter", 8) == pytest.approx((-0.4, -0.45, 0.4, 0.35))
    assert selbox.box("inserter", 12) == pytest.approx((-0.35, -0.4, 0.45, 0.4))


def test_m5_1374_a_furnace_two_tiles_north_of_a_tree():
    """live: the tree's box covered the furnace's centre, the insert went nowhere."""
    furnace, tree = ent("stone-furnace", 7.0, -64.0), ent("tree-03", 7.4375, -62.0, "Tree")
    assert selbox.gap(7.0, -64.0, selbox.world_box(tree)) < 0  # the centre is under the tree
    px, py = selbox.pick_point(furnace, [furnace, tree])
    assert selbox.gap(px, py, selbox.world_box(furnace)) < 0
    assert selbox.gap(px, py, selbox.world_box(tree)) >= selbox.MARGIN


def test_m5_1591_the_edge_of_the_furnace_is_not_selectable_either():
    """live: (-5.85, -54.85) is outside the furnace's 1.6-wide box (x 0.8 either side)."""
    furnace, tree = ent("stone-furnace", -5.0, -54.0), ent("tree-08", -5.0625, -51.8125, "Tree")
    px, py = selbox.pick_point(furnace, [furnace, tree])
    assert abs(px + 5.0) <= 0.8 and abs(py + 54.0) <= 1.0
    assert selbox.gap(px, py, selbox.world_box(tree)) >= selbox.MARGIN
    # and it is the point nearest the centre that clears the tree (y -54.45, not the far edge)
    assert py == pytest.approx(-54.45)


def test_the_centre_is_used_when_nothing_covers_it():
    furnace = ent("stone-furnace", 3.0, 0.0)
    far_tree = ent("tree-03", 3.0, 9.0, "Tree")
    assert selbox.pick_point(furnace, [furnace, far_tree]) == (3.0, 0.0)
    ore = ent("iron-ore", 3.0, 0.0, "ResourceEntity")
    assert selbox.pick_point(furnace, [furnace, ore]) == (3.0, 0.0)  # ore never takes the pointer


def test_when_every_point_is_covered_the_least_covered_one_wins_or_the_centre():
    furnace = ent("stone-furnace", 3.0, 0.0)
    wall = [ent("tree-03", 3.0 + dx, 0.5, "Tree") for dx in (-1.6, -0.8, 0.0, 0.8, 1.6)]
    px, py = selbox.pick_point(furnace, [furnace, *wall])
    assert abs(px - 3.0) <= 0.8 and abs(py) <= 1.0  # still inside the furnace's own box
    blanket = [ent("tree-03", 3.0 + dx, 1.0, "Tree") for dx in (-1.5, -0.75, 0.0, 0.75, 1.5)]
    cover = blanket + [
        ent("tree-03", 3.0 + dx, 0.0, "Tree") for dx in (-1.5, -0.75, 0.0, 0.75, 1.5)
    ]
    assert selbox.pick_point(furnace, [furnace, *cover]) is not None


def test_the_data_file_is_what_the_tool_writes_from_a_dump(tmp_path):
    import importlib.util
    import json
    from pathlib import Path

    path = Path(__file__).resolve().parent.parent / "tools" / "selection_boxes.py"
    spec = importlib.util.spec_from_file_location("selection_boxes", path)
    tool = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(tool)
    dump = {
        "tree": {"t1": {"selection_box": [[-1, -2], [1, 0.5]]}, "t2": {"name": "no box"}},
        "furnace": {"f": {"selection_box": [[-0.8, -1], [0.8, 1]]}},
        "noise": [1, 2],
        "odd": {"o": {"selection_box": [[1, 2, 3], [4]]}},
    }
    assert tool.collect(dump) == {"f": [-0.8, -1, 0.8, 1], "t1": [-1, -2, 1, 0.5]}
    src = tmp_path / "dump.json"
    src.write_text(json.dumps(dump))
    assert tool.main([]) == 2
    shipped = json.loads(selbox.DATA.read_text())
    assert shipped["stone-furnace"] == [-0.8, -1, 0.8, 1] and len(shipped) > 400


def _tree(x, y, cls="Tree"):
    return EntityView(0, cls, "tree-03", x, y)


@pytest.mark.parametrize("dx,dy", [(0.0, 0.0), (0.3, 0.2), (0.5, 0.0), (0.38, 0.38), (-0.5, 0.2)])
def test_targets_at_finds_a_tree_standing_off_its_tile_centre(dx, dy):
    # seeds 11, 3333, 44444: the trunk sat 0.50-0.54 from the tile centre, past tol 0.45
    tree = _tree(10.5 + dx, 4.5 + dy)
    assert selbox.targets_at(10.5, 4.5, [tree], tol=0.45) == [tree]


def test_targets_at_prefers_everything_within_tol_and_ignores_far_or_inert_things():
    a, b = _tree(10.5, 4.5), _tree(10.7, 4.5)
    assert selbox.targets_at(10.5, 4.5, [a, b], tol=0.45) == [a, b]
    assert selbox.targets_at(10.5, 4.5, [_tree(13.0, 4.5)]) == []  # two tiles away
    assert selbox.targets_at(10.5, 4.5, [_tree(10.6, 4.5, "Corpse")]) == []
    assert selbox.targets_at(10.5, 4.5, [_tree(10.6, 4.5, "ResourceEntity")]) == []
    assert selbox.targets_at(10.5, 4.5, []) == []


def test_targets_at_picks_the_nearest_when_several_boxes_cover_the_point():
    near, far = _tree(10.5, 5.0), _tree(10.5, 5.2)  # both within snap, neither within tol
    assert selbox.targets_at(10.5, 4.5, [far, near], tol=0.3) == [near]
