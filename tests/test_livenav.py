"""Unit tests for live/livenav.py: the obstacle grid read from live memory."""

import math
import sys
from dataclasses import dataclass
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from live import livenav  # noqa: E402


@dataclass
class Ent:
    name: str
    cls: str
    x: float
    y: float
    ptr: int = 0


def test_box_cells_of_a_two_by_two_on_a_corner():
    assert livenav.box_cells(10.0, 5.0, 1.0, 1.0) == {(9, 4), (10, 4), (9, 5), (10, 5)}


def test_box_cells_of_a_thin_tree_is_its_own_cell():
    assert livenav.box_cells(3.4, -2.7, 0.2, 0.2) == {(3, -3)}


def test_box_cells_touching_an_edge_does_not_claim_the_neighbour():
    # a 1x1 centered on a tile center ends exactly on the tile's edges
    assert livenav.box_cells(0.5, 0.5, 0.5, 0.5) == {(0, 0)}


def test_half_extent_prefers_game_data_and_falls_back_by_class():
    sizes = {"stone-furnace": (2, 2), "boiler": (3, 2)}
    assert livenav.half_extent("boiler", "Boiler", sizes.__getitem__) == (1.5, 1.0)
    assert livenav.half_extent("tree-04", "Tree", sizes.__getitem__) == (0.2, 0.2)
    assert livenav.half_extent("big-rock", "SimpleEntity", sizes.__getitem__) == (1.0, 1.0)
    assert livenav.half_extent("mystery", "Unknown", None) == (0.5, 0.5)


def test_blocked_from_entities_uses_the_collision_test_and_skips_the_character():
    ents = [
        Ent("character", "Character", 0.5, 0.5),
        Ent("iron-ore", "ResourceEntity", 2.5, 0.5),
        Ent("tree-01", "Tree", 4.5, 0.5),
        Ent("stone-furnace", "Furnace", 8.0, 2.0),
    ]
    blocked = livenav.blocked_from_entities(
        ents,
        collides=lambda e: e.cls != "ResourceEntity",
        size_of={"stone-furnace": (2, 2)}.__getitem__,
    )
    assert blocked == {(4, 0), (7, 1), (8, 1), (7, 2), (8, 2)}


def test_a_building_turned_a_quarter_blocks_its_turned_footprint():
    """A steam engine lying east-west is 5 wide and 3 tall. The game data lists
    it 3x5, and the grid used to block the wrong cross of cells."""

    @dataclass
    class Turned(Ent):
        direction: int | None = None

    sizes = {"steam-engine": (3, 5)}.__getitem__
    lying = Turned("steam-engine", "Generator", -29.5, -27.5, ptr=1, direction=4)
    cells = livenav.blocked_from_entities([lying], lambda e: True, sizes)
    assert cells == {(x, y) for x in range(-32, -27) for y in range(-29, -26)}
    upright = Turned("steam-engine", "Generator", -29.5, -27.5, ptr=1, direction=0)
    cells = livenav.blocked_from_entities([upright], lambda e: True, sizes)
    assert cells == {(x, y) for x in range(-31, -28) for y in range(-30, -25)}


def test_crash_site_wreckage_blocks_its_real_off_centre_box():
    """Live, 2026-12-12: a walk slid along this wreck for five minutes. The
    one-tile guess left (-14, -4) and the row y=-3 open; the game's box
    ({-1.1, -0.6}, {1.0, 1.0}) covers them."""
    wreck = Ent("crash-site-spaceship-wreck-medium-2", "ContainerEntity", -14.96, -3.57, ptr=1)
    cells = livenav.blocked_from_entities([wreck], lambda e: True)
    assert cells == {(x, y) for x in range(-17, -13) for y in range(-5, -2)}


def test_blocked_from_tiles_offsets_by_the_window_origin():
    rows = [[False, True], [True, False]]
    assert livenav.blocked_from_tiles(rows, -5, 10) == {(-4, 10), (-5, 11)}


def test_nearest_free_returns_the_point_itself_when_clear():
    assert livenav.nearest_free((1.2, 1.7), set()) == (1.2, 1.7)


def test_nearest_free_finds_the_closest_gap_or_nothing():
    wall = {(x, y) for x in range(-2, 3) for y in range(-2, 3)}
    spot = livenav.nearest_free((0.5, 0.5), wall, radius=3)
    assert spot in {(3.3, 0.5), (-2.3, 0.5), (0.5, 3.3), (0.5, -2.3)}
    assert livenav.nearest_free((0.5, 0.5), wall, radius=2) is None


def test_nearest_free_measures_from_the_point_not_the_cell_index():
    """The live case: target (18.83, -41.05) in a tree's cell. The cell to the
    west is 1.5 tiles away at its center; the one to the south is 0.4 away."""
    blocked = {(18, -42)}
    spot = livenav.nearest_free((18.83, -41.05), blocked)
    assert spot == (18.7, -40.7)
    assert ((spot[0] - 18.83) ** 2 + (spot[1] + 41.05) ** 2) ** 0.5 < 0.5


def test_clamp_into_keeps_a_margin_from_the_cell_edges():
    assert livenav.clamp_into((5.0, 5.0), (7, 3)) == (7.3, 3.7)
    assert livenav.clamp_into((7.5, 3.5), (7, 3)) == (7.5, 3.5)


def test_walk_window_covers_both_ends_with_padding():
    assert livenav.walk_window((0.5, 0.5), (10.2, -3.9), 2) == (-2, -6, 15, 9)


# -- LiveNav against fakes ------------------------------------------------------


class FakeWM:
    def __init__(self, water=(), masks=None):
        self.water = set(water)
        self.masks = masks or {}

    def entity_mask(self, ptr):
        if ptr == 0xDEAD:
            raise OSError("stale")
        return self.masks.get(ptr, 0)

    def blocked_window(self, mask, x0, y0, w, h):
        return [[(x0 + i, y0 + j) in self.water for i in range(w)] for j in range(h)]


class FakeState:
    controller = 0x1000

    def __init__(self, entities, wm):
        self.entities = entities
        self.wm = wm

    def _read_u64(self, addr):
        return 0xC0FFEE

    def entities_near(self, x, y, radius, contents=False):
        return list(self.entities)


class FakePose:
    def __init__(self, xy):
        self.xy = xy

    def read(self):
        return self.xy


class FakeMover:
    """Teleports to the goal unless told to fall short a number of times."""

    def __init__(self, start, short=0):
        self.pose = FakePose(start)
        self.blocked = set()
        self.calls = []
        self.short = short

    def goto(self, x, y, tol=0.12):
        self.calls.append((x, y, tol, set(self.blocked)))
        if self.short > 0:
            self.short -= 1
            self.pose.xy = (self.pose.xy[0] + 1.0, self.pose.xy[1])
        else:
            self.pose.xy = (x, y)
        return "report"


def make_nav(entities=(), water=(), start=(0.5, 0.5), short=0, size_of=None):
    masks = {0xC0FFEE: 0xA002, 1: 0x103413, 2: 0x20}
    state = FakeState(list(entities), FakeWM(water, masks))
    mover = FakeMover(start, short=short)
    logs = []
    nav = livenav.LiveNav(mover, state, pad=3, size_of=size_of, log=logs.append)
    return nav, mover, logs


def test_grid_merges_water_and_colliding_entities_only():
    nav, _, _ = make_nav(
        entities=[
            Ent("tree-01", "Tree", 4.5, 0.5, ptr=1),
            Ent("iron-ore", "ResourceEntity", 5.5, 0.5, ptr=2),
            Ent("gone", "Tree", 6.5, 0.5, ptr=0xDEAD),
        ],
        water={(2, 2)},
    )
    assert nav.grid((0.5, 0.5), (8.5, 0.5)) == {(2, 2), (4, 0)}


def test_goto_hands_the_mover_the_live_grid():
    nav, mover, _ = make_nav(entities=[Ent("tree-01", "Tree", 4.5, 0.5, ptr=1)])
    assert nav.goto(8.5, 0.5, tol=1.0) == "report"
    assert mover.calls[0][3] == {(4, 0)}
    assert mover.pose.read() == (8.5, 0.5)


def test_goto_does_nothing_when_already_there():
    nav, mover, _ = make_nav(start=(8.0, 0.5))
    assert nav.goto(8.5, 0.5, tol=1.0) is None
    assert mover.calls == []


def test_goto_aims_at_the_nearest_free_cell_when_the_target_is_blocked():
    nav, mover, logs = make_nav(entities=[Ent("tree-01", "Tree", 8.5, 0.5, ptr=1)])
    nav.goto(8.5, 0.5, tol=1.5)
    gx, gy = mover.calls[0][0], mover.calls[0][1]
    assert (gx, gy) != (8.5, 0.5)
    assert (math.floor(gx), math.floor(gy)) != (8, 0)  # not the tree's cell
    assert math.hypot(gx - 8.5, gy - 0.5) < 1.0  # but right next to it
    assert any("is blocked" in line for line in logs)


def test_goto_asks_for_less_slack_at_an_aim_point_that_is_off_target():
    """m5-0848 live: the target (tol 1.5) was blocked, the aim 1.37 away, the walker stopped
    0.2 short of the aim: 1.58 from the target, a failed step. The aim's tolerance now leaves
    room for the distance between aim and target."""
    nav, mover, _ = make_nav(entities=[Ent("tree-01", "Tree", 8.5, 0.5, ptr=1)])
    nav.goto(8.5, 0.5, tol=1.5)
    gx, gy, aim_tol = mover.calls[0][:3]
    assert math.hypot(gx - 8.5, gy - 0.5) + aim_tol <= 1.5 + 1e-9
    assert 0.1 <= aim_tol <= 0.5
    clear, mover2, _ = make_nav()
    clear.goto(8.5, 0.5, tol=1.5)
    assert mover2.calls[0][2] == 0.5  # an unblocked target keeps the old tolerance


def test_goto_refuses_a_timed_walk_on_a_dead_tick_sensor():
    nav, mover, _ = make_nav()
    nav.precheck = lambda: False
    with pytest.raises(RuntimeError, match="tick sensor"):
        nav.goto(8.5, 0.5)
    assert mover.calls == []
    checked = []
    nav.precheck = lambda: checked.append(1) or True
    nav.goto(8.5, 0.5)
    assert checked == [1]


def test_goto_retries_with_a_fresh_grid_when_the_walk_falls_short():
    nav, mover, logs = make_nav(short=2)
    nav.goto(8.5, 0.5, tol=1.0, attempts=3)
    assert len(mover.calls) == 3
    assert mover.pose.read() == (8.5, 0.5)
    assert sum("attempt" in line for line in logs) == 2


def test_goto_frees_the_cell_the_character_stands_in():
    """An obstacle's box can clip the character's own cell; A* needs it free."""
    nav, mover, _ = make_nav(entities=[Ent("tree-01", "Tree", 0.6, 0.6, ptr=1)])
    nav.goto(8.5, 0.5)
    assert (0, 0) not in mover.calls[0][3]


def test_nearest_free_skips_unreachable_enclosed_pocket():
    """Seed 555555 m1-0011: a 2-cell tree pocket 1.21 tiles from target was chosen over
    a reachable open cell 1.39 away, causing A* to return None and walk straight into trees."""
    # Goal at (10.5, 10.5) blocked; (10, 11) is free but completely boxed in by trees;
    # (10, 8) is free and reachable from (0, 0).
    blocked = {
        (10, 10),
        (10, 9),
        (9, 10),
        (11, 10),
        (9, 11),
        (11, 11),
        (9, 12),
        (10, 12),
        (11, 12),
    }
    # Without reachability check, the enclosed pocket (10, 11) is geometrically closer:
    blind = livenav.nearest_free((10.5, 10.5), blocked)
    assert blind is not None
    assert (math.floor(blind[0]), math.floor(blind[1])) == (10, 11)
    # With reachable_from=(0, 0), the enclosed pocket is skipped in favour of a reachable cell:
    reach = livenav.nearest_free((10.5, 10.5), blocked, reachable_from=(0, 0))
    assert reach is not None
    assert (math.floor(reach[0]), math.floor(reach[1])) != (10, 11)


def test_nearest_free_falls_back_when_no_candidate_is_reachable():
    # Start (0, 0) completely boxed in; nearest_free still returns the closest free cell.
    blocked = {(10, 10), (1, 0), (-1, 0), (0, 1), (0, -1)}
    spot = livenav.nearest_free((10.5, 10.5), blocked, reachable_from=(0, 0))
    assert spot is not None
    assert math.hypot(spot[0] - 10.5, spot[1] - 10.5) < 1.5


def test_goto_does_not_aim_at_a_belt_when_the_target_is_blocked():
    """Live m5-0890-walk (run-20261214-122215): the stand spot (78.91, -20.31)
    read blocked, and the nearest free point, (78.70, -19.70), was on the
    west-running coal belt at y -19.5. The belt carried the character off it
    (shortfalls at x 76.3, 72.4, 69.2) and the walk failed 3 x 4 times. A belt
    is walked across, but never chosen to stop on."""
    row = [
        Ent("transport-belt", "TransportBelt", x + 0.5, -19.5, ptr=100 + x) for x in range(70, 90)
    ]
    tree = Ent("tree-01", "Tree", 78.9, -20.3, ptr=1)
    nav, mover, logs = make_nav(entities=[tree, *row], start=(84.5, -23.5))
    nav.goto(78.91, -20.31, tol=1.0)
    gx, gy, _tol, grid = mover.calls[0]
    assert (math.floor(gx), math.floor(gy)) != (78, -21)  # not the tree's cell
    assert math.floor(gy) != -20  # not the belt row
    assert math.hypot(gx - 78.91, gy + 20.31) < 1.1  # the cell south of the tree
    assert not {(x, -20) for x in range(70, 90)} & grid  # belts stay walkable
    assert any("is blocked" in line for line in logs)
    assert livenav.belt_cells(row) == {(x, -20) for x in range(70, 90)}


#: Live run-20270101-190121, m5-0895-walk: the trees round the stand point
#: (107.6, -15.64) as the oracle map has them, and the coal belt just laid.
M5_0895_TREES = [
    (107.3125, -15.375),
    (107.1875, -17.1875),
    (109.3125, -14.6875),
    (104.875, -15.0625),
]
M5_0895_TARGET = (107.6, -15.64)


def m5_0895_entities():
    trees = [Ent("tree-03", "Tree", x, y, ptr=1) for x, y in M5_0895_TREES]
    belts = [
        Ent("transport-belt", "TransportBelt", x + 0.5, -16.5, ptr=100 + x) for x in range(108, 115)
    ]
    return trees + belts


def test_a_stand_point_inside_a_tree_is_approached_within_the_steps_tolerance():
    """The compiler does not count trees when it picks where to stand, so the
    point for clearing the tree at (107.19, -17.19) lay inside the box of the
    one at (107.31, -15.38). With footprints for buildings only, that trunk
    blocks its own cell and the walk aims at the cell beside it."""
    from factorio_bot import gamedata
    from live.netpower import building_size

    nav, mover, logs = make_nav(
        entities=m5_0895_entities(),
        start=(110.32, -12.11),
        size_of=building_size(gamedata.load()),
    )
    tx, ty = M5_0895_TARGET
    nav.goto(tx, ty, tol=1.0)
    gx, gy, aim_tol, _grid = mover.calls[0]
    gap = math.hypot(gx - tx, gy - ty)
    assert gap + aim_tol <= 1.0 + 1e-9  # stopping anywhere in the aim circle verifies
    assert (math.floor(gx), math.floor(gy)) != (107, -16)  # not the tree's cell
    assert math.floor(gy) != -17  # not the belt row
    assert len(mover.calls) == 1
    assert any("is blocked" in line for line in logs)


def test_whole_tile_trees_put_the_nearest_free_cell_out_of_tolerance():
    """What the GUI rig did until then: the game data's (1, 1) for a tree made
    the three trunks close every cell round the point, and all twelve attempts
    ended at (108.3, -17.2), 1.7-1.9 tiles away."""
    from factorio_bot import gamedata

    nav, mover, _logs = make_nav(
        entities=m5_0895_entities(),
        start=(110.32, -12.11),
        size_of=gamedata.load().entity_size,
    )
    tx, ty = M5_0895_TARGET
    nav.goto(tx, ty, tol=1.0)
    gx, gy, _aim_tol, _grid = mover.calls[0]
    assert (gx, gy) == pytest.approx((108.3, -17.3))
    assert math.hypot(gx - tx, gy - ty) > 1.0
