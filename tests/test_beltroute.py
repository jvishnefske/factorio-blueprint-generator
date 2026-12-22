"""Unit tests for the belt router (live/beltroute.py).

Most tests run the route through `walk`, which follows the belts the way an
item would: from the start tile, step one tile in the belt's direction, or for
an underground entrance jump to its matching exit. It must reach the goal and
visit every piece exactly once, so a wrong direction anywhere is caught.
"""

import math
import random
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from factorio_bot.blueprint import E, Entity, N, S, W  # noqa: E402
from live.beltroute import RouteError, belt_tiles, route_belt  # noqa: E402

STEP = {N: (0, -1), E: (1, 0), S: (0, 1), W: (-1, 0)}


def tile(p: Entity) -> tuple[int, int]:
    return (math.floor(p.x), math.floor(p.y))


def never(_t):
    return False


def walk(pieces, start, goal, max_gap=4):
    """Follow the route from start; return the list of tiles visited.

    Asserts the route is a single connected chain start..goal covering every
    piece, with every surface belt facing the next piece and every underground
    entrance paired with an exit in the same direction within max_gap.
    """
    by_tile = {}
    for p in pieces:
        assert p.x - math.floor(p.x) == 0.5, f"not centred: {p}"
        assert p.y - math.floor(p.y) == 0.5, f"not centred: {p}"
        assert tile(p) not in by_tile, f"two pieces on {tile(p)}"
        by_tile[tile(p)] = p
    assert start in by_tile, "no piece on start"
    assert goal in by_tile, "no piece on goal"
    cur = start
    seen = [cur]
    while cur != goal:
        p = by_tile[cur]
        dx, dy = STEP[p.direction]
        kind = p.extra.get("type")
        assert kind != "output" or cur == seen[-1], "exit visited without entrance"
        if kind == "input":
            assert p.name == "underground-belt"
            nxt = None
            for k in range(1, max_gap + 2):
                t = (cur[0] + dx * k, cur[1] + dy * k)
                q = by_tile.get(t)
                if q is not None and q.extra.get("type") == "output":
                    assert q.direction == p.direction, "exit faces a different way"
                    assert q.name == "underground-belt"
                    assert k >= 2, "entrance and exit adjacent (no gap)"
                    nxt = t
                    break
            assert nxt is not None, f"underground entrance at {cur} has no exit"
        else:
            nxt = (cur[0] + dx, cur[1] + dy)
            assert nxt in by_tile, f"belt at {cur} faces {nxt}, which has no piece"
            q = by_tile[nxt]
            assert q.extra.get("type") != "input" or q.direction == p.direction, (
                f"underground entrance at {nxt} not entered travelling its direction"
            )
        assert nxt not in seen, f"route loops at {nxt}"
        seen.append(nxt)
        cur = nxt
    assert len(seen) == len(pieces), "route has pieces the walk never reached"
    assert seen[0] == start
    assert seen[-1] == goal
    return seen


def hop_spans(pieces):
    """Tiles skipped by each underground pair (entrance/exit excluded)."""
    spans = []
    for i, p in enumerate(pieces):
        if p.extra.get("type") == "input":
            q = pieces[i + 1]
            assert q.extra.get("type") == "output"
            (x0, y0), (x1, y1) = tile(p), tile(q)
            n = abs(x1 - x0) + abs(y1 - y0)
            dx, dy = (x1 - x0) // n, (y1 - y0) // n
            spans.append({(x0 + dx * k, y0 + dy * k) for k in range(1, n)})
    return spans


def wall(x0: int, width: int, y0: int = -50, y1: int = 50):
    cells = {(x, y) for x in range(x0, x0 + width) for y in range(y0, y1 + 1)}
    return cells.__contains__


# ---------------------------------------------------------------- constants


def test_direction_constants_pinned():
    assert (N, E, S, W) == (0, 4, 8, 12)


# ---------------------------------------------------------------- surface


def test_straight_line_east():
    pieces = route_belt((0, 0), (5, 0), never)
    assert [tile(p) for p in pieces] == [(x, 0) for x in range(6)]
    assert all(p.direction == E for p in pieces)
    assert all(p.name == "transport-belt" and not p.extra for p in pieces)
    assert pieces[0].x == 0.5
    assert pieces[0].y == 0.5
    walk(pieces, (0, 0), (5, 0))


def test_straight_line_north_custom_belt_name():
    pieces = route_belt((2, 3), (2, -1), never, belt="fast-transport-belt")
    assert [tile(p) for p in pieces] == [(2, y) for y in range(3, -2, -1)]
    assert all(p.direction == N for p in pieces)
    assert all(p.name == "fast-transport-belt" for p in pieces)


def test_l_shape_single_turn_corner_faces_new_direction():
    pieces = route_belt((0, 0), (3, 3), never)
    walk(pieces, (0, 0), (3, 3))
    assert len(pieces) == 7  # Manhattan 6 + 1
    dirs = [p.direction for p in pieces]
    # Exactly one turn: the run of first-direction belts then the second.
    turns = sum(1 for a, b in zip(dirs[:-1], dirs[1:], strict=True) if a != b)
    assert turns == 1
    assert set(dirs) == {E, S}
    corner = next(i for i in range(len(dirs) - 1) if dirs[i] != dirs[i + 1])
    # The corner belt (where the path changes direction) faces the new way.
    c = tile(pieces[corner + 1])
    assert c[0] in (0, 3)
    assert c[1] in (0, 3)
    assert pieces[corner + 1].direction == dirs[-1]
    # Goal continues the last step's direction.
    assert pieces[-1].direction == dirs[-2]


def test_end_dir_respected_on_goal():
    pieces = route_belt((0, 0), (4, 0), never, end_dir=S)
    walk(pieces, (0, 0), (4, 0))
    assert [tile(p) for p in pieces] == [(x, 0) for x in range(5)]
    assert [p.direction for p in pieces] == [E, E, E, E, S]


def test_end_dir_none_goal_continues_last_step():
    pieces = route_belt((0, 0), (0, 4), never)
    assert pieces[-1].direction == S


def test_start_equals_goal():
    assert route_belt((7, -2), (7, -2), never) == [Entity("transport-belt", 7.5, -1.5, N)]
    assert route_belt((7, -2), (7, -2), never, end_dir=W) == [
        Entity("transport-belt", 7.5, -1.5, W)
    ]


def test_obstacle_detour_on_surface():
    blocked = {(3, 0), (3, 1), (3, -1)}.__contains__
    pieces = route_belt((0, 0), (6, 0), blocked, underground=None)
    walk(pieces, (0, 0), (6, 0))
    tiles = belt_tiles(pieces)
    assert not any(blocked(t) for t in tiles)
    # A 3-tall block costs a 4-tile detour.
    assert len(pieces) == 7 + 4
    assert all(p.name == "transport-belt" for p in pieces)


def test_end_dir_never_faces_back_into_feeder():
    # Goal must output north; it may not be fed from the north tile (head-on belts).
    pieces = route_belt((0, -3), (0, 0), never, end_dir=N)
    walk(pieces, (0, -3), (0, 0))
    assert pieces[-1].direction == N
    feeder = tile(pieces[-2])
    assert feeder != (0, -1)
    assert STEP[pieces[-2].direction] == (0 - feeder[0], 0 - feeder[1])


def test_turn_penalty_prefers_fewer_turns():
    # Several equal-length routes exist; the one with the fewest turns wins.
    pieces = route_belt(
        (7, 2), (3, 0), {(0, 3)}.__contains__, end_dir=E, underground=None, bounds=(0, 0, 7, 3)
    )
    walk(pieces, (7, 2), (3, 0))
    assert len(pieces) == 7
    dirs = [p.direction for p in pieces[:-1]]
    assert sum(1 for a, b in zip(dirs[:-1], dirs[1:], strict=True) if a != b) == 1
    assert pieces[-1].direction == E


def test_single_tile_obstacle_prefers_surface_over_underground():
    blocked = {(3, 0)}.__contains__
    pieces = route_belt((0, 0), (6, 0), blocked)
    walk(pieces, (0, 0), (6, 0))
    assert all(p.name == "transport-belt" for p in pieces)
    assert len(pieces) == 9


def test_detour_without_underground():
    pieces = route_belt((0, 0), (8, 0), wall(4, 1, -3, 3), underground=None)
    walk(pieces, (0, 0), (8, 0))
    assert (4, 0) not in belt_tiles(pieces)
    assert all(p.name == "transport-belt" for p in pieces)


def test_maze_route_is_valid():
    walls = set()
    walls |= {(2, y) for y in range(-5, 4)}
    walls |= {(5, y) for y in range(-3, 6)}
    walls |= {(8, y) for y in range(-5, 4)}
    pieces = route_belt(
        (0, 0), (10, 0), walls.__contains__, underground=None, bounds=(-1, -5, 11, 5)
    )
    walk(pieces, (0, 0), (10, 0))
    assert not belt_tiles(pieces) & walls
    for t in belt_tiles(pieces):
        assert -1 <= t[0] <= 11
        assert -5 <= t[1] <= 5


# ---------------------------------------------------------------- underground


@pytest.mark.parametrize("width", [1, 2, 3, 4])
def test_wall_crossed_with_underground_pair(width):
    goal = (10, 0)
    blocked = wall(4, width)
    pieces = route_belt((0, 0), goal, blocked, bounds=(0, -3, 10, 3))
    walk(pieces, (0, 0), goal)
    ug = [p for p in pieces if p.name == "underground-belt"]
    assert [tile(p) for p in ug] == [(3, 0), (4 + width, 0)]
    assert [p.extra for p in ug] == [{"type": "input"}, {"type": "output"}]
    assert [p.direction for p in ug] == [E, E]
    tiles = belt_tiles(pieces)
    for x in range(4, 4 + width):
        assert (x, 0) not in tiles
    assert len(pieces) == 11 - width
    assert all(p.name == "transport-belt" and not p.extra for p in pieces if p not in ug)


def test_underground_going_west_and_custom_names():
    pieces = route_belt(
        (9, 2),
        (0, 2),
        wall(4, 2),
        belt="fast-transport-belt",
        underground="fast-underground-belt",
        bounds=(0, 0, 9, 4),
    )
    ug = [p for p in pieces if p.extra]
    assert [tile(p) for p in ug] == [(6, 2), (3, 2)]
    assert [p.extra["type"] for p in ug] == ["input", "output"]
    assert [p.direction for p in ug] == [W, W]
    assert [p.name for p in ug] == ["fast-underground-belt"] * 2
    assert {p.name for p in pieces if not p.extra} == {"fast-transport-belt"}


def test_underground_from_start_tile():
    # The start tile itself may be the entrance.
    pieces = route_belt((0, 0), (5, 0), wall(1, 3), bounds=(0, -2, 5, 2))
    walk(pieces, (0, 0), (5, 0))
    assert pieces[0].extra == {"type": "input"}
    assert pieces[0].direction == E
    assert tile(pieces[1]) == (4, 0)
    assert pieces[1].extra == {"type": "output"}


def test_underground_entrance_entered_straight_then_turn_after_exit():
    # Goal is off the line of the crossing: must turn after the exit, not on entry.
    pieces = route_belt((0, 0), (8, 3), wall(4, 2), bounds=(0, -3, 8, 3))
    walk(pieces, (0, 0), (8, 3))
    ug = [p for p in pieces if p.extra]
    assert len(ug) == 2
    i = pieces.index(ug[0])
    # The belt before the entrance faces the entrance's direction.
    if i > 0:
        assert pieces[i - 1].direction == ug[0].direction


def test_wall_wider_than_max_gap_raises():
    blocked = wall(4, 5)
    with pytest.raises(RouteError, match="no route"):
        route_belt((0, 0), (12, 0), blocked, bounds=(0, -3, 12, 3))


def test_max_gap_parameter_limits_hop():
    blocked = wall(4, 3)
    with pytest.raises(RouteError):
        route_belt((0, 0), (10, 0), blocked, max_gap=2, bounds=(0, -3, 10, 3))
    pieces = route_belt((0, 0), (10, 0), blocked, max_gap=3, bounds=(0, -3, 10, 3))
    walk(pieces, (0, 0), (10, 0), max_gap=3)


def test_wall_without_underground_raises():
    blocked = wall(4, 1)
    with pytest.raises(RouteError):
        route_belt((0, 0), (10, 0), blocked, underground=None, bounds=(0, -3, 10, 3))


def test_goal_may_be_underground_exit():
    pieces = route_belt((0, 0), (3, 0), wall(2, 1), bounds=(0, -3, 6, 3))
    walk(pieces, (0, 0), (3, 0))
    assert [tile(p) for p in pieces] == [(0, 0), (1, 0), (3, 0)]
    assert [p.extra for p in pieces] == [{}, {"type": "input"}, {"type": "output"}]


def test_hop_never_passes_over_goal():
    # Cheapest unconstrained route: hop from the start over the wall *and* the
    # goal, then step back west onto it. That hop is illegal, so the route has
    # to cross the wall on another row and come back up.
    goal = (2, 0)
    pieces = route_belt((0, 0), goal, wall(1, 1), end_dir=W, bounds=(-3, -3, 5, 3))
    walk(pieces, (0, 0), goal)
    assert pieces[-1].direction == W
    spans = hop_spans(pieces)
    assert spans
    for sp in spans:
        assert goal not in sp
        assert (0, 0) not in sp


def test_hop_never_passes_over_goal_even_when_it_is_the_only_route():
    # From start (5, 0) the only way out is west, under the goal (4, 0) and the
    # blocked (3, 0). That hop is forbidden, so there is no route.
    blocked = {(0, 0), (0, 1), (3, 0), (5, 1)}.__contains__
    with pytest.raises(RouteError, match="no route"):
        route_belt((5, 0), (4, 0), blocked, end_dir=E, bounds=(0, 0, 5, 2))


def test_goal_exit_conflicts_with_end_dir_uses_surface_after_exit():
    # Exit can't be the goal if the goal must face elsewhere; it needs room to turn.
    pieces = route_belt((0, 0), (3, 0), wall(2, 1), end_dir=S, bounds=(0, -3, 6, 3))
    walk(pieces, (0, 0), (3, 0))
    assert tile(pieces[-1]) == (3, 0)
    assert pieces[-1].direction == S
    assert pieces[-1].extra == {}
    # The exit at (3, -1) outputs east, so the belt comes round and feeds the
    # goal from the east; it never feeds it head-on from (3, 1).
    assert [(tile(p), p.direction) for p in pieces] == [
        ((0, 0), N),
        ((0, -1), E),
        ((1, -1), E),
        ((3, -1), E),
        ((4, -1), S),
        ((4, 0), W),
        ((3, 0), S),
    ]
    assert [p.extra.get("type") for p in pieces] == [
        None,
        None,
        "input",
        "output",
        None,
        None,
        None,
    ]


def test_fuzz_random_obstacles():
    rng = random.Random(1234)
    routed = failed = hops = 0
    for _ in range(300):
        cells = {(rng.randrange(0, 14), rng.randrange(0, 10)) for _ in range(rng.randrange(0, 60))}
        free = [(x, y) for x in range(14) for y in range(10) if (x, y) not in cells]
        start, goal = rng.choice(free), rng.choice(free)
        end_dir = rng.choice([None, N, E, S, W])
        kw = {"end_dir": end_dir, "bounds": (0, 0, 13, 9)}
        try:
            pieces = route_belt(start, goal, cells.__contains__, **kw)
        except RouteError:
            failed += 1
            continue
        assert pieces == route_belt(start, goal, cells.__contains__, **kw)
        routed += 1
        walk(pieces, start, goal)
        tiles = belt_tiles(pieces)
        assert not tiles & cells
        assert all(0 <= x <= 13 and 0 <= y <= 9 for x, y in tiles)
        for sp in hop_spans(pieces):
            hops += 1
            assert start not in sp
            assert goal not in sp
        if end_dir is not None:
            assert pieces[-1].direction == end_dir
    # The fuzz must actually exercise routes, failures and undergrounds.
    assert routed > 200
    assert failed > 0
    assert hops > 20


# ---------------------------------------------------------------- errors


def test_blocked_start_raises():
    with pytest.raises(RouteError, match="start"):
        route_belt((0, 0), (5, 0), {(0, 0)}.__contains__)


def test_blocked_goal_raises():
    with pytest.raises(RouteError, match="goal"):
        route_belt((0, 0), (5, 0), {(5, 0)}.__contains__)


def test_start_outside_bounds_raises():
    with pytest.raises(RouteError):
        route_belt((0, 0), (5, 0), never, bounds=(1, -1, 6, 1))


def test_bounds_respected_default_padding():
    # Default bounds pad the start/goal bbox by exactly 30: a 6-wide wall spanning
    # y -30..30 fills them, so there is no detour (and too wide to tunnel).
    blocked = wall(5, 6, -30, 30)
    with pytest.raises(RouteError):
        route_belt((0, 0), (12, 0), blocked)
    # One tile shorter at each end and the default bounds reach round it.
    pieces = route_belt((0, 0), (12, 0), wall(5, 6, -29, 29))
    walk(pieces, (0, 0), (12, 0))
    assert {-30, 30} & {y for _, y in belt_tiles(pieces)}
    # With bounds wide enough the detour is found.
    pieces = route_belt((0, 0), (12, 0), blocked, bounds=(-1, -40, 13, 40))
    walk(pieces, (0, 0), (12, 0))


def test_error_message_names_tiles():
    blocked = wall(4, 5)
    with pytest.raises(RouteError) as ei:
        route_belt((0, 0), (12, 0), blocked, bounds=(0, -3, 12, 3))
    assert "(0, 0)" in str(ei.value)
    assert "(12, 0)" in str(ei.value)


# ---------------------------------------------------------------- determinism


def test_deterministic():
    walls = {(3, y) for y in range(-2, 3)} | {(6, 1), (6, 2), (7, -1)}
    a = route_belt((0, 0), (9, 4), walls.__contains__)
    b = route_belt((0, 0), (9, 4), walls.__contains__)
    assert a == b
    walk(a, (0, 0), (9, 4))
    # Diagonal in open space: same answer every time, minimal length.
    c = [route_belt((0, 0), (5, 5), never) for _ in range(3)]
    assert c[0] == c[1] == c[2]
    assert len(c[0]) == 11


def test_belt_tiles():
    pieces = [Entity("transport-belt", 1.5, 2.5, E), Entity("transport-belt", -0.5, -3.5, N)]
    assert belt_tiles(pieces) == {(1, 2), (-1, -4)}
    assert belt_tiles([]) == set()


# ---------------------------------------------------------------- start_dir


def _collector_case():
    """The model-map m5-6333 shape: a drill collector belt at (0, -1) runs
    south into the start (0, 0); the goal lies north, past the collector."""
    built = {(0, -1), (-1, -1), (-2, -1), (1, -1)}  # collector + its neighbours
    return built.__contains__, (0, 0), (0, -6)


def test_without_start_dir_the_route_may_hop_back_over_its_feeder():
    """The old behaviour, kept as the default: an entrance on the start facing
    north, which the collector belt (moving south) would feed from its front."""
    blocked, start, goal = _collector_case()
    pieces = route_belt(start, goal, blocked, bounds=(-4, -8, 4, 2))
    assert pieces[0].extra == {"type": "input"}
    assert pieces[0].direction == N


def test_start_dir_never_doubles_back_against_the_feeding_flow():
    blocked, start, goal = _collector_case()
    pieces = route_belt(start, goal, blocked, start_dir=S, bounds=(-4, -8, 4, 2))
    walk(pieces, start, goal)
    assert pieces[0].direction != N, "leaves the start against the flow arriving from the north"


def test_start_dir_allows_a_straight_hop_from_the_start():
    pieces = route_belt((0, 0), (5, 0), wall(1, 3), start_dir=E, bounds=(0, -2, 5, 2))
    walk(pieces, (0, 0), (5, 0))
    assert pieces[0].extra == {"type": "input"}
    assert pieces[0].direction == E


def test_start_dir_allows_a_side_loaded_hop_from_the_start():
    # Arriving travelling south, an entrance facing east is side-loaded (one
    # lane), which the game accepts: the hop over the wall is kept.
    pieces = route_belt((0, 0), (5, 0), wall(1, 3), start_dir=S, bounds=(0, -2, 5, 2))
    walk(pieces, (0, 0), (5, 0))
    assert pieces[0].extra == {"type": "input"}
    assert pieces[0].direction == E


def test_start_dir_forbids_a_hop_back_from_the_start():
    # Only a hop west would cross the wall at once; arriving travelling east,
    # an entrance facing west would be fed from its front, so the route
    # takes the surface way round instead.
    blocked = wall(-3, 3, y0=-1, y1=1)
    plain = route_belt((0, 0), (-5, 0), blocked, bounds=(-5, -4, 0, 4))
    assert plain[0].extra == {"type": "input"} and plain[0].direction == W
    pieces = route_belt((0, 0), (-5, 0), blocked, start_dir=E, bounds=(-5, -4, 0, 4))
    walk(pieces, (0, 0), (-5, 0))
    assert pieces[0].direction != W


def test_start_dir_must_be_a_cardinal_direction():
    with pytest.raises(RouteError, match="start_dir"):
        route_belt((0, 0), (3, 0), never, start_dir=2)
