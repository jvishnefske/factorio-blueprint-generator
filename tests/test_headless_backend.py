"""Unit tests for the headless backend (live/headless_backend.py), without a game.

The backend talks to the game through a console with ``query(lua) -> dict``,
``run_ticks(n) -> int`` and a ``tick``. These tests give it a scripted console
that answers by what the Lua *does* (recognised by a fragment of it), so what
is checked here is the Python half: how a step's parameters become a console
conversation, how the replies become the result string and the WorldView, the
walking route, reach and relocation logic, and the engine wiring. That the Lua
itself is right is what tests/test_headless_game.py proves against the real
server (marked ``game``).
"""

import json
import re
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from live import headless_backend as hb  # noqa: E402
from live import mission as m  # noqa: E402
from live.engine import BackendError  # noqa: E402

POSE = "R.x = c.position.x R.y = c.position.y"


class Console:
    """A console that answers queries by fragment, first rule wins."""

    def __init__(self):
        self.tick = 0
        self.rules: list[tuple[str, object]] = []
        self.queries: list[str] = []
        self.ticks: list[int] = []
        self.stopped = False
        self.pose = (0.0, 0.0)

    def when(self, needle: str, reply, first: bool = True) -> None:
        self.rules.insert(0, (needle, reply)) if first else self.rules.append((needle, reply))

    def query(self, lua: str) -> dict:
        flat = " ".join(line.strip() for line in lua.splitlines())
        self.queries.append(flat)
        for needle, reply in self.rules:
            if needle in flat:
                return dict(reply(flat)) if callable(reply) else dict(reply)
        if flat.endswith(POSE) or POSE in flat:
            return {"x": self.pose[0], "y": self.pose[1]}
        raise AssertionError(f"no rule for query: {flat[:200]}")

    def run_ticks(self, n: int) -> int:
        self.ticks.append(n)
        self.tick += n
        return n

    def stop(self) -> None:
        self.stopped = True

    def last(self, needle: str) -> str:
        return [q for q in self.queries if needle in q][-1]


@pytest.fixture
def con() -> Console:
    console = Console()
    # hand-craft trigger bookkeeping (see test_a_hand_craft_grants_its_trigger_technology)
    console.when("storage.handcrafted", {"granted": {}}, first=False)
    return console


@pytest.fixture
def backend(con) -> hb.HeadlessBackend:
    return hb.HeadlessBackend(con, log=lambda *_: None)


def step(kind: str, **params) -> m.Step:
    return m.Step(id=f"t-{kind}", kind=kind, params=params, expect=[m.has_item("x", 1)])


# -- Lua literals ----------------------------------------------------------


def test_lua_literal_covers_the_json_types():
    assert hb.lua_literal(None) == "nil"
    assert hb.lua_literal(True) == "true" and hb.lua_literal(False) == "false"
    assert hb.lua_literal(3) == "3" and hb.lua_literal(0.5) == "0.5"
    assert hb.lua_literal('a"b\\c\nd') == '"a\\"b\\\\c\\nd"'
    assert hb.lua_literal([1, [2.5, "x"]]) == '{1, {2.5, "x"}}'
    assert hb.lua_literal({"k": 1}) == '{["k"] = 1}'
    with pytest.raises(TypeError):
        hb.lua_literal(object())


def test_every_console_snippet_is_one_comment_free_line():
    # a Lua comment would swallow the rest of the collapsed `/c` line
    for lua in (hb.SETUP_LUA, hb.TICK_HANDLER_LUA, hb.OBSERVE_LUA):
        assert "--" not in lua
    # and the observe dump reuses the oracle's own snippets, not copies of them
    from live import oracle

    assert oracle._BUILT_LUA in hb.OBSERVE_LUA
    assert oracle._PROGRESS_FIELDS_LUA in hb.OBSERVE_LUA


# -- observation -----------------------------------------------------------


RAW_WORLD = {
    "tick": 600,
    "x": 1.5,
    "y": -2.0,
    "inventory": {"iron-plate": 8, "wood": 0},
    "natural": [{"name": "tree-07", "x": 3.0, "y": 4.0}],
    "built": [
        {
            "name": "stone-furnace",
            "x": 9.0,
            "y": 5.0,
            "direction": 0,
            "recipe": "iron-plate",
            "contents": {"iron-ore": 3},
            "fuel": {"coal": 2},
            "status_name": "working",
        },
        {"name": "wooden-chest", "x": 1.5, "y": 1.5, "contents": {}, "fuel": None},
    ],
    "ghosts": [{"name": "assembling-machine-1", "x": 7.0, "y": 7.0, "direction": 4}],
    "researched": ["automation"],
    "current": "logistics",
    "queue": ["logistics", "stone-wall"],
    "production": {"iron-plate": 12},
    "rockets_launched": 1,
}


def test_parse_world_maps_every_field():
    view = hb.parse_world(RAW_WORLD)
    assert (view.x, view.y, view.tick) == (1.5, -2.0, 600)
    assert view.inventory == {"iron-plate": 8}  # zero counts are not inventory
    by_name = {e.name: e for e in view.entities}
    tree, furnace, chest = by_name["tree-07"], by_name["stone-furnace"], by_name["wooden-chest"]
    assert tree.status == "natural" and tree.contents is None
    assert furnace.recipe == "iron-plate" and furnace.contents == {"iron-ore": 3}
    assert furnace.fuel == {"coal": 2} and furnace.status == "working"
    assert chest.contents == {} and chest.fuel == {}
    ghost = by_name["assembling-machine-1-ghost"]
    assert ghost.status == "ghost" and ghost.direction == 4
    assert view.researched == frozenset({"automation"})
    assert view.researching == "logistics"
    assert view.research_queue == ("logistics", "stone-wall")
    assert view.production == {"iron-plate": 12.0} and view.rockets_launched == 1


def test_parse_world_normalises_empty_lua_tables():
    """table_to_json writes {} for an empty list, and nothing for nil."""
    view = hb.parse_world(
        {"tick": 1, "x": 0, "y": 0, "inventory": {}, "built": {}, "researched": {}, "queue": {}}
    )
    assert view.entities == [] and view.researched == frozenset()
    assert view.researching is None and view.research_queue == ()
    assert view.rockets_launched == 0 and view.production == {}


def test_observe_is_one_console_query(con, backend):
    con.when("R.built = built", RAW_WORLD)
    view = backend.observe()
    assert view.tick == 600 and len(con.queries) == 1
    assert "radius = 24.0" in con.queries[0]  # the natural-entity radius was filled in
    assert "__NATURAL_RADIUS__" not in con.queries[0]


# -- time, wiring ----------------------------------------------------------


def test_game_clock_runs_in_ticks(con, backend):
    con.tick = 120
    backend.start_tick = 60
    assert backend.time == 1.0
    backend.advance(2.0)
    assert con.ticks == [120] and backend.time == 3.0
    backend.advance(0.001)  # never zero ticks: a wait must always move the game
    assert con.ticks[-1] == 1
    backend.settle(step("walk", x=0, y=0))
    assert con.ticks[-1] == round(hb.SETTLE_SECONDS * 60)
    backend.settle(step("walk", x=0, y=0, settle=1.0))
    assert con.ticks[-1] == 60


def test_new_game_installs_the_start_and_the_tick_handler(con, backend):
    con.tick = 35
    con.when("get_created_items", {"x": 0.0, "y": 0.0, "kit": {"wood": 1}})
    con.when("script.on_event", {"installed": True})
    info = backend.new_game()
    assert info["kit"] == {"wood": 1}
    # a fresh game is run on to the fixed start tick first, whatever the boot left
    assert con.ticks == [hb.START_TICK - 35]
    assert backend.start_tick == hb.START_TICK
    assert "freeplay" in con.queries[0] and "on_tick" in con.queries[1]


def test_a_game_booted_past_the_start_tick_says_so(con):
    said = []
    late = hb.HeadlessBackend(con, log=said.append)
    con.tick = hb.START_TICK + 5
    con.when("get_created_items", {"x": 0.0, "y": 0.0, "kit": {}})
    con.when("script.on_event", {"installed": True})
    late.new_game()
    assert con.ticks == [] and late.start_tick == hb.START_TICK + 5
    assert "not tick-identical" in said[0]


def test_close_stops_the_console(con, backend):
    with backend:
        pass
    assert con.stopped
    hb.HeadlessBackend(object(), log=print).close()  # a console without stop() is fine


def test_the_engine_is_wired_to_the_game_clock_and_runs_waits(con, backend):
    """A wait step polls through backend.advance, so the game runs while it waits."""
    seen = {"polls": 0}

    def view(_):
        seen["polls"] += 1
        plates = 8 if seen["polls"] > 3 else 0
        return {
            **RAW_WORLD,
            "built": [
                {"name": "stone-furnace", "x": 9, "y": 5, "contents": {"iron-plate": plates}}
            ],
        }

    con.when("R.built = built", view)
    wait = m.Step(
        id="w",
        kind="wait",
        params={},
        expect=[m.entity_contains(9, 5, "iron-plate", 8)],
        timeout=30,
        retries=0,
    )
    report = backend.engine(log=lambda *_: None).run(m.Mission(name="t", steps=[wait]))
    assert report.ok and sum(con.ticks) >= 60  # it slept at least one game second


def test_the_engine_reports_a_kind_the_backend_lacks(con, backend):
    class Bare:
        def observe(self):
            return hb.parse_world(RAW_WORLD)

    engine = hb.Engine(Bare(), log=lambda *_: None)
    res = engine.run_step(step("fly"))
    assert res.status == "failed" and "cannot perform" in res.detail


# -- craft -----------------------------------------------------------------


def test_a_hand_craft_grants_its_trigger_technology(con, backend):
    """automation-science-pack is granted by crafting a lab; a character with no
    player does not count, so the backend grants it (and records that it did)."""
    con.when("begin_crafting", {"before": 0, "queued": 1, "size": 1})
    con.when("R.now", {"now": 1, "left": 0})
    con.when("storage.handcrafted", {"granted": ["automation-science-pack"]})
    out = backend.do_craft(m.Step(id="c-lab", kind="craft", params={"item": "lab", "count": 1}))
    assert out.endswith("; trigger research automation-science-pack")
    assert backend.triggers == [("c-lab", "automation-science-pack")]
    lua = con.last("storage.handcrafted")
    assert '["lab"] or 0) + 1' in lua and 'it == "lab"' in lua
    assert backend.state()["triggers"] == [["c-lab", "automation-science-pack"]]


def test_craft_counts_crafts_not_items_and_waits_for_the_queue(con, backend):
    con.when("begin_crafting", {"before": 0, "queued": 2, "size": 2})
    con.when("R.now", {"now": 4, "left": 0})
    out = backend.do_craft(step("craft", item="copper-cable", count=3))
    # one craft of copper-cable makes two cables: three cables need two crafts
    assert "count = 2" in con.last("begin_crafting")
    assert out.startswith("crafted 4x copper-cable (2 crafts")
    assert con.ticks == [60 * 60]  # the step's own timeout (60 s here) bounds the wait


def test_craft_that_cannot_be_queued_says_so_and_runs_nothing(con, backend):
    con.when("begin_crafting", {"before": 0, "queued": 0, "size": 0})
    out = backend.do_craft(step("craft", item="iron-gear-wheel", count=1))
    assert "could not be queued" in out and con.ticks == []


def test_craft_reports_a_queue_that_did_not_drain(con, backend):
    con.when("begin_crafting", {"before": 0, "queued": 1, "size": 1})
    con.when("R.now", {"now": 0, "left": 3})
    assert "3 still queued" in backend.do_craft(step("craft", item="pipe", count=1))


def test_craft_uses_an_explicit_recipe(con, backend):
    con.when("begin_crafting", {"before": 0, "queued": 1})
    con.when("R.now", {"now": 1, "left": 0})
    backend.do_craft(step("craft", item="firearm-magazine", count=1, recipe="firearm-magazine"))
    assert 'recipe = "firearm-magazine"' in con.last("begin_crafting")


# -- reach and walking -----------------------------------------------------


def walking_console(con: Console, arrive=True, state="done", boxes=(), tiles=()):
    """Answer walks: obstacles from `boxes`/`tiles`; the character ends on the route's last
    waypoint when it `arrive`s, or stays where it was (a stalled walk)."""
    con.when(
        "collision_mask", {"boxes": [list(b) for b in boxes], "tiles": [list(t) for t in tiles]}
    )
    walks: list[str] = []

    def start(flat):
        walks.append(flat)
        return {}

    con.when("storage.walk = {state", start)

    def finish(_):
        if arrive and walks:
            last = re.findall(r"\{(-?[\d.e+-]+), (-?[\d.e+-]+)\}", walks[-1].split("pts =")[1])[-1]
            con.pose = (float(last[0]), float(last[1]))
        return {"state": state, "x": con.pose[0], "y": con.pose[1]}

    con.when("R.state = w.state", finish)


def at(con: Console, x: float, y: float) -> None:
    """Put the character on the spot, so a step on (x, y) needs no walk into reach."""
    con.pose = (x, y)


def test_walk_runs_a_route_and_reports_where_it_ended(con, backend):
    walking_console(con)
    out = backend.do_walk(step("walk", x=10.0, y=0.5))
    assert out.startswith("at (10.00, 0.50): done after")
    sent = con.last("storage.walk = {state")
    assert "leg_tol = 0.6" in sent and "{10.0, 0.5}" in sent  # the last leg ends on the goal
    assert con.ticks and con.ticks[0] > 120  # the budget is the route over run speed, plus slack


def test_walk_that_is_already_there_does_nothing(con, backend):
    out = backend.do_walk(step("walk", x=0.4, y=0.0, tol=1.0))
    assert "already there" in out and con.ticks == []


def test_walk_replans_when_it_stalls_then_gives_up(con, backend):
    walking_console(con, arrive=False, state="stuck")
    out = backend.do_walk(step("walk", x=20.0, y=0.0))
    assert out.startswith("stopped short at (0.00, 0.00)")
    assert len(con.ticks) == hb.WALK_ATTEMPTS  # three attempts, each replanned


def test_walk_with_no_route_stops_at_once(con, backend):
    wall = [(x + 0.0, -40.0, x + 1.0, 40.0) for x in range(-8, 9)]  # a wall across the window
    walking_console(con)
    con.when("collision_mask", {"boxes": [list(b) for b in wall], "tiles": []})
    out = backend.do_walk(step("walk", x=30.0, y=0.0))
    assert "no route" in out and con.ticks == []


def test_a_failed_tick_handler_is_an_error_not_a_silent_stall(con, backend):
    walking_console(con)
    con.when("R.state = w.state", {"state": "walking", "x": 0.0, "y": 0.0, "err": "boom"})
    with pytest.raises(RuntimeError, match="handler failed: boom"):
        backend.do_walk(step("walk", x=10.0, y=0.0))


def test_route_goes_round_a_tree_line(con, backend):
    # a wall of trees across the straight line, open to the north
    wall = [(4.8, y + 0.8, 5.2, y + 1.2) for y in range(-6, 12)]
    con.when("collision_mask", {"boxes": [list(b) for b in wall], "tiles": []})
    route = backend._route((0.5, 0.5), (10.5, 0.5))
    assert route is not None and route[-1] == (10.5, 0.5)
    assert any(py < -6 for _, py in route), "the route detours round the open end"


def test_route_water_tiles_block(con, backend):
    ring = [[9.5 + dx, 0.5 + dy] for dx in range(3) for dy in range(-1, 2) if (dx, dy) != (1, 0)]
    con.when("collision_mask", {"boxes": [], "tiles": ring})
    # the goal is a pond's island: water on all eight sides, so there is no way in
    assert backend._route((0.5, 0.5), (10.5, 0.5)) is None
    con.when("collision_mask", {"boxes": [], "tiles": [r for r in ring if r != [9.5, 0.5]]})
    assert backend._route((0.5, 0.5), (10.5, 0.5)) is not None  # one gap, and there is


def test_route_stands_in_a_cell_a_tree_only_clips(con, backend):
    """The goal's cell is 'blocked' by a tree box in its corner; the spot itself is free."""
    con.when("collision_mask", {"boxes": [[10.0, 10.0, 10.3, 10.3]], "tiles": []})
    route = backend._route((0.5, 0.5), (10.9, 10.9))
    assert route[-1] == (10.9, 10.9)


def test_route_moves_the_goal_off_a_tree_it_would_stand_in(con, backend):
    con.when("collision_mask", {"boxes": [[10.0, 10.0, 11.0, 11.0]], "tiles": []})
    route = backend._route((0.5, 0.5), (10.5, 10.5))
    assert route[-1] != (10.5, 10.5)
    assert hb.point_is_free(route[-1], [(10.0, 10.0, 11.0, 11.0)])


def test_route_inside_one_cell_still_walks_the_last_stretch(con, backend):
    con.when("collision_mask", {"boxes": [], "tiles": []})
    assert backend._route((0.2, 0.2), (0.9, 0.9)) == [(0.9, 0.9)]


def test_point_is_free_grows_boxes_by_the_characters_size():
    box = [(0.0, 0.0, 1.0, 1.0)]
    assert not hb.point_is_free((1.2, 0.5), box)
    assert hb.point_is_free((1.3, 0.5), box)
    assert hb.point_is_free((5.0, 5.0), [])


def test_a_far_target_is_walked_into_reach_and_counted(con, backend):
    walking_console(con)
    note = backend._ensure_reach(40.0, 0.0, 10.0)
    assert "tiles into reach" in note
    assert backend.approaches and backend.approaches[0][1] == pytest.approx(37.5, abs=0.1)


def test_a_near_target_needs_no_walk(con, backend):
    assert backend._ensure_reach(3.0, 0.0, 10.0) == "" and backend.approaches == []


def test_failing_to_get_into_reach_is_retryable_not_a_backend_error(con, backend):
    walking_console(con, arrive=False, state="stuck")
    with pytest.raises(RuntimeError, match="walking there failed") as err:
        backend._ensure_reach(40.0, 0.0, 10.0)
    assert not isinstance(err.value, BackendError)


# -- place -----------------------------------------------------------------


def place_step(**extra):
    return step("place", entity="stone-furnace", x=9.0, y=5.0, direction=0, **extra)


def test_place_reports_what_the_game_built(con, backend):
    con.when("create_entity", {"have": 1, "placed": [9.0, 5.0, 0]})
    con.pose = (8.0, 3.0)
    out = backend.do_place(place_step())
    assert out == "placed stone-furnace at (9.0, 5.0) facing 0"
    lua = con.last("create_entity")
    assert 'name = "stone-furnace"' in lua and "can_place_entity" in lua
    assert "build_check_type = defines.build_check_type.manual" in lua
    # the item leaves the inventory only inside the branch that built
    assert lua.index("create_entity") < lua.index("remove_item")
    assert con.ticks == [12]  # the action's own overhead, as SimWorld


@pytest.mark.parametrize(
    ("reply", "words"),
    [
        ({"have": 0, "why": "no item"}, "no stone-furnace in the inventory"),
        ({"have": 1, "why": "blocked"}, "blocked"),
        ({"have": 1, "why": "out of reach"}, "out of reach"),
        ({"have": 1, "why": "refused"}, "refused"),
    ],
)
def test_place_failures_are_strings_the_engine_can_retry(con, backend, reply, words):
    con.when("create_entity", reply)
    con.pose = (8.0, 3.0)
    assert words in backend.do_place(place_step())


def test_place_takes_the_item_name_from_the_step_or_the_game_data(con, backend):
    con.when("create_entity", {"have": 0, "why": "no item"})
    con.pose = (8.0, 3.0)
    backend.do_place(step("place", entity="pipe", x=9.0, y=5.0, item="pipe"))
    assert 'get_item_count("pipe")' in con.last("create_entity")
    backend.do_place(step("place", entity="no-such-entity", x=9.0, y=5.0))
    assert 'get_item_count("no-such-entity")' in con.last("create_entity")


def test_place_walks_into_build_range_first(con, backend):
    walking_console(con)
    con.when("create_entity", {"have": 1, "placed": [30.0, 5.0, 0]})
    out = backend.do_place(step("place", entity="stone-furnace", x=30.0, y=5.0))
    assert "walked" in out and backend.approaches


# -- entity actions --------------------------------------------------------


def test_rotate_turns_the_entity_the_asked_number_of_times(con, backend):
    at(con, 68.0, 18.0)
    con.when("e.rotate", {"name": "burner-mining-drill", "before": 0, "after": 8, "reach": True})
    out = backend.do_rotate(step("rotate", x=68.0, y=18.0, steps=2))
    assert out == "burner-mining-drill turned 0 -> 8"
    assert "for _ = 1, 2 do" in con.last("e.rotate")
    at(con, 1.0, 1.0)
    con.when("e.rotate", {})
    assert "nothing at" in backend.do_rotate(step("rotate", x=1.0, y=1.0))


def test_the_lookup_is_by_position_not_by_name_and_skips_ghosts_and_ore(con, backend):
    at(con, 68.0, 18.0)
    con.when("e.rotate", {})
    backend.do_rotate(step("rotate", x=68.0, y=18.0, tol=0.3))
    lua = con.last("e.rotate")
    assert "(cand.position.x - 68.0)" in lua and "d <= 0.3" in lua
    assert "entity-ghost" in lua and "resource" in lua


def test_mine_takes_the_prototypes_real_mining_time(con, backend):
    at(con, 19.5, -42.5)
    con.when("mine_entity", {"name": "tree-07", "mining_time": 0.55, "reach": True, "ok": True})
    out = backend.do_mine(step("mine", x=19.5, y=-42.5, tol=0.45))
    assert out == "mined tree-07 at (19.5, -42.5)"
    assert con.ticks == [round(0.55 / 0.5 * 60)]  # mining_time over the character's mining speed


@pytest.mark.parametrize(
    ("reply", "words"),
    [
        ({}, "nothing to mine"),
        ({"name": "tree-07", "mining_time": 0.5, "reach": False}, "out of reach"),
        ({"name": "tree-07", "mining_time": 0.5, "reach": True, "ok": False}, "could not be mined"),
    ],
)
def test_mine_failures(con, backend, reply, words):
    at(con, 1.0, 1.0)
    con.when("mine_entity", reply)
    out = backend.do_mine(step("mine", x=1.0, y=1.0))
    assert words in out and con.ticks == []


def test_insert_debits_the_inventory_by_what_the_entity_took(con, backend):
    at(con, 9.0, 5.0)
    con.when("e.insert", {"name": "stone-furnace", "reach": True, "have": 8, "want": 3, "moved": 3})
    out = backend.do_insert(step("insert", x=9.0, y=5.0, item="coal", count=3))
    assert out == "3/3x coal moved into stone-furnace"
    lua = con.last("e.insert")
    assert "local want = 3 or R.have" in lua
    assert lua.index("e.insert") < lua.index("remove_item")


def test_insert_without_a_count_means_everything_held(con, backend):
    at(con, 1.0, 1.0)
    con.when("e.insert", {"name": "wooden-chest", "reach": True, "have": 4, "want": 4, "moved": 4})
    backend.do_insert(step("insert", x=1.0, y=1.0, item="wood"))
    assert "local want = nil or R.have" in con.last("e.insert")


@pytest.mark.parametrize(
    ("reply", "words"),
    [
        ({}, "nothing at"),
        (
            {"name": "stone-furnace", "reach": True, "have": 0, "want": 0},
            "no coal in the inventory",
        ),
        ({"name": "stone-furnace", "reach": False, "have": 5, "want": 5}, "out of reach"),
    ],
)
def test_insert_failures(con, backend, reply, words):
    at(con, 9.0, 5.0)
    con.when("e.insert", reply)
    assert words in backend.do_insert(step("insert", x=9.0, y=5.0, item="coal"))


def test_take_reports_what_came_out(con, backend):
    at(con, 9.0, 5.0)
    con.when("inv.remove", {"name": "stone-furnace", "reach": True, "taken": 8})
    out = backend.do_take(step("take", x=9.0, y=5.0, item="iron-plate", count=8))
    assert out == "took 8x iron-plate from stone-furnace"
    assert "local want = 8" in con.last("inv.remove")
    # the entity gives up only what the character's inventory really took
    assert con.last("inv.remove").index("c.insert") < con.last("inv.remove").index("inv.remove{")


@pytest.mark.parametrize(
    ("reply", "words"),
    [
        ({}, "nothing at"),
        ({"name": "wooden-chest", "reach": True, "taken": 0}, "holds no wood"),
        ({"name": "wooden-chest", "reach": False, "taken": 0}, "out of reach"),
    ],
)
def test_take_failures(con, backend, reply, words):
    at(con, 1.0, 1.0)
    con.when("inv.remove", reply)
    assert words in backend.do_take(step("take", x=1.0, y=1.0, item="wood"))


def test_take_without_a_count_takes_every_unit_of_the_item(con, backend):
    at(con, 1.0, 1.0)
    con.when("inv.remove", {"name": "wooden-chest", "reach": True, "taken": 3})
    backend.do_take(step("take", x=1.0, y=1.0, item="wood"))
    assert "local want = nil" in con.last("inv.remove")


def test_set_recipe_checks_the_game_before_and_after(con, backend):
    ok = {
        "name": "assembling-machine-1",
        "reach": True,
        "known": True,
        "enabled": True,
        "category_ok": True,
        "set": True,
    }
    con.when("e.set_recipe", ok)
    out = backend.do_set_recipe(step("set_recipe", x=3.0, y=3.0, recipe="iron-gear-wheel"))
    assert out == "assembling-machine-1 set to iron-gear-wheel"
    assert "pcall" in con.last("e.set_recipe")  # a refusal is a reply, not a crash
    con.when("e.set_recipe", {**ok, "set": False})
    assert "refused" in backend.do_set_recipe(step("set_recipe", x=3.0, y=3.0, recipe="x"))
    con.when("e.set_recipe", {**ok, "enabled": False})
    assert "not unlocked" in backend.do_set_recipe(step("set_recipe", x=3.0, y=3.0, recipe="x"))
    con.when("e.set_recipe", {**ok, "category_ok": False})
    assert "cannot craft" in backend.do_set_recipe(step("set_recipe", x=3.0, y=3.0, recipe="x"))
    con.when("e.set_recipe", {**ok, "reach": False})
    assert "out of reach" in backend.do_set_recipe(step("set_recipe", x=3.0, y=3.0, recipe="x"))
    con.when("e.set_recipe", {})
    assert "nothing at" in backend.do_set_recipe(step("set_recipe", x=3.0, y=3.0, recipe="x"))
    con.when("e.set_recipe", {"name": "assembling-machine-1", "known": False})
    with pytest.raises(BackendError, match="unknown recipe"):
        backend.do_set_recipe(step("set_recipe", x=3.0, y=3.0, recipe="nonsense"))


def test_research_answers_in_the_games_terms(con, backend):
    q = "f.add_research"
    con.when(q, {"known": True, "added": True})
    assert backend.do_research(step("research", tech="logistics")) == "queued research logistics"
    con.when(q, {"known": True, "done": True})
    assert "already researched" in backend.do_research(step("research", tech="logistics"))
    con.when(q, {"known": True, "missing": ["a", "b"]})
    assert "missing prerequisites ['a', 'b']" in backend.do_research(step("research", tech="x"))
    con.when(q, {"known": True, "trigger": True, "missing": {}})
    assert "trigger technology" in backend.do_research(step("research", tech="steam-power"))
    con.when(q, {"known": True, "missing": {}})
    assert "could not be queued" in backend.do_research(step("research", tech="x"))
    con.when(q, {"known": False})
    with pytest.raises(BackendError, match="unknown technology"):
        backend.do_research(step("research", tech="nonsense"))


def test_stamp_needs_construction_robotics_like_the_gui(con, backend):
    con.when("import_stack", {"unlocked": False})
    assert "locked until construction-robotics" in backend.do_stamp(
        step("stamp", blueprint="0eNq", x=10.0, y=10.0)
    )
    con.when("import_stack", {"unlocked": True, "imported": 0, "ghosts": 5})
    out = backend.do_stamp(step("stamp", blueprint="0eNq", x=10.0, y=10.0))
    assert out == "stamped 5 ghosts at (10.0, 10.0)"
    assert '"0eNq"' in con.last("import_stack")


def test_launch(con, backend):
    q = "launch_rocket"
    con.when(q, {})
    assert "no rocket silo" in backend.do_launch(step("launch", x=0.0, y=0.0))
    con.when(q, {"name": "rocket-silo", "parts": 12, "launched": False})
    assert "would not launch (rocket parts 12)" in backend.do_launch(step("launch", x=0.0, y=0.0))
    con.when(q, {"name": "rocket-silo", "parts": 50, "launched": True})
    assert backend.do_launch(step("launch", x=0.0, y=0.0)) == "launch requested"
    assert "d <= 4.5" in con.last(q)  # a silo is big: the lookup tolerance is wide


def test_recover_stops_what_the_character_was_doing(con, backend):
    con.when("walking_state", {"ok": True})
    assert "cleared" in backend.recover(step("walk", x=0, y=0), 2)


# -- mining ore ------------------------------------------------------------


class Ore:
    """The inventory and the mining passes of a scripted patch."""

    def __init__(self, con: Console, per_pass):
        self.have = 0
        self.passes = list(per_pass)
        con.when("R.n = c.get_item_count", lambda _: {"n": self.have})
        con.when("R.mined = mined", self.mine)
        con.pose = (50.0, 50.0)

    def mine(self, _):
        mined = self.passes.pop(0) if self.passes else 0
        self.have += mined
        return {"mined": mined, "seconds": float(mined)}


def test_mining_ore_runs_the_clock_for_the_time_mined(con, backend):
    Ore(con, [6])
    out = backend.do_mine_resource(step("mine_resource", resource="coal", count=6, x=50.0, y=50.0))
    assert out.startswith("mined 6/6x coal")
    assert con.ticks == [round(6 / 0.5 * 60)]  # six ore at two seconds each


def test_mining_moves_to_thicker_ore_when_the_reachable_tiles_run_out(con, backend):
    ore = Ore(con, [4, 9])
    # a 5x5 block of ore far from where the character stands; only its middle has 8 neighbours
    tiles = [[60.5 + dx, 40.5 + dy] for dx in range(5) for dy in range(5)]
    con.when("R.here", {"here": [50.0, 50.0], "tiles": tiles})
    walking_console(con)
    out = backend.do_mine_resource(step("mine_resource", resource="coal", count=13, x=50.0, y=50.0))
    assert ore.have == 13 and "relocated 1x" in out
    walks = [q for q in con.queries if "storage.walk = {state" in q]
    assert len(walks) == 2  # out to the richer spot, and back home afterwards
    assert "{61.5, 43.5}" in walks[0]  # the nearest tile with eight neighbours


def test_richer_spot_is_a_tile_with_all_eight_neighbours(con, backend):
    tiles = [[10.5 + dx, 10.5 + dy] for dx in range(3) for dy in range(3)] + [[40.5, 40.5]]
    con.when("R.here", {"here": [0.0, 0.0], "tiles": tiles})
    assert backend._richer_spot("coal") == (11.5, 11.5)
    con.when("R.here", {"here": [0.0, 0.0], "tiles": [[1.5, 1.5], [9.5, 9.5]]})
    assert backend._richer_spot("coal") == (1.5, 1.5)  # no interior: the nearest tile will do
    con.when("R.here", {"here": [0.0, 0.0], "tiles": {}})
    assert backend._richer_spot("coal") is None


def test_mining_gives_up_when_there_is_no_ore_to_move_to(con, backend):
    Ore(con, [2])
    con.when("R.here", {"here": [50.0, 50.0], "tiles": {}})
    out = backend.do_mine_resource(step("mine_resource", resource="coal", count=6, x=50.0, y=50.0))
    assert out.startswith("mined 2/6x coal")


def test_mining_stops_at_the_deadline(con, backend):
    Ore(con, [1, 1, 1, 1])
    con.when("R.here", {"here": [50.0, 50.0], "tiles": [[50.5, 50.5]]})
    walking_console(con)
    out = backend.do_mine_resource(
        m.Step(
            id="m",
            kind="mine_resource",
            params={"resource": "coal", "count": 99, "x": 50.0, "y": 50.0},
            expect=[m.has_item("coal", 1)],
            timeout=3.0,
        )
    )
    assert out.startswith("mined ") and "/99x" in out


def test_mining_needs_a_tile(con, backend):
    with pytest.raises(BackendError, match="needs the tile"):
        backend.do_mine_resource(step("mine_resource", resource="coal", count=1))


def test_the_mining_pass_asks_for_the_time_budget_and_caps_the_batch(con, backend):
    con.when("R.mined = mined", {"mined": 0, "seconds": 0.0})
    backend._mining_pass("coal", 5000, 1.0, 2.0, 30.0)
    lua = con.last("R.mined = mined")
    assert f"mined < {hb.MINE_RESOURCE_BATCH}" in lua and "seconds + t > 30.0" in lua
    assert "(e.position.x - 1.0)" in lua


# -- checkpoint ------------------------------------------------------------


def test_checkpoint_writes_the_observed_world_and_marks_it_achievements_off(con, tmp_path):
    con.when("R.built = built", RAW_WORLD)
    backend = hb.HeadlessBackend(con, log=lambda *_: None, checkpoint_dir=tmp_path / "cp")
    out = backend.do_checkpoint(step("checkpoint", name="m1-primitives"))
    assert "m1-primitives at tick 600" in out
    saved = json.loads((tmp_path / "cp" / "m1-primitives.json").read_text())
    assert saved["achievements"] is False and saved["inventory"] == {"iron-plate": 8}


def test_checkpoint_without_a_directory_just_reports(con, backend):
    con.when("R.built = built", RAW_WORLD)
    assert backend.do_checkpoint(step("checkpoint", name="x")) == "checkpoint x at tick 600"


# -- a mission on the whole stack ------------------------------------------


def test_a_mission_runs_through_the_unmodified_engine(con, backend):
    """craft -> verified by the delta the engine reads back through observe()."""
    state = {"gears": 0}

    def craft(_):
        state["gears"] += 2
        return {"before": 0, "queued": 2, "size": 2}

    con.when("begin_crafting", craft)
    con.when("R.now", lambda _: {"now": state["gears"], "left": 0})
    con.when(
        "R.built = built", lambda _: {**RAW_WORLD, "inventory": {"iron-gear-wheel": state["gears"]}}
    )
    mission = m.Mission(
        name="gears",
        steps=[
            m.Step(
                id="g1",
                kind="craft",
                params={"item": "iron-gear-wheel", "count": 2},
                expect=[m.item_delta("iron-gear-wheel", at_least=2)],
            )
        ],
    )
    report = backend.engine(log=lambda *_: None).run(mission)
    assert report.ok, report.summary()
    assert report.results[0].delta["inventory"] == {"iron-gear-wheel": 2}
    assert report.results[0].duration > 0  # game seconds, from the backend's clock


# -- checkpoint support: state, restore, boot, trace ----------------------------------


def test_state_and_restore_round_trip_the_backends_own_counters(con, backend):
    con.tick = 900
    backend.start_tick = 600
    backend.approaches = [("s1", 3.5)]
    backend.triggers = [("c-lab", "automation-science-pack")]
    backend._step_id = "s2"
    state = backend.state()
    assert state == {
        "tick": 900,
        "start_tick": 600,
        "approaches": [["s1", 3.5]],
        "triggers": [["c-lab", "automation-science-pack"]],
        "step_id": "s2",
    }
    fresh = hb.HeadlessBackend(con, log=lambda *_: None)
    con.when("R.char = storage.char", {"char": True, "walk": "done"})
    con.when("script.on_event", {"installed": True})
    fresh.restore(json.loads(json.dumps(state)))
    assert fresh.state() == state
    assert "on_tick" in con.queries[-1]  # the handler a save does not hold, installed again
    assert fresh.time == 5.0


@pytest.mark.parametrize(
    "reply, tick, message",
    [
        ({"char": True, "walk": "idle"}, 901, "save is at tick 901"),
        ({"char": False, "walk": "none"}, 900, "no character"),
        ({"char": True, "walk": "walking"}, 900, "middle of a walk"),
    ],
)
def test_restore_refuses_a_save_it_cannot_continue_exactly(con, backend, reply, tick, message):
    con.tick = tick
    con.when("R.char = storage.char", reply)
    with pytest.raises(BackendError, match=message):
        backend.restore({"tick": 900, "start_tick": 600})


def test_trace_rows_are_drained_from_the_save(con, backend):
    con.when("storage.trace = storage.trace or", {"ok": True})
    backend.trace_on()
    con.when("R.rows = storage.trace", {"rows": [[601, 0.5, 0.5, -1, 0, 0]]})
    assert backend.trace_drain() == [[601, 0.5, 0.5, -1, 0, 0]]
    con.when("R.rows = storage.trace", {"rows": {}})
    assert backend.trace_drain() == []
    assert "record" in hb.TICK_HANDLER_LUA and len(hb.HeadlessBackend.TRACE_FIELDS) == 6


def test_boot_starts_fresh_or_restores_and_stops_the_server_on_failure(tmp_path, monkeypatch):
    from live import headless_server as hs

    made = []

    class Server:
        def __init__(self, run_dir, save, root, die_with_parent):
            self.run_dir, self.save, self.die = run_dir, save, die_with_parent
            self.tick = 600
            self.stopped = False
            made.append(self)

        def start(self):
            return self

        def stop(self):
            self.stopped = True

    monkeypatch.setattr(hs, "HeadlessServer", Server)
    calls = []
    monkeypatch.setattr(hb.HeadlessBackend, "new_game", lambda self: calls.append("new"))
    monkeypatch.setattr(hb.HeadlessBackend, "restore", lambda self, st: calls.append(st))
    root = tmp_path.resolve()
    b = hb.HeadlessBackend.boot(root / "run", root / "s.zip", root, log=lambda *_: None)
    assert calls == ["new"] and made[0].die is True
    assert (root / "run" / "TAINTED.txt").exists() and (root / "run" / "saves").is_dir()
    assert b.checkpoint_dir == root / "run" / "checkpoints"
    hb.HeadlessBackend.boot(root / "run2", root / "s.zip", root, state={"tick": 600})
    assert calls[-1] == {"tick": 600}

    def boom(self, st):
        raise BackendError("bad save")

    monkeypatch.setattr(hb.HeadlessBackend, "restore", boom)
    with pytest.raises(BackendError):
        hb.HeadlessBackend.boot(root / "run3", root / "s.zip", root, state={"tick": 600})
    assert made[-1].stopped
