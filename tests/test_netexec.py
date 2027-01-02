"""NetBackend against a small fake world: the step logic, with no game and no network.

The fake applies the input actions the way the real server was seen to (tests in
test_netverbs pin the bytes; LAN.md lists what each did live)."""

import math

import pytest

from live import netproto as P
from live.engine import BackendError, Engine
from live.mission import Condition, Mission, Step
from live.netexec import NetBackend
from live.netsession import SessionLost
from live.netverbs import Verbs
from live.state import EntityView

ITEMS = {
    "wood": 1,
    "wooden-chest": 2,
    "iron-ore": 3,
    "stone-furnace": 4,
    "coal": 5,
    "small-electric-pole": 20,
    "copper-cable": 21,
}
RECIPES = {"wooden-chest": 1, "small-electric-pole": 3}


class FakeWorld:
    """Character, inventory, cursor and a few entities; also the client, session, state, mover."""

    def __init__(self):
        self.pos = (0.0, 0.0)
        self.inv = {"wood": 10, "stone-furnace": 1, "coal": 7}
        self.cursor = None  # (item, count)
        self.entities: list[EntityView] = []
        self.selected = None
        self.tick = 100
        self.sent = []
        self.drop_ok = True
        self.disconnected_reason = None
        self.crafts_pending = 0
        self.walks: list[tuple[float, float]] = []
        self.ensures = 0
        self.yield_per_tile = 5
        self.extra_ids = False
        self.refuse_tiles: set = set()

    # client -------------------------------------------------------------------------
    def act(self, action_type, data=()):
        name = P.INPUT_ACTION_TYPES[action_type]
        self.sent.append((name, tuple(data)))
        getattr(self, f"_on_{name}", lambda d: None)(data)

    def _on_CursorTransfer(self, data):
        item_id = data[0][0]
        if self.extra_ids and data[0][2] != 4:
            return  # a stack with extra data is only found by its id
        item = next(k for k, v in ITEMS.items() if v == item_id)
        if self.inv.get(item):
            self.cursor = (item, self.inv.pop(item))

    def _on_ClearCursor(self, data):
        if self.cursor:
            self.inv[self.cursor[0]] = self.inv.get(self.cursor[0], 0) + self.cursor[1]
        self.cursor = None

    def _on_SelectedEntityChanged(self, data):
        self.selected = (data[0] / 256, data[1] / 256)

    def _entity_at(self, pos):
        for e in self.entities:
            if abs(e.x - pos[0]) < 0.6 and abs(e.y - pos[1]) < 0.6:
                return e
        return None

    def _on_Build(self, data):
        x, y, direction = data[0][0] / 256, data[0][1] / 256, data[0][2]
        if (math.floor(x), math.floor(y)) in self.refuse_tiles:
            return  # the server refuses the build: the item stays in hand
        if self.cursor:
            item, n = self.cursor
            self.cursor = (item, n - 1) if n > 1 else None
            self.entities.append(EntityView(0, "Furnace", item, x, y, direction, None, {}, {}))

    def _on_FastEntityTransfer(self, data):
        e = self._entity_at(self.selected)
        if e is None:
            return
        if data[0] == 1 and self.cursor:
            item, n = self.cursor
            e.contents[item] = e.contents.get(item, 0) + n
            self.cursor = None
        elif data[0] == 0:
            for k, v in list(e.contents.items()):
                self.inv[k] = self.inv.get(k, 0) + v
            e.contents.clear()

    def _on_DropItem(self, data):
        e = self._entity_at((data[0] / 256, data[1] / 256))
        if e and self.cursor and self.drop_ok:
            item, n = self.cursor
            e.contents[item] = e.contents.get(item, 0) + 1
            self.cursor = (item, n - 1) if n > 1 else None

    def _on_Craft(self, data):
        item, per_craft, cost = {
            1: ("wooden-chest", 1, {"wood": 2}),
            3: ("small-electric-pole", 2, {"wood": 1, "copper-cable": 2}),
        }[data[0]]
        for name, n in cost.items():
            self.inv[name] = self.inv.get(name, 0) - n * data[1]
        self.inv[item] = self.inv.get(item, 0) + per_craft * data[1]

    def _on_BeginMining(self, data):
        e = self._entity_at(self.selected)
        if e is None:
            return
        if e.cls == "ResourceEntity":
            self.inv[e.name] = self.inv.get(e.name, 0) + self.yield_per_tile
            return
        self.entities.remove(e)
        self.inv[e.name] = self.inv.get(e.name, 0) + 1

    # session ---------------------------------------------------------------------------
    @property
    def tick_now(self):
        return self.tick

    def ensure(self):
        self.ensures += 1
        return False

    def flush(self, timeout=10.0):
        self.tick += 5
        return True

    # session.tick property is used by the backend: expose as attribute via subclass below

    # state -------------------------------------------------------------------------------
    def character_position(self):
        return self.pos

    def read_inventory(self):
        return dict(self.inv)

    def slot_extra_id(self, slot):
        return 4 if self.extra_ids else 0

    def slot_of(self, item):
        return 0 if self.inv.get(item) else None

    def cursor_stack(self):
        return self.cursor

    def read_slots(self):
        return {i: (k, v) for i, (k, v) in enumerate(self.inv.items())}

    def entities_near(self, x, y, radius, contents=False):
        return [e for e in self.entities if math.hypot(e.x - x, e.y - y) <= radius]

    def snapshot(self, radius=24.0, center=None, contents=False):
        class Snap:
            pass

        s = Snap()
        s.x, s.y = self.pos
        s.tick = self.tick
        s.inventory = dict(self.inv)
        s.entities = self.entities_near(*self.pos, radius)
        return s

    # mover -------------------------------------------------------------------------------
    def goto(self, x, y, tol=1.0):
        self.walks.append((x, y))
        self.pos = (x, y)

        class R:
            ticks = 7

        return R()


class FakeSession:
    def __init__(self, world):
        self.w = world

    @property
    def tick(self):
        return self.w.tick

    def ensure(self):
        return self.w.ensure()

    def flush(self, timeout=10.0):
        return self.w.flush(timeout)

    @property
    def disconnected_reason(self):
        return self.w.disconnected_reason


@pytest.fixture
def world():
    return FakeWorld()


@pytest.fixture
def backend(world):
    verbs = Verbs(world, ITEMS, RECIPES, {"automation": 9})
    clock = {"t": 0.0}

    def sleep(dt):
        clock["t"] += dt

    b = NetBackend(
        FakeSession(world),
        verbs,
        world,
        world,
        log=lambda *_: None,
        sleep=sleep,
        clock=lambda: clock["t"],
    )
    return b


def step(kind, **params):
    return Step(
        id=f"t-{kind}",
        kind=kind,
        params=params,
        expect=[Condition("has_item", {"item": "wood", "at_least": 0})],
    )


def test_craft_waits_for_the_inventory_to_rise(backend, world):
    detail = backend.do_craft(step("craft", item="wooden-chest", count=2))
    assert "crafted 2x wooden-chest" in detail
    assert world.sent[0][0] == "ClearCursor" and ("Craft", (1, 2)) in world.sent


def test_craft_reports_a_queue_that_delivers_nothing(backend, world):
    world._on_Craft = lambda data: None
    detail = backend.do_craft(
        step(
            "craft",
            item="wooden-chest",
            count=1,
        )
    )
    assert "only 0/1 arrived" in detail


def test_place_picks_up_builds_and_clears_the_hand(backend, world):
    detail = backend.do_place(step("place", entity="stone-furnace", x=3.0, y=0.0, direction=4))
    assert "stone-furnace" in detail
    [e] = world.entities
    assert (e.x, e.y, e.direction) == (3.0, 0.0, 4)
    assert world.cursor is None and "stone-furnace" not in world.inv
    names = [n for n, _ in world.sent]
    assert names.index("CursorTransfer") < names.index("Build") < len(names) - 1


def test_place_far_away_walks_closer_first(backend, world):
    backend.do_place(step("place", entity="stone-furnace", x=30.0, y=0.0))
    assert world.walks and world.walks[0][0] > 15


def test_place_that_lands_off_target_is_taken_back_and_reported(backend, world):
    real = world._on_Build

    def crooked(data):
        real(((data[0][0] + 256, data[0][1], data[0][2], 0, None, 0, 0),))

    world._on_Build = crooked
    with pytest.raises(BackendError, match="taken back"):
        backend.do_place(step("place", entity="stone-furnace", x=3.0, y=0.0))
    assert world.entities == [] and world.inv.get("stone-furnace") == 1


def test_pick_up_that_does_not_reach_the_cursor_is_an_error(backend, world):
    world._on_CursorTransfer = lambda data: None
    with pytest.raises(BackendError, match="did not reach the cursor"):
        backend.do_place(step("place", entity="stone-furnace", x=3.0, y=0.0))
    with pytest.raises(BackendError, match="no coal"):
        world.inv.pop("coal")
        backend._pick_up("coal")


def test_insert_the_whole_stack_and_an_exact_count(backend, world):
    backend.do_place(step("place", entity="stone-furnace", x=3.0, y=0.0))
    detail = backend.do_insert(step("insert", x=3.0, y=0.0, item="coal", count=7))
    assert "moved 7/7x coal" in detail and world.entities[0].contents == {"coal": 7}
    world.inv["coal"] = 9
    detail = backend.do_insert(step("insert", x=3.0, y=0.0, item="coal", count=4))
    assert "moved 4/4x coal" in detail
    assert world.entities[0].contents["coal"] == 11 and world.inv["coal"] == 5
    assert [n for n, _ in world.sent].count("DropItem") == 4


def test_insert_stops_when_nothing_goes_in(backend, world):
    backend.do_place(step("place", entity="stone-furnace", x=3.0, y=0.0))
    world.drop_ok = False
    detail = backend.do_insert(step("insert", x=3.0, y=0.0, item="coal", count=3))
    assert "moved 0/3x coal" in detail
    with pytest.raises(BackendError, match="no iron-ore"):
        backend.do_insert(step("insert", x=3.0, y=0.0, item="iron-ore", count=1))


def test_insert_fill_to_tops_up_only_what_is_missing(backend, world):
    backend.do_place(step("place", entity="stone-furnace", x=3.0, y=0.0))
    world.entities[0].contents["coal"] = 3
    world.entities[0].fuel = {"coal": 3}
    detail = backend.do_insert(step("insert", x=3.0, y=0.0, item="coal", fill_to=5))
    assert "moved 2/2x coal" in detail
    assert "already holds" in backend.do_insert(
        step("insert", x=3.0, y=0.0, item="coal", fill_to=5)
    )


def test_take_empties_the_entity(backend, world):
    backend.do_place(step("place", entity="stone-furnace", x=3.0, y=0.0))
    world.entities[0].contents["iron-plate"] = 8
    backend.do_take(step("take", x=3.0, y=0.0, item="iron-plate", count=8))
    assert world.inv["iron-plate"] == 8


def test_mine_removes_the_entity_and_mining_nothing_is_fine(backend, world):
    backend.do_place(step("place", entity="stone-furnace", x=3.0, y=0.0))
    assert "mined out 1" in backend.do_mine(step("mine", x=3.0, y=0.0, tol=0.45))
    assert world.inv["stone-furnace"] == 1
    assert "nothing to mine" in backend.do_mine(step("mine", x=3.0, y=0.0, tol=0.45))


def test_mine_that_never_finishes_says_so(backend, world):
    backend.do_place(step("place", entity="stone-furnace", x=3.0, y=0.0))
    world._on_BeginMining = lambda data: None
    assert "still something" in backend.do_mine(step("mine", x=3.0, y=0.0, mine_timeout=1.0))


def test_rotate_and_set_recipe_and_research_send_their_actions(backend, world):
    backend.do_place(step("place", entity="stone-furnace", x=3.0, y=0.0))
    backend.do_rotate(step("rotate", x=3.0, y=0.0, steps=2))
    backend.do_set_recipe(step("set_recipe", x=3.0, y=0.0, recipe="wooden-chest"))
    detail = backend.do_research(step("research", tech="automation"))
    assert "unverifiable" in detail
    names = [n for n, _ in world.sent]
    assert names.count("RotateEntity") == 2
    assert {"OpenGui", "SetupAssemblingMachine", "CloseGui", "StartResearch"} <= set(names)


def test_stamp_imports_blueprint_and_builds(backend, world):
    detail = backend.do_stamp(step("stamp", blueprint="0eNpTest", x=5.5, y=-2.5, direction=4))
    assert "stamped 8 chars" in detail
    names = [n for n, _ in world.sent]
    assert "ImportBlueprintString" in names
    assert "Build" in names
    imp = [d for n, d in world.sent if n == "ImportBlueprintString"][0]
    assert imp == (b"0eNpTest", 1, 0, 0)
    bld = [d for n, d in world.sent if n == "Build"][0]
    assert bld[0][:3] == (round(5.5 * 256), round(-2.5 * 256), 4)
    assert backend.do_checkpoint(step("checkpoint", name="m1")) == "checkpoint m1"


def test_launch_sends_action_and_waits_for_rocket_count(backend, world):
    detail = backend.do_launch(step("launch", x=3.0, y=0.0))
    assert "unverifiable" in detail
    assert backend.launch_presses == 1
    names = [n for n, _ in world.sent]
    assert {"OpenGui", "LaunchRocket", "CloseGui"} <= set(names)

    class FakeResearch:
        def __init__(self, counts):
            self._counts = iter(counts)
            self.progress = None

        def refresh(self):
            val = next(self._counts)
            self.progress = {"rockets_launched": val}

    backend.research = FakeResearch([0, 0, 1])
    observed = backend.do_launch(
        Step(id="t-launch", kind="launch", params={"x": 3.0, "y": 0.0}, timeout=60.0)
    )
    assert "0 -> 1 rockets" in observed
    assert backend.launch_presses == 2

    backend.research = FakeResearch([1, 1])
    stalled = backend.do_launch(
        Step(id="t-launch", kind="launch", params={"x": 3.0, "y": 0.0}, timeout=10.0)
    )
    assert "stayed at 1" in stalled
    assert backend.launch_presses == 3


def test_recover_stops_everything_and_reconnects(backend, world):
    detail = backend.recover(step("mine"), 2)
    names = [n for n, _ in world.sent]
    assert names == ["StopMining", "StopWalking", "CloseGui", "ClearCursor"]
    assert "attempt 2" in detail and world.ensures >= 1


def test_observe_builds_a_world_view_with_the_session_tick(backend, world):
    backend.do_place(step("place", entity="stone-furnace", x=3.0, y=0.0))
    view = backend.observe()
    assert view.tick == world.tick and view.inventory["wood"] == 10
    assert view.entity_at(3.0, 0.0, name="stone-furnace") is not None


def test_a_failed_flush_is_a_backend_error_unless_the_link_is_dead(backend, world):
    world.flush = lambda timeout=10.0: False
    with pytest.raises(BackendError, match="did not run past"):
        backend.do_rotate(step("rotate", x=0.0, y=0.0))
    world.disconnected_reason = "no server tick for 10 s"
    with pytest.raises(SessionLost, match="no server tick"):
        backend.do_rotate(step("rotate", x=0.0, y=0.0))


def test_a_dead_link_is_retried_after_a_rejoin_not_failed(backend, world):
    """The engine retries what raises something other than BackendError, and calls recover
    between attempts, which is where the session joins again (live: r18-m5 retried a walk on a
    dead link 12 times because nothing noticed it was dead)."""
    rejoined = []

    def ensure():
        if world.disconnected_reason:
            rejoined.append(world.disconnected_reason)
            world.disconnected_reason = None
        return bool(rejoined)

    world.ensure = ensure
    real_flush = world.flush
    died = {"once": False}

    def flush(timeout=10.0):
        if not died["once"]:  # the link dies in the middle of the first attempt
            died["once"] = True
            world.disconnected_reason = "no server tick for 10 s"
        return False if world.disconnected_reason else real_flush(timeout)

    world.flush = flush
    mission = Mission(
        name="dead-link",
        steps=[
            Step(
                id="a-rotate",
                kind="rotate",
                params={"x": 3.0, "y": 0.0, "steps": 1},
                expect=[Condition("near", {"x": 0.0, "y": 0.0})],
            )
        ],
    )
    report = Engine(backend, log=lambda *_: None, sleep=lambda _s: None).run(mission)
    assert report.ok, report.summary()
    assert rejoined == ["no server tick for 10 s"]
    assert report.results[0].attempts == 2


def test_engine_runs_a_mission_through_the_backend(backend, world):
    mission = Mission(
        name="mini",
        steps=[
            Step(
                id="a-place",
                kind="place",
                params={"entity": "stone-furnace", "x": 3.0, "y": 0.0, "direction": 0},
                expect=[Condition("entity_at", {"name": "stone-furnace", "x": 3.0, "y": 0.0})],
            ),
            Step(
                id="b-insert",
                kind="insert",
                params={"x": 3.0, "y": 0.0, "item": "coal", "count": 7},
                expect=[Condition("item_delta", {"item": "coal", "delta": -7})],
            ),
        ],
    )
    report = Engine(backend, log=lambda *_: None, sleep=lambda _s: None).run(mission)
    assert report.ok, report.summary()


def ore(world, xs, ys=(0.5,), name="iron-ore"):
    for x in xs:
        for y in ys:
            world.entities.append(EntityView(0, "ResourceEntity", name, x, y))


def test_mine_resource_takes_tiles_until_the_count_is_met(backend, world):
    ore(world, [1.5, 2.5, 3.5])
    detail = backend.do_mine_resource(
        step("mine_resource", resource="iron-ore", count=8, x=1.5, y=0.5)
    )
    assert "mined 10x iron-ore from 2 tile(s)" in detail


def test_mine_resource_walks_to_ore_that_is_out_of_reach(backend, world):
    ore(world, [20.5])
    backend.do_mine_resource(step("mine_resource", resource="iron-ore", count=3, x=20.5, y=0.5))
    assert world.walks and world.walks[0] == (20.5, 0.5)


def test_mine_resource_moves_on_when_the_tiles_in_reach_are_empty(backend, world):
    world.yield_per_tile = 0
    ore(world, [1.5])
    ore(world, [30.5, 31.5, 29.5], ys=(-0.5, 0.5, 1.5))  # a thick patch further away
    detail = backend.do_mine_resource(
        step("mine_resource", resource="iron-ore", count=3, x=1.5, y=0.5, timeout=30.0)
    )
    assert "mined 0/3x iron-ore" in detail
    assert len(world.walks) >= 2  # out to the patch, and back home


def test_mine_resource_needs_a_tile_and_gives_up_without_ore(backend, world):
    with pytest.raises(BackendError, match="needs the tile"):
        backend.do_mine_resource(
            Step(id="m", kind="mine_resource", params={"resource": "coal", "count": 1})
        )
    detail = backend.do_mine_resource(
        step("mine_resource", resource="coal", count=1, x=0.5, y=0.5, timeout=5.0)
    )
    assert "mined 0/1x coal" in detail


class FakeResearch:
    def __init__(self, got, queue=()):
        self.got = got
        self.progress = {"queue": list(queue), "rockets_launched": 2, "production": {"x": 1.0}}
        self.progress_time = 1e18
        self.refreshes = 0

    def __call__(self):
        return self.got

    def refresh(self):
        self.refreshes += 1
        return self.got


@pytest.mark.parametrize(
    ("got", "queue", "text"),
    [
        ((frozenset(), "automation"), (), "confirmed (researching)"),
        ((frozenset({"automation"}), None), (), "confirmed (researched)"),
        ((frozenset(), "logistics"), ("automation",), "queued behind"),
        ((frozenset(), "logistics"), (), "other: the labs are on 'logistics'"),
    ],
)
def test_research_is_confirmed_from_the_autosave_reader(backend, world, got, queue, text):
    backend.research = FakeResearch(got, queue)
    assert text in backend.do_research(step("research", tech="automation"))
    view = backend.observe()
    assert (
        view.researched == got[0]
        and view.rockets_launched == 2
        and view.research_queue == tuple(queue)
    )


def test_research_that_no_autosave_confirms_times_out(backend, world):
    r = FakeResearch((frozenset(), None))
    r.progress_time = 0.0
    backend.research = r
    assert "no autosave confirmed" in backend.do_research(
        step("research", tech="automation", confirm_timeout=30.0)
    )
    r.got = None
    assert backend.observe().researched is None


def test_a_world_read_that_keeps_failing_is_raised_after_three_tries(backend, world):
    calls = {"n": 0}

    def torn(**kw):
        calls["n"] += 1
        raise OSError("torn read")

    world.snapshot = torn
    with pytest.raises(OSError):
        backend.observe()
    assert calls["n"] == 3
    world.entities_near = lambda *a, **k: (_ for _ in ()).throw(ValueError("torn"))
    with pytest.raises(ValueError):
        backend._entities_near(0, 0, 1)


def test_walk_reports_where_it_ended_up(backend, world):
    assert "at (4.00, 0.00)" in backend.do_walk(step("walk", x=4.0, y=0.0))


def test_a_self_orienting_building_tries_directions_until_the_item_is_used(backend, world):
    real = world._on_Build
    tried = []

    def picky(data):
        tried.append(data[0][2])
        if data[0][2] == 12:  # only this way faces the water
            real(data)

    world._on_Build = picky
    world.inv["offshore-pump"] = 1
    ITEMS["offshore-pump"] = 6
    backend.do_place(step("place", entity="offshore-pump", x=3.0, y=0.0, direction=12))
    assert tried == [12]
    assert world.entities[0].name == "offshore-pump" and world.cursor is None
    # planned 8, the water only takes 12: it is placed, found facing the wrong way, taken back
    world.entities.clear()
    world.inv["offshore-pump"] = 1
    tried.clear()
    with pytest.raises(BackendError, match="taken back"):
        backend.do_place(step("place", entity="offshore-pump", x=3.0, y=0.0, direction=8))
    assert tried == [8, 0, 4, 12]


def test_a_stack_with_extra_data_is_picked_up_by_its_id(backend, world):
    world.extra_ids = True
    world.inv["coal"] = 3
    backend._pick_up("coal")
    assert world.sent[-1] == ("CursorTransfer", ((5, 1, 4, 0, (1, 0), 1),))
    assert world.cursor == ("coal", 3)


def test_a_stack_that_is_mid_move_is_found_after_a_moment(backend, world):
    real = world.slot_of
    seen = {"n": 0}

    def flaky(item):
        seen["n"] += 1
        return None if seen["n"] < 3 else real(item)

    world.slot_of = flaky
    backend._pick_up("coal")
    assert world.cursor == ("coal", 7) and seen["n"] == 3


def test_insert_counts_what_moved_once_the_stacks_settle(backend, world):
    backend.do_place(step("place", entity="stone-furnace", x=3.0, y=0.0))
    real = world.read_inventory
    noisy = {"left": 1}

    def settling():
        inv = real()
        if world.entities[0].contents.get("coal") and noisy["left"] > 0:
            noisy["left"] -= 1  # the first look after the transfer catches a stack in flight
            inv["coal"] = inv.get("coal", 0) + 3
        return inv

    world.read_inventory = settling
    detail = backend.do_insert(step("insert", x=3.0, y=0.0, item="coal", count=7))
    assert "moved 7/7x coal" in detail and noisy["left"] == 0


def boiler(world, fuel, x=10.0, y=0.0):
    world.entities.append(EntityView(0, "Boiler", "boiler", x, y, 0, None, {}, dict(fuel)))


def test_a_dry_boiler_is_fuelled_with_coal_in_hand(backend, world):
    boiler(world, {})
    assert backend.power_guard() == 1
    assert backend.power_topups == 1
    assert world.entities[0].contents == {"coal": 7}  # the stack the fake character held
    assert world.inv.get("coal", 0) == 0


def test_a_boiler_with_fuel_or_no_coal_in_hand_is_left_alone(backend, world):
    boiler(world, {"coal": 12})
    assert backend.power_guard() == 0 and backend.power_topups == 0
    world.entities[0].fuel = {}
    world.inv["coal"] = 2  # not worth a trip
    assert backend.power_guard() == 0
    assert not [n for n, _ in world.sent if n == "FastEntityTransfer"]


def test_the_guard_runs_before_steps_at_most_once_a_minute_and_after_a_failed_attempt(
    backend, world
):
    boiler(world, {})
    backend.prepare(step("wait"))
    assert backend.power_topups == 1
    boiler(world, {}, x=14.0)
    world.inv["coal"] = 9
    backend.prepare(step("wait"))  # within the minute: not looked at again
    assert backend.power_topups == 1
    backend.recover(step("wait"), 2)  # a timed-out wait looks at once
    assert backend.power_topups == 2


def test_a_failing_top_up_does_not_fail_the_step(backend, world):
    boiler(world, {})
    world.read_inventory = lambda: (_ for _ in ()).throw(OSError("torn"))
    assert backend.power_guard() == 0  # logged, not raised


def tree(world, x, y):
    world.entities.append(EntityView(0, "Tree", "tree-03", x, y))


def test_the_pointer_stays_at_the_centre_when_no_tree_reaches_it(backend, world):
    backend.do_place(step("place", entity="stone-furnace", x=3.0, y=0.0))
    assert backend.select_point(3.0, 0.0) == (3.0, 0.0)
    tree(world, 3.0, 9.0)  # far away
    assert backend.select_point(3.0, 0.0) == (3.0, 0.0)


def test_the_pointer_moves_to_the_side_of_a_building_a_tree_does_not_cover(backend, world):
    """m5-1374 live: a furnace 2 tiles south of a tree: the tree's tall box won the selection and
    the insert went nowhere. The southern edge of the furnace is outside the tree's box."""
    backend.do_place(step("place", entity="stone-furnace", x=7.0, y=-64.0))
    tree(world, 7.44, -62.0)  # south of the furnace: its box reaches up over the furnace
    px, py = backend.select_point(7.0, -64.0)
    assert (px, py) != (7.0, -64.0)
    assert abs(px - 7.0) <= 1.0 and abs(py + 64.0) <= 1.0  # still inside the furnace
    from live import selbox

    trees = [e for e in world.entities if e.cls == "Tree"]
    assert all(selbox.gap(px, py, selbox.world_box(t)) > 0 for t in trees)  # clear of the trees


def test_insert_selects_the_uncovered_point(backend, world):
    backend.do_place(step("place", entity="stone-furnace", x=7.0, y=-64.0))
    tree(world, 7.44, -62.0)
    backend.do_insert(step("insert", x=7.0, y=-64.0, item="coal", count=7))
    selected = [d for n, d in world.sent if n == "SelectedEntityChanged"]
    assert selected and selected[-1] != (round(7.0 * 256), round(-64.0 * 256))


def test_a_building_wholly_under_a_tree_is_pointed_at_in_the_middle(backend, world):
    backend.do_place(step("place", entity="stone-furnace", x=7.0, y=-64.0))
    for dx in (-1.5, -0.5, 0.5, 1.5):  # a wall of trees: nowhere is clear
        tree(world, 7.0 + dx, -63.0)
    assert backend.select_point(7.0, -64.0) == (7.0, -64.0)
    assert backend.select_point(40.0, 40.0) == (40.0, 40.0)  # nothing there at all


def test_place_clears_a_tree_that_overlaps_the_footprint(backend, world):
    """m5-1379 live: a tree 0.4 from the tile an inserter was to stand on; the build was refused."""
    tree(world, 3.0, 0.9)  # its 0.8 box reaches 0.5 into the 2x2 furnace site (y -1..1)
    tree(world, 3.0, 6.0)  # far away: left alone
    backend.do_place(step("place", entity="stone-furnace", x=3.0, y=0.0))
    names = [(e.name, e.y) for e in world.entities]
    assert ("stone-furnace", 0.0) in names and ("tree-03", 0.9) not in names
    assert ("tree-03", 6.0) in names
    assert world.inv.get("tree-03", 0) == 1  # mined, not walked through


def test_place_leaves_trees_that_only_touch_the_site_alone(backend, world):
    tree(world, 3.0, 1.45)  # box edge at 1.05: clear of the site's 1.0
    backend.do_place(step("place", entity="stone-furnace", x=3.0, y=0.0))
    assert ("tree-03", 1.45) in [(e.name, e.y) for e in world.entities]


# -- power repair -----------------------------------------------------------------------------


def engine(world, x=0.0, y=0.0):
    world.entities.append(EntityView(0, "Generator", "steam-engine", x, y, 0, None, {}, {}))


def pole(world, x, y):
    world.entities.append(EntityView(0, "ElectricPole", "small-electric-pole", x, y))


def drill(world, x, y):
    world.entities.append(
        EntityView(0, "MiningDrill", "electric-mining-drill", x, y, 0, None, {}, {})
    )


def groups_of(world):
    from live import netpower

    poles = [(e.x, e.y) for e in world.entities if e.name == "small-electric-pole"]
    return len(netpower.wire_groups(poles, 7.5))


def unwired_world(world, poles_in_hand=12):
    """An engine with its pole, and a drill with a pole of its own 31 tiles away: two groups."""
    engine(world)
    pole(world, 2.5, 0.5)  # its supply square touches the engine
    drill(world, 33.5, 0.5)
    pole(world, 35.5, 3.5)
    world.inv["small-electric-pole"] = poles_in_hand
    world.entities = [e for e in world.entities if e.cls != "Tree"]


def test_the_repair_wires_a_disconnected_group_and_reports_every_pole(backend, world):
    unwired_world(world)
    assert groups_of(world) == 2
    placed = backend.power_repair(step("wait"))
    assert placed >= 4 and groups_of(world) == 1
    log = backend.pole_log
    assert len(log) == placed and {e["step"] for e in log} == {"t-wait"}
    assert all(e["groups_before"] == 2 and e["groups_after"] == 1 for e in log)
    [record] = backend.repair_log
    assert record["groups_before"] == 2 and record["poles_placed"] == placed
    assert backend.deviations["power_poles"] == log
    assert backend.deviation_note() == f"deviations: {placed} poles, 0 fuel top-ups, 0 coal mined"
    assert {(e["x"], e["y"]) for e in log} == backend.bridge_poles
    assert backend.power_repair(step("wait")) == 0  # nothing left to do: no more poles


def test_the_repair_covers_a_drill_that_has_no_pole_at_all(backend, world):
    engine(world)
    pole(world, 2.5, 0.5)
    drill(world, 20.5, 0.5)  # no pole anywhere near it
    world.inv["small-electric-pole"] = 12
    assert backend.power_repair(step("wait")) >= 2
    from live import netpower

    poles = [(e.x, e.y) for e in world.entities if e.name == "small-electric-pole"]
    drills = [(19.0, -1.0, 22.0, 2.0)]
    assert all(netpower.covered(poles, drills, 2.5)) and groups_of(world) == 1


def test_the_repair_crafts_poles_from_wood_and_cable_when_it_has_none(backend, world):
    unwired_world(world, poles_in_hand=0)
    world.inv.update({"wood": 30, "copper-cable": 40})
    assert backend.power_repair(step("wait")) >= 4 and groups_of(world) == 1
    assert world.inv["wood"] < 30  # crafted on the spot
    assert any(n == "Craft" for n, _ in world.sent)


def test_the_repair_says_so_with_numbers_when_it_cannot_finish(backend, world):
    unwired_world(world, poles_in_hand=2)
    world.inv.update({"wood": 0, "copper-cable": 0, "copper-plate": 0})
    logs = []
    backend.log = logs.append
    assert backend.power_repair(step("wait")) == 0  # a partial chain would wire nothing
    assert groups_of(world) == 2 and backend.pole_log == []
    assert any("could not join" in line and "poles in hand 2" in line for line in logs)
    assert backend.power_repair(step("wait")) == 0  # asked again: the same answer, no loop


def test_a_refused_tile_is_planned_around_not_retried(backend, world):
    unwired_world(world)
    first = netpower_first_pole(world)
    world.refuse_tiles = {first}
    assert backend.power_repair(step("wait")) >= 4
    assert groups_of(world) == 1
    assert first in backend._refused
    assert all((math.floor(e["x"]), math.floor(e["y"])) != first for e in backend.pole_log)
    assert len(backend.repair_log) == 2  # the plan was redone once


def netpower_first_pole(world):
    from live import netpower

    poles = [(e.x, e.y) for e in world.entities if e.name == "small-electric-pole"]
    sources = [(-1.35, -2.35, 1.35, 2.35)]
    consumers = [(32.1, -0.9, 34.9, 1.9)]
    plan = netpower.plan_bridges(poles, sources, consumers, 7.5, 2.5, lambda tx, ty: False, 20)
    nearest = min(
        plan.new_poles, key=lambda p: math.hypot(p[0] - world.pos[0], p[1] - world.pos[1])
    )
    return (math.floor(nearest[0]), math.floor(nearest[1]))


def test_nothing_is_done_without_a_generator_or_when_all_is_wired(backend, world):
    pole(world, 2.5, 0.5)
    drill(world, 20.5, 0.5)
    world.inv["small-electric-pole"] = 5
    assert backend.power_repair(step("wait")) == 0 and backend.pole_log == []  # no engine
    assert backend.deviation_note() == ""


def test_the_repair_never_fails_the_step_that_follows(backend, world):
    unwired_world(world)
    world.entities_near = lambda *a, **k: (_ for _ in ()).throw(OSError("torn"))
    assert backend.power_repair(step("wait")) == 0


def test_before_wait_runs_the_guard_and_the_repair(backend, world):
    unwired_world(world)
    boiler(world, {})
    backend.before_wait(step("wait"))
    assert backend.power_topups == 1 and groups_of(world) == 1


def test_a_plan_build_may_remove_one_of_our_bridge_poles(backend, world):
    pole(world, 3.2, 0.2)  # in the way of a furnace at (3, 0), 2x2
    backend.bridge_poles.add((3.2, 0.2))
    pole(world, 30.5, 30.5)  # a plan pole elsewhere: not ours, never touched
    backend.do_place(step("place", entity="stone-furnace", x=3.0, y=0.0))
    names = [(e.name, e.x) for e in world.entities]
    assert ("stone-furnace", 3.0) in names and ("small-electric-pole", 3.2) not in names
    assert ("small-electric-pole", 30.5) in names and (3.2, 0.2) not in backend.bridge_poles


def test_mine_chops_a_tree_whose_trunk_is_past_the_tolerance_of_the_tile_centre(backend, world):
    tree(world, 3.04, 0.5)  # 0.54 from the tile centre
    detail = backend.do_mine(step("mine", x=3.5, y=0.5, tol=0.45))
    assert "mined out 1" in detail
    assert world.inv.get("tree-03", 0) == 1


def furnace(world, fuel, x=12.0, y=0.0):
    world.entities.append(EntityView(0, "Furnace", "stone-furnace", x, y, 0, None, {}, dict(fuel)))


def test_a_dry_furnace_is_fuelled_after_the_boiler(backend, world):
    boiler(world, {})
    furnace(world, {})
    world.inv["coal"] = 40
    assert backend.power_guard() == 2
    assert world.entities[0].contents == {"coal": 20}
    assert world.entities[1].contents == {"coal": 5}


def test_a_fuelled_furnace_is_left_alone(backend, world):
    furnace(world, {"coal": 3})
    assert backend.power_guard() == 0


def test_a_dry_boiler_with_no_coal_in_hand_sends_the_character_to_mine_some(backend, world):
    world.inv["coal"] = 0
    boiler(world, {})
    ore(world, [60.5, 61.5, 59.5], ys=(-0.5, 0.5, 1.5), name="coal")
    assert backend.power_guard() == 1
    assert backend.coal_mined >= 5
    assert world.entities[0].contents.get("coal", 0) >= 5
    assert backend.deviations["coal_mined"] == backend.coal_mined
    assert world.pos == (0.0, 0.0)  # and it walked back to where it was


def test_no_coal_patch_in_the_scan_is_logged_and_not_retried_at_once(backend, world):
    world.inv["coal"] = 0
    boiler(world, {})
    assert backend.power_guard() == 0 and backend.coal_mined == 0
    walks = len(world.walks)
    assert backend.power_guard() == 0  # backed off: no second trip
    assert len(world.walks) == walks


def test_before_wait_walks_back_after_the_repair(backend, world):
    unwired_world(world)
    world.pos = (-30.5, -40.5)
    backend.before_wait(step("wait"))
    assert groups_of(world) == 1
    assert world.walks  # the repair went out to place poles
    assert world.pos == (-30.5, -40.5)


def test_a_failed_walk_back_does_not_fail_the_step(backend, world):
    world.pos = (50.0, 0.0)

    def broken(x, y, tol=1.0):
        raise OSError("lost")

    world.goto = broken
    backend._go_home((0.0, 0.0))  # logged, not raised


def test_the_note_counts_fuel_and_coal(backend):
    backend.power_topups, backend.coal_mined = 3, 40
    assert "3 fuel top-ups, 40 coal mined" in backend.deviation_note()


def test_walk_chops_a_tree_blocking_the_goal_and_retries(backend, world):
    """Seed 9812002 m3-0100: a tree at (48.81, 27.19) blocked all 4 cells around (49.01, 27.04),
    leaving the nearest free spot 1.29 away (> tol 1.0). Chopping it lets the walk finish."""
    tree(world, 48.81, 27.19)

    def blocked_goto(x, y, tol=1.0):
        # While the tree is standing, stop at the nearest free spot 1.29 tiles away.
        if any(e.cls == "Tree" and abs(e.x - 48.81) < 0.2 for e in world.entities):
            world.pos = (49.30, 28.30)
        else:
            world.pos = (x, y)

        class R:
            ticks = 12

        return R()

    world.goto = blocked_goto
    backend.do_walk(step("walk", x=49.01, y=27.04, tol=1.0))
    assert math.hypot(world.pos[0] - 49.01, world.pos[1] - 27.04) <= 1.0
    assert not any(e.cls == "Tree" and abs(e.x - 48.81) < 0.2 for e in world.entities)


def test_walk_chops_a_tree_directly_ahead_when_stopped_short(backend, world):
    tree(world, 1.5, 0.0)

    def stuck_goto(x, y, tol=1.0):
        if any(e.cls == "Tree" and abs(e.x - 1.5) < 0.2 for e in world.entities):
            world.pos = (0.0, 0.0)
        else:
            world.pos = (x, y)

        class R:
            ticks = 10

        return R()

    world.goto = stuck_goto
    backend.do_walk(step("walk", x=20.0, y=0.0, tol=1.0))
    assert world.pos == (20.0, 0.0)
    assert not any(e.cls == "Tree" and abs(e.x - 1.5) < 0.2 for e in world.entities)
