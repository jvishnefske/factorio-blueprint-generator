"""Unit tests for the live action backend (live/actions.py).

The input sequences are driven against a fake GameSession and a fake memory
reader, so the GUI choreography (which slot gets clicked, what closes the
inventory, when ctrl is held) is checked without a game. Whether an action
*worked* is never decided here — that is the engine's read-back — so these
tests assert the sequence and the reported detail, not success.
"""

import contextlib
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from live import actions  # noqa: E402
from live import mission as m  # noqa: E402
from live.engine import BackendError, Engine  # noqa: E402
from live.state import EntityView, Snapshot  # noqa: E402


class FakeSession:
    """Records every synthetic input instead of sending it to an X server.

    It also plays the few rules of the game the hand logic depends on, against
    the FakeState in `game`: E toggles the character screen, a click on an
    inventory slot while it is open picks that stack up, Q and Escape put a
    held stack back, a ctrl+click in the world hands the stack over, a plain
    click in the world places one item - or, with an empty hand, opens
    whatever was clicked - and T opens the technology screen.
    """

    def __init__(self, gui_states=None, slot_filled=True, workdir=None):
        self.calls: list[tuple] = []
        self.gui_states = list(gui_states or [])
        self._filled = slot_filled
        self.display = ":99"
        self.workdir = Path(workdir or "/tmp")
        self.game = None  # the FakeState this session acts on
        self.open = False  # is the character screen up?
        self.ctrl = False
        self.dead_keys: set[str] = set()  # keys the "game" ignores

    def geometry(self):
        return (0, 0, 1280, 720)

    def focus(self):
        self.calls.append(("focus",))

    def key(self, keysym):
        self.calls.append(("key", keysym))
        if keysym in self.dead_keys:
            return
        if keysym == "e":
            self.open = not self.open
        elif keysym == "t":
            self.open = True
        elif keysym == "Escape":
            self.open = False
            if self.game is not None:
                self.game.put_back()
        elif keysym == "q" and self.game is not None:
            self.game.put_back()

    def key_down(self, keysym):
        self.calls.append(("key_down", keysym))
        if keysym == "ctrl":
            self.ctrl = True

    def key_up(self, keysym):
        self.calls.append(("key_up", keysym))
        if keysym == "ctrl":
            self.ctrl = False

    def type_text(self, text):
        self.calls.append(("type", text))

    def mouse_move(self, x, y):
        self.calls.append(("move", x, y))

    def mouse_down(self, button):
        self.calls.append(("down", button))

    def mouse_up(self, button):
        self.calls.append(("up", button))

    def click(self, x, y, button=1, dwell=0.0):
        self.calls.append(("click", x, y, button))
        if self.game is None or button != 1:
            return
        if self.open:
            for slot in range(80):
                if actions.inv_slot_px(slot) == (x, y):
                    self.game.pick(slot)
        elif self.ctrl:
            self.game.cursor = None  # the whole stack goes into the entity
        elif self.game.cursor is not None:
            self.game.use_one()  # a building placed from the stack
        else:
            self.open = True  # an empty-handed click opens the thing clicked

    def _xdotool(self, *args, check=True):
        self.calls.append(("xdotool", *args))
        return ""

    def wait_gui(self, state, timeout=12.0):
        self.calls.append(("wait_gui", state))
        if self.gui_states and self.gui_states.pop(0) == "fail":
            raise RuntimeError(f"GUI never reached {state}")
        if (state == "window") != self.open:
            raise RuntimeError(f"GUI never reached {state} (now {self.gui_state()})")

    def gui_state(self):
        return "window" if self.open else "world"

    def close_guis(self, tries=6):
        self.calls.append(("close_guis",))
        self.open = False

    def slot_filled(self, x, y):
        self.calls.append(("slot_filled", x, y))
        return self._filled

    def icon_in_slot(self, x, y):
        self.calls.append(("icon_in_slot", x, y))
        return self._filled

    def screenshot(self, path):
        self.calls.append(("screenshot", str(path)))
        return Path(path)


class FakePose:
    def __init__(self, x=0.0, y=0.0):
        self.xy = (x, y)

    def read(self):
        return self.xy


class FakeState:
    """Stands in for live/state.State with scripted memory contents."""

    def __init__(self, inventory=None, entities=None, pose=(0.0, 0.0)):
        self.inventory = dict(inventory or {})
        self.entities = list(entities or [])
        self.pose = FakePose(*pose)
        self.reads = 0
        self.cursor = None  # (item, count) on the cursor, as State.cursor_stack()
        self.sticky = False  # a stack that will not go back (a full inventory)
        self.unpickable = False  # clicks on slots do nothing (a GUI in the way)
        self.stack_size = 10**9  # items one inventory slot holds (50 for coal)

    def read_inventory(self):
        self.reads += 1
        return {name: count for name, count in self.inventory.items() if count}

    def read_slots(self):
        return {i: (name, count) for i, (name, count) in enumerate(self.inventory.items()) if count}

    def cursor_stack(self):
        return self.cursor

    def pick(self, slot):
        """A click on inventory slot `slot`: the stack moves to the cursor."""
        names = list(self.inventory)
        if self.unpickable or self.cursor is not None or slot >= len(names):
            return
        name = names[slot]
        if self.inventory[name] > 0:
            take = min(self.inventory[name], self.stack_size)  # one slot's worth
            self.cursor = (name, take)
            self.inventory[name] -= take  # a held stack is not in the inventory array

    def put_back(self):
        if self.cursor is not None and not self.sticky:
            name, count = self.cursor
            self.inventory[name] = self.inventory.get(name, 0) + count
            self.cursor = None

    def use_one(self):
        if self.cursor is not None:
            name, count = self.cursor
            self.cursor = (name, count - 1) if count > 1 else None

    def slot_of(self, item):
        for index, (name, count) in self.read_slots().items():
            if name == item and count > 0:
                return index
        return None

    def entities_near(self, x, y, radius, contents=False):
        return [e for e in self.entities if abs(e.x - x) <= radius and abs(e.y - y) <= radius]

    def snapshot(self, radius=32.0, center=None, contents=False):
        x, y = self.pose.read()
        return Snapshot(
            tick=1000,
            x=x,
            y=y,
            inventory=dict(self.inventory),
            entities=list(self.entities),
        )


def backend(**kw):
    session = kw.pop("session", None) or FakeSession()
    state = kw.pop("state", None) or FakeState()
    clock = {"t": 0.0}

    def fake_sleep(seconds):
        clock["t"] += seconds

    live = actions.LiveBackend(
        session,
        state,
        log=lambda *_: None,
        sleep=fake_sleep,
        clock=lambda: clock["t"],
        **kw,
    )
    session.game = state
    return live, session, state


def step(kind, **params) -> m.Step:
    timeout = params.pop("timeout", 5.0)
    return m.Step(
        id="s", kind=kind, params=params, expect=[m.has_item("nothing", 1)], timeout=timeout
    )


# -- pure geometry -------------------------------------------------------------


def test_inv_slot_px_grid():
    assert actions.inv_slot_px(0) == actions.INV_SLOT0
    assert actions.inv_slot_px(1) == (actions.INV_SLOT0[0] + 31, actions.INV_SLOT0[1])
    assert actions.inv_slot_px(10) == (actions.INV_SLOT0[0], actions.INV_SLOT0[1] + 31)
    assert actions.inv_slot_px(23) == (actions.INV_SLOT0[0] + 3 * 31, actions.INV_SLOT0[1] + 62)


def test_cursor_point_is_the_center_for_every_footprint():
    # 2x2 snaps to the nearest tile corner, and the intended center *is* that
    # corner. Hovering the top-left tile's middle sat on the boundary between
    # two snaps and put a live drill one tile west of its target.
    assert actions.cursor_point((12.0, 4.0), (2, 2)) == (12.0, 4.0)
    # 3x3: the center is a tile center already.
    assert actions.cursor_point((11.5, 5.5), (3, 3)) == (11.5, 5.5)
    # 3x2 boiler: odd in x, even in y.
    assert actions.cursor_point((11.5, 5.0), (3, 2)) == (11.5, 5.0)


def test_screen_mapping_uses_the_measured_scale():
    live, session, state = backend()
    state.pose.xy = (10.0, 10.0)
    assert live.screen((10.0, 10.0)) == (640, 360)
    one_tile = live.screen((11.0, 10.0))
    assert one_tile[0] - 640 == round(actions.PX_PER_TILE)


# -- inventory handling --------------------------------------------------------


def test_hold_clicks_the_slot_memory_reports_and_closes_with_e():
    live, session, state = backend(state=FakeState(inventory={"coal": 5, "stone-furnace": 2}))
    slot = live.hold("stone-furnace")
    assert slot == 1
    assert ("click", *actions.inv_slot_px(1), 1) in session.calls
    # E closes while keeping the stack; Escape would have cancelled it.
    assert ("key", "e") in session.calls
    assert ("key", "Escape") not in session.calls


def test_hold_refuses_when_memory_says_the_item_is_not_there():
    live, session, state = backend(state=FakeState(inventory={"coal": 5}))
    with pytest.raises(BackendError, match="no stone-furnace in the inventory"):
        live.hold("stone-furnace")


def test_hold_is_proven_by_the_cursor_stack_in_memory():
    live, session, state = backend(state=FakeState(inventory={"coal": 5, "stone-furnace": 2}))
    live.hold("stone-furnace")
    assert state.cursor == ("stone-furnace", 2)
    assert not session.open  # back in the world view, the stack still in hand


def test_hold_uses_a_stack_that_is_already_on_the_cursor():
    """Live, 2026-12-11: the game had been saved with two furnaces in hand.
    They are not in the inventory array, the bot looked only there, and the
    run stopped on "no stone-furnace in the inventory"."""
    state = FakeState(inventory={"coal": 5})
    state.cursor = ("stone-furnace", 2)
    live, session, _ = backend(state=state)
    assert live.hold("stone-furnace") is None
    assert not [c for c in session.calls if c[0] in ("click", "key")]


def test_hold_puts_a_different_stack_back_first():
    state = FakeState(inventory={"coal": 0, "stone-furnace": 2})
    state.cursor = ("coal", 5)
    live, session, _ = backend(state=state)
    live.hold("stone-furnace")
    assert state.cursor == ("stone-furnace", 2) and state.inventory["coal"] == 5
    assert session.calls.index(("key", "q")) < session.calls.index(("key", "e"))


def test_hold_starts_over_from_the_world_view_when_the_click_picks_nothing():
    """A click that did not land is not answered with another E (it toggles):
    the bot goes back to the world view, reads the slot again, and retries -
    a bounded number of times."""
    state = FakeState(inventory={"stone-furnace": 2})
    state.unpickable = True
    live, session, _ = backend(state=state)
    with pytest.raises(BackendError, match="could not pick up stone-furnace"):
        live.hold("stone-furnace")
    clicks = [c for c in session.calls if c[0] == "click"]
    assert len(clicks) == actions.HOLD_TRIES
    assert session.calls.count(("close_guis",)) == actions.HOLD_TRIES
    assert not session.open


def test_open_inventory_never_presses_e_twice_on_a_guess():
    """The loop two live runs died in: the screen was open, the sensor said
    it was not, and every retry pressed E again - closing it. Now a miss goes
    back to the world view (read back) before E is pressed again."""
    session = FakeSession(gui_states=["fail"])  # the first wait does not see it
    live, session, _ = backend(session=session)
    live.open_inventory()
    assert session.open
    keys = [c for c in session.calls if c in (("key", "e"), ("close_guis",))]
    assert keys == [("key", "e"), ("close_guis",), ("key", "e")]


def test_open_inventory_gives_up_in_the_world_view():
    session = FakeSession(gui_states=["fail", "fail"])
    live, session, _ = backend(session=session)
    with pytest.raises(actions.GuiTimeout, match="never opened"):
        live.open_inventory()
    assert not session.open
    assert session.calls.count(("key", "e")) == 2


def test_close_inventory_reads_the_state_before_every_e():
    live, session, _ = backend()
    live.close_inventory()  # already closed: nothing to press
    assert session.calls == []
    session.key("e")
    live.close_inventory()
    assert not session.open and session.calls.count(("key", "e")) == 2
    session.key("e")
    session.dead_keys.add("e")
    with pytest.raises(BackendError, match="could not close the inventory"):
        live.close_inventory()


# -- primitives ----------------------------------------------------------------


def crafting_state(item, per_read=1, start=0, after_reads=0):
    """A FakeState whose inventory gains `per_read` of `item` on each read,
    once `after_reads` reads have gone by - a crafting queue delivering."""
    state = FakeState(inventory={item: start} if start else {})
    real = state.read_inventory
    seen = {"n": 0}

    def read():
        seen["n"] += 1
        if seen["n"] > after_reads + 1:  # the first read is the "before"
            state.inventory[item] = state.inventory.get(item, 0) + per_read
        return real()

    state.read_inventory = read
    return state


def test_craft_searches_the_recipe_clicks_and_waits_for_the_items():
    state = crafting_state("stone-furnace")
    live, session, _ = backend(state=state)
    detail = live.do_craft(step("craft", item="stone-furnace", count=2, timeout=60.0))
    assert ("type", "stone furnace") in session.calls
    assert session.calls.count(("click", *actions.FIRST_RECIPE_SLOT, 1)) == 2
    assert "crafted 2x stone-furnace (2 crafts)" in detail
    assert ("close_guis",) in session.calls


def test_craft_clicks_the_result_slot_the_step_names():
    """Live m5-0556 (run-20261214-064456): "inserter" lists the burner
    inserter first, and clicking the first result crafted burner inserters.
    The step's slot (column, row) moves the click by the grid pitch (30 px
    on the video)."""
    state = crafting_state("inserter")
    live, session, _ = backend(state=state)
    detail = live.do_craft(step("craft", item="inserter", count=2, slot=[1, 0], timeout=60.0))
    at = (actions.FIRST_RECIPE_SLOT[0] + 30, actions.FIRST_RECIPE_SLOT[1])
    assert session.calls.count(("click", *at, 1)) == 2
    assert ("click", *actions.FIRST_RECIPE_SLOT, 1) not in session.calls
    assert "crafted 2x inserter" in detail


def test_a_one_item_craft_spends_under_two_seconds_in_fixed_pauses():
    """Measured live: 3.05 s of the 4.9 s a craft took were fixed sleeps
    (live/runs/m3/timing-before.json). The pauses are named constants now;
    this keeps their sum from creeping back up unnoticed."""
    state = crafting_state("stone-furnace")
    slept = []
    live, _session, _ = backend(state=state)
    real = live.sleep
    live.sleep = lambda seconds: (slept.append(seconds), real(seconds))[1]
    live.do_craft(step("craft", item="stone-furnace", count=1, timeout=60.0))
    assert sum(slept) < 2.0
    pauses = (
        actions.CRAFT_OPEN_SETTLE
        + actions.CRAFT_SEARCH_SETTLE
        + actions.CRAFT_FILTER_SETTLE
        + actions.CRAFT_CLICK_GAP
    )
    assert pauses <= sum(slept) + 1e-9


def test_observe_reads_again_after_a_torn_read_of_game_memory():
    live, _session, state = backend()
    real = state.snapshot
    calls = {"n": 0}

    def flaky(**kw):
        calls["n"] += 1
        if calls["n"] < 3:
            raise OverflowError("Python int too large to convert to C long")
        return real(**kw)

    state.snapshot = flaky
    assert live.observe() is not None and calls["n"] == 3
    calls["n"] = -10  # never recovers: the error is not swallowed forever
    with pytest.raises(OverflowError):
        live.observe()


def test_craft_clicks_once_per_craft_not_once_per_item():
    """A craft of copper cable makes two. Thirty clicks for thirty cables
    would have spent thirty plates where the plan budgeted fifteen."""
    state = crafting_state("copper-cable", per_read=2)
    live, session, _ = backend(state=state)
    detail = live.do_craft(step("craft", item="copper-cable", count=30, timeout=60.0))
    assert session.calls.count(("click", *actions.FIRST_RECIPE_SLOT, 1)) == 15
    assert "crafted 30x copper-cable (15 crafts)" in detail
    assert actions._result_amount("copper-cable", "copper-cable") == 2
    assert actions._result_amount("no-such-recipe", "x") == 1


def test_craft_waits_out_a_slow_queue_instead_of_failing_the_read_back():
    """The items arrive seconds after the clicks; the step must still be
    reported as crafted, or the engine's retry queues the order again."""
    state = crafting_state("automation-science-pack", after_reads=20)
    live, _, _ = backend(state=state)
    detail = live.do_craft(step("craft", item="automation-science-pack", count=3, timeout=600.0))
    assert "crafted 3x" in detail


def test_craft_reports_a_queue_that_never_delivers():
    live, session, _ = backend(state=FakeState(inventory={}))
    detail = live.do_craft(step("craft", item="stone-furnace", count=2, timeout=600.0))
    assert "only 0/2 arrived" in detail


def test_craft_wait_is_bounded_by_the_step_timeout():
    state = crafting_state("iron-gear-wheel", after_reads=10**9)
    live, _, _ = backend(state=state)
    detail = live.do_craft(step("craft", item="iron-gear-wheel", count=1, timeout=5.0))
    assert "only 0/1 arrived" in detail


def test_craft_reports_an_empty_search_instead_of_clicking():
    session = FakeSession(slot_filled=False)
    live, session, _ = backend(session=session)
    detail = live.do_craft(step("craft", item="nonsense-item", count=1))
    assert "showed no result" in detail
    assert ("click", *actions.FIRST_RECIPE_SLOT, 1) not in session.calls


def test_craft_sees_a_thin_dark_icon_slot_filled_misses():
    """m5-0818-craft (run-20261231-142220): the small electric pole was the
    search's first result, but slot_filled's four probes all fell on the dark
    slot background, and four recoveries reported "no result"."""

    class ThinIcon(FakeSession):
        def slot_filled(self, x, y):
            self.calls.append(("slot_filled", x, y))
            return False

    state = crafting_state("small-electric-pole", per_read=2)
    live, session, _ = backend(session=ThinIcon(), state=state)
    detail = live.do_craft(step("craft", item="small-electric-pole", count=4, timeout=60.0))
    assert ("icon_in_slot", *actions.FIRST_RECIPE_SLOT) in session.calls
    assert session.calls.count(("click", *actions.FIRST_RECIPE_SLOT, 1)) == 2
    assert "crafted 4x small-electric-pole (2 crafts)" in detail


def test_place_holds_the_item_rotates_and_clicks_the_cursor_tile():
    state = FakeState(inventory={"stone-furnace": 2}, pose=(10.0, 10.0))
    live, session, _ = backend(state=state)
    detail = live.do_place(step("place", entity="stone-furnace", x=12.0, y=10.0, direction=8))
    rotates = [c for c in session.calls if c == ("key", "r")]
    assert len(rotates) == 2  # direction 8 = two quarter turns
    want = live.screen(actions.cursor_point((12.0, 10.0), (2, 2)))
    assert ("click", want[0], want[1], 1) in session.calls
    # The rest of the stack goes back, and memory confirms the hand is empty.
    assert ("key", "q") in session.calls
    assert state.cursor is None and state.inventory["stone-furnace"] == 1
    assert "stone-furnace" in detail


def test_placing_the_last_one_leaves_nothing_to_clear_and_presses_no_q():
    state = FakeState(inventory={"stone-furnace": 1}, pose=(10.0, 10.0))
    live, session, _ = backend(state=state)
    live.do_place(step("place", entity="stone-furnace", x=12.0, y=10.0))
    assert state.cursor is None
    assert ("key", "q") not in session.calls


def landing_click(session, state, landed):
    """Make a world click with a building in hand put `landed` on the map."""
    click = session.click

    def placing_click(x, y, button=1, dwell=0.0):
        holding = state.cursor is not None and not session.open
        click(x, y, button, dwell)
        if holding and button == 1 and landed not in state.entities:
            state.entities.append(landed)

    session.click = placing_click


def mining_takes_back(session, state):
    """Make a held right button mine whatever the fake map holds."""
    down = session.mouse_down

    def mouse_down(button):
        down(button)
        if button == 3:
            for e in list(state.entities):
                state.entities.remove(e)
                state.inventory[e.name] = state.inventory.get(e.name, 0) + 1

    session.mouse_down = mouse_down


def test_place_counts_its_turns_from_a_fresh_pick_up():
    """Measured live (lab, 2026-12-12): the game forgets R the moment the stack
    leaves the cursor. A boiler still in hand from a failed attempt has that
    attempt's turns on it; pressing R twice more would face it north again."""
    state = FakeState(inventory={"boiler": 0}, pose=(10.0, 10.0))
    state.cursor = ("boiler", 1)
    live, session, _ = backend(state=state)
    live.do_place(step("place", entity="boiler", x=13.5, y=10.0, direction=8))
    keys = [c[1] for c in session.calls if c[0] == "key"]
    assert keys.index("q") < keys.index("r")  # put back before any turn
    assert keys.count("r") == 2


def test_place_never_turns_a_building_the_game_orients_itself():
    """Lab, 2026-12-12: an offshore pump faced the water whatever R had been
    pressed; the mission's direction is the site's, read back, not keyed in."""
    state = FakeState(inventory={"offshore-pump": 1}, pose=(10.0, 10.0))
    live, session, _ = backend(state=state)
    live.do_place(step("place", entity="offshore-pump", x=12.5, y=10.5, direction=12))
    assert ("key", "r") not in session.calls


def test_a_building_that_landed_off_its_tile_is_mined_back_and_reported():
    state = FakeState(inventory={"boiler": 1}, pose=(10.0, 10.0))
    live, session, _ = backend(state=state)
    astray = EntityView(ptr=1, cls="Boiler", name="boiler", x=13.0, y=10.5, direction=4)
    landing_click(session, state, astray)
    mining_takes_back(session, state)
    with pytest.raises(BackendError, match=r"landed at \(13.0, 10.5\) facing 4.*taken back"):
        live.do_place(step("place", entity="boiler", x=13.5, y=10.0, direction=4))
    assert state.entities == [] and state.inventory["boiler"] == 1


def test_a_building_facing_the_wrong_way_is_mined_back_and_reported():
    state = FakeState(inventory={"offshore-pump": 1}, pose=(10.0, 10.0))
    live, session, _ = backend(state=state)
    pump = EntityView(ptr=1, cls="OffshorePump", name="offshore-pump", x=12.5, y=10.5, direction=12)
    landing_click(session, state, pump)
    mining_takes_back(session, state)
    with pytest.raises(BackendError, match="facing 12.*facing 8: taken back"):
        live.do_place(step("place", entity="offshore-pump", x=12.5, y=10.5, direction=8))
    assert state.inventory["offshore-pump"] == 1


def test_a_building_that_landed_as_asked_stays():
    state = FakeState(inventory={"boiler": 1, "steam-engine": 1}, pose=(10.0, 10.0))
    live, session, _ = backend(state=state)
    neighbour = EntityView(ptr=1, cls="Boiler", name="boiler", x=13.5, y=13.0, direction=0)
    state.entities.append(neighbour)  # an older boiler next door is not this step's business
    boiler = EntityView(ptr=2, cls="Boiler", name="boiler", x=13.0, y=10.5, direction=4)
    landing_click(session, state, boiler)
    live.do_place(step("place", entity="boiler", x=13.0, y=10.5, direction=4))
    assert state.entities == [neighbour, boiler]
    assert ("down", 3) not in session.calls


def test_a_facing_is_not_judged_when_the_mission_did_not_ask_for_one():
    """Direction 0 is "whatever" in the step's read-back too: a chest stores
    none, and a pole's field is not a facing."""
    state = FakeState(inventory={"small-electric-pole": 1}, pose=(10.0, 10.0))
    live, session, _ = backend(state=state)
    pole = EntityView(
        ptr=1, cls="ElectricPole", name="small-electric-pole", x=12.5, y=10.5, direction=6
    )
    landing_click(session, state, pole)
    live.do_place(step("place", entity="small-electric-pole", x=12.5, y=10.5))
    assert state.entities == [pole]


def test_rotate_hovers_then_presses_r():
    live, session, state = backend(state=FakeState(pose=(0.0, 0.0)))
    live.do_rotate(step("rotate", x=4.0, y=0.0, steps=3))
    assert session.calls.count(("key", "r")) == 3
    assert ("move", *live.screen((4.0, 0.0))) in session.calls


def test_mine_holds_right_click_until_the_entity_is_gone():
    tree = EntityView(ptr=1, cls="Tree", name="tree-01", x=3.5, y=0.5)
    state = FakeState(entities=[tree])
    live, session, _ = backend(state=state)

    original = state.entities_near
    calls = {"n": 0}

    def vanishing(x, y, radius, contents=False):
        calls["n"] += 1
        if calls["n"] >= 2:
            state.entities = []
        return original(x, y, radius, contents)

    state.entities_near = vanishing
    detail = live.do_mine(step("mine", x=3.5, y=0.5, tol=0.5, timeout=10.0))
    assert ("down", 3) in session.calls and ("up", 3) in session.calls
    assert "mined out" in detail


def test_mine_stops_when_the_tree_is_gone_even_though_a_stump_took_its_place():
    """Live: felling a tree leaves a stump on the same spot. Waiting for an
    empty tile held the mining button for the full timeout, every tree."""
    tree = EntityView(ptr=1, cls="Tree", name="tree-04", x=3.5, y=0.5)
    stump = EntityView(ptr=2, cls="Corpse", name="tree-04-stump", x=3.5, y=0.5)
    state = FakeState(entities=[tree])
    live, session, _ = backend(state=state)
    original = state.entities_near
    calls = {"n": 0}

    def felled(x, y, radius, contents=False):
        calls["n"] += 1
        if calls["n"] >= 3:
            state.entities = [stump]
        return original(x, y, radius, contents)

    state.entities_near = felled
    detail = live.do_mine(step("mine", x=3.5, y=0.5, tol=0.5, mine_timeout=60.0))
    assert "mined out" in detail
    assert calls["n"] == 3  # it did not wait out the timeout


def test_mine_aimed_off_the_trunk_watches_the_trunk():
    """A tree whose trunk lies in the box of the tree in front is clicked
    higher up (live m5-0724): the cursor goes to x/y, the tree watched is the
    one at tx/ty, even though nothing stands within tol of the cursor."""
    tree = EntityView(ptr=1, cls="Tree", name="tree-04", x=3.5, y=0.5)
    state = FakeState(pose=(0.0, 0.0), entities=[tree])
    live, session, _ = backend(state=state)
    original = state.entities_near
    calls = {"n": 0}

    def felled(x, y, radius, contents=False):
        calls["n"] += 1
        if calls["n"] >= 2:
            state.entities = []
        return original(x, y, radius, contents)

    state.entities_near = felled
    detail = live.do_mine(step("mine", x=4.0, y=-1.0, tx=3.5, ty=0.5, tol=0.45, mine_timeout=10.0))
    assert "mined out" in detail
    assert ("move", *live.screen((4.0, -1.0))) in session.calls
    assert ("move", *live.screen((3.5, 0.5))) not in session.calls


def test_mine_with_nothing_there_does_not_hold_the_button():
    live, session, _ = backend(state=FakeState(entities=[]))
    assert "nothing to mine" in live.do_mine(step("mine", x=3.5, y=0.5))
    assert ("down", 3) not in session.calls


def test_mine_reports_a_target_that_never_disappears():
    tree = EntityView(ptr=1, cls="Tree", name="tree-01", x=3.5, y=0.5)
    live, session, _ = backend(state=FakeState(entities=[tree]))
    detail = live.do_mine(step("mine", x=3.5, y=0.5, tol=0.5, mine_timeout=2.0))
    assert "still something" in detail
    assert ("up", 3) in session.calls  # the button is always released


def test_mine_resource_stops_once_the_count_has_risen():
    state = FakeState(inventory={"iron-ore": 0}, pose=(0.0, 0.0))
    live, session, _ = backend(state=state)

    real = state.read_inventory

    def rising():
        state.inventory["iron-ore"] = state.inventory.get("iron-ore", 0) + 2
        return real()

    state.read_inventory = rising
    detail = live.do_mine_resource(
        step("mine_resource", resource="iron-ore", count=4, x=1.5, y=0.5, timeout=5.0)
    )
    assert ("down", 3) in session.calls and ("up", 3) in session.calls
    assert "iron-ore" in detail


def test_mine_resource_moves_to_the_next_tile_when_one_runs_dry():
    """Live: an edge tile held 12 ore, the order was 13, and the button stayed
    down on bare ground until the timeout. The next tile in reach has more."""
    ore = [
        EntityView(ptr=1, cls="ResourceEntity", name="iron-ore", x=1.5, y=0.5),
        EntityView(ptr=2, cls="ResourceEntity", name="iron-ore", x=1.5, y=1.5),
        EntityView(ptr=3, cls="ResourceEntity", name="coal", x=0.5, y=1.5),
        EntityView(ptr=4, cls="ResourceEntity", name="iron-ore", x=9.5, y=9.5),  # out of reach
    ]
    state = FakeState(inventory={}, entities=ore, pose=(0.5, 0.5))
    live, session, _ = backend(state=state)
    assert live.resource_tiles("iron-ore", (1.5, 0.5)) == [(1.5, 0.5), (1.5, 1.5)]

    yields = {(1.5, 0.5): 2, (1.5, 1.5): 50}  # ore left in each tile
    where = {"tile": None}
    real_move = session.mouse_move

    def mouse_move(x, y):
        real_move(x, y)
        for tile in yields:
            if live.screen(tile) == (x, y):
                where["tile"] = tile

    session.mouse_move = mouse_move
    real_read = state.read_inventory
    held = {"down": False}
    session.mouse_down = lambda b: held.__setitem__("down", True)
    session.mouse_up = lambda b: held.__setitem__("down", False)

    def read():
        tile = where["tile"]
        if held["down"] and tile is not None and yields[tile] > 0:
            yields[tile] -= 1
            state.inventory["iron-ore"] = state.inventory.get("iron-ore", 0) + 1
        return real_read()

    state.read_inventory = read
    detail = live.do_mine_resource(
        step("mine_resource", resource="iron-ore", count=5, x=1.5, y=0.5, timeout=120.0)
    )
    assert "mined 5x iron-ore from 2 tile(s)" in detail
    assert yields == {(1.5, 0.5): 0, (1.5, 1.5): 47}
    assert held["down"] is False


def test_mine_resource_reports_a_patch_that_is_out_of_ore():
    ore = [EntityView(ptr=1, cls="ResourceEntity", name="iron-ore", x=1.5, y=0.5)]
    state = FakeState(inventory={}, entities=ore, pose=(0.5, 0.5))
    live, session, _ = backend(state=state)
    detail = live.do_mine_resource(
        step("mine_resource", resource="iron-ore", count=5, x=1.5, y=0.5, timeout=600.0)
    )
    assert "mined 0/5x iron-ore from 1 tile(s)" in detail
    assert ("up", 3) in session.calls


class TeleportMover:
    def __init__(self, state):
        self.state = state
        self.trips = []

    def goto(self, x, y, tol=1.0):
        self.trips.append((x, y))
        self.state.pose.xy = (x, y)


def ore_block(x0, y0, n, name="iron-ore"):
    return [
        EntityView(
            ptr=100 + i * n + j, cls="ResourceEntity", name=name, x=x0 + i + 0.5, y=y0 + j + 0.5
        )
        for i in range(n)
        for j in range(n)
    ]


def test_richer_spot_is_the_nearest_tile_inside_a_patch():
    state = FakeState(entities=ore_block(10, 10, 5), pose=(0.5, 0.5))
    live, _, _ = backend(state=state)
    assert live.richer_spot("iron-ore") == (11.5, 11.5)  # the nearest fully surrounded tile
    assert live.richer_spot("copper-ore") is None
    lone = FakeState(
        entities=[EntityView(ptr=1, cls="ResourceEntity", name="coal", x=3.5, y=0.5)],
        pose=(0.5, 0.5),
    )
    live, _, _ = backend(state=lone)
    assert live.richer_spot("coal") == (3.5, 0.5)  # no interior: any tile will do


def test_mine_resource_walks_into_the_patch_when_reach_is_empty_then_returns():
    """Live: the nearest ore tile was a lone edge tile with 12 ore. With it
    gone there was nothing in reach, and every retry mined 0/13."""
    edge = EntityView(ptr=1, cls="ResourceEntity", name="iron-ore", x=1.5, y=0.5)
    state = FakeState(inventory={}, entities=[edge, *ore_block(20, 20, 5)], pose=(0.5, 0.5))
    mover = TeleportMover(state)
    live, session, _ = backend(state=state, mover=mover)
    held = {"down": False}
    session.mouse_down = lambda b: held.__setitem__("down", True)
    session.mouse_up = lambda b: held.__setitem__("down", False)
    real_read = state.read_inventory

    def read():
        # only the thick patch yields anything
        if held["down"] and state.pose.read()[0] > 10:
            state.inventory["iron-ore"] = state.inventory.get("iron-ore", 0) + 1
        return real_read()

    state.read_inventory = read
    detail = live.do_mine_resource(
        step("mine_resource", resource="iron-ore", count=4, x=1.5, y=0.5, timeout=300.0)
    )
    assert "mined 4x iron-ore" in detail
    assert mover.trips[0] == (21.5, 21.5)  # into the patch
    assert mover.trips[-1] == (0.5, 0.5)  # and back to where the mission left us
    assert state.pose.read() == (0.5, 0.5)


def test_mine_resource_walks_into_reach_of_a_tile_it_cannot_reach():
    """Live m5-0223 (run-20261214-025002): the resumed character stood 14
    tiles east of the copper tile; the fallback aimed the mouse at x=-33 and
    every attempt died in xdotool. The step now walks to the tile first."""
    ore = ore_block(24, 104, 3, name="copper-ore")
    state = FakeState(inventory={}, entities=ore, pose=(39.49, 103.89))
    mover = TeleportMover(state)
    live, session, _ = backend(state=state, mover=mover)
    held = {"down": False}
    session.mouse_down = lambda b: held.__setitem__("down", True)
    session.mouse_up = lambda b: held.__setitem__("down", False)
    real_read = state.read_inventory

    def read():
        if held["down"]:
            state.inventory["copper-ore"] = state.inventory.get("copper-ore", 0) + 1
        return real_read()

    state.read_inventory = read
    detail = live.do_mine_resource(
        step("mine_resource", resource="copper-ore", count=3, x=25.5, y=105.5, timeout=300.0)
    )
    assert "mined 3x copper-ore" in detail
    assert mover.trips == [(25.5, 105.5)]  # in, and no "home" 14 tiles off
    moves = [c for c in session.calls if c[0] == "move"]
    assert moves and all(c[1] >= 0 and c[2] >= 0 for c in moves)


def test_mine_resource_without_a_mover_refuses_a_tile_out_of_reach():
    state = FakeState(inventory={}, entities=ore_block(24, 104, 3), pose=(39.49, 103.89))
    live, session, _ = backend(state=state)
    with pytest.raises(BackendError, match="out of reach"):
        live.do_mine_resource(
            step("mine_resource", resource="iron-ore", count=3, x=25.5, y=105.5, timeout=5.0)
        )
    assert ("down", 3) not in session.calls


def test_mine_resource_gives_up_after_bounded_relocations():
    state = FakeState(inventory={}, entities=ore_block(20, 20, 5), pose=(0.5, 0.5))
    mover = TeleportMover(state)
    live, _, _ = backend(state=state, mover=mover)
    detail = live.do_mine_resource(
        step("mine_resource", resource="iron-ore", count=4, x=1.5, y=0.5, timeout=10**6)
    )
    assert "mined 0/4x" in detail
    assert len(mover.trips) == actions.MINE_RELOCATIONS + 1  # the moves, then home


def test_resource_tiles_falls_back_to_the_requested_tile():
    live, _, _ = backend(state=FakeState(pose=(0.0, 0.0)))
    assert live.resource_tiles("coal", (3.5, 4.5)) == [(3.5, 4.5)]


def test_mine_resource_needs_a_tile():
    live, _, _ = backend()
    with pytest.raises(BackendError, match="needs the tile"):
        live.do_mine_resource(step("mine_resource", resource="coal", count=1))


def test_insert_of_the_whole_holding_ctrl_clicks_the_stack():
    """Asking for at least what we hold: one ctrl+click hands the stack over."""
    state = FakeState(inventory={"coal": 10}, pose=(0.0, 0.0))
    live, session, _ = backend(state=state)
    detail = live.do_insert(step("insert", x=2.0, y=0.0, item="coal", count=10))
    assert ("key_down", "ctrl") in session.calls and ("key_up", "ctrl") in session.calls
    assert ("key_down", "z") not in session.calls
    assert "ctrl-clicked" in detail
    # The cursor is parked on the target before the press, as placement does.
    assert ("move", *live.screen((2.0, 0.0))) in session.calls


def test_inserting_more_than_one_stack_takes_a_ctrl_click_per_stack():
    """Live (run-20261212-112517, m5-0233): 100 coal is two stacks of 50, one
    ctrl+click moves one stack, so the step 'failed' twice with 50 moved
    each time before the supervisor noticed the chest held 100."""
    state = FakeState(inventory={"coal": 100}, pose=(0.0, 0.0))
    state.stack_size = 50
    live, session, _ = backend(state=state)
    detail = live.do_insert(step("insert", x=2.0, y=0.0, item="coal", count=100))
    assert state.read_inventory().get("coal", 0) == 0
    assert session.calls.count(("key_down", "ctrl")) == 2
    assert "100/100" in detail


def test_insert_without_a_count_means_everything():
    state = FakeState(inventory={"coal": 80}, pose=(0.0, 0.0))
    live, session, _ = backend(state=state)
    detail = live.do_insert(step("insert", x=2.0, y=0.0, item="coal"))
    assert ("key_down", "ctrl") in session.calls
    assert "ctrl-clicked" in detail


def dropping_state(inventory, lose_first=0):
    """A FakeState whose inventory loses one item per Z press (after `lose_first`
    presses the game swallowed), the way the real drop key behaves."""
    state = FakeState(inventory=inventory, pose=(0.0, 0.0))
    state.lost = lose_first
    return state


def drop_backend(state, item="coal"):
    live, session, _ = backend(state=state)
    original = session.key_up

    def key_up(keysym):
        original(keysym)
        if keysym == "z":
            if state.lost > 0:
                state.lost -= 1
            elif state.cursor is not None and state.cursor[0] == item:
                state.use_one()  # the drop key hands over one item from the cursor

    session.key_up = key_up
    return live, session


def test_insert_of_part_of_a_stack_drops_exactly_that_many():
    """Live: ctrl+click fuelled the drill with all six coal and left none for
    the furnace. A partial insert is one drop-key press per item."""
    state = dropping_state({"coal": 6})
    live, session = drop_backend(state)
    detail = live.do_insert(step("insert", x=2.0, y=0.0, item="coal", count=3))
    assert session.calls.count(("key_down", "z")) == 3
    assert ("key_down", "ctrl") not in session.calls
    assert state.inventory["coal"] == 3
    assert "dropped 3/3x coal" in detail
    assert ("key", "q") in session.calls  # the rest of the stack goes back


def boiler_holding(coal):
    # As state.entity_contents reports it: everything held, and the fuel part.
    return EntityView(
        ptr=7,
        cls="Boiler",
        name="boiler",
        x=2.0,
        y=0.0,
        contents={"coal": coal},
        fuel={"coal": coal},
    )


def test_a_fill_to_insert_tops_up_only_what_the_boiler_is_missing():
    """Live m5-0454 (run-20261214-041136): the boiler ran dry because the plan
    could not know what it burnt. A top-up reads the boiler and puts in the
    difference to `fill_to`, at most `count`."""
    state = dropping_state({"coal": 30})
    state.entities = [boiler_holding(35)]
    live, session = drop_backend(state)
    detail = live.do_insert(step("insert", x=2.0, y=0.0, item="coal", count=30, fill_to=40))
    assert session.calls.count(("key_down", "z")) == 5
    assert state.inventory["coal"] == 25
    assert "dropped 5/5x coal" in detail


def test_a_fill_to_insert_never_puts_in_more_than_its_count():
    state = dropping_state({"coal": 50})
    state.entities = [boiler_holding(0)]
    live, session = drop_backend(state)
    live.do_insert(step("insert", x=2.0, y=0.0, item="coal", count=30, fill_to=40))
    assert session.calls.count(("key_down", "z")) == 30


def test_a_full_boiler_gets_nothing():
    state = dropping_state({"coal": 30})
    state.entities = [boiler_holding(44)]
    live, session = drop_backend(state)
    detail = live.do_insert(step("insert", x=2.0, y=0.0, item="coal", count=30, fill_to=40))
    assert "already holds coal=44>=40" in detail
    assert ("key_down", "z") not in session.calls and ("key_down", "ctrl") not in session.calls
    assert state.inventory["coal"] == 30


def test_a_fill_to_insert_without_a_readable_target_is_a_backend_error():
    state = dropping_state({"coal": 30})
    live, _ = drop_backend(state)
    with pytest.raises(BackendError, match="cannot read"):
        live.do_insert(step("insert", x=2.0, y=0.0, item="coal", count=30, fill_to=40))


def test_every_drop_press_happens_inside_the_precise_context_and_nothing_else_does():
    """Fast mode slows the game to speed 1 for exactly the drop-key presses
    (a press hands over 0 or 2 items at speed >= 4, live/fastmode.py)."""
    state = dropping_state({"coal": 6})
    live, session = drop_backend(state)
    inside = {"now": False, "entered": 0}

    @contextlib.contextmanager
    def precise():
        inside["now"] = True
        inside["entered"] += 1
        session.calls.append(("precise", "enter"))
        try:
            yield
        finally:
            inside["now"] = False
            session.calls.append(("precise", "exit"))

    live.precise = precise
    live.do_insert(step("insert", x=2.0, y=0.0, item="coal", count=3))
    assert inside["entered"] == 1 and state.inventory["coal"] == 3
    enter = session.calls.index(("precise", "enter"))
    leave = session.calls.index(("precise", "exit"))
    presses = [
        i for i, c in enumerate(session.calls) if c[:2] in (("key_down", "z"), ("key_up", "z"))
    ]
    assert presses and all(enter < i < leave for i in presses)
    # the walk, the pick-up and the hand clearing happen at the run's speed
    assert ("key", "q") in session.calls[leave:]


def test_a_whole_stack_insert_needs_no_precise_context():
    state = FakeState(inventory={"coal": 5}, pose=(0.0, 0.0))
    live, session, _ = backend(state=state)

    def refuse():
        raise AssertionError("a ctrl+click moves a whole stack whatever the speed")

    live.precise = refuse
    live.do_insert(step("insert", x=2.0, y=0.0, item="coal", count=5))


def test_the_default_precise_context_does_nothing():
    live, _, _ = backend()
    with live.precise():
        pass


def test_insert_recounts_and_tops_up_when_the_game_swallows_a_press():
    state = dropping_state({"coal": 6}, lose_first=1)
    live, session = drop_backend(state)
    detail = live.do_insert(step("insert", x=2.0, y=0.0, item="coal", count=3))
    assert state.inventory["coal"] == 3
    assert session.calls.count(("key_down", "z")) == 4  # 3, then 1 more
    assert "dropped 3/3x" in detail


def test_insert_counts_the_cursor_and_stops_when_a_press_hands_over_two():
    """Live x10, run-20261214-142137 m5-1097: inside precise() one press
    handed over two gears, the loop pressed 20 times for 20 and 21 went in;
    the second assembler got 19 and made only 3 of its 4 drills (m5-1105).
    The presses stop when the cursor count says the order is complete."""
    state = dropping_state({"iron-gear-wheel": 40})
    live, session = drop_backend(state, item="iron-gear-wheel")
    original = session.key_up
    presses = {"n": 0}

    def key_up(keysym):
        original(keysym)
        if keysym == "z":
            presses["n"] += 1
            if presses["n"] == 3:
                state.use_one()  # this press hands over a second gear

    session.key_up = key_up
    detail = live.do_insert(step("insert", x=2.0, y=0.0, item="iron-gear-wheel", count=20))
    assert state.inventory["iron-gear-wheel"] == 20
    assert session.calls.count(("key_down", "z")) == 19
    assert "dropped 20/20x" in detail


def refilling_hand(ore: int, double_at: int):
    """A drop-key backend whose hand refills from the inventory when it runs
    out (the game does), and whose press number `double_at` hands over two."""
    state = dropping_state({"copper-ore": ore})
    state.stack_size = 50
    live, session = drop_backend(state, item="copper-ore")
    original = session.key_up
    presses = {"n": 0}

    def key_up(keysym):
        original(keysym)
        if keysym == "z":
            presses["n"] += 1
            if presses["n"] == double_at:
                state.use_one()
            if state.cursor is None and state.inventory.get("copper-ore"):
                take = min(state.inventory["copper-ore"], state.stack_size)
                state.cursor = ("copper-ore", take)
                state.inventory["copper-ore"] -= take

    session.key_up = key_up
    return state, live


def carried(state, item="copper-ore"):
    held = state.cursor[1] if state.cursor and state.cursor[0] == item else 0
    return state.read_inventory().get(item, 0) + held


def test_insert_counts_across_the_hand_refilling_from_the_inventory():
    """Live x10, run-20261214-143935 m5-1128: 86 of 50 copper ore went in.
    When the cursor stack runs out the game refills the hand from the
    inventory, so a count off the cursor alone starts over; the count is
    inventory plus cursor."""
    state, live = refilling_hand(86, double_at=2)
    detail = live.do_insert(step("insert", x=2.0, y=0.0, item="copper-ore", count=50))
    assert carried(state) == 36
    assert "dropped 50/50x" in detail
    # An order larger than the stack in the hand: 60 of 86.
    state, live = refilling_hand(86, double_at=0)
    detail = live.do_insert(step("insert", x=2.0, y=0.0, item="copper-ore", count=60))
    assert carried(state) == 26
    assert "dropped 60/60x" in detail


def test_a_press_that_shows_late_is_not_pressed_again():
    """Live x10, run-20261214-150100 m5-1096: 13 of 12 circuits. A press
    whose count had not shown in memory within 0.3 s was taken for a
    swallowed one and pressed again. Here each press shows after 0.5 s."""
    state = FakeState(inventory={"electronic-circuit": 30}, pose=(0.0, 0.0))
    live, session, _ = backend(state=state)
    due: list[float] = []
    original = session.key_up

    def key_up(keysym):
        original(keysym)
        if keysym == "z":
            due.append(live.clock() + 0.5)

    def cursor_stack():
        while due and due[0] <= live.clock():
            due.pop(0)
            state.use_one()
        return state.cursor

    session.key_up = key_up
    state.cursor_stack = cursor_stack
    live.do_insert(step("insert", x=2.0, y=0.0, item="electronic-circuit", count=12))
    assert session.calls.count(("key_down", "z")) == 12
    assert state.read_inventory()["electronic-circuit"] == 18


def test_insert_gives_up_after_bounded_rounds_and_reports_what_moved():
    state = dropping_state({"coal": 6}, lose_first=10**6)
    live, session = drop_backend(state)
    detail = live.do_insert(step("insert", x=2.0, y=0.0, item="coal", count=2))
    assert "dropped 0/2x" in detail
    assert session.calls.count(("key_down", "z")) == 2 * actions.INSERT_ROUNDS


def test_insert_with_nothing_to_insert_is_a_backend_error():
    live, _, _ = backend(state=FakeState(inventory={}, pose=(0.0, 0.0)))
    with pytest.raises(BackendError, match="no coal"):
        live.do_insert(step("insert", x=2.0, y=0.0, item="coal", count=3))


def test_take_uses_an_empty_hand_ctrl_click():
    live, session, _ = backend(state=FakeState(pose=(0.0, 0.0)))
    detail = live.do_take(step("take", x=2.0, y=0.0, item="iron-plate", count=8))
    # The hand is empty (memory says so): no Q, which would be the pipette.
    assert ("key", "q") not in session.calls
    assert ("key_down", "ctrl") in session.calls
    assert "iron-plate" in detail


def test_take_empties_a_full_hand_first_with_the_pointer_parked():
    state = FakeState(inventory={"coal": 0}, pose=(0.0, 0.0))
    state.cursor = ("coal", 4)
    live, session, _ = backend(state=state)
    live.do_take(step("take", x=2.0, y=0.0, item="iron-plate", count=8))
    assert session.calls[:2] == [("move", *actions.POINTER_PARK), ("key", "q")]
    assert state.cursor is None and state.inventory["coal"] == 4


def _assembler(recipe=None, x=2.5, y=0.5):
    return EntityView(
        ptr=1, cls="AssemblingMachine", name="assembling-machine-1", x=x, y=y, recipe=recipe
    )


def test_set_recipe_on_a_new_machine_clicks_the_pickers_first_result():
    """m5-0333-recipe: a machine with no recipe opens the picker itself.

    The old code clicked RECIPE_BUTTON (a group tab there) and then the
    character screen's FIRST_RECIPE_SLOT, which in the picker is the
    "Intermediate products" tab: the recipe stayed None on every retry.
    """
    state = FakeState(pose=(0.0, 0.0), entities=[_assembler()])
    live, session, _ = backend(state=state)
    detail = live.do_set_recipe(step("set_recipe", x=2.5, y=0.5, recipe="automation-science-pack"))
    clicks = [c[1:3] for c in session.calls if c[0] == "click"]
    assert actions.RECIPE_BUTTON not in clicks
    assert actions.FIRST_RECIPE_SLOT not in clicks
    assert clicks[-1] == actions.RECIPE_PICKER_SLOT
    assert ("type", "automation science pack") in session.calls
    assert "set automation science pack" in detail


def test_set_recipe_on_a_machine_with_a_recipe_opens_the_picker_first():
    state = FakeState(pose=(0.0, 0.0), entities=[_assembler("iron-gear-wheel")])
    live, session, _ = backend(state=state)
    live.do_set_recipe(step("set_recipe", x=2.5, y=0.5, recipe="copper-cable"))
    clicks = [c[1:3] for c in session.calls if c[0] == "click"]
    assert clicks.index(actions.RECIPE_BUTTON) < clicks.index(actions.RECIPE_PICKER_SLOT)


def test_set_recipe_reads_the_machine_again_after_a_torn_read():
    class Torn(FakeState):
        fails = 1

        def entities_near(self, x, y, radius, contents=False):
            if self.fails:
                self.fails -= 1
                raise OverflowError("Python int too large to convert to C long")
            return super().entities_near(x, y, radius, contents)

    state = Torn(pose=(0.0, 0.0), entities=[_assembler("iron-gear-wheel")])
    live, session, _ = backend(state=state)
    live.do_set_recipe(step("set_recipe", x=2.5, y=0.5, recipe="copper-cable"))
    assert ("click", *actions.RECIPE_BUTTON, 1) in session.calls


def test_the_recipe_button_is_not_on_the_character_inventory():
    """m5-0444-recipe: the machine GUI shows the character inventory on the
    left; the old RECIPE_BUTTON was its slot 7, so the click took a stack."""
    half = actions.INV_PITCH / 2
    for slot in range(80):
        sx, sy = actions.inv_slot_px(slot)
        bx, by = actions.RECIPE_BUTTON
        assert abs(bx - sx) > half or abs(by - sy) > half, slot


def test_set_recipe_sees_a_dark_icon_slot_filled_misses():
    """m5-0444-recipe: the burner drill's dark grey icon fails slot_filled."""

    class DarkIcon(FakeSession):
        def slot_filled(self, x, y):
            return False

        def icon_in_slot(self, x, y):
            return True

    state = FakeState(pose=(0.0, 0.0), entities=[_assembler("automation-science-pack")])
    live, session, _ = backend(session=DarkIcon(), state=state)
    detail = live.do_set_recipe(step("set_recipe", x=2.5, y=0.5, recipe="burner-mining-drill"))
    assert ("click", *actions.RECIPE_PICKER_SLOT, 1) in session.calls
    assert "set burner mining drill" in detail


def test_set_recipe_reports_an_empty_picker():
    session = FakeSession(slot_filled=False)
    live, session, _ = backend(session=session, state=FakeState(pose=(0.0, 0.0)))
    detail = live.do_set_recipe(step("set_recipe", x=2.0, y=0.0, recipe="copper-plate"))
    assert "no result" in detail
    assert ("click", *actions.RECIPE_PICKER_SLOT, 1) not in session.calls


def test_set_recipe_reports_a_machine_gui_that_never_opened():
    session = FakeSession(gui_states=["fail"])
    live, session, _ = backend(session=session, state=FakeState(pose=(0.0, 0.0)))
    detail = live.do_set_recipe(step("set_recipe", x=2.0, y=0.0, recipe="copper-plate"))
    assert "never opened" in detail


class FakeResearch:
    """A scripted research reader: each refresh() is the next autosave's answer."""

    def __init__(self, answers, times=None):
        self.answers = list(answers)
        self.times = list(times or [])
        self.progress_time = 0.0
        self.progress = None
        self.refreshes = 0

    def refresh(self):
        self.refreshes += 1
        if not self.answers:
            return None
        done, current = self.answers.pop(0)
        self.progress_time = self.times.pop(0) if self.times else 1e12
        return (frozenset(done), current)

    def __call__(self):
        return None


def test_research_opens_the_tech_screen_and_starts_it():
    live, session, _ = backend()
    detail = live.do_research(step("research", tech="electric-mining-drill"))
    assert ("key", "t") in session.calls
    assert ("click", *actions.TECH_SEARCH, 1) in session.calls
    assert ("type", "electric mining drill") in session.calls
    assert ("click", *actions.TECH_FIRST_RESULT, 1) in session.calls
    assert ("click", *actions.RESEARCH_START, 1) in session.calls
    assert "unverifiable" in detail  # no reader attached: said, not assumed


def test_research_is_confirmed_from_what_the_game_says_the_labs_are_on():
    research = FakeResearch([((), "automation")])
    live, session, _ = backend(research=research)
    detail = live.do_research(step("research", tech="automation"))
    assert "result 1 for 'automation': confirmed (researching)" in detail
    assert session.calls.count(("key", "t")) == 1


def test_research_tries_the_next_search_result_when_the_first_was_another_tech():
    """Searching "automation" also lists Automation 2: if the labs turn out
    to be on that, the next result is started instead."""
    research = FakeResearch([((), "automation-2"), ((), "automation")])
    live, session, _ = backend(research=research)
    detail = live.do_research(step("research", tech="automation"))
    assert "result 2 for 'automation': confirmed" in detail
    second = (
        actions.TECH_FIRST_RESULT[0] + actions.TECH_RESULT_PITCH,
        actions.TECH_FIRST_RESULT[1],
    )
    assert ("click", *second, 1) in session.calls


def test_a_tech_queued_behind_the_running_one_counts_as_started():
    """Clicking a tech while another is researched queues it: the save shows
    the labs on the first, and the second in the research queue."""
    research = FakeResearch([((), "automation")])
    research.progress = {"queue": ["electric-mining-drill"]}
    live, _, _ = backend(research=research)
    detail = live.do_research(step("research", tech="electric-mining-drill"))
    assert "result 1 for 'electric mining drill': confirmed (queued behind 'automation')" in detail


def test_a_tech_that_is_neither_running_nor_queued_is_still_a_miss():
    research = FakeResearch([((), "automation-2")] * 4)
    research.progress = {"queue": ["steam-power"]}
    live, _, _ = backend(research=research)
    assert "other:" in live.do_research(step("research", tech="automation"))


def test_research_accepts_a_technology_that_already_finished():
    live, _, _ = backend(research=FakeResearch([(("automation",), None)]))
    assert "confirmed (researched)" in live.do_research(step("research", tech="automation"))


def test_research_ignores_an_autosave_older_than_the_click():
    """An autosave written before the click cannot know about it."""
    research = FakeResearch([((), None), ((), "automation")], times=[50.0, 500.0])
    live, _, _ = backend(research=research, wall=lambda: 100.0)
    detail = live.do_research(step("research", tech="automation"))
    assert "confirmed" in detail and research.refreshes == 2


def test_research_reports_when_no_autosave_confirms_in_time():
    live, _, _ = backend(research=FakeResearch([]))
    detail = live.do_research(step("research", tech="automation", confirm_timeout=30.0))
    assert "no autosave confirmed it within 30s" in detail


def test_research_reports_an_empty_search_and_a_screen_that_never_opened():
    session = FakeSession(slot_filled=False)
    live, _, _ = backend(session=session)
    assert "no search result" in live.do_research(step("research", tech="nonsense"))
    session = FakeSession(gui_states=["fail"])
    live, _, _ = backend(session=session)
    assert "never opened" in live.do_research(step("research", tech="automation"))


def test_checkpoint_takes_a_screenshot(tmp_path):
    session = FakeSession(workdir=tmp_path)
    live, session, _ = backend(session=session)
    detail = live.do_checkpoint(step("checkpoint", name="m2-first-plates"))
    assert any(c[0] == "screenshot" for c in session.calls)
    assert "m2-first-plates" in detail


def test_observe_builds_a_world_view_from_memory():
    furnace = EntityView(
        ptr=1,
        cls="Furnace",
        name="stone-furnace",
        x=12.0,
        y=4.0,
        direction=0,
        recipe="iron-plate",
        contents={"iron-ore": 8},
        fuel={"coal": 2},
    )
    state = FakeState(inventory={"coal": 5}, entities=[furnace], pose=(1.0, 2.0))
    live, _, _ = backend(state=state)
    view = live.observe()
    assert (view.x, view.y) == (1.0, 2.0)
    assert view.inventory == {"coal": 5}
    assert view.researched is None  # no research reader attached
    assert m.evaluate(m.entity_recipe(12.0, 4.0, "iron-plate"), view)
    assert m.evaluate(m.entity_contains(12.0, 4.0, "coal", 2), view)
    # Research conditions must come back unknown, never a silent pass.
    assert m.evaluate(m.researched("automation"), view).verdict is m.Verdict.UNKNOWN


def test_observe_uses_an_injected_research_reader():
    state = FakeState()
    live, _, _ = backend(state=state, research=lambda: (frozenset({"automation"}), "logistics"))
    view = live.observe()
    assert m.evaluate(m.researched("automation"), view)
    assert m.evaluate(m.researching("logistics"), view)


def test_recover_clears_the_hand_and_the_guis():
    state = FakeState(inventory={"coal": 0})
    state.cursor = ("coal", 3)
    live, session, _ = backend(state=state)
    session.open = True
    live.recover(step("craft", item="x", count=1), 2)
    assert ("close_guis",) in session.calls
    assert not session.open and state.cursor is None and state.inventory["coal"] == 3


def test_engine_runs_a_mission_against_the_live_backend():
    """End to end with fakes: the engine verifies from the backend's reads."""
    state = FakeState(inventory={"stone-furnace": 1}, pose=(10.0, 10.0))
    live, session, _ = backend(state=state)
    placed = EntityView(
        ptr=9, cls="Furnace", name="stone-furnace", x=12.0, y=10.0, direction=0, contents={}
    )

    def place(step_):
        state.entities.append(placed)
        state.inventory["stone-furnace"] -= 1
        return "clicked"

    live.do_place = place
    mission = m.Mission(
        name="t",
        steps=[
            m.Step(
                id="p1",
                kind="place",
                params={"entity": "stone-furnace", "x": 12.0, "y": 10.0},
                expect=[
                    m.entity_at("stone-furnace", 12.0, 10.0),
                    m.item_delta("stone-furnace", at_most=-1),
                ],
            )
        ],
    )
    report = Engine(live, log=lambda *_: None).run(mission)
    assert report.ok
    assert report.results[0].delta["inventory"] == {"stone-furnace": -1}
    assert report.results[0].delta["entities"]["added"][0]["name"] == "stone-furnace"


def test_autosave_research_without_saves_returns_nothing(tmp_path):
    reader = actions.AutosaveResearch(tmp_path, log=lambda *_: None)
    assert reader() is None


def test_autosave_research_caches(tmp_path, monkeypatch):
    saves = tmp_path / "saves"
    saves.mkdir()
    (saves / "_autosave1.zip").write_bytes(b"not really a save")
    calls = {"n": 0}

    def fake_dump(save, outdir):
        calls["n"] += 1
        return {
            "researched": ["automation"],
            "current": "logistics",
            "rockets_launched": 0,
            "production": {"iron-plate": 12.0},
        }

    import live.oracle

    monkeypatch.setattr(live.oracle, "dump_progress", fake_dump)
    reader = actions.AutosaveResearch(tmp_path, min_interval=1e6, log=lambda *_: None)
    assert reader() == (frozenset({"automation"}), "logistics")
    assert reader() == (frozenset({"automation"}), "logistics")
    assert calls["n"] == 1  # the second call came from the cache
    assert reader.progress["production"] == {"iron-plate": 12.0}


def test_autosave_research_refresh_only_redumps_a_newer_save(tmp_path, monkeypatch):
    """refresh() skips the rate limit, but an autosave already read teaches
    nothing new, and each dump costs a headless server boot."""
    import os

    saves = tmp_path / "saves"
    saves.mkdir()
    first = saves / "_autosave1.zip"
    first.write_bytes(b"a")
    os.utime(first, (1000, 1000))
    counts = iter([0, 1])
    calls = {"n": 0}

    def fake_dump(save, outdir):
        calls["n"] += 1
        return {"researched": [], "current": None, "rockets_launched": next(counts)}

    import live.oracle

    monkeypatch.setattr(live.oracle, "dump_progress", fake_dump)
    reader = actions.AutosaveResearch(tmp_path, min_interval=1e6, log=lambda *_: None)
    reader.refresh()
    reader.refresh()
    assert calls["n"] == 1
    second = saves / "_autosave2.zip"
    second.write_bytes(b"b")
    os.utime(second, (2000, 2000))
    reader.refresh()
    assert calls["n"] == 2
    assert reader.progress["rockets_launched"] == 1


class FakeProgress:
    """A scripted launch-count reader (stands in for AutosaveResearch)."""

    def __init__(self, counts):
        self.counts = list(counts)
        self.progress = None

    def refresh(self):
        if self.counts:
            self.progress = {"rockets_launched": self.counts.pop(0), "production": {"x": 1.0}}
        return (frozenset(), None)

    def __call__(self):
        return (frozenset(), None) if self.progress is not None else None


def test_launch_is_only_reported_once_the_games_own_count_rises():
    live, session, _ = backend(research=FakeProgress([0, 0, 0, 1]))
    detail = live.do_launch(step("launch", x=5.0, y=5.0, timeout=600.0))
    assert "launch observed: 0 -> 1" in detail
    assert ("click", *actions.SILO_LAUNCH, 1) in session.calls
    view = live.observe()
    assert view.rockets_launched == 1
    assert view.production == {"x": 1.0}


def test_launch_that_never_shows_in_the_statistics_says_so():
    live, _, _ = backend(research=FakeProgress([0] * 100))
    detail = live.do_launch(step("launch", x=5.0, y=5.0, timeout=60.0))
    assert "stayed at 0" in detail
    assert live.observe().rockets_launched == 0
    assert live.launch_presses == 1


def test_launch_without_a_reader_is_unverifiable_not_assumed():
    """Pressing the button is never evidence: the view keeps the count unknown."""
    live, _, _ = backend()
    detail = live.do_launch(step("launch", x=5.0, y=5.0))
    assert "unverifiable" in detail
    assert live.observe().rockets_launched is None


def test_launch_reports_a_silo_gui_that_never_opened():
    session = FakeSession(gui_states=["fail"])
    live, _, _ = backend(session=session, research=FakeProgress([0]))
    assert "never opened" in live.do_launch(step("launch", x=5.0, y=5.0))


def test_autosave_research_survives_an_oracle_failure(tmp_path, monkeypatch):
    saves = tmp_path / "saves"
    saves.mkdir()
    (saves / "_autosave1.zip").write_bytes(b"x")
    import live.oracle

    monkeypatch.setattr(
        live.oracle, "dump_progress", lambda *a, **k: (_ for _ in ()).throw(RuntimeError("boom"))
    )
    logs: list[str] = []
    reader = actions.AutosaveResearch(tmp_path, log=logs.append)
    assert reader() is None
    assert any("research read failed" in line for line in logs)


def test_clear_hand_presses_nothing_when_memory_says_the_hand_is_empty():
    """Q with an empty hand is the pipette: over ore it pulls a mining drill
    out of the inventory (live: "no burner-mining-drill in the inventory" one
    step later). The cursor stack is read from memory, so an empty hand is
    known to be empty and no key is pressed at all."""
    live, session, _ = backend()
    live.clear_hand()
    assert session.calls == []


def test_clear_hand_parks_the_pointer_presses_q_and_reads_the_result_back():
    state = FakeState(inventory={"coal": 0})
    state.cursor = ("coal", 7)
    live, session, _ = backend(state=state)
    live.clear_hand()
    assert session.calls == [("move", *actions.POINTER_PARK), ("key", "q")]
    assert state.cursor is None and state.inventory["coal"] == 7


def test_the_pointer_rests_where_nothing_raises_a_tooltip():
    """It used to rest on the research panel at (1150, 52). The panel's
    tooltip reaches down to y=300 and left to x=706 - over the character
    screen's title bar, where the GUI classifier reads its pixels."""
    live, _, _ = backend()
    x, y = actions.POINTER_PARK
    assert not live.clickable(actions.POINTER_PARK)  # not on the world: nothing to pipette
    assert 1062 <= x <= 1210 and 140 <= y <= 310  # on the minimap (measured frame)
    assert y > 120  # below the research panel and the shortcut row


def test_clear_hand_says_so_when_the_stack_will_not_go_back():
    state = FakeState()
    state.cursor = ("coal", 7)
    state.sticky = True
    live, session, _ = backend(state=state)
    with pytest.raises(BackendError, match="could not put coal back"):
        live.clear_hand()
    assert session.calls.count(("key", "q")) == 3


class ConsoleOpen(FakeSession):
    """The console's input line has the keyboard (run-20261214-181058,
    m5-0456): keys are typed into it as text and do nothing in the game,
    memory still reads the world view, and Escape closes it without
    touching the cursor."""

    def __init__(self, **kw):
        super().__init__(**kw)
        self.console = True
        self.typed = ""

    def key(self, keysym):
        if not self.console:
            return super().key(keysym)
        self.calls.append(("key", keysym))
        if keysym == "Escape":
            self.console = False
        else:
            self.typed += keysym


def test_clear_hand_takes_the_keys_back_from_an_open_console():
    state = FakeState(inventory={"stone-furnace": 0})
    state.cursor = ("stone-furnace", 5)
    session = ConsoleOpen()
    live, session, _ = backend(session=session, state=state)
    live.clear_hand()
    assert session.typed == "q"  # the first Q went into the console ...
    assert session.calls.count(("key", "Escape")) == 1  # ... Escape closed it ...
    assert state.cursor is None and state.inventory["stone-furnace"] == 5  # ... the next Q worked
    # Escape did not clear the hand itself: Q did, once the console let go.
    assert session.calls[-1] == ("key", "q")


def test_clickable_excludes_the_quickbar_and_the_minimap():
    live, _, _ = backend()
    assert live.clickable((640, 360))
    assert not live.clickable((725, 618))  # the live miss: on the quickbar
    assert not live.clickable((1150, 200))  # the minimap
    assert not live.clickable((20, 300))  # the window's black margin


def test_aim_walks_closer_when_the_target_is_under_the_hud():
    """Live: a furnace 5.7 tiles south of the character mapped onto the
    quickbar; the click never reached the world."""
    state = FakeState(pose=(69.2, 14.6))
    mover = TeleportMover(state)
    logs = []
    live, session, _ = backend(state=state, mover=mover)
    live.log = logs.append
    assert not live.clickable(live.screen((71.0, 20.0)))
    point = live.aim((71.0, 20.0), clearance=1.0)
    assert live.clickable(point)
    assert len(mover.trips) == 1
    gx, gy = mover.trips[0]
    dist = ((gx - 71.0) ** 2 + (gy - 20.0) ** 2) ** 0.5
    assert abs(dist - (1.0 + actions.APPROACH_DISTANCE)) < 1e-6  # not on the build site
    assert any("under the HUD" in line for line in logs)


def test_aim_stands_to_the_east_when_straight_in_is_still_covered():
    """A big building needs a big stand-off; straight below us that is still
    under the quickbar, so the character goes round to where the view is clear."""
    state = FakeState(pose=(50.0, 30.0))
    mover = TeleportMover(state)
    live, _, _ = backend(state=state, mover=mover)
    point = live.aim((50.0, 40.0), clearance=5.5)
    assert live.clickable(point)
    assert mover.trips[0] == (50.0 + 5.5 + actions.APPROACH_DISTANCE, 40.0)


def test_aim_leaves_a_visible_target_alone_and_needs_a_mover_to_walk():
    state = FakeState(pose=(10.0, 10.0))
    mover = TeleportMover(state)
    live, _, _ = backend(state=state, mover=mover)
    assert live.aim((12.0, 10.0)) == live.screen((12.0, 10.0))
    assert mover.trips == []
    still, _, _ = backend(state=FakeState(pose=(10.0, 10.0)))
    assert still.aim((10.0, 16.0)) == still.screen((10.0, 16.0))  # no mover: best effort


def test_recover_releases_everything_and_checks_the_sensors_first():
    checked = []
    live, session, _ = backend(health=lambda: checked.append(len(session.calls)) or True)
    live.recover(step("walk", x=1, y=1), 2)
    for key in ("w", "a", "s", "d", "ctrl", "shift"):
        assert ("key_up", key) in session.calls
    assert ("up", 3) in session.calls  # a mining hold must not stay down either
    assert checked and checked[0] <= session.calls.index(("close_guis",))
    assert session.calls[-1] == ("close_guis",)  # empty hand: nothing more to press


def test_settle_pose_releases_movement_keys_and_waits_for_stillness():
    state = FakeState(pose=(0.0, 0.0))
    live, session, _ = backend(state=state)
    moves = iter([(1.0, 0.0), (1.4, 0.0), (1.4, 0.0)])
    state.pose.read = lambda: next(moves, (1.4, 0.0))
    where = live.settle_pose()
    assert where == (1.4, 0.0)
    for key in ("w", "a", "s", "d"):
        assert ("key_up", key) in session.calls


def test_settle_pose_gives_up_loudly():
    state = FakeState(pose=(0.0, 0.0))
    logs: list[str] = []
    session, st = FakeSession(), state
    clock = {"t": 0.0}
    live = actions.LiveBackend(
        session,
        st,
        log=logs.append,
        sleep=lambda s: clock.__setitem__("t", clock["t"] + s),
        clock=lambda: clock["t"],
    )
    drift = iter(range(100))
    st.pose.read = lambda: (next(drift) * 1.0, 0.0)
    live.settle_pose(tries=3)
    assert any("never settled" in line for line in logs)


# -- recovery that does not repeat itself ---------------------------------------


def test_the_first_retry_restores_the_baseline_and_stays_put():
    state = FakeState(pose=(10.0, 10.0))
    mover = TeleportMover(state)
    live, session, _ = backend(state=state, mover=mover)
    done = live.recover(step("place", entity="stone-furnace", x=14.0, y=10.0), 2)
    assert done == "world view, empty hand"
    assert mover.trips == [] and ("focus",) not in session.calls


def test_a_step_that_failed_twice_is_tried_from_another_side_each_time():
    """Not the same click four times: east of the target, then north, west,
    south - a different pose and a different part of the screen every time."""
    state = FakeState(pose=(10.0, 10.0))
    mover = TeleportMover(state)
    live, session, _ = backend(state=state, mover=mover)
    place = step("place", entity="stone-furnace", x=14.0, y=10.0)
    keep = 1.0 + actions.APPROACH_DISTANCE  # a 2x2 furnace: half its size, plus the stand-off
    done = [live.recover(place, attempt) for attempt in (3, 4, 5, 6, 7)]
    assert mover.trips == [
        (14.0 + keep, 10.0),
        (14.0, 10.0 - keep),
        (14.0 - keep, 10.0),
        (14.0, 10.0 + keep),
        (14.0 + keep, 10.0),
    ]
    assert "re-approached from (17.5, 10.0)" in done[0]
    assert session.calls.count(("focus",)) == 5  # a key that goes nowhere looks the same
    for spot in mover.trips:
        state.pose.xy = spot
        assert live.clickable(live.screen((14.0, 10.0)))  # the target is on the world from there


def test_reapproach_does_not_stand_on_a_belt():
    """Live m5-0848-belt-coal (run-20261214-095729): building a west-running
    coal belt from its east end, the third attempt walked to the spot east of
    the target, (104.5, -19.5), which was on the belt just laid. The belt
    carried the character to its end at (101.98, -19.6), onto the tile it
    was to build on; three walks back ended 2.53 short. The next side whose
    spot is off every belt is taken instead."""
    belts = [
        EntityView(ptr=i, cls="TransportBelt", name="transport-belt", x=x, y=-19.5, direction=12)
        for i, x in enumerate((102.5, 103.5, 104.5, 105.5))
    ]
    state = FakeState(pose=(105.27, -18.58), entities=belts)
    mover = TeleportMover(state)
    live, _, _ = backend(state=state, mover=mover)
    place = step("place", entity="transport-belt", x=101.5, y=-19.5, direction=12)
    keep = 0.5 + actions.APPROACH_DISTANCE
    assert live.reapproach(place, 3) == (101.5, -19.5 - keep)  # north, not east
    assert mover.trips == [(101.5, -19.5 - keep)]
    # West of the belt's end is free ground: attempt 5 goes there as before.
    assert live.reapproach(place, 5) == (101.5 - keep, -19.5)
    # A splitter turned east covers two tiles across the line.
    split = EntityView(ptr=9, cls="Splitter", name="splitter", x=104.5, y=-20.0, direction=4)
    state.entities = [split]
    assert live._on_belt((104.5, -20.6))
    assert not live._on_belt((104.5, -18.4))


def test_reapproach_keeps_clear_of_big_things_and_leaves_other_steps_alone():
    state = FakeState(pose=(0.0, 0.0))
    mover = TeleportMover(state)
    live, _, _ = backend(state=state, mover=mover)
    assert live.reapproach(step("launch", x=50.0, y=40.0), 3) == (
        50.0 + 5.5 + actions.APPROACH_DISTANCE,
        40.0,
    )
    assert live.reapproach(step("walk", x=5.0, y=5.0), 3) is None
    assert live.reapproach(step("craft", item="x", count=1), 3) is None
    assert live.reapproach(step("mine_resource", resource="coal", count=1, x=1.0, y=1.0), 3) is None
    nomover, _, _ = backend(state=FakeState())
    assert nomover.reapproach(step("take", x=5.0, y=5.0, item="x", count=1), 3) is None


def test_a_walk_that_fails_does_not_end_the_recovery():
    class Stuck:
        def goto(self, x, y, tol=1.0):
            raise RuntimeError("no path")

    logs = []
    live, _, _ = backend(state=FakeState(), mover=Stuck())
    live.log = logs.append
    assert (
        live.recover(step("take", x=5.0, y=5.0, item="x", count=1), 3) == "world view, empty hand"
    )
    assert any("could not re-approach" in line for line in logs)


# -- the optional vision cross-check only watches --------------------------------


class FakeVision:
    """Records what the backend asks the OpenCV checker to compare."""

    def __init__(self, broken=False):
        self.calls: list[tuple] = []
        self.broken = broken
        self.frames = 0

    def frame(self):
        if self.broken:
            raise RuntimeError("no screen")
        self.frames += 1
        return f"frame-{self.frames}"

    def _note(self, *call):
        if self.broken:
            raise RuntimeError("cv2 fell over")
        self.calls.append(call)

    def check_gui(self, believed, frame=None):
        self._note("gui", believed)

    def check_inventory_slots(self, occupied, slots=80, frame=None):
        self._note("inventory", sorted(occupied))

    def check_entity(self, before, after, xy, size, present, name="", action="place"):
        self._note("entity", before, after, xy, tuple(size), present, name)

    def check_pose(self, before, after, moved):
        self._note("pose", before, after, tuple(round(v, 2) for v in moved))


def test_without_a_checker_no_frame_is_grabbed_and_nothing_extra_is_pressed():
    state = FakeState(inventory={"stone-furnace": 1}, pose=(10.0, 10.0))
    live, session, _ = backend(state=state)
    assert live.vision is None and live._frame() is None
    live.do_place(step("place", entity="stone-furnace", x=12.0, y=10.0))
    assert ("move", *actions.POINTER_PARK) not in session.calls  # the fast path is untouched


def test_hold_has_the_window_the_slots_and_the_world_view_cross_checked():
    vision = FakeVision()
    state = FakeState(inventory={"coal": 5, "stone-furnace": 2})
    live, _, _ = backend(state=state, vision=vision)
    live.hold("stone-furnace")
    assert vision.calls == [("gui", "window"), ("inventory", [0, 1]), ("gui", "world")]


def test_a_placement_is_compared_before_and_after_with_what_memory_says():
    vision = FakeVision()
    state = FakeState(inventory={"stone-furnace": 1}, pose=(10.0, 10.0))
    live, session, _ = backend(state=state, vision=vision)
    furnace = EntityView(ptr=1, cls="Furnace", name="stone-furnace", x=12.0, y=10.0)
    click = session.click

    def placing_click(x, y, button=1, dwell=0.0):
        click(x, y, button, dwell)
        if not session.open and state.cursor is None and furnace not in state.entities:
            state.entities.append(furnace)  # the last furnace left the hand: it is built

    session.click = placing_click
    live.do_place(step("place", entity="stone-furnace", x=12.0, y=10.0))
    entity = [c for c in vision.calls if c[0] == "entity"]
    want = live.screen((12.0, 10.0))
    assert entity == [("entity", "frame-1", "frame-2", want, (2, 2), True, "stone-furnace")]
    # both pictures are taken with the pointer (and the building preview) off the site
    parks = [i for i, c in enumerate(session.calls) if c == ("move", *actions.POINTER_PARK)]
    assert len(parks) == 2 and parks[0] < session.calls.index(("click", want[0], want[1], 1))


def test_a_placement_that_memory_does_not_see_is_reported_as_absent_to_the_checker():
    vision = FakeVision()
    state = FakeState(inventory={"stone-furnace": 1}, pose=(10.0, 10.0))
    live, _, _ = backend(state=state, vision=vision)
    live.do_place(step("place", entity="stone-furnace", x=12.0, y=10.0))
    assert [c[5] for c in vision.calls if c[0] == "entity"] == [False]


def test_a_walk_is_compared_with_the_scroll_of_the_screen():
    vision = FakeVision()
    state = FakeState(pose=(10.0, 10.0))
    live, _, _ = backend(state=state, mover=TeleportMover(state), vision=vision)
    live.do_walk(step("walk", x=13.0, y=9.0))
    assert vision.calls == [("pose", "frame-1", "frame-2", (3.0, -1.0))]


def test_a_checker_that_raises_never_breaks_the_action():
    logs = []
    state = FakeState(inventory={"stone-furnace": 2}, pose=(10.0, 10.0))
    live, _, _ = backend(state=state, mover=TeleportMover(state), vision=FakeVision(broken=True))
    live.log = logs.append
    live.hold("stone-furnace")
    assert state.cursor == ("stone-furnace", 2)
    live.clear_hand()
    live.do_walk(step("walk", x=11.0, y=10.0))
    assert any("vision check check_gui raised" in line for line in logs)
    assert any("vision frame grab raised" in line for line in logs)


# -- two clocks: input pauses on realtime, the simulation on game time -------------


def fast_backend(speed=8.0, **kw):
    """A backend whose game clock runs `speed` times faster than its realtime
    clock - fast mode at full rate. `t["real"]` is the realtime clock."""
    session = kw.pop("session", None) or FakeSession()
    state = kw.pop("state", None) or FakeState()
    t = {"real": 0.0, "game_sleeps": [], "sleeps": []}

    def sleep(seconds):
        t["sleeps"].append(seconds)
        t["real"] += seconds

    def game_sleep(seconds):
        t["game_sleeps"].append(seconds)
        t["real"] += seconds / speed

    live = actions.LiveBackend(
        session,
        state,
        log=lambda *_: None,
        sleep=sleep,
        clock=lambda: t["real"],
        game_clock=lambda: t["real"] * speed,
        game_sleep=game_sleep,
        **kw,
    )
    session.game = state
    return live, session, state, t


def test_the_game_clock_defaults_to_the_realtime_clock():
    live, _, _ = backend()
    assert live.game_clock is live.clock and live.game_sleep is live.sleep


def test_a_craft_that_never_arrives_gives_up_after_craft_stall_game_seconds():
    live, _, _, t = fast_backend(state=FakeState(inventory={}))
    detail = live._await_crafted("stone-furnace", 0, 2, 2, timeout=600.0)
    assert "only 0/2 arrived" in detail
    # CRAFT_STALL game seconds is an eighth of that on the realtime clock
    assert actions.CRAFT_STALL / 8 < t["real"] <= actions.CRAFT_STALL / 8 + 2 * actions.POLL
    slow, _, _ = backend(state=FakeState(inventory={}))
    start = slow.clock()
    slow._await_crafted("stone-furnace", 0, 2, 2, timeout=600.0)
    assert slow.clock() - start > actions.CRAFT_STALL  # at speed 1 the same wait is all of it


def test_a_craft_step_timeout_is_game_seconds():
    state = crafting_state("iron-gear-wheel", after_reads=10**9)
    live, _, _, t = fast_backend(state=state)
    detail = live.do_craft(step("craft", item="iron-gear-wheel", count=1, timeout=16.0))
    assert "only 0/1 arrived" in detail
    pauses = sum(s for s in t["sleeps"] if s != actions.POLL)
    waited = t["real"] - pauses
    assert 16.0 / 8 <= waited <= 16.0 / 8 + 2 * actions.POLL


def test_a_slow_craft_that_keeps_delivering_is_not_cut_off_by_the_stall():
    """One item every 40 game seconds, three wanted: 120 s in all, more than
    CRAFT_STALL, but the stall timer restarts on game time with each item."""
    state = FakeState(inventory={})
    real = state.read_inventory
    reads = {"n": 0}

    def read():
        reads["n"] += 1
        if reads["n"] % 25 == 0:  # 25 polls = 5 s realtime = 40 game s at speed 8
            state.inventory["automation-science-pack"] = (
                state.inventory.get("automation-science-pack", 0) + 1
            )
        return real()

    state.read_inventory = read
    live, _, _, t = fast_backend(state=state)
    detail = live._await_crafted("automation-science-pack", 0, 3, 3, timeout=600.0)
    assert "crafted 3x" in detail
    assert t["real"] * 8 > actions.CRAFT_STALL


def test_mining_an_entity_is_bounded_by_game_seconds():
    tree = EntityView(ptr=1, cls="Tree", name="tree-01", x=3.5, y=0.5)
    live, session, _, t = fast_backend(state=FakeState(entities=[tree]))
    detail = live.do_mine(step("mine", x=3.5, y=0.5, tol=0.5, mine_timeout=16.0))
    assert "still something" in detail and "after 16s" in detail
    held = sum(s for s in t["sleeps"] if s == actions.POLL)
    assert 16.0 / 8 <= held <= 16.0 / 8 + actions.POLL
    assert ("up", 3) in session.calls


def test_a_resource_tile_counts_as_empty_after_mine_stall_game_seconds():
    live, session, state, t = fast_backend(state=FakeState(inventory={}))
    deadline = live.game_clock() + 600.0
    start = t["real"]
    assert live._mine_tile((1.5, 0.5), "iron-ore", 0, 5, deadline) is False
    waited = t["real"] - start - actions.DWELL
    assert actions.MINE_STALL / 8 < waited <= actions.MINE_STALL / 8 + 2 * actions.POLL
    assert ("up", 3) in session.calls


def test_a_resource_tile_stops_at_the_game_time_deadline():
    live, _, _, t = fast_backend(state=FakeState(inventory={}))
    deadline = live.game_clock() + 4.0  # shorter than MINE_STALL
    start = t["real"]
    assert live._mine_tile((1.5, 0.5), "iron-ore", 0, 5, deadline) is False
    # the deadline was set before the hover pause, so that pause is inside it
    assert 4.0 / 8 <= t["real"] - start <= 4.0 / 8 + actions.POLL


def test_mine_resource_step_timeout_is_game_seconds():
    ore = [EntityView(ptr=1, cls="ResourceEntity", name="iron-ore", x=1.5, y=0.5)]
    live, _, state, t = fast_backend(state=FakeState(inventory={}, entities=ore, pose=(0.5, 0.5)))
    real = state.read_inventory

    def trickle():  # one ore a read: the tile never stalls, only the deadline stops it
        state.inventory["iron-ore"] = state.inventory.get("iron-ore", 0) + 1
        return real()

    state.read_inventory = trickle
    detail = live.do_mine_resource(
        step("mine_resource", resource="iron-ore", count=10**6, x=1.5, y=0.5, timeout=8.0)
    )
    assert "from 1 tile(s)" in detail
    assert 8.0 / 8 <= t["real"] <= 8.0 / 8 + actions.POLL  # the deadline is set first


def test_research_confirmation_polls_on_game_time():
    live, _, _, t = fast_backend(research=FakeResearch([]))
    detail = live._await_research("automation", started=0.0, timeout=30.0)
    assert "no autosave confirmed it within 30s" in detail
    assert t["game_sleeps"] == [10.0, 10.0, 10.0]
    assert 10.0 not in t["sleeps"]
    assert t["real"] == pytest.approx(30.0 / 8)


def test_the_launch_wait_polls_on_game_time():
    live, _, _, t = fast_backend(research=FakeProgress([0] * 100))
    detail = live._await_launch(0, timeout=60.0)
    assert "stayed at 0 for 60s" in detail
    assert t["game_sleeps"] == [15.0] * 4
    assert t["real"] == pytest.approx(60.0 / 8)


def test_the_hand_settle_is_timed_on_the_realtime_clock():
    """The hand is a frame-paced thing: at speed 8 it still gets its full time."""
    live, _, _, t = fast_backend()
    assert live._await_hand(lambda held: False, timeout=1.0) is False
    assert t["real"] >= 1.0 and t["game_sleeps"] == []
    assert live._await_hand(lambda held: True, timeout=1.0) is True


def test_input_pauses_use_the_realtime_sleep_not_the_game_sleep():
    state = crafting_state("stone-furnace")
    live, _, _, t = fast_backend(state=state)
    live.do_craft(step("craft", item="stone-furnace", count=1, timeout=60.0))
    assert actions.CRAFT_OPEN_SETTLE in t["sleeps"] and actions.CRAFT_CLICK_GAP in t["sleeps"]
    assert t["game_sleeps"] == []


def test_resource_tiles_skip_ore_under_a_building():
    """Holding the mine button over ore under a drill picks the drill up: the
    cursor selects the building, not the resource. The compiled M5 named the
    coal tile under its own burner drill (m5-0538) and copper under electric
    drills; live, those tiles must never be tried."""
    ore = [
        EntityView(ptr=1, cls="ResourceEntity", name="coal", x=1.5, y=0.5),
        EntityView(ptr=2, cls="ResourceEntity", name="coal", x=2.5, y=0.5),
        EntityView(ptr=3, cls="ResourceEntity", name="coal", x=1.5, y=-0.5),
        EntityView(ptr=4, cls="ResourceEntity", name="coal", x=0.5, y=1.5),
        # a 2x2 burner drill centred on (2.0, 0.0) covers (1.5, +-0.5), (2.5, +-0.5)
        EntityView(ptr=5, cls="MiningDrill", name="burner-mining-drill", x=2.0, y=0.0),
    ]
    state = FakeState(inventory={}, entities=ore, pose=(0.5, 0.5))
    live, _, _ = backend(state=state)
    assert live.resource_tiles("coal", (1.5, 0.5)) == [(0.5, 1.5)]


def test_under_building_turns_the_box_with_the_entity():
    # a 3x2 boiler facing east stands 2x3
    boiler = EntityView(ptr=1, cls="Boiler", name="boiler", x=0.0, y=0.5, direction=4)
    assert actions.under_building(0.5, 1.5, [boiler])
    assert not actions.under_building(1.5, 0.5, [boiler])
    tree = EntityView(ptr=2, cls="Tree", name="tree-01", x=0.5, y=0.5)
    assert not actions.under_building(0.5, 0.5, [tree])


def test_cheap_insert_hands_over_the_stack_when_the_tolerance_allows():
    """C12: 40 wanted from a stack of 50, slack 25: one ctrl+click, no drop key."""
    state = FakeState(inventory={"coal": 50}, pose=(0.0, 0.0))
    state.stack_size = 50
    live, session, _ = backend(state=state, cheap_inserts=True)
    detail = live.do_insert(step("insert", x=2.0, y=0.0, item="coal", count=40))
    assert ("key_down", "z") not in session.calls
    assert session.calls.count(("key_down", "ctrl")) == 1
    assert state.inventory.get("coal", 0) == 0
    assert "50/40" in detail and "1 presses" in detail
    assert live.insert_stats[0]["presses"] == 1


def test_cheap_insert_drops_a_small_exact_remainder_with_one_readback():
    state = dropping_state({"coal": 50})
    state.stack_size = 50
    live, session = drop_backend(state)
    live.cheap_inserts = True
    detail = live.do_insert(step("insert", x=2.0, y=0.0, item="coal", count=3, slack=0))
    assert session.calls.count(("key_down", "z")) == 3
    assert state.inventory["coal"] == 47
    assert "3/3x coal" in detail


def test_cheap_insert_uses_ctrl_right_for_half_when_enabled():
    state = FakeState(inventory={"coal": 50}, pose=(0.0, 0.0))
    state.stack_size = 50
    live, session, _ = backend(state=state, cheap_inserts=True, half_transfer=True)
    orig = session.click
    buttons = []

    def click(x, y, button=1, dwell=0.15):
        buttons.append(button)
        return orig(x, y, button, dwell) if dwell is None else orig(x, y)

    session.click = click
    live.do_insert(step("insert", x=2.0, y=0.0, item="coal", count=25, slack=2))
    assert 3 in buttons


def test_exact_inserts_skip_the_cheap_path():
    state = dropping_state({"coal": 6})
    live, session = drop_backend(state)
    live.cheap_inserts = True
    live.do_insert(step("insert", x=2.0, y=0.0, item="coal", count=3, exact=True))
    assert session.calls.count(("key_down", "z")) == 3
    assert live.insert_stats == []


def test_set_recipe_clicks_the_picker_result_the_step_names():
    """Live m5-1551 (run-20261214-151557, 48:58): the picker listed burner
    inserter, inserter and long-handed inserter at x 505, 535, 565, and the
    first-result click set the burner inserter three times in a row."""
    state = FakeState(pose=(0.0, 0.0), entities=[_assembler()])
    live, session, _ = backend(state=state)
    detail = live.do_set_recipe(step("set_recipe", x=2.5, y=0.5, recipe="inserter", slot=[1, 0]))
    clicks = [c[1:3] for c in session.calls if c[0] == "click"]
    assert clicks[-1] == (actions.RECIPE_PICKER_SLOT[0] + 30, actions.RECIPE_PICKER_SLOT[1])
    assert actions.RECIPE_PICKER_SLOT not in clicks
    assert "set inserter" in detail


def test_set_recipe_types_the_hyphen_in_long_handed():
    """Live m5-1653: "long handed inserter" found nothing in the picker."""
    state = FakeState(pose=(0.0, 0.0), entities=[_assembler()])
    live, session, _ = backend(state=state)
    detail = live.do_set_recipe(step("set_recipe", x=2.5, y=0.5, recipe="long-handed-inserter"))
    assert ("type", "long-handed inserter") in session.calls
    assert "set long-handed inserter" in detail


# -- enemy nests: a walk into biter range is refused (card t_d60a8ff2) ----------------


def test_a_walk_into_reach_of_a_nest_is_refused_before_a_key_is_pressed():
    """run-20270101-103430, m5-0718: the walk to (-163.85, 137.15) ended 38
    tiles from a spawner and 32 from a worm, and a small biter killed the
    character there."""
    from live.engine import FatalError

    state = FakeState(pose=(-25.0, -44.0))
    mover = TeleportMover(state)
    live, session, _ = backend(state=state, mover=mover, nests=[(-181.05, 164.48)])
    with pytest.raises(
        actions.HazardError, match=r"32 tiles from an enemy nest at \(-181.1, 164.5\)"
    ):
        live.do_walk(step("walk", x=-163.85, y=137.15))
    assert mover.trips == [] and state.pose.xy == (-25.0, -44.0)
    assert issubclass(actions.HazardError, FatalError)
    assert issubclass(actions.HazardError, actions.BackendError)
    # outside the guard the same backend walks
    live.do_walk(step("walk", x=-120.0, y=120.0))
    assert mover.trips == [(-120.0, 120.0)]


def test_nests_that_settled_since_the_map_come_from_the_newest_autosave():
    state = FakeState(pose=(0.0, 0.0))
    research = FakeResearch([])
    live, _, _ = backend(state=state, mover=TeleportMover(state), research=research)
    live.do_walk(step("walk", x=30.0, y=0.0))  # no nests known: nothing to guard
    assert live.known_nests() == []
    research.progress = {"nests": [{"name": "biter-spawner", "x": 40.0, "y": 0.0}]}
    assert live.known_nests() == [(40.0, 0.0)]
    with pytest.raises(actions.HazardError, match="--enemies-from"):
        live.do_walk(step("walk", x=10.0, y=0.0))
    live.guard_nests(-8.0, 0.0)  # exactly at the guard distance is outside it
    assert actions.NEST_GUARD == 48.0
