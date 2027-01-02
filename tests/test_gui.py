"""The GUI-state sensor (live/gui.py): memory first, pixels where memory is silent.

Driven by a tiny model of what was measured live on 2026-12-12
(live/runs/m2/gui-memory.json): the game records a gui_type for every GUI the
player "opens" (3 = the character screen, 1 = a machine), the menu and the
technology screen are not such GUIs and read 0 - and both freeze the tick.
"""

import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from live import gui  # noqa: E402


class FakeGame:
    """Session + memory reader + tick, with the game's own GUI rules."""

    def __init__(self, up="world"):
        self.up = up  # world | character | machine | menu | tech | stall | broken
        self.keys: list[str] = []
        self.dead: set[str] = set()  # keys the game ignores
        self.stall_reads = 0  # tick samples a "stall" survives before it resumes
        self.pixel_reads = 0
        self.t = 0.0

    # -- the session
    def key(self, keysym):
        self.keys.append(keysym)
        if keysym in self.dead:
            return
        if keysym == "e":
            self.up = {"world": "character", "character": "world", "machine": "world"}.get(
                self.up, self.up
            )
        elif keysym == "Escape":
            self.up = "menu" if self.up == "world" else "world"

    def gui_state(self):
        self.pixel_reads += 1
        return {"menu": "menu", "tech": "tech", "character": "window", "machine": "window"}.get(
            self.up, "world"
        )

    def wait_gui(self, state, timeout=12.0):
        if not gui.accepts(state, self.gui_state()):
            raise RuntimeError(f"GUI never reached state {state!r}")

    def close_guis(self, tries=6):
        self.keys.append("close_guis")
        self.up = "world"

    # -- the memory reader
    def gui_type(self):
        if self.up == "broken":
            raise RuntimeError("implausible gui_type 200")
        return {"character": 3, "machine": 1}.get(self.up, 0)

    def gui_class(self):
        return {"character": "ControllerGui", "machine": "MiningDrillGui"}.get(self.up)

    # -- the tick
    def tick_alive(self):
        if self.up == "stall":
            self.stall_reads -= 1
            if self.stall_reads <= 0:
                self.up = "world"
            return False
        return self.up in ("world", "character", "machine")

    def sleep(self, seconds):
        self.t += seconds

    def clock(self):
        return self.t


def sensor(game) -> gui.MemoryGui:
    return gui.MemoryGui(
        game, game, game.tick_alive, sleep=game.sleep, clock=game.clock, log=lambda *_: None
    )


@pytest.mark.parametrize(
    ("up", "state"),
    [
        ("world", "world"),
        ("character", "window"),
        ("machine", "window"),
        ("menu", "menu"),
        ("tech", "tech"),
    ],
)
def test_state_is_what_memory_and_the_tick_say(up, state):
    assert sensor(FakeGame(up)).state() == state


def test_pixels_are_only_asked_when_the_tick_is_frozen():
    """A window or the world view is decided without looking at the screen -
    which is the point: no tooltip can hide what memory says."""
    for up in ("world", "character", "machine"):
        game = FakeGame(up)
        sensor(game).state()
        assert game.pixel_reads == 0
    game = FakeGame("menu")
    sensor(game).state()
    assert game.pixel_reads == 1


def test_a_frozen_tick_with_nothing_recognisable_is_paused_not_the_world():
    game = FakeGame("stall")
    game.stall_reads = 10**6
    assert sensor(game).state() == "paused"


def test_describe_names_the_open_gui():
    assert sensor(FakeGame("character")).describe() == "window (controller, ControllerGui)"
    assert sensor(FakeGame("machine")).describe() == "window (entity, MiningDrillGui)"
    assert sensor(FakeGame("world")).describe() == "world"


def test_wait_returns_once_the_state_is_reached_and_window_accepts_tech():
    game = FakeGame("world")
    game.key("e")
    sensor(game).wait("window")
    sensor(FakeGame("tech")).wait("window")
    assert gui.accepts("window", "tech") and not gui.accepts("world", "tech")


def test_wait_times_out_with_what_memory_sees():
    game = FakeGame("world")
    with pytest.raises(gui.GuiTimeout, match=r"never reached state 'window' \(now world\)"):
        sensor(game).wait("window", timeout=1.0)
    assert 1.0 <= game.t < 2.0  # bounded, and short: memory answers at once
    game = FakeGame("machine")
    with pytest.raises(gui.GuiTimeout, match="MiningDrillGui"):
        sensor(game).wait("world", timeout=0.5)


@pytest.mark.parametrize(
    ("up", "keys"),
    [
        ("world", []),
        ("character", ["Escape"]),
        ("machine", ["Escape"]),
        ("menu", ["Escape"]),
        ("tech", ["Escape"]),
    ],
)
def test_close_all_presses_escape_only_for_a_state_it_just_read(up, keys):
    game = FakeGame(up)
    sensor(game).close_all()
    assert game.up == "world"
    assert game.keys == keys


def test_close_all_waits_out_an_autosave_instead_of_opening_the_menu():
    """The tick freezes for a moment at every autosave. An Escape pressed
    into that would open the game menu on top of a healthy world view."""
    game = FakeGame("stall")
    game.stall_reads = 4
    sensor(game).close_all()
    assert game.keys == [] and game.up == "world"


def test_close_all_gives_up_loudly_when_escape_does_nothing():
    game = FakeGame("character")
    game.dead.add("Escape")
    with pytest.raises(RuntimeError, match="could not get back to the world view"):
        sensor(game).close_all(tries=3)
    assert game.keys == ["Escape"] * 3


def test_a_broken_reader_is_an_error_everywhere_never_a_silent_world():
    game = FakeGame("broken")
    with pytest.raises(RuntimeError, match="implausible"):
        sensor(game).state()


# -- the self-test that decides whether memory is trusted on this game ----------


def test_selftest_passes_on_the_measured_behaviour_and_leaves_the_world_view():
    game = FakeGame("world")
    logs = []
    assert gui.selftest(sensor(game), game, log=logs.append, sleep=game.sleep)
    assert game.up == "world" and game.keys == ["e", "e"]
    assert any("from memory" in line for line in logs)


def test_selftest_fails_when_memory_never_shows_the_character_screen():
    """An offset that moved in another build: the cell does not change."""

    class Blind(FakeGame):
        def gui_type(self):
            return 0

    game = Blind("world")
    logs = []
    assert not gui.selftest(sensor(game), game, log=logs.append, sleep=game.sleep)
    assert game.keys == ["e", "e"]  # the screen it opened is closed again
    assert any("self-test failed" in line for line in logs)


def test_selftest_fails_on_a_wrong_gui_type_a_gui_already_open_or_a_broken_cell():
    class Wrong(FakeGame):
        def gui_type(self):
            return 7 if self.up == "character" else 0

    game = Wrong("world")
    assert not gui.selftest(sensor(game), game, log=lambda *_: None, sleep=game.sleep)
    game = FakeGame("machine")
    assert not gui.selftest(sensor(game), game, log=lambda *_: None, sleep=game.sleep)
    assert game.keys == []  # nothing pressed on a state it did not expect
    game = FakeGame("broken")
    assert not gui.selftest(sensor(game), game, log=lambda *_: None, sleep=game.sleep)


# -- the pixel fallback behind the same interface --------------------------------


def test_pixel_gui_delegates_and_reports_a_miss_as_a_gui_timeout():
    game = FakeGame("character")
    pix = gui.PixelGui(game)
    assert pix.source == "pixels" and pix.state() == "window"
    assert pix.describe() == "window (pixels)"
    pix.wait("window")
    with pytest.raises(gui.GuiTimeout, match="never reached"):
        pix.wait("world")
    pix.close_all()
    assert game.up == "world" and game.keys == ["close_guis"]


# -- the map (remote view): memory says "world", the screen says otherwise -------------


class MapGame(FakeGame):
    """M was pressed: no GUI in memory, the tick runs, the map covers the world."""

    def __init__(self, up="map", picker=True):
        super().__init__(up)
        self.picker = picker  # the ghost-cursor picker E opens over the map

    def key(self, keysym):
        if keysym == "Escape" and self.up == "map":
            self.keys.append(keysym)
            if self.picker:
                self.picker = False
            else:
                self.up = "world"
            return
        super().key(keysym)

    def tick_alive(self):
        return self.up == "map" or super().tick_alive()

    def remote_view(self):
        return self.up == "map"


def test_the_map_is_not_the_world_view_and_escape_closes_it():
    """run-20270101-190121, m5-0779 on: the map was up, memory read "world",
    the walk keys panned the map and five steps failed on a character that
    stood still."""
    game = MapGame()
    logs = []
    memory = sensor(game)
    memory.log = logs.append
    assert memory.state() == gui.REMOTE and not gui.accepts(gui.WORLD, memory.state())
    memory.close_all()
    assert game.up == "world" and game.keys == ["Escape", "Escape"]  # the picker, then the map
    assert memory.state() == gui.WORLD
    assert logs.count("[gui] the map (remote view) is up: Escape") == 2


def test_a_session_that_cannot_see_the_map_reads_the_world_as_before():
    assert sensor(FakeGame("world")).state() == gui.WORLD  # no remote_view probe at all

    class Blind(FakeGame):
        def remote_view(self):
            return None  # no screen file

    assert sensor(Blind("world")).state() == gui.WORLD


def test_the_boot_leaves_the_map_before_the_reader_is_proven():
    game = MapGame()
    memory = sensor(game)
    assert memory.leave_remote_view() is True
    assert game.up == "world" and game.keys == ["Escape", "Escape"]
    assert memory.leave_remote_view() is False and game.keys == ["Escape", "Escape"]
    stuck = MapGame()
    stuck.dead.add("Escape")
    stuck.key = lambda keysym: stuck.keys.append(keysym)  # the game ignores every key
    assert sensor(stuck).leave_remote_view(tries=3) is True and stuck.keys == ["Escape"] * 3
