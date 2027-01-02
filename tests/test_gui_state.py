"""The GUI-state classifier (live/driver.py), on pixels measured from the game.

Each fixture is what the probes read in a real session (1280x720, llvmpipe):
the world view at spawn, the character screen, the game menu, and the
technology screen.
"""

import json
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from live import driver  # noqa: E402

# probe order: MENU_GREEN x2, MENU_EXIT, MENU_TITLE, TECH_FRAME x5, WINDOW_TITLE x3.
# The third title probe (560, 177) was added on 2026-12-12; its readings are
# from that day's lab session (live/runs/m2/gui-probes-tooltip.json).
WORLD = [
    (30, 32, 9), (75, 74, 19), (111, 75, 28), (61, 56, 18),
    (47, 46, 14), (36, 33, 32), (57, 52, 8), (97, 102, 38), (129, 142, 46),
    (24, 22, 11), (45, 41, 17), (69, 69, 40),
]  # fmt: skip
INVENTORY = [
    (47, 46, 47), (36, 35, 36), (91, 87, 87), (49, 48, 49),
    (47, 46, 14), (36, 33, 32), (57, 52, 8), (97, 102, 38), (129, 142, 46),
    (49, 47, 48), (50, 49, 50), (50, 49, 50),
]  # fmt: skip
MENU = [
    (94, 182, 99), (94, 182, 99), (254, 90, 90), (50, 49, 50),
    (19, 19, 6), (15, 13, 13), (23, 21, 3), (40, 42, 15), (53, 58, 19),
    (10, 9, 4), (18, 17, 7), (29, 29, 17),
]  # fmt: skip
TECH = [
    (17, 17, 6), (31, 30, 10), (211, 82, 85), (27, 26, 8),
    (49, 48, 49), (49, 48, 49), (49, 48, 49), (49, 48, 49), (49, 48, 49),
    (10, 8, 4), (18, 15, 6), (23, 20, 9),
]  # fmt: skip

EVIDENCE = (
    Path(__file__).resolve().parent.parent / "live" / "runs" / "m2" / "gui-probes-tooltip.json"
)


def measured(name: str) -> list[tuple[int, int, int]]:
    """Probe pixels read from the live game, reordered to GUI_PROBES."""
    data = json.loads(EVIDENCE.read_text())
    by_point = dict(zip(map(tuple, data["points"]), data["readings"][name], strict=True))
    return [tuple(by_point[p]) for p in driver.GUI_PROBES]


@pytest.mark.parametrize("state", ["world", "window", "tech", "menu"])
@pytest.mark.parametrize("pointer", ["minimap", "research-panel"])
def test_a_tooltip_over_one_probe_does_not_change_the_state(state, pointer):
    """The blocker of two live runs. With the pointer resting on the research
    panel its tooltip covers (760, 177): that probe read (14, 14, 14) on an
    *open* character screen, the classifier said "world", and every retry
    pressed E at a screen it could not see."""
    assert driver.classify_gui(measured(f"{state}/{pointer}")) == state


@pytest.mark.parametrize(
    ("pixels", "state"),
    [(WORLD, "world"), (INVENTORY, "window"), (MENU, "menu"), (TECH, "tech")],
)
def test_measured_screens_classify(pixels, state):
    assert len(pixels) == len(driver.GUI_PROBES)
    assert driver.classify_gui(pixels) == state


def test_the_old_probe_point_is_not_used():
    """(640, 273) is on the Resume caption; it read green=109 against a
    threshold of 110 and a paused menu was taken for the world."""
    assert (640, 273) not in driver.GUI_PROBES


def test_menu_survives_one_bad_green_probe():
    pixels = list(MENU)
    pixels[0] = (62, 109, 65)  # the reading that broke the old detector
    assert driver.classify_gui(pixels) == "menu"


def test_tech_screen_is_not_mistaken_for_the_menu_by_its_red_tiles():
    """The tech list is full of red tiles; one lands on the Exit probe."""
    assert driver._is_red(TECH[2])
    assert driver.classify_gui(TECH) == "tech"


def test_grey_terrain_under_one_probe_is_still_the_world():
    pixels = list(WORLD)
    pixels[9] = (49, 48, 49)  # one title-bar probe happens to be frame grey
    assert driver.classify_gui(pixels) == "world"


class FakeSession(driver.GameSession):
    def __init__(self, states):
        super().__init__(workdir=Path("fake-session"))  # nothing is written: the fake never boots
        self.states = list(states)
        self.keys = []

    def gui_state(self):
        return self.states.pop(0) if len(self.states) > 1 else self.states[0]

    def key(self, keysym):
        self.keys.append(keysym)


def test_wait_gui_window_accepts_the_technology_screen(monkeypatch):
    monkeypatch.setattr(driver.time, "sleep", lambda s: None)
    FakeSession(["world", "tech"]).wait_gui("window")
    with pytest.raises(RuntimeError, match="never reached"):
        FakeSession(["world"]).wait_gui("window", timeout=0.01)


def test_close_guis_escapes_until_the_world_shows(monkeypatch):
    monkeypatch.setattr(driver.time, "sleep", lambda s: None)
    session = FakeSession(["tech", "menu", "world"])
    session.close_guis()
    assert session.keys == ["Escape", "Escape"]


# -- boot: "the game is up and the intro dialog is gone" -------------------------


def test_a_resumed_save_with_a_slightly_darker_hud_counts_as_in_game():
    """Live: (49, 48, 49) at the HUD probe, one short of the old 50..80 band;
    the boot pressed Tab for four minutes at a game that was already running."""
    assert driver.ingame_without_dialog((49, 48, 49), (34, 37, 9), (49, 53, 14))
    assert driver.ingame_without_dialog((46, 43, 42), (49, 53, 8), (49, 69, 16))
    assert driver.ingame_without_dialog((67, 62, 62), (24, 22, 11), (66, 57, 19))


def test_loading_screens_and_the_intro_dialog_are_not_in_game():
    assert not driver.ingame_without_dialog((0, 0, 0), (0, 0, 0), (0, 0, 0))  # black: loading
    assert not driver.ingame_without_dialog((143, 102, 46), (41, 44, 9), (58, 61, 14))  # no HUD
    assert not driver.ingame_without_dialog((60, 60, 60), (49, 48, 49), (64, 63, 64))  # dialog up


# -- the pointer ------------------------------------------------------------------


class PointerSession(driver.GameSession):
    def __init__(self):
        super().__init__(workdir=Path("/tmp/fbot-none"))
        self.sent: list[tuple[str, ...]] = []

    def _xdotool(self, *args, check=True):
        self.sent.append(args)
        return ""


def test_a_move_to_where_the_pointer_already_is_does_not_wait_for_it_to_leave():
    """`xdotool mousemove --sync` returns when the pointer has left its old
    position; told to go where it already is, it waits 15 s. Live, that was
    15 of the 19 seconds of every placement (park on the tile, click the tile)."""
    session = PointerSession()
    session.mouse_move(447, 192)
    session.mouse_move(447, 192)
    session.mouse_move(500, 192)
    assert session.sent == [
        ("mousemove", "--sync", "447", "192"),
        ("mousemove", "447", "192"),
        ("mousemove", "--sync", "500", "192"),
    ]


def test_click_parks_then_presses_without_a_second_synchronous_move(monkeypatch):
    monkeypatch.setattr(driver.time, "sleep", lambda s: None)
    session = PointerSession()
    session.mouse_move(447, 192)
    session.click(447, 192)
    assert session.sent[1:] == [("mousemove", "447", "192"), ("click", "1")]
