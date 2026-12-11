"""The GUI-state classifier (live/driver.py), on pixels measured from the game.

Each fixture is what the probes read in a real session (1280x720, llvmpipe):
the world view at spawn, the character screen, the game menu, and the
technology screen.
"""

import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from live import driver  # noqa: E402

# probe order: MENU_GREEN x2, MENU_EXIT, MENU_TITLE, TECH_FRAME x5, WINDOW_TITLE x2
WORLD = [
    (30, 32, 9), (75, 74, 19), (111, 75, 28), (61, 56, 18),
    (47, 46, 14), (36, 33, 32), (57, 52, 8), (97, 102, 38), (129, 142, 46),
    (24, 22, 11), (45, 41, 17),
]  # fmt: skip
INVENTORY = [
    (47, 46, 47), (36, 35, 36), (91, 87, 87), (49, 48, 49),
    (47, 46, 14), (36, 33, 32), (57, 52, 8), (97, 102, 38), (129, 142, 46),
    (49, 47, 48), (50, 49, 50),
]  # fmt: skip
MENU = [
    (94, 182, 99), (94, 182, 99), (254, 90, 90), (50, 49, 50),
    (19, 19, 6), (15, 13, 13), (23, 21, 3), (40, 42, 15), (53, 58, 19),
    (10, 9, 4), (18, 17, 7),
]  # fmt: skip
TECH = [
    (17, 17, 6), (31, 30, 10), (211, 82, 85), (27, 26, 8),
    (49, 48, 49), (49, 48, 49), (49, 48, 49), (49, 48, 49), (49, 48, 49),
    (10, 8, 4), (18, 15, 6),
]  # fmt: skip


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
