"""Alt mode (the entity-info overlay) is read from the HUD's ALT button and toggled with one key."""

from __future__ import annotations

from pathlib import Path

import pytest

from live import driver
from live.driver import ALT_BUTTON, GameSession, alt_mode_on

# Measured on a live 2.0.77 game, 1280x720: the button off, on, and off again.
OFF = (140, 140, 140)
ON = (241, 190, 100)


@pytest.mark.parametrize(
    ("px", "expected"),
    [
        (OFF, False),
        (ON, True),
        ((150, 148, 146), False),
        ((250, 200, 90), True),
        ((30, 30, 30), None),  # the dark gap beside the button
        ((60, 120, 200), None),  # a dialog or tooltip over the HUD
        ((255, 255, 255), None),
    ],
)
def test_alt_mode_on_reads_the_button(px, expected):
    assert alt_mode_on(px) is expected


class FakeSession(GameSession):
    """A GameSession whose HUD pixel is a script and whose key presses are recorded."""

    def __init__(self, pixels):
        super().__init__(workdir=Path("fake-session"))  # nothing is written: the fake never boots
        self.script = list(pixels)
        self.keys: list[str] = []
        self.coords_asked: list[list[tuple[int, int]]] = []

    def pixels(self, coords, shot=None):
        self.coords_asked.append(list(coords))
        return [self.script.pop(0) if len(self.script) > 1 else self.script[0]]

    def key(self, keysym):
        self.keys.append(keysym)


@pytest.fixture(autouse=True)
def _no_real_sleep(monkeypatch):
    monkeypatch.setattr(driver.time, "sleep", lambda _s: None)


def test_already_on_presses_nothing():
    s = FakeSession([ON])
    logs: list[str] = []
    assert s.ensure_alt_mode(True, log=logs.append) is True
    assert s.keys == []
    assert s.coords_asked == [[ALT_BUTTON]]
    assert logs == ["[gui] alt mode on"]


def test_off_presses_alt_once_then_confirms():
    s = FakeSession([OFF, ON])
    assert s.ensure_alt_mode(True, log=lambda _m: None) is True
    assert s.keys == ["alt"]


def test_can_turn_it_off_again():
    s = FakeSession([ON, OFF])
    assert s.ensure_alt_mode(False, log=lambda _m: None) is True
    assert s.keys == ["alt"]


def test_unreadable_button_is_looked_at_again_not_pressed():
    s = FakeSession([(60, 120, 200), (30, 30, 30), ON])
    assert s.ensure_alt_mode(True, log=lambda _m: None) is True
    assert s.keys == []


def test_never_confirmed_gives_up_after_the_tries_and_says_so():
    s = FakeSession([OFF])  # a press that does nothing: the button stays off
    logs: list[str] = []
    assert s.ensure_alt_mode(True, log=logs.append, tries=3) is False
    assert s.keys == ["alt", "alt", "alt"]
    assert logs == ["[gui] alt mode could not be set to on"]


def test_unreadable_throughout_gives_up_without_pressing():
    s = FakeSession([(30, 30, 30)])
    assert s.ensure_alt_mode(True, log=lambda _m: None, tries=2) is False
    assert s.keys == []


def test_rig_only_sets_alt_mode_when_asked():
    import inspect

    from live.rig import LiveRig

    # Off by default: a default run never presses a key for this.
    assert inspect.signature(LiveRig.__init__).parameters["alt_mode"].default is False
