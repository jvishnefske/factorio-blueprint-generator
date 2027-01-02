"""Which GUI is up - from memory first, from pixels only where memory is silent.

The bot used to decide this from two probe pixels on a screenshot. On
2026-12-11 that stopped a run at step 55, and on 2026-12-12 at step 6: the
pointer was parked on the research panel, the panel's tooltip covered one of
the two pixels, an *open* character screen read as "world", and every retry
pressed E again - which closed the screen it could not see, then reopened it,
for four recoveries (evidence: ``live/runs/m2/gui-probes-tooltip.json``).

The game knows what the player has open, and says so in memory
(``live/state.py``: ``gui_type`` and the class of the open GUI object):

==================  ========  ==========  =======================
what is up          gui_type  tick        reported here
==================  ========  ==========  =======================
nothing             0         advancing   ``world``
character screen    3         advancing   ``window``
a machine / chest   1         advancing   ``window``
production, ...     other     advancing   ``window``
game menu           0         **frozen**  ``menu``  (pixels say which
technology screen   0         **frozen**  ``tech``   of the two)
some other pause    0         frozen      ``paused``
==================  ========  ==========  =======================

Measured live, 2026-12-12 (``live/runs/m2/gui-memory.json``). Pixels are
consulted only to tell the menu from the technology screen while the tick is
frozen - neither is an "opened" GUI in the game's sense - and there the
classifier's menu/tech probes are not the ones a tooltip can hide.

:class:`PixelGui` is the old behaviour behind the same interface: the boot
sequence uses it before the memory reader exists, and it is the fallback when
the memory reader fails its self-test (:func:`selftest`) on a build whose
layout has moved.
"""

from __future__ import annotations

import time

from live.awaiting import timed_sleep
from live.state import GUI_TYPE_CONTROLLER, GUI_TYPE_ENTITY, GUI_TYPE_NONE

WORLD = "world"
WINDOW = "window"
MENU = "menu"
TECH = "tech"
PAUSED = "paused"
REMOTE = "remote"  # the map ("Remote view") covers the world; Escape closes it

GUI_TYPE_NAMES = {
    GUI_TYPE_NONE: "none",
    GUI_TYPE_ENTITY: "entity",
    2: "research",
    GUI_TYPE_CONTROLLER: "controller",
    4: "production",
    5: "item",
}

OPEN_TIMEOUT = 5.0  # seconds for a key press to show up as a GUI in memory
STALL_GRACE = 4.0  # an autosave freezes the tick for a moment; that is not a menu


class GuiTimeout(RuntimeError):
    """The GUI did not reach the state an action was waiting for."""


def accepts(want: str, got: str) -> bool:
    """Does the observed state satisfy the one waited for?

    "window" accepts the full-screen technology view too: both are "a GUI is
    up and taking input" (the contract ``GameSession.wait_gui`` always had).
    """
    return got in ({WINDOW, TECH} if want == WINDOW else {want})


class PixelGui:
    """GUI state from the screen's probe pixels (``live/driver.classify_gui``)."""

    source = "pixels"

    def __init__(self, session):
        self.session = session

    def state(self) -> str:
        return self.session.gui_state()

    def describe(self) -> str:
        return f"{self.state()} (pixels)"

    def wait(self, want: str, timeout: float = 12.0) -> None:
        try:
            self.session.wait_gui(want, timeout=timeout)
        except GuiTimeout:
            raise
        except RuntimeError as exc:
            raise GuiTimeout(str(exc)) from exc

    def close_all(self, tries: int = 6) -> None:
        self.session.close_guis(tries=tries)


class MemoryGui:
    """GUI state from the game's memory, with the tick as the pause signal.

    `state` is the M0 reader (``gui_type()``, ``gui_class()``), `tick_alive`
    a callable that is True when the simulation advanced during a short
    sample (``SensorSuite.tick_alive``). `session` supplies the Escape key and
    the pixel classifier for the one question memory cannot answer.
    """

    source = "memory"

    def __init__(
        self, session, state, tick_alive, sleep=time.sleep, clock=time.monotonic, log=print
    ):
        self.session = session
        self.mem = state
        self.tick_alive = tick_alive
        self.sleep = sleep
        self.clock = clock
        self.log = log

    def gui_type(self) -> int:
        return self.mem.gui_type()

    def state(self) -> str:
        if self.gui_type() != GUI_TYPE_NONE:
            return WINDOW
        if self.tick_alive():
            return REMOTE if self._remote_view() else WORLD
        seen = self.session.gui_state()
        return seen if seen in (MENU, TECH) else PAUSED

    def _remote_view(self) -> bool:
        """Is the map up? Memory says "no GUI" and the tick runs on with it
        (the walk keys then pan the map and the character stands still), so
        the session's screen is asked - where it can answer at no cost."""
        probe = getattr(self.session, "remote_view", None)
        return bool(probe()) if probe is not None else False

    def leave_remote_view(self, tries: int = 4) -> bool:
        """Escape out of the map if it is up; True when it was.

        For the boot, before the reader is proven: a game saved with the map
        up may load with it up, and the self-test's E would then open the
        map's ghost-cursor picker instead of the character screen.
        """
        was_up = False
        for _ in range(tries):
            if not self._remote_view():
                break
            was_up = True
            self.log("[gui] the map (remote view) is up: Escape")
            self.session.key("Escape")
            timed_sleep("gui.escape.settle", 0.5, sleep=self.sleep, clock=self.clock)
        return was_up

    def describe(self) -> str:
        """The state with what memory knows about it, for logs and errors."""
        kind = self.gui_type()
        if kind == GUI_TYPE_NONE:
            return self.state()
        name = GUI_TYPE_NAMES.get(kind, f"type {kind}")
        return f"window ({name}, {self.mem.gui_class() or 'unknown class'})"

    def wait(self, want: str, timeout: float = OPEN_TIMEOUT) -> None:
        """Poll until the GUI is in state `want`; :class:`GuiTimeout` if not."""
        deadline = self.clock() + timeout
        while True:
            got = self.state()
            if accepts(want, got):
                return
            if self.clock() >= deadline:
                raise GuiTimeout(f"GUI never reached state {want!r} (now {self.describe()})")
            timed_sleep("gui.wait.poll", 0.1, sleep=self.sleep, clock=self.clock)

    def close_all(self, tries: int = 8) -> None:
        """Escape out of whatever is open until memory shows the world view.

        Never presses a key on a guess: every Escape answers a state that was
        just read, and a frozen tick with nothing recognisable on screen is
        first given time to be an autosave.
        """
        for _ in range(tries):
            got = self.state()
            if got == WORLD:
                return
            if got == PAUSED and self._stall_passes():
                continue
            if got == REMOTE:
                self.log("[gui] the map (remote view) is up: Escape")
            self.session.key("Escape")
            self._settle(got)
        got = self.state()
        if got != WORLD:
            raise RuntimeError(f"could not get back to the world view (now {self.describe()})")

    def _stall_passes(self) -> bool:
        """Wait out a short freeze; True if the simulation came back by itself."""
        deadline = self.clock() + STALL_GRACE
        while self.clock() < deadline:
            timed_sleep("gui.stall.poll", 0.25, sleep=self.sleep, clock=self.clock)
            if self.tick_alive():
                return True
        return False

    def _settle(self, before: str, timeout: float = 2.0) -> None:
        """Give an Escape time to take effect (until the state changes)."""
        deadline = self.clock() + timeout
        while self.clock() < deadline:
            timed_sleep("gui.escape.settle", 0.15, sleep=self.sleep, clock=self.clock)
            if self.state() != before:
                return


def selftest(gui: MemoryGui, session, log=print, sleep=time.sleep) -> bool:
    """Prove the memory GUI reader on this game before anything relies on it.

    From the world view: the reader must say "nothing open", then show the
    character screen within a few seconds of pressing E, then nothing again
    after the second E. Anything else - an offset that moved in another
    build, a cell that does not change - and the caller keeps the pixel
    classifier instead. Leaves the game in the world view either way.
    """
    try:
        if gui.gui_type() != GUI_TYPE_NONE:
            log(f"[gui] self-test: expected no GUI at the start, memory says {gui.describe()}")
            return False
        session.key("e")
        try:
            gui.wait(WINDOW)
            opened = gui.gui_type()
        finally:
            session.key("e")
        if opened != GUI_TYPE_CONTROLLER:
            log(f"[gui] self-test: E opened gui_type {opened}, expected {GUI_TYPE_CONTROLLER}")
            timed_sleep("gui.selftest.close", 1.0, sleep=sleep)
            return False
        gui.wait(WORLD)
    except (RuntimeError, OSError) as exc:
        log(f"[gui] self-test failed: {exc}")
        return False
    log("[gui] GUI state comes from memory (self-test passed: none -> controller -> none)")
    return True
