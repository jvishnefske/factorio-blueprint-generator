"""Live action primitives: act, read back from memory, report the delta.

This is the engine's other backend (the first is live/simworld.py): the same
mission, the same verification contracts, executed against a real
achievements-enabled game through synthetic input only.

Every primitive follows the same shape — do the GUI/world interaction, then
let the engine re-read the world through the M0 memory reader (live/state.py)
and check the step's expectations. Nothing here decides whether an action
worked; that is the engine's job, from observed state. What *is* here is the
input sequence, and the facts each sequence depends on:

- **Screen mapping**: 48.13 px/tile at default zoom in the 1280x720 llvmpipe
  window, measured in R3 (``live/bpimport.world_to_screen``). The nominal 32
  in pilot.py is wrong and lands a tile off.
- **Where to click to place something**: an even footprint centers on a tile
  corner, so the cursor goes to the center of the footprint's top-left tile
  and the game snaps to the nearest corner; an odd footprint centers on a tile
  center, so the cursor goes there. R3 landed 198/200 placements on the exact
  target tile this way, and the two misses placed nothing at all (caught by
  read-back).
- **Which slot holds the item**: from memory, not bookkeeping. Crafted items
  merge into existing stacks (DESIGN.md lesson 4), so the slot index comes
  from ``State.slot_of`` and maps straight to a GUI pixel.
- **Escape cancels, E closes** (lesson 3): closing the inventory with Escape
  returns a held stack; closing with E keeps it on the cursor.
- **Dwell before every press** (lesson 1): the game samples its cursor per
  frame, and a frame is 50-100 ms under software rendering.
- **Fast transfer in the world**: ctrl+click an entity with a stack held
  inserts that whole stack; ctrl+click it with an empty hand takes its
  contents. For an *exact* count the drop key (Z) hands one item to the entity
  under the cursor per press (one-item-per-right-click did nothing live); the
  insert primitive counts those presses against memory.

Calibration status, honestly: the sequences for craft, place, rotate, mine,
insert, take and walk are built from flows already exercised live (R1-R4 and
``mission_first_plates``). The three GUI-heavy ones — ``set_recipe``,
``research`` and ``stamp`` — follow the documented 2.0 layout but their pixel
constants have not been confirmed on this host yet; they are collected in
:data:`NEEDS_CALIBRATION` and every one of them is still verified by read-back,
so a wrong constant fails the step loudly instead of silently doing nothing.
"""

from __future__ import annotations

import contextlib
import math
import struct
import time
from pathlib import Path

from live import cheapinsert as ci
from live import craftsearch
from live.bpimport import PX_PER_TILE, world_to_screen
from live.engine import BackendError, FatalError
from live.gui import WINDOW, WORLD, GuiTimeout, PixelGui
from live.mission import EntitySpec, Step, WorldView

# -- GUI geometry (1280x720 window, UI scale 100%) ----------------------------

INV_SLOT0 = (341, 241)  # first main-inventory slot, character screen open
INV_PITCH = 31
INV_COLUMNS = 10
FIRST_RECIPE_SLOT = (668, 272)  # first result with the crafting search active
# Result to result in the crafting grid. Measured on the video of
# run-20261214-064456 (m5-0556-craft, 26:41): "inserter" showed burner
# inserter, inserter and long-handed inserter centred at x 668, 698, 728.
CRAFT_PITCH = 30
# An assembler that has a recipe opens its machine GUI: the character's
# inventory on the left (the same grid as INV_SLOT0), the machine on the
# right with a gear button beside the recipe name that opens the picker.
# Measured live on run-20261214-020339 (m5-0444-recipe, screenshot of :96):
# the button spans x 924-952, y 343-371. The old (560, 250) was inventory
# slot 7, so the "recipe button" click picked up a stack instead.
RECIPE_BUTTON = (938, 357)
# The recipe picker a machine with no recipe opens straight away ("Select a
# recipe for assembling"): its first result with the search active. Measured
# on the video of run-20261213-223312 (m5-0333-recipe, 22:41): the red-pack
# result sits here, while FIRST_RECIPE_SLOT - the character screen's crafting
# grid - lands on the picker's "Intermediate products" tab, whose icon passes
# slot_filled, so the old click picked a tab and the recipe stayed None.
RECIPE_PICKER_SLOT = (505, 315)
# The picker's results sit CRAFT_PITCH apart, 10 to a row: run-20261214-151557
# (m5-1551-recipe, 48:58) showed "inserter"'s three results at x 505, 535, 565.
RESEARCH_START = (390, 348)  # technology screen: "Start research" (measured live)
TECH_SEARCH = (425, 378)  # technology screen: the list's search button
TECH_FIRST_RESULT = (70, 425)  # first tile of the (filtered) technology list
TECH_RESULT_PITCH = 54  # tiles are 54 px apart
TECH_CANDIDATES = 4  # search results to try before giving up
RESEARCH_CONFIRM = 400.0  # seconds to wait for an autosave that shows the research
IMPORT_SHORTCUT = (1185, 690)  # shortcut bar: "Import string"
IMPORT_CONFIRM = (760, 520)  # import dialog: "Import"
SILO_LAUNCH = (640, 600)  # rocket silo GUI: launch button

#: Primitives whose pixel constants still need a live calibration pass.
NEEDS_CALIBRATION = ("set_recipe", "stamp", "launch")

# Fixed waits, in seconds. Every one of them is a pause *between* a key or a
# click and the next thing, and every action runs through several: measured on
# 2026-12-12 (live/runs/m3/timing-before.json) a one-item craft took 4.9 s of
# which 3.05 s were sleeps, a placement 3.2 s of which 1.75, an insert 3.9 s of
# which 2.85. The game is far quicker than these were written for: a click
# 0.03 s after the pointer warp landed on the right tile 8 times in 8 while a
# second game and a screen recording were running (live/runs/m3/timing-after.json),
# and everything below is read back from memory afterwards, so a pause that is
# too short costs a retry, never a wrong result.
DWELL = 0.15  # pointer warp -> click: the game samples its pointer once per frame
PLACE_SETTLE = 0.3  # extra dwell after the inventory closes, before a placement
HOLD_SETTLE = 0.15  # character screen open -> click the slot
STEP_SETTLE = 0.1  # after every step, before the engine looks at the world again
AFTER_CLICK = 0.2  # after a click or key that changes the world, before reading back
POLL = 0.2  # how often a read-back loop looks at memory (a read costs microseconds)
CRAFT_OPEN_SETTLE = 0.2  # character screen open -> ctrl+f
CRAFT_SEARCH_SETTLE = 0.3  # ctrl+f -> typing the recipe name
CRAFT_FILTER_SETTLE = 0.6  # name typed -> the filtered result is drawn
CRAFT_CLICK_GAP = 0.1  # between two clicks on the recipe
DROP_HOLD = 0.09  # seconds the drop key stays down: longer than one frame
DROP_GAP = 0.11  # and up for as long again, so every press is its own event
# Seconds a press may take to show in memory before it counts as swallowed
# and is pressed again. 0.3 s let a late count read as a miss: the extra
# press put one item too many in (run-20261214-150100, m5-1096: 13 of 12
# circuits, and the second drill assembler made 3 of its 4 drills).
DROP_SETTLE = 1.0
INSERT_ROUNDS = 4  # re-count and top up this many times before giving up
CRAFT_STALL = 45.0  # seconds without a new item before a craft wait gives up
MINE_STALL = 6.0  # seconds without a new item before a resource tile counts as empty
RESOURCE_REACH = 2.5  # tiles; the character's resource reach is 2.7
MINE_RELOCATIONS = 3  # walks to thicker ore before a mining order gives up
# Where a world click is safe in the 1280x720 window: clear of the minimap and
# side panel (right), the quickbar and weapon panel (bottom) and the window's
# black margin. Measured from screenshots; (x0, y0, x1, y1).
WORLD_RECT = (60, 60, 1030, 590)
# Where the pointer rests while Q is pressed: on the minimap. Nothing there to
# pipette, and - unlike the research panel at (1150, 52), where it used to
# rest - nothing that raises a tooltip. That tooltip covered the pixel the
# GUI classifier read, an open character screen was taken for the world view,
# and two live runs died on "GUI never reached state 'window'" (measured:
# live/runs/m2/gui-probes-tooltip.json).
POINTER_PARK = (1136, 225)
HOLD_TRIES = 2  # times to pick a stack before giving up
# A step that has failed twice is not tried a third time from the same spot:
# the character walks round to another side of the target first (east, north,
# west, south in turn), so the click is mapped from a different pose and a
# different part of the screen.
ESCALATE_FROM = 3  # the attempt number from which recover() re-approaches
REAPPROACH_SIDES = ((1.0, 0.0), (0.0, -1.0), (-1.0, 0.0), (0.0, 1.0))
REAPPROACH_KINDS = frozenset({"place", "insert", "take", "mine", "rotate", "set_recipe", "launch"})
STEP_CLEARANCE = {"set_recipe": 2.5, "launch": 5.5, "insert": 1.5, "take": 1.5}
HAND_SETTLE = 1.5  # seconds for a pick-up or a put-back to show in memory
APPROACH_DISTANCE = 2.5  # tiles from a target when walking closer to click it
#: What carries a character standing on it (pipe-to-ground is walked over too,
#: but does not move).
MOVING_BELTS = ("transport-belt", "underground-belt", "splitter", "loader")


def inv_slot_px(index: int) -> tuple[int, int]:
    """Screen pixel of main-inventory slot `index` (row-major, 10 per row)."""
    row, col = divmod(index, INV_COLUMNS)
    return (INV_SLOT0[0] + col * INV_PITCH, INV_SLOT0[1] + row * INV_PITCH)


#: Buildings the game turns itself (the prototype flag "filter-directions"):
#: an offshore pump faces the water of the site it is held over. Measured
#: live: R presses before the click change nothing, and on a corner where two
#: facings are legal the game chose - so the facing is a property of the
#: site, which the planner picks, and all this side can do is read it back.
SELF_ORIENTING = frozenset({"offshore-pump"})


def cursor_point(center: tuple[float, float], size: tuple[int, int]) -> tuple[float, float]:
    """World point to hover so a placement lands centered on `center`.

    The game snaps a building to the grid position nearest the cursor: the
    nearest tile *corner* for an even footprint, the nearest tile center for
    an odd one. Either way the point with the most margin is `center` itself,
    half a tile from every wrong answer.

    This used to hover the middle of the top-left footprint tile for even
    sizes, which is exactly *on* the boundary between two snaps: live, a 2x2
    burner drill aimed at (68, 18) landed on (67, 18) - the read-back caught
    it, with the item spent.
    """
    del size  # the rule is the same for every footprint; kept for callers
    return (float(center[0]), float(center[1]))


class AutosaveResearch:
    """Research state from the newest autosave, through the oracle.

    Memory does not give us the force's technology set yet (live/STATE.md), so
    the only read-only source is the game's own autosave, dumped on a copy.
    That costs a couple of minutes of latency, which is why it is cached and
    refreshed at most every `min_interval` seconds. Without one of these a
    mission's ``researched`` conditions come back UNKNOWN, and the engine
    reports those steps as unverified rather than passing them.
    """

    def __init__(self, workdir: Path | str, min_interval: float = 120.0, log=print):
        self.workdir = Path(workdir)
        self.min_interval = min_interval
        self.log = log
        self._last = 0.0
        self._state: tuple[frozenset[str], str | None] | None = None
        self._seen: tuple[str, float] | None = None  # (save name, mtime) last dumped
        #: The last full progress dump (research, production, launch count,
        #: game tick), or None before the first autosave has been read.
        self.progress: dict | None = None
        #: Wall-clock time the autosave behind `progress` was written.
        self.progress_time = 0.0

    def newest_autosave(self) -> Path | None:
        saves = sorted(
            (self.workdir / "saves").glob("_autosave*.zip"), key=lambda p: p.stat().st_mtime
        )
        return saves[-1] if saves else None

    def refresh(self) -> tuple[frozenset[str], str | None] | None:
        """Read the newest autosave now, ignoring the rate limit."""
        self._last = -1e18
        return self()

    def __call__(self) -> tuple[frozenset[str], str | None] | None:
        now = time.monotonic()
        if self._state is not None and now - self._last < self.min_interval:
            return self._state
        save = self.newest_autosave()
        if save is None:
            return self._state
        seen = (save.name, save.stat().st_mtime)
        if seen == self._seen:
            return self._state  # nothing newer to learn from
        try:
            from live.oracle import dump_progress

            db = dump_progress(save, self.workdir / "oracle-progress")
        except Exception as exc:  # an oracle hiccup must not kill a run
            self.log(f"[actions] research read failed: {exc}")
            return self._state
        self.progress = db
        self.progress_time = seen[1]
        self._seen = seen
        self._state = (frozenset(db.get("researched", ())), db.get("current"))
        self._last = now
        return self._state


class HazardError(BackendError, FatalError):
    """The step would walk the character into reach of an enemy nest."""


#: A walk whose target is nearer than this to a known spawner or worm is
#: refused (tiles). Live the character died 38 tiles from a spawner and 32
#: from a worm (run-20270101-103430, m5-0718: biters stand ~15 tiles out and
#: see 30). Below the compiler's clearance (live/simworld.NEST_CLEARANCE), so
#: a plan made with the same nests never trips it.
NEST_GUARD = 48.0


class LiveBackend:
    """Verified action primitives against a real game session.

    `session` is a live/driver.GameSession, `state` the attached M0 reader
    (live/state.py), `mover` anything with ``goto(x, y, tol=...)`` (the
    tick-exact mover or the navigator). `research` is an optional callable
    returning ``(researched set, current tech)`` — without it, research
    conditions stay unknown instead of silently passing.
    """

    def __init__(
        self,
        session,
        state,
        mover=None,
        research=None,
        radius: float = 24.0,
        px_per_tile: float = PX_PER_TILE,
        health=None,
        gui=None,
        vision=None,
        log=print,
        sleep=time.sleep,
        clock=time.monotonic,
        wall=time.time,
        game_clock=None,
        game_sleep=None,
        precise=None,
        cheap_inserts: bool = False,
        half_transfer: bool = False,
        nests=(),
    ):
        # Enemy spawners and worms the map knew when the run was planned,
        # (x, y) each; the autosave dumps add the ones that settled since.
        self.nests = [(float(x), float(y)) for x, y in nests]
        # Which GUI is up: live/gui.MemoryGui in a real run (the rig builds
        # it once the sensors are locked), the pixel classifier otherwise.
        self.gui = gui or PixelGui(session)
        # Optional ground truth (live/visioncheck.py, needs OpenCV): after an
        # action, what memory says is compared with what the screen shows.
        # It only watches and counts; nothing here decides anything from it.
        self.vision = vision
        # Two kinds of time (live/gameclock.py). `sleep`/`clock` pace the
        # input: pauses between keys and clicks, GUI and hand settles - things
        # that take rendered frames. `game_sleep`/`game_clock` time what the
        # simulation does: crafting, mining, research, the launch. In a real
        # run both come from the tick counter; they differ by the game speed
        # in fast mode. Default: the same clock (unit tests, speed 1).
        self.sleep = sleep  # injectable so the unit tests do not really wait
        self.clock = clock
        self.game_clock = game_clock or clock
        self.game_sleep = game_sleep or sleep
        # () -> context manager for inputs whose *count* matters (the drop
        # key). Fast mode runs them at game speed 1 (live/fastmode.slowed);
        # the default is a do-nothing context.
        self.precise = precise or contextlib.nullcontext
        self.wall = wall  # wall-clock time, comparable with a save file's mtime
        self.session = session
        self.state = state
        self.mover = mover
        self.research = research
        self.radius = radius
        self.px_per_tile = px_per_tile
        self.log = log
        self.health = health  # () -> bool: check and repair the sensors
        # C12: land inside a tolerance with stack/half transfers and one
        # read-back instead of one Z press and one read per item (live/cheapinsert.py).
        self.cheap_inserts = cheap_inserts
        self.half_transfer = half_transfer  # ctrl+right moves half: unproven live, off
        self.insert_stats: list[dict] = []  # one row per insert step: presses, seconds
        self.launch_presses = 0  # times we pressed launch - a belief, never evidence

    # -- observation -------------------------------------------------------

    #: Reads of the world that are retried: a torn read of memory the game is
    #: writing at that instant (a building placed a moment ago) is not an
    #: error in the next read, and must not end a run.
    OBSERVE_TRIES = 3

    def _snapshot(self):
        for attempt in range(1, self.OBSERVE_TRIES + 1):
            try:
                return self.state.snapshot(radius=self.radius, contents=True)
            except (OverflowError, struct.error, ValueError, OSError) as exc:
                if attempt == self.OBSERVE_TRIES:
                    raise
                self.log(f"[actions] the world read failed ({exc!r}); reading it again")
                self.sleep(0.2)
        raise AssertionError("unreachable")

    def observe(self) -> WorldView:
        snap = self._snapshot()
        researched = current = rockets = production = None
        queue: list[str] = []
        if self.research is not None:
            got = self.research()
            if got is not None:
                researched, current = got
            # The launch count and the production statistics come from the
            # same autosave dump. They are only ever what the game recorded:
            # without a dump they stay None, and a condition on them is
            # UNKNOWN rather than passed.
            progress = getattr(self.research, "progress", None)
            if progress is not None:
                rockets = progress.get("rockets_launched")
                production = progress.get("production")
                queue = list(progress.get("queue") or [])
        return WorldView(
            x=snap.x,
            y=snap.y,
            tick=snap.tick,
            inventory=dict(snap.inventory),
            entities=[
                EntitySpec(
                    name=e.name,
                    x=e.x,
                    y=e.y,
                    direction=e.direction,
                    recipe=e.recipe,
                    contents=e.contents,
                    fuel=e.fuel,
                )
                for e in snap.entities
            ],
            researched=researched,
            researching=current,
            research_queue=tuple(queue),
            rockets_launched=rockets,
            production=production,
        )

    def pose(self) -> tuple[float, float]:
        if self.state.pose is None:
            raise BackendError("no pose sensor attached")
        return self.state.pose.read()

    def screen(self, world: tuple[float, float]) -> tuple[int, int]:
        """Screen pixel for a world position, from a *settled* pose.

        Every world click is mapped from where the character is, so a pose
        that is still changing puts the cursor on the wrong tile. Live runs
        showed exactly that: a placement consumed its item and the chest
        turned up somewhere else (and once the character itself had wandered
        onto the build site). Releasing the movement keys and waiting for two
        agreeing reads costs a fraction of a second.
        """
        return world_to_screen(
            self.session.geometry(), self.settle_pose(), world, px_per_tile=self.px_per_tile
        )

    def clickable(self, point: tuple[int, int]) -> bool:
        """Is this screen point on the world, clear of every HUD panel?"""
        x, y = point
        return WORLD_RECT[0] <= x <= WORLD_RECT[2] and WORLD_RECT[1] <= y <= WORLD_RECT[3]

    def aim(self, world: tuple[float, float], clearance: float = 0.0) -> tuple[int, int]:
        """Screen pixel for a world position, walking closer if the HUD covers it.

        Build reach is ten tiles but the view is not: five tiles below the
        character the quickbar is in the way, and to the right the minimap
        is. A click there lands on the GUI - live, a furnace "placed" 5.7
        tiles south went nowhere, four times. When the mapped point is not
        clickable the character walks to `clearance` + 2.5 tiles from the
        target (far enough not to stand on a building site) and maps again.
        """
        point = self.screen(world)
        if self.clickable(point) or self.mover is None:
            return point
        here = self.pose()
        dx, dy = here[0] - world[0], here[1] - world[1]
        dist = max(1e-6, (dx * dx + dy * dy) ** 0.5)
        keep = clearance + APPROACH_DISTANCE
        # Straight in if that is enough; otherwise stand east of the target
        # (it is then to our left, where the view has no panels), or south.
        spots = [
            (world[0] + dx / dist * keep, world[1] + dy / dist * keep),
            (world[0] + keep, world[1]),
            (world[0], world[1] + keep),
        ]
        geometry = self.session.geometry()
        gx, gy = spots[0]
        for spot in spots:
            seen_from = world_to_screen(geometry, spot, world, px_per_tile=self.px_per_tile)
            if self.clickable(seen_from):
                gx, gy = spot
                break
        self.log(f"[actions] {world} is under the HUD at {point}; walking to ({gx:.1f}, {gy:.1f})")
        self.mover.goto(gx, gy, tol=0.7)
        return self.screen(world)

    def settle_pose(self, tol: float = 0.03, tries: int = 12) -> tuple[float, float]:
        """Release any held movement key and wait until the pose stops moving."""
        for key in ("w", "a", "s", "d"):
            self.session.key_up(key)
        last = self.pose()
        for _ in range(tries):
            self.sleep(0.15)
            now = self.pose()
            if abs(now[0] - last[0]) < tol and abs(now[1] - last[1]) < tol:
                return now
            last = now
        self.log(f"[actions] pose never settled (last {last})")
        return last

    # -- housekeeping ------------------------------------------------------

    def _see(self, check: str, *args, **kw) -> None:
        """Run one vision cross-check, if the mode is on; never raises."""
        if self.vision is None:
            return
        try:
            getattr(self.vision, check)(*args, **kw)
        except Exception as exc:  # a watcher must never break what it watches
            self.log(f"[actions] vision check {check} raised {exc!r}")

    def _frame(self):
        """The screen right now, for a later before/after comparison (or None)."""
        if self.vision is None:
            return None
        try:
            return self.vision.frame()
        except Exception as exc:
            self.log(f"[actions] vision frame grab raised {exc!r}")
            return None

    def held(self) -> tuple[str, int] | None:
        """The stack on the cursor as (item, count), from memory; None = empty."""
        return self.state.cursor_stack()

    def _await_hand(self, want, timeout: float = HAND_SETTLE) -> bool:
        """Poll memory until `want(held)` is true; False when it never is."""
        deadline = self.clock() + timeout
        while True:
            if want(self.held()):
                return True
            if self.clock() >= deadline:
                return False
            self.sleep(0.1)

    def clear_hand(self) -> None:
        """Put whatever is on the cursor back - only if memory says something is.

        Q is two keys in one: with something in hand it clears the cursor, and
        with an *empty* hand it is the pipette - it picks up whatever building
        would go on the thing under the pointer. Over an ore tile that is a
        mining drill: live, a routine "clear the hand" above the iron patch
        pulled the drill stack out of the inventory onto the cursor, and the
        next step reported "no burner-mining-drill in the inventory". So the
        key is only pressed when the cursor stack read from memory is not
        empty, with the pointer resting where there is nothing to pipette,
        and the result is read back.
        """
        held = self.held()
        if held is None:
            return
        for _ in range(3):
            self.session.mouse_move(*POINTER_PARK)
            self.sleep(DWELL)  # the game samples its pointer once per frame
            self.session.key("q")
            if self._await_hand(lambda now: now is None):
                return
            self._unfocus_text_input()
        raise BackendError(f"could not put {held[0]} back: it is still on the cursor")

    def _unfocus_text_input(self) -> None:
        """Take keyboard focus back from a text line the game shows no GUI for.

        run-20261214-181058, m5-0456/0457 (run.mp4 at 0:18:57): a fast-mode
        speed command whose Return never registered left the console's input
        line open, and every Q went into it as text ("/c game.speed=10qqqq")
        while memory read the world view (the console is not a GUI to the
        game) - four recoveries of "still on the cursor". Escape closes the
        console and drops the text. With nothing focused it opens the game
        menu instead; ``close_all`` sees that (the tick freezes) and closes it.
        """
        self.log("[actions] Q did not clear the hand: Escape, in case a text line has the keys")
        self.session.key("Escape")
        self.sleep(DWELL)
        self.gui.close_all()

    def open_inventory(self) -> None:
        """Open the character screen and *see* it open, or raise.

        E toggles. Pressing it again because the screen "did not open" closes
        a screen that did - the loop two live runs died in - so a miss is
        answered by going back to the world view first (Escape, read back),
        never by a second E on a guess.
        """
        for attempt in (1, 2):
            if self.gui.state() != WORLD:
                self.gui.close_all()
            self.session.key("e")
            try:
                self.gui.wait(WINDOW)
            except GuiTimeout as exc:
                self.log(f"[actions] the character screen did not open (try {attempt}): {exc}")
                continue
            if self.vision is not None:
                self.sleep(0.3)  # let the frame with the open screen reach the display
                self._see("check_gui", WINDOW)
                self._see("check_inventory_slots", set(self.state.read_slots()))
            return
        self.gui.close_all()
        raise GuiTimeout("the character screen never opened")

    def close_inventory(self) -> None:
        """Close the character screen with E, which keeps a held stack."""
        for _ in range(4):
            if self.gui.state() == WORLD:
                return
            self.session.key("e")  # E keeps the stack; Escape would cancel it
            try:
                self.gui.wait(WORLD, timeout=2.0)
            except GuiTimeout:
                continue
            if self.vision is not None:
                self.sleep(0.3)
                self._see("check_gui", WORLD)
            return
        raise BackendError("could not close the inventory while holding a stack")

    def recover(self, step: Step, attempt: int) -> str:
        """Between retries: back to a *known* state - world view, empty hand.

        Both are read back from memory, so the next attempt starts from what
        the game says is true and not from what the last attempt assumed.
        From the third attempt on the same thing is not simply tried again:
        the window gets the keyboard focus back (a key that goes nowhere
        looks exactly like a GUI that will not open) and the character moves
        to another side of the target. Returns what was done, for the log.
        """
        self.log(f"[actions] recovering before attempt {attempt} of {step.id}")
        for key in ("w", "a", "s", "d", "ctrl", "shift"):
            self.session.key_up(key)  # nothing a dead attempt held may stay down
        self.session.mouse_up(3)
        if self.health is not None:
            self.health()
        self.gui.close_all()
        self.clear_hand()
        done = "world view, empty hand"
        if attempt >= ESCALATE_FROM:
            self.session.focus()
            spot = self.reapproach(step, attempt)
            if spot is not None:
                done += f", re-approached from ({spot[0]:.1f}, {spot[1]:.1f})"
        return done

    def reapproach(self, step: Step, attempt: int) -> tuple[float, float] | None:
        """Walk to another side of the step's target; None if there is none."""
        if self.mover is None or step.kind not in REAPPROACH_KINDS or "x" not in step.params:
            return None
        target = (float(step.params["x"]), float(step.params["y"]))
        if "tx" in step.params:  # a mine aimed off the trunk: go round the trunk
            target = (float(step.params["tx"]), float(step.params["ty"]))
        clearance = STEP_CLEARANCE.get(step.kind, 1.0)
        if step.kind == "place":
            clearance = max(_entity_size(step.params["entity"])) / 2
        keep = clearance + APPROACH_DISTANCE
        first = (attempt - ESCALATE_FROM) % len(REAPPROACH_SIDES)
        sides = [REAPPROACH_SIDES[(first + k) % len(REAPPROACH_SIDES)] for k in range(4)]
        spots = [(target[0] + dx * keep, target[1] + dy * keep) for dx, dy in sides]
        # Not onto a belt: it carries the character off (live m5-0848, the
        # spot east of a belt's end was on the belt, which took the character
        # to its end, onto the very tile it was to build on).
        spot = next((p for p in spots if not self._on_belt(p)), spots[0])
        self.log(f"[actions] {step.id}: trying from another side, walking to {spot}")
        try:
            self.mover.goto(spot[0], spot[1], tol=0.7)
        except Exception as exc:  # a failed walk must not end the recovery
            self.log(f"[actions] could not re-approach {step.id}: {exc!r}")
            return None
        return spot

    def _on_belt(self, point: tuple[float, float]) -> bool:
        """Is `point` on a belt, splitter or loader (the things that move a
        character standing on them), as memory has them now?"""
        try:
            near = self.state.entities_near(point[0], point[1], 2.0)
        except Exception:  # a read that fails must not end the recovery
            return False
        for e in near:
            if not e.name.endswith(MOVING_BELTS):
                continue
            w, h = _entity_size(e.name)
            if e.direction in (4, 12):  # a splitter turned east/west is 1 x 2
                w, h = h, w
            if abs(point[0] - e.x) <= w / 2 and abs(point[1] - e.y) <= h / 2:
                return True
        return False

    def settle(self, step: Step) -> None:
        self.sleep(float(step.params.get("settle", STEP_SETTLE)))

    # -- inventory handling ------------------------------------------------

    def hold(self, item: str) -> int | None:
        """Get a stack of `item` onto the cursor; returns the slot it came from.

        The slot comes from memory (R1), so this never guesses which slot a
        crafted item merged into - and so does the proof that the click
        worked: the stack is on the cursor when memory says it is. Returns
        None when the item was already in hand (a retry, or a game saved
        mid-step: the cursor stack is not in the inventory array, and looking
        only there used to report "no stone-furnace in the inventory").
        """
        held = self.held()
        if held is not None and held[0] == item:
            if self.gui.state() != WORLD:
                self.close_inventory()
            return None
        if held is not None:
            self.clear_hand()
        for attempt in range(1, HOLD_TRIES + 1):
            slot = self.state.slot_of(item)
            if slot is None:
                raise BackendError(f"no {item} in the inventory")
            self.open_inventory()
            self.sleep(HOLD_SETTLE)
            self.session.click(*inv_slot_px(slot))
            if self._await_hand(lambda now: now is not None and now[0] == item):
                self.close_inventory()
                return slot
            self.log(
                f"[actions] slot {slot} did not put {item} on the cursor "
                f"(try {attempt}, holding {self.held()}); starting over from the world view"
            )
            self.gui.close_all()
            self.clear_hand()
        raise BackendError(f"could not pick up {item}: the cursor never held it")

    # -- primitives --------------------------------------------------------

    def known_nests(self) -> list[tuple[float, float]]:
        """Every nest the run knows of: the map's, and the newest autosave's."""
        progress = getattr(self.research, "progress", None) or {}
        fresh = [(float(n["x"]), float(n["y"])) for n in progress.get("nests") or ()]
        return [*self.nests, *fresh]

    def guard_nests(self, x: float, y: float) -> None:
        """Refuse to walk to a place enemies defend: :class:`HazardError`.

        Fatal on purpose. The character has no way to win that fight, a
        retry walks in again, and a death ends the run with its inventory on
        the ground; stopping here leaves a game that can be resumed once the
        plan keeps clear of the nest.
        """
        near = min(self.known_nests(), key=lambda n: math.hypot(n[0] - x, n[1] - y), default=None)
        if near is None:
            return
        dist = math.hypot(near[0] - x, near[1] - y)
        if dist < NEST_GUARD:
            raise HazardError(
                f"({x:.1f}, {y:.1f}) is {dist:.0f} tiles from an enemy nest at "
                f"({near[0]:.1f}, {near[1]:.1f}), inside the {NEST_GUARD:.0f}-tile guard: "
                "not walking the character into biter range; replan with the nests of "
                "this run's newest autosave (speedrun.py --enemies-from SAVE)"
            )

    def do_walk(self, step: Step) -> str:
        x, y = float(step.params["x"]), float(step.params["y"])
        if self.mover is None:
            raise BackendError("no mover attached")
        self.guard_nests(x, y)
        start, before = self.pose(), self._frame()
        self.mover.goto(x, y, tol=float(step.params.get("tol", 1.0)))
        here = self.pose()
        if before is not None:
            # The camera follows the character: the terrain must have
            # scrolled by exactly the distance memory says we walked.
            self.settle_pose()
            here = self.pose()
            self._see("check_pose", before, self._frame(), (here[0] - start[0], here[1] - start[1]))
        return f"at ({here[0]:.2f}, {here[1]:.2f})"

    def do_craft(self, step: Step) -> str:
        """Craft through the character screen's recipe search (live-validated)."""
        item = step.params["item"]
        count = int(step.params["count"])
        recipe = step.params.get("recipe") or item
        name = craftsearch.query(recipe)
        # One click is one *craft*, and a craft can make several items (two
        # cables, two belts): clicking once per item would spend twice the
        # plates the plan budgeted.
        clicks = max(1, -(-count // _result_amount(recipe, item)))
        self.clear_hand()  # a held stack is not in the inventory the recipe draws on
        before = self.state.read_inventory().get(item, 0)
        self.open_inventory()
        self.sleep(CRAFT_OPEN_SETTLE)
        self.session.key("ctrl+f")
        self.sleep(CRAFT_SEARCH_SETTLE)
        self.session.type_text(name)
        self.sleep(CRAFT_FILTER_SETTLE)
        # Not always the first result: "inserter" lists the burner inserter
        # first (m5-0556). The compiler names the slot when it is another.
        col, row = step.params.get("slot") or (0, 0)
        at = (FIRST_RECIPE_SLOT[0] + col * CRAFT_PITCH, FIRST_RECIPE_SLOT[1] + row * CRAFT_PITCH)
        # Either probe: slot_filled's four pixels miss the thin, dark small
        # electric pole when the pointer is not over the slot (run-20261231-
        # 142220 m5-0818: the result was on screen with its count, all four
        # probes fell on the dark slot background, and every retry saw "no
        # result"); icon_in_slot's grid sees it. It saw every other search
        # result in that run, so it stays as the first check.
        if not (self.session.slot_filled(*at) or self.session.icon_in_slot(*at)):
            self.gui.close_all()
            return f"recipe search for {name!r} showed no result at slot {(col, row)}"
        for _ in range(clicks):
            self.session.click(*at)
            self.sleep(CRAFT_CLICK_GAP)
        self.gui.close_all()
        return self._await_crafted(item, before, count, clicks, float(step.timeout or 600.0))

    def _await_crafted(self, item: str, before: int, count: int, clicks: int, timeout: float):
        """Wait for the hand-crafting queue to deliver, watching the inventory.

        Queueing is instant and crafting is not (a science pack takes five
        seconds). Reading back straight after the clicks fails the step, and
        the retry queues the whole order a second time.
        """
        deadline = self.game_clock() + timeout
        last, last_change = before, self.game_clock()
        while self.game_clock() < deadline:
            now = self.state.read_inventory().get(item, 0)
            if now - before >= count:
                return f"crafted {now - before}x {item} ({clicks} crafts)"
            if now != last:
                last, last_change = now, self.game_clock()
            elif self.game_clock() - last_change > CRAFT_STALL:
                break  # nothing has come out for a long time: the queue is stuck or empty
            self.sleep(POLL)
        got = self.state.read_inventory().get(item, 0) - before
        return f"queued {clicks} crafts of {item} but only {got}/{count} arrived"

    def do_place(self, step: Step) -> str:
        """Put a building down at a tile, facing the way the mission asked.

        Rotation is counted from a fresh pick-up. Measured live (2.0.77): R
        turns the building in hand a quarter turn clockwise, and the turn is
        forgotten the moment the stack leaves the cursor - put back with Q,
        or used up - so a stack picked up now faces north. A stack that is
        *already* in hand (a retry) may carry an earlier attempt's turns and
        is put back first.

        What lands is read back before the step ends. A building of this kind
        that appeared somewhere else or facing another way is mined back into
        the inventory and reported, so the retry starts with the item - a
        misplaced building used to stay where it fell, with the item spent.
        """
        entity = step.params["entity"]
        center = (float(step.params["x"]), float(step.params["y"]))
        direction = int(step.params.get("direction", 0))
        item = step.params.get("item") or _placing_item(entity)
        turns = 0 if entity in SELF_ORIENTING else (direction // 4) % 4
        held = self.held()
        if held is not None and held[0] == item:
            self.clear_hand()
        self.hold(item)
        for _ in range(turns):
            self.session.key("r")
            self.sleep(0.2)
        size = _entity_size(entity)
        reach = max(size) / 2 + 2.0
        sx, sy = self.aim(cursor_point(center, size), clearance=max(size) / 2)
        already = {
            (e.x, e.y)
            for e in self.state.entities_near(center[0], center[1], reach)
            if e.name == entity
        }
        before = None
        if self.vision is not None:
            # The building's preview follows the pointer; keep it off the
            # site for the "before" picture.
            self.session.mouse_move(*POINTER_PARK)
            self.sleep(DWELL)
            before = self._frame()
        # Park the cursor on the target and let the game sample it there for
        # several frames before pressing. Closing the inventory leaves the
        # pointer on a slot, and at llvmpipe frame times a click too soon
        # after the warp registers at that old position - which places the
        # building next to the character instead of on the target (seen live:
        # the item was consumed and the read-back found the character).
        self.session.mouse_move(sx, sy)
        self.sleep(PLACE_SETTLE)
        self.session.click(sx, sy, 1, dwell=DWELL)
        self.sleep(AFTER_CLICK)
        self.clear_hand()
        if before is not None:
            self.session.mouse_move(*POINTER_PARK)
            self.sleep(DWELL)
            there = any(
                e.name == entity for e in self.state.entities_near(center[0], center[1], 0.6)
            )
            self._see("check_entity", before, self._frame(), (sx, sy), size, there, name=entity)
        self._take_back_misplaced(entity, center, direction, reach, already)
        return f"clicked ({sx}, {sy}) for {entity} at {center}"

    def _take_back_misplaced(
        self,
        entity: str,
        center: tuple[float, float],
        direction: int,
        reach: float,
        already: set[tuple[float, float]],
    ) -> None:
        """Mine back a building this placement put on the wrong spot or facing.

        Only buildings that were not there before the click are judged. The
        facing is compared when the mission asked for one (direction 0 is "do
        not care", as in the step's own read-back) and for buildings the game
        orients itself, where a different facing means the site is not the
        one the planner thought it was.
        """
        judge_facing = direction != 0 or entity in SELF_ORIENTING
        wrong = []
        for e in self.state.entities_near(center[0], center[1], reach):
            if e.name != entity or (e.x, e.y) in already:
                continue
            off = abs(e.x - center[0]) > 0.3 or abs(e.y - center[1]) > 0.3
            turned = judge_facing and e.direction is not None and e.direction != direction
            if off or turned:
                wrong.append(e)
        if not wrong:
            return
        found = ", ".join(f"({e.x}, {e.y}) facing {e.direction}" for e in wrong)
        for e in wrong:
            self.do_mine(Step(id="take-back", kind="mine", params={"x": e.x, "y": e.y, "tol": 0.3}))
        raise BackendError(
            f"{entity} landed at {found}, not at {center} facing {direction}: taken back"
        )

    def do_rotate(self, step: Step) -> str:
        center = (float(step.params["x"]), float(step.params["y"]))
        steps = int(step.params.get("steps", 1))
        self.clear_hand()
        sx, sy = self.aim(center, clearance=1.0)
        self.session.mouse_move(sx, sy)
        self.sleep(DWELL)
        for _ in range(steps):
            self.session.key("r")
            self.sleep(0.25)
        return f"rotated at ({sx}, {sy}) x{steps}"

    def do_mine(self, step: Step) -> str:
        """Hold right-click on a target until the read-back says it is gone.

        Closed loop on memory rather than a duration: mining times vary with
        the entity and the game's UPS (DESIGN.md lesson 7).
        """
        aim = (float(step.params["x"]), float(step.params["y"]))
        # A tree whose trunk lies in the box of the tree in front of it is
        # aimed at higher up (live m5-0724); what is mined stands at tx/ty.
        center = (
            (float(step.params["tx"]), float(step.params["ty"])) if "tx" in step.params else aim
        )
        tol = float(step.params.get("tol", 0.6))
        timeout = float(step.params.get("mine_timeout", step.timeout or 60.0))
        self.clear_hand()  # mining with a building in hand costs ~16 s per entity
        # What is there *now* is what this step mines. A felled tree leaves a
        # stump entity on the same spot, and waiting for the tile to be empty
        # held the button for the whole 90 s timeout on a live run.
        targets = {_identity(e) for e in self.state.entities_near(center[0], center[1], tol)}
        targets = {t for t in targets if t[0] != "character"}
        if not targets:
            return f"nothing to mine at {center}"
        sx, sy = self.aim(aim, clearance=1.0)
        self.session.mouse_move(sx, sy)
        self.sleep(DWELL)
        self.session.mouse_down(3)
        try:
            deadline = self.game_clock() + timeout
            while self.game_clock() < deadline:
                self.sleep(POLL)
                near = {_identity(e) for e in self.state.entities_near(center[0], center[1], tol)}
                if not (near & targets):
                    return f"mined out at ({sx}, {sy})"
        finally:
            self.session.mouse_up(3)
        return f"still something at ({sx}, {sy}) after {timeout:.0f}s"

    def do_mine_resource(self, step: Step) -> str:
        """Hold right-click on resource tiles until the count has risen.

        The tile the mission names is where to *start*. A tile at the edge of
        a patch can hold a dozen ore: live, a 13-ore order emptied one at 12
        and then held the button on bare ground until the timeout, twice. So
        the tiles within reach are read from memory, and when one stops
        yielding the cursor moves on to the next.
        """
        resource = step.params["resource"]
        count = int(step.params["count"])
        if "x" not in step.params:
            raise BackendError("mine_resource needs the tile to mine (x, y)")
        center = (float(step.params["x"]), float(step.params.get("y", 0.0)))
        before = self.state.read_inventory().get(resource, 0)
        deadline = self.game_clock() + float(step.timeout or 120.0)
        self.clear_hand()
        home = self.pose()
        if math.hypot(center[0] - home[0], center[1] - home[1]) > RESOURCE_REACH:
            # Not where the mission's walk left us (live, m5-0223: a resume
            # woke 14 tiles east and the mouse was sent to x=-33). Clicking
            # from here mines nothing; walk to the tile first.
            if self.mover is None:
                raise BackendError(f"{resource} at {center} is out of reach of {home}")
            self.log(f"[actions] {resource} at {center} is out of reach of {home}; walking there")
            self.mover.goto(center[0], center[1], tol=1.0)
            home = self.pose()
        tried = moves = 0
        try:
            while True:
                for tile in self.resource_tiles(resource, center):
                    if self.game_clock() >= deadline:
                        break
                    tried += 1
                    if self._mine_tile(tile, resource, before, count, deadline):
                        got = self.state.read_inventory().get(resource, 0) - before
                        return f"mined {got}x {resource} from {tried} tile(s)"
                # Everything in reach is empty. Go where the ore is thick.
                if self.game_clock() >= deadline or moves >= MINE_RELOCATIONS:
                    break
                spot = self.richer_spot(resource)
                if spot is None or self.mover is None:
                    break
                moves += 1
                self.log(f"[actions] no {resource} left in reach; moving to {spot}")
                self.mover.goto(spot[0], spot[1], tol=1.0)
                center = spot
        finally:
            if moves and self.mover is not None:
                # The mission's next step assumes we stand where it sent us.
                self.mover.goto(home[0], home[1], tol=1.0)
        got = self.state.read_inventory().get(resource, 0) - before
        return f"mined {got}/{count}x {resource} from {tried} tile(s)"

    def _mine_tile(self, tile, resource: str, before: int, count: int, deadline: float) -> bool:
        """Hold the button on one tile; True once the order is filled."""
        sx, sy = self.screen(tile)
        self.session.mouse_move(sx, sy)
        self.sleep(DWELL)
        self.session.mouse_down(3)
        try:
            last = self.state.read_inventory().get(resource, 0)
            last_change = self.game_clock()
            while self.game_clock() < deadline:
                self.sleep(POLL)
                now = self.state.read_inventory().get(resource, 0)
                if now - before >= count:
                    return True
                if now != last:
                    last, last_change = now, self.game_clock()
                elif self.game_clock() - last_change > MINE_STALL:
                    return False  # this tile is empty (or was never reachable)
        finally:
            self.session.mouse_up(3)
        return False

    def richer_spot(self, resource: str, radius: float = 40.0) -> tuple[float, float] | None:
        """The nearest tile of `resource` that sits *inside* a patch.

        "Inside" is all eight neighbours being the same resource: those tiles
        are rich, and standing on one puts a dozen more in reach. Read from
        memory, so a mined-out tile is not offered again.
        """
        here = self.pose()
        tiles = {
            (e.x, e.y)
            for e in self.state.entities_near(here[0], here[1], radius)
            if e.name == resource
        }
        inside = [
            t
            for t in tiles
            if all(
                (t[0] + dx, t[1] + dy) in tiles
                for dx in (-1.0, 0.0, 1.0)
                for dy in (-1.0, 0.0, 1.0)
            )
        ]
        pool = inside or sorted(tiles)
        if not pool:
            return None
        return min(pool, key=lambda t: (t[0] - here[0]) ** 2 + (t[1] - here[1]) ** 2)

    def resource_tiles(
        self, resource: str, center: tuple[float, float]
    ) -> list[tuple[float, float]]:
        """Tiles of `resource` the character can mine from where it stands.

        The requested tile first, then the others within reach, nearest to it
        first - read from memory, so a tile that has been mined out is simply
        no longer in the list on the next call.
        """
        here = self.pose()
        # Buildings reach further than the ore they cover: a 3x3 drill's centre
        # is 1.5 tiles from its edge ore.
        seen = self.state.entities_near(here[0], here[1], RESOURCE_REACH + 3.0)
        tiles = sorted(
            {
                (e.x, e.y)
                for e in seen
                if e.name == resource
                and math.hypot(e.x - here[0], e.y - here[1]) <= RESOURCE_REACH
                and not under_building(e.x, e.y, seen)
            },
            key=lambda t: (t[0] - center[0]) ** 2 + (t[1] - center[1]) ** 2,
        )
        return tiles or [center]

    def do_insert(self, step: Step) -> str:
        """Put `count` of an item into an entity - that many, not a stackful.

        Two transfers exist in the world view with a stack on the cursor:
        ctrl+click hands over the *whole* stack, and the drop key (Z) hands
        over exactly one item to the entity under the cursor. The first live
        M1 run fuelled its drill with ctrl+click, which took all six coal and
        left none for the furnace two steps later. So: the whole stack when
        the step asks for at least what we hold, otherwise one Z per item,
        counted against memory (a press can be lost at llvmpipe frame times;
        live, two quick presses moved one item).
        """
        item = step.params["item"]
        center = (float(step.params["x"]), float(step.params["y"]))
        self.clear_hand()  # a stack left on the cursor is not in the count below
        have = self.state.read_inventory().get(item, 0)
        want = int(step.params.get("count") or have)
        if step.params.get("fill_to") is not None:
            # Top up to a level, read off the entity now: what a boiler burnt
            # since the last visit depends on game time, which the plan
            # cannot know (live, m5-0454: the M3 boiler's 40 coal ran out at
            # x10 under idle drain the compiler never charged).
            fill_to = int(step.params["fill_to"])
            held = self.observe().holds(center[0], center[1], item)
            if held is None:
                raise BackendError(f"cannot read the {item} held at {center}")
            if held >= fill_to:
                return f"the entity at {center} already holds {item}={held}>={fill_to}"
            want = min(want, fill_to - held) if step.params.get("count") else fill_to - held
        if have < 1:
            raise BackendError(f"no {item} in the inventory")
        if self.cheap_inserts and not step.params.get("exact"):
            return self._cheap_insert(step, item, center, have, want)
        if want >= have:
            # One ctrl+click moves one stack, and an inventory holds as many
            # stacks as it holds: 100 coal is two clicks (live, m5-0233).
            detail = ""
            moved = 0
            for _round in range(INSERT_ROUNDS):
                detail = self._insert_stack(item, center)
                left = self.state.read_inventory().get(item, 0)
                moved = have - left
                if left == 0 or moved >= want:
                    break
            return f"{detail}; {moved}/{want}x {item} moved"
        moved = 0
        for _round in range(INSERT_ROUNDS):
            left = want - moved
            if left <= 0:
                break
            self.aim(center, clearance=1.5)  # walk first: the hand must stay full after
            self.hold(item)
            sx, sy = self.screen(center)
            self.session.mouse_move(sx, sy)
            self.sleep(PLACE_SETTLE)
            try:
                # One press, one item - at speed 1 only: in fast mode a press
                # hands over 0 or 2 (live/fastmode.py), so precise() slows the
                # game down for exactly these presses.
                with self.precise():
                    self._drop(item, left)
            finally:
                self.sleep(AFTER_CLICK)
                self.clear_hand()
            self.sleep(AFTER_CLICK)
            # Only after the hand is cleared: the stack on the cursor is not
            # in the inventory array, so the count is meaningless until then.
            moved = have - self.state.read_inventory().get(item, 0)
        return f"dropped {moved}/{want}x {item} into the entity at {center}"

    def _cheap_insert(self, step: Step, item: str, center, have: int, want: int) -> str:
        """Greedy tolerance insert: ops from live/cheapinsert.py, one read per round."""
        started = self.clock()
        pressed = 0
        moved = 0
        slack_param = step.params.get("slack")
        for _round in range(INSERT_ROUNDS):
            left = want - moved
            if left <= 0:
                break
            self.aim(center, clearance=1.5)
            self.hold(item)
            held = (self.held() or (item, 0))[1]
            slack = int(slack_param) if slack_param is not None else ci.default_slack(left, held)
            ops = ci.plan(left, held, slack, self.half_transfer)
            sx, sy = self.screen(center)
            self.session.mouse_move(sx, sy)
            self.sleep(PLACE_SETTLE)
            try:
                for op, n in ops:
                    if op == ci.DROP:
                        with self.precise():
                            for _ in range(n):
                                self.session.key_down("z")
                                self.sleep(DROP_HOLD)
                                self.session.key_up("z")
                                self.sleep(DROP_GAP)
                    else:
                        self.session.key_down("ctrl")
                        try:
                            self.session.click(sx, sy, 1 if op == ci.STACK else 3, dwell=DWELL)
                        finally:
                            self.session.key_up("ctrl")
                    self.sleep(AFTER_CLICK)
                pressed += ci.presses(ops)
            finally:
                self.sleep(AFTER_CLICK)
                self.clear_hand()
            # One read after the sequence; the hand is clear, so the count is real.
            moved = have - self.state.read_inventory().get(item, 0)
        self.insert_stats.append(
            {
                "item": item,
                "want": want,
                "moved": moved,
                "presses": pressed,
                "seconds": round(self.clock() - started, 3),
            }
        )
        return (
            f"cheap-inserted {moved}/{want}x {item} into the entity at {center} "
            f"in {pressed} presses"
        )

    def _drop(self, item: str, count: int) -> None:
        """Press the drop key until `count` items have left the player.

        Counted off memory after every press, not by the number of presses:
        live at x10, inside precise(), a press now and then hands over two
        (m5-1097, run-20261214-142137: 21 of 20 gears went into the first
        assembler, the second got 19 and could make only 3 of its 4 drills;
        m5-1037 the same day: 42 of 40 coal). The count is inventory plus
        cursor: when the hand runs out the game refills it from the
        inventory, so the cursor alone reads as if nothing had moved
        (run-20261214-143935, m5-1128: 86 of 50 copper ore). A press that
        moves nothing (swallowed) is pressed again, at most `count` times in
        all; the caller's rounds re-count from there.
        """
        if self._held_count(item) is None:
            return
        start = carried = self._carried(item)
        misses = 0
        while start - carried < count and misses < count and self._held_count(item):
            before = carried
            self.session.key_down("z")
            self.sleep(DROP_HOLD)
            self.session.key_up("z")
            self.sleep(DROP_GAP)
            # The count can lag the press by a frame: wait for it to move.
            self._await_hand(lambda _h, b=before: self._carried(item) != b, DROP_SETTLE)
            carried = self._carried(item)
            if carried == before:
                misses += 1
            elif before - carried != 1:
                self.log(f"[actions] one drop press moved {before - carried}x {item}")
        self.sleep(AFTER_CLICK)

    def _carried(self, item: str) -> int:
        """`item` on the player: the inventory array plus the cursor stack."""
        return self.state.read_inventory().get(item, 0) + (self._held_count(item) or 0)

    def _held_count(self, item: str) -> int | None:
        """How many of `item` are on the cursor (None: something else or nothing)."""
        held = self.held()
        return held[1] if held and held[0] == item else None

    def _insert_stack(self, item: str, center: tuple[float, float]) -> str:
        """ctrl+click with the stack held: everything in that stack goes in."""
        self.aim(center, clearance=1.5)
        self.hold(item)
        sx, sy = self.screen(center)
        self.session.mouse_move(sx, sy)
        self.sleep(PLACE_SETTLE)
        try:
            self.session.key_down("ctrl")
            try:
                self.session.click(sx, sy, 1, dwell=DWELL)
            finally:
                self.session.key_up("ctrl")
            detail = f"ctrl-clicked the {item} stack into ({sx}, {sy})"
        finally:
            self.sleep(AFTER_CLICK)
            self.clear_hand()
        return detail

    def do_take(self, step: Step) -> str:
        """Empty-hand ctrl+click on an entity pulls its contents to the player.

        Fast transfer takes *everything* the entity holds of every type, not
        the step's count: the count is a floor the engine checks against the
        inventory delta, not an amount this can control.
        """
        center = (float(step.params["x"]), float(step.params["y"]))
        self.clear_hand()
        sx, sy = self.aim(center, clearance=1.5)
        self.session.mouse_move(sx, sy)
        self.sleep(DWELL)
        self.session.key_down("ctrl")
        try:
            self.session.click(sx, sy, 1, dwell=0.2)
        finally:
            self.session.key_up("ctrl")
        self.sleep(AFTER_CLICK)
        return f"ctrl-clicked ({sx}, {sy}) to take {step.params['item']}"

    def do_set_recipe(self, step: Step) -> str:
        """Open a machine, pick a recipe by name, close. Read back from memory.

        The recipe a crafting machine is set to is the one entity-configuration
        field the memory reader decodes (live/STATE.md R2), so this step is
        fully verifiable even though its pixel constants are still uncalibrated.
        """
        center = (float(step.params["x"]), float(step.params["y"]))
        recipe = craftsearch.query(str(step.params["recipe"]))
        self.clear_hand()
        current = self._machine_recipe(center)
        sx, sy = self.aim(center, clearance=2.5)
        self.session.click(sx, sy, 1, dwell=DWELL)
        try:
            self.gui.wait(WINDOW)
        except RuntimeError:
            return f"machine GUI never opened at ({sx}, {sy})"
        self.sleep(0.5)
        if current is not None:
            # A machine with a recipe opens its own GUI; the picker is behind
            # its recipe button. One with none opens the picker itself, where
            # this point is a group tab.
            self.session.click(*RECIPE_BUTTON)
            self.sleep(0.8)
        self.session.key("ctrl+f")
        self.sleep(0.5)
        self.session.type_text(recipe)
        self.sleep(1.5)
        # Not always the first result: "inserter" lists the burner inserter
        # first (m5-1551). The compiler names the slot when it is another.
        col, row = step.params.get("slot") or (0, 0)
        at = (RECIPE_PICKER_SLOT[0] + col * CRAFT_PITCH, RECIPE_PICKER_SLOT[1] + row * CRAFT_PITCH)
        if not self.session.icon_in_slot(*at):
            self.gui.close_all()
            return f"recipe picker showed no result for {recipe!r} at slot {(col, row)}"
        self.session.click(*at)
        self.sleep(0.4)
        self.gui.close_all()
        return f"set {recipe} on the machine at {center}"

    def _machine_recipe(self, center: tuple[float, float]) -> str | None:
        """The recipe memory says the machine at `center` runs (None: none, or no machine).

        Read again on a torn read, as `_snapshot` does: the game may be
        writing the entity table at that instant (seen live in
        run-20261214-020339, 02:13:40).
        """
        for attempt in range(1, self.OBSERVE_TRIES + 1):
            try:
                near = self.state.entities_near(center[0], center[1], 1.0)
                break
            except (OverflowError, struct.error, ValueError, OSError) as exc:
                if attempt == self.OBSERVE_TRIES:
                    raise
                self.log(f"[actions] the machine read failed ({exc!r}); reading it again")
                self.sleep(0.2)
        best = min(
            near,
            key=lambda e: (e.x - center[0]) ** 2 + (e.y - center[1]) ** 2,
            default=None,
        )
        return getattr(best, "recipe", None)

    def do_research(self, step: Step) -> str:
        """Queue a technology from the technology screen (T), and confirm it.

        The screen's search matches substrings, so the first result is not
        necessarily the technology asked for: "automation" lists the science
        pack, Automation, Automation 2 and Automation 3 (measured live,
        live/runs/m3/gui-probes.json). The only way to know which one a click
        started is to ask the game, so each candidate is started and then
        checked against what the next autosave says the labs are on.
        """
        tech = str(step.params["tech"])
        name = tech.replace("-", " ")
        timeout = float(step.params.get("confirm_timeout", RESEARCH_CONFIRM))
        detail = f"no search result for {name!r}"
        for index in range(TECH_CANDIDATES):
            self.clear_hand()
            self.session.key("t")
            try:
                self.gui.wait(WINDOW)
            except RuntimeError:
                return "technology screen never opened"
            self.sleep(0.8)
            self.session.click(*TECH_SEARCH)
            self.sleep(0.6)
            self.session.type_text(name)
            self.sleep(1.5)
            slot = (TECH_FIRST_RESULT[0] + index * TECH_RESULT_PITCH, TECH_FIRST_RESULT[1])
            if not self.session.slot_filled(*slot):
                self.gui.close_all()
                return detail
            started = self.wall()
            self.session.click(*slot)
            self.sleep(0.6)
            self.session.click(*RESEARCH_START)
            self.sleep(0.5)
            self.gui.close_all()
            verdict = self._await_research(tech, started, timeout)
            detail = f"result {index + 1} for {name!r}: {verdict}"
            if not verdict.startswith("other:"):
                return detail
        return detail

    def _await_research(self, tech: str, started: float, timeout: float) -> str:
        """What the game says the labs are doing, from an autosave after `started`."""
        refresh = getattr(self.research, "refresh", None)
        if refresh is None:
            return "queued (no research reader attached: unverifiable)"
        deadline = self.game_clock() + timeout
        while self.game_clock() < deadline:
            got = refresh()
            if got is not None and getattr(self.research, "progress_time", 0.0) > started:
                done, current = got
                if current == tech or tech in done:
                    return f"confirmed ({'researching' if current == tech else 'researched'})"
                # A tech clicked while another is running goes to the end of
                # the research queue, so "the labs are on something else" is
                # only a miss when this one is not queued behind it either.
                queue = (getattr(self.research, "progress", None) or {}).get("queue") or []
                if tech in queue:
                    return f"confirmed (queued behind {current!r})"
                return f"other: the labs are on {current!r}"
            self.game_sleep(10.0)
        return f"queued, but no autosave confirmed it within {timeout:.0f}s"

    def do_stamp(self, step: Step) -> str:
        """Import a blueprint string through the clipboard and stamp it (R4).

        Needs ``construction-robotics``: every blueprint shortcut, including
        "Import string", is locked until then (measured in R4).
        """
        blueprint = step.params["blueprint"]
        anchor = (float(step.params["x"]), float(step.params["y"]))
        from live.xclip import ClipboardOwner

        with ClipboardOwner(self.session.display, blueprint):
            self.session.click(*IMPORT_SHORTCUT, dwell=DWELL)
            try:
                self.gui.wait(WINDOW)
            except RuntimeError:
                return "the import dialog never opened (construction robotics?)"
            self.sleep(0.6)
            self.session.key("ctrl+v")
            self.sleep(1.0)
            self.session.click(*IMPORT_CONFIRM)
            self.sleep(1.2)
        sx, sy = self.screen(anchor)
        self.session.click(sx, sy, 1, dwell=DWELL)
        self.sleep(2.0)
        self.clear_hand()
        return f"stamped {len(blueprint)} chars of blueprint at {anchor}"

    def do_launch(self, step: Step) -> str:
        """Open the silo and press launch; count the launch we observed."""
        center = (float(step.params["x"]), float(step.params["y"]))
        before = self._launch_count()
        self.clear_hand()
        sx, sy = self.aim(center, clearance=5.5)
        self.session.click(sx, sy, 1, dwell=DWELL)
        try:
            self.gui.wait(WINDOW)
        except RuntimeError:
            return f"silo GUI never opened at ({sx}, {sy})"
        self.sleep(0.6)
        self.session.click(*SILO_LAUNCH)
        self.sleep(1.5)
        self.gui.close_all()
        self.launch_presses += 1
        return self._await_launch(before, float(step.timeout or 600.0))

    def _launch_count(self) -> int | None:
        """Rockets launched according to the game's own statistics, or None."""
        refresh = getattr(self.research, "refresh", None)
        if refresh is None:
            return None
        refresh()
        progress = getattr(self.research, "progress", None)
        return None if progress is None else progress.get("rockets_launched")

    def _await_launch(self, before: int | None, timeout: float) -> str:
        """Wait until an autosave shows the launch count above `before`.

        Pressing the button proves nothing; the count in the force statistics
        does, and it only reaches us with the next autosave.
        """
        if before is None:
            return "pressed launch (no launch-count reader attached: unverifiable)"
        deadline = self.game_clock() + timeout
        while self.game_clock() < deadline:
            self.game_sleep(15.0)
            now = self._launch_count()
            if now is not None and now > before:
                return f"launch observed: {before} -> {now} rockets in the game's statistics"
        return f"pressed launch; the count stayed at {before} for {timeout:.0f}s"

    def do_checkpoint(self, step: Step) -> str:
        shot = self.session.workdir / f"checkpoint_{step.params['name']}.png"
        self.session.screenshot(shot)
        return f"checkpoint {step.params['name']} ({shot.name})"


def _identity(entity) -> tuple[str, float, float]:
    """What makes an observed entity "the same one" across two reads."""
    return (entity.name, round(entity.x, 3), round(entity.y, 3))


def _result_amount(recipe: str, item: str) -> int:
    """How many of `item` one craft of `recipe` yields (1 when unknown)."""
    from factorio_bot import gamedata

    info = gamedata.load().recipes.get(recipe)
    amount = info.result_amount(item) if info else 0
    return max(1, int(amount or 1))


def under_building(x: float, y: float, seen) -> bool:
    """Is the tile centred at (x, y) under one of the buildings in `seen`?

    Hand mining there is impossible: the cursor selects the building, and
    holding the mine button picks the building up instead of the ore.
    """
    from factorio_bot import gamedata

    gd = gamedata.load()
    for e in seen:
        info = gd.entities.get(e.name)
        if info is None or not info.item:
            continue  # resources, trees, characters: not a building
        w, h = gd.entity_size(e.name, e.direction or 0)
        if abs(x - e.x) < w / 2 and abs(y - e.y) < h / 2:
            return True
    return False


def _entity_size(entity: str) -> tuple[int, int]:
    from factorio_bot import gamedata

    return gamedata.load().entity_size(entity)


def _placing_item(entity: str) -> str:
    from factorio_bot import gamedata

    info = gamedata.load().entities.get(entity)
    return info.item if info else entity
