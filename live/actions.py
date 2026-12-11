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

import time
from pathlib import Path

from live.bpimport import PX_PER_TILE, world_to_screen
from live.engine import BackendError
from live.mission import EntitySpec, Step, WorldView

# -- GUI geometry (1280x720 window, UI scale 100%) ----------------------------

INV_SLOT0 = (341, 241)  # first main-inventory slot, character screen open
INV_PITCH = 31
INV_COLUMNS = 10
FIRST_RECIPE_SLOT = (668, 272)  # first result with the crafting search active
RECIPE_BUTTON = (560, 250)  # machine GUI: the recipe-select button
RESEARCH_START = (960, 620)  # technology screen: "Start research"
IMPORT_SHORTCUT = (1185, 690)  # shortcut bar: "Import string"
IMPORT_CONFIRM = (760, 520)  # import dialog: "Import"
SILO_LAUNCH = (640, 600)  # rocket silo GUI: launch button

#: Primitives whose pixel constants still need a live calibration pass.
NEEDS_CALIBRATION = ("set_recipe", "research", "stamp", "launch")

DWELL = 0.45  # > 2 frame times under llvmpipe
PLACE_SETTLE = 0.8  # extra dwell after the inventory closes, before a placement
DROP_HOLD = 0.09  # seconds the drop key stays down: longer than one frame
DROP_GAP = 0.11  # and up for as long again, so every press is its own event
INSERT_ROUNDS = 4  # re-count and top up this many times before giving up


def inv_slot_px(index: int) -> tuple[int, int]:
    """Screen pixel of main-inventory slot `index` (row-major, 10 per row)."""
    row, col = divmod(index, INV_COLUMNS)
    return (INV_SLOT0[0] + col * INV_PITCH, INV_SLOT0[1] + row * INV_PITCH)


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
        self._seen = seen
        self._state = (frozenset(db.get("researched", ())), db.get("current"))
        self._last = now
        return self._state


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
        log=print,
        sleep=time.sleep,
        clock=time.monotonic,
    ):
        self.sleep = sleep  # injectable so the unit tests do not really wait
        self.clock = clock
        self.session = session
        self.state = state
        self.mover = mover
        self.research = research
        self.radius = radius
        self.px_per_tile = px_per_tile
        self.log = log
        self.health = health  # () -> bool: check and repair the sensors
        self.launch_presses = 0  # times we pressed launch - a belief, never evidence

    # -- observation -------------------------------------------------------

    def observe(self) -> WorldView:
        snap = self.state.snapshot(radius=self.radius, contents=True)
        researched = current = rockets = production = None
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

    def clear_hand(self) -> None:
        """Put whatever is on the cursor back (q), then park the pointer."""
        self.session.key("q")
        self.sleep(0.2)

    def recover(self, step: Step, attempt: int) -> None:
        """Between retries: drop the cursor stack and get back to the world."""
        self.log(f"[actions] recovering before attempt {attempt} of {step.id}")
        for key in ("w", "a", "s", "d", "ctrl", "shift"):
            self.session.key_up(key)  # nothing a dead attempt held may stay down
        self.session.mouse_up(3)
        if self.health is not None:
            self.health()
        self.clear_hand()
        self.session.close_guis()

    def settle(self, step: Step) -> None:
        self.sleep(float(step.params.get("settle", 0.3)))

    # -- inventory handling ------------------------------------------------

    def hold(self, item: str) -> int:
        """Pick the stack of `item` onto the cursor; returns the slot used.

        The slot comes from memory (R1), so this never guesses which slot a
        crafted item merged into.
        """
        slot = self.state.slot_of(item)
        if slot is None:
            raise BackendError(f"no {item} in the inventory")
        self.session.key("e")
        self.session.wait_gui("window")
        self.sleep(0.4)
        self.session.click(*inv_slot_px(slot))
        self.sleep(0.3)
        for _ in range(4):
            self.session.key("e")  # E keeps the stack; Escape would cancel it
            self.sleep(0.8)
            if self.session.gui_state() == "world":
                return slot
        raise BackendError("could not close the inventory while holding a stack")

    # -- primitives --------------------------------------------------------

    def do_walk(self, step: Step) -> str:
        x, y = float(step.params["x"]), float(step.params["y"])
        if self.mover is None:
            raise BackendError("no mover attached")
        self.mover.goto(x, y, tol=float(step.params.get("tol", 1.0)))
        here = self.pose()
        return f"at ({here[0]:.2f}, {here[1]:.2f})"

    def do_craft(self, step: Step) -> str:
        """Craft through the character screen's recipe search (live-validated)."""
        item = step.params["item"]
        count = int(step.params["count"])
        name = (step.params.get("recipe") or item).replace("-", " ")
        clicks = max(1, count)
        self.session.key("e")
        self.session.wait_gui("window")
        self.sleep(0.5)
        self.session.key("ctrl+f")
        self.sleep(0.8)
        self.session.type_text(name)
        self.sleep(1.5)
        if not self.session.slot_filled(*FIRST_RECIPE_SLOT):
            self.session.close_guis()
            return f"recipe search for {name!r} showed no result"
        for _ in range(clicks):
            self.session.click(*FIRST_RECIPE_SLOT)
            self.sleep(0.25)
        self.session.close_guis()
        return f"queued {clicks}x {name}"

    def do_place(self, step: Step) -> str:
        entity = step.params["entity"]
        center = (float(step.params["x"]), float(step.params["y"]))
        direction = int(step.params.get("direction", 0))
        item = step.params.get("item") or _placing_item(entity)
        self.hold(item)
        for _ in range((direction // 4) % 4):
            self.session.key("r")
            self.sleep(0.2)
        size = _entity_size(entity)
        sx, sy = self.screen(cursor_point(center, size))
        # Park the cursor on the target and let the game sample it there for
        # several frames before pressing. Closing the inventory leaves the
        # pointer on a slot, and at llvmpipe frame times a click too soon
        # after the warp registers at that old position - which places the
        # building next to the character instead of on the target (seen live:
        # the item was consumed and the read-back found the character).
        self.session.mouse_move(sx, sy)
        self.sleep(PLACE_SETTLE)
        self.session.click(sx, sy, 1, dwell=DWELL)
        self.sleep(0.4)
        self.clear_hand()
        return f"clicked ({sx}, {sy}) for {entity} at {center}"

    def do_rotate(self, step: Step) -> str:
        center = (float(step.params["x"]), float(step.params["y"]))
        steps = int(step.params.get("steps", 1))
        self.clear_hand()
        sx, sy = self.screen(center)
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
        center = (float(step.params["x"]), float(step.params["y"]))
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
        sx, sy = self.screen(center)
        self.session.mouse_move(sx, sy)
        self.sleep(DWELL)
        self.session.mouse_down(3)
        try:
            deadline = self.clock() + timeout
            while self.clock() < deadline:
                self.sleep(0.4)
                near = {_identity(e) for e in self.state.entities_near(center[0], center[1], tol)}
                if not (near & targets):
                    return f"mined out at ({sx}, {sy})"
        finally:
            self.session.mouse_up(3)
        return f"still something at ({sx}, {sy}) after {timeout:.0f}s"

    def do_mine_resource(self, step: Step) -> str:
        """Hold right-click on a resource tile until the count has risen."""
        resource = step.params["resource"]
        count = int(step.params["count"])
        center = (float(step.params.get("x", 0.0)), float(step.params.get("y", 0.0)))
        if "x" not in step.params:
            raise BackendError("mine_resource needs the tile to mine (x, y)")
        before = self.state.read_inventory().get(resource, 0)
        timeout = float(step.timeout or 120.0)
        self.clear_hand()
        sx, sy = self.screen(center)
        self.session.mouse_move(sx, sy)
        self.sleep(DWELL)
        self.session.mouse_down(3)
        try:
            deadline = self.clock() + timeout
            while self.clock() < deadline:
                self.sleep(0.5)
                if self.state.read_inventory().get(resource, 0) - before >= count:
                    break
        finally:
            self.session.mouse_up(3)
        got = self.state.read_inventory().get(resource, 0) - before
        return f"mined {got}x {resource}"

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
        have = self.state.read_inventory().get(item, 0)
        want = int(step.params.get("count") or have)
        if have < 1:
            raise BackendError(f"no {item} in the inventory")
        if want >= have:
            return self._insert_stack(item, center)
        moved = 0
        for _round in range(INSERT_ROUNDS):
            left = want - moved
            if left <= 0:
                break
            self.hold(item)
            sx, sy = self.screen(center)
            self.session.mouse_move(sx, sy)
            self.sleep(PLACE_SETTLE)
            try:
                for _ in range(left):
                    self.session.key_down("z")
                    self.sleep(DROP_HOLD)
                    self.session.key_up("z")
                    self.sleep(DROP_GAP)
            finally:
                self.sleep(0.3)
                self.clear_hand()
            self.sleep(0.3)
            # Only after the hand is cleared: the stack on the cursor is not
            # in the inventory array, so the count is meaningless until then.
            moved = have - self.state.read_inventory().get(item, 0)
        return f"dropped {moved}/{want}x {item} into the entity at {center}"

    def _insert_stack(self, item: str, center: tuple[float, float]) -> str:
        """ctrl+click with the stack held: everything in that stack goes in."""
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
            self.sleep(0.3)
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
        sx, sy = self.screen(center)
        self.session.mouse_move(sx, sy)
        self.sleep(DWELL)
        self.session.key_down("ctrl")
        try:
            self.session.click(sx, sy, 1, dwell=0.2)
        finally:
            self.session.key_up("ctrl")
        self.sleep(0.4)
        return f"ctrl-clicked ({sx}, {sy}) to take {step.params['item']}"

    def do_set_recipe(self, step: Step) -> str:
        """Open a machine, pick a recipe by name, close. Read back from memory.

        The recipe a crafting machine is set to is the one entity-configuration
        field the memory reader decodes (live/STATE.md R2), so this step is
        fully verifiable even though its pixel constants are still uncalibrated.
        """
        center = (float(step.params["x"]), float(step.params["y"]))
        recipe = str(step.params["recipe"]).replace("-", " ")
        self.clear_hand()
        sx, sy = self.screen(center)
        self.session.click(sx, sy, 1, dwell=DWELL)
        try:
            self.session.wait_gui("window")
        except RuntimeError:
            return f"machine GUI never opened at ({sx}, {sy})"
        self.sleep(0.5)
        self.session.click(*RECIPE_BUTTON)
        self.sleep(0.8)
        self.session.key("ctrl+f")
        self.sleep(0.5)
        self.session.type_text(recipe)
        self.sleep(1.5)
        if not self.session.slot_filled(*FIRST_RECIPE_SLOT):
            self.session.close_guis()
            return f"recipe picker showed no result for {recipe!r}"
        self.session.click(*FIRST_RECIPE_SLOT)
        self.sleep(0.4)
        self.session.close_guis()
        return f"set {recipe} on the machine at {center}"

    def do_research(self, step: Step) -> str:
        """Queue a technology from the technology screen (T)."""
        tech = str(step.params["tech"]).replace("-", " ")
        self.clear_hand()
        self.session.key("t")
        try:
            self.session.wait_gui("window")
        except RuntimeError:
            return "technology screen never opened"
        self.sleep(0.8)
        self.session.key("ctrl+f")
        self.sleep(0.5)
        self.session.type_text(tech)
        self.sleep(1.5)
        if not self.session.slot_filled(*FIRST_RECIPE_SLOT):
            self.session.close_guis()
            return f"technology search showed no result for {tech!r}"
        self.session.click(*FIRST_RECIPE_SLOT)
        self.sleep(0.6)
        self.session.click(*RESEARCH_START)
        self.sleep(0.5)
        self.session.close_guis()
        return f"queued research {tech}"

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
                self.session.wait_gui("window")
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
        sx, sy = self.screen(center)
        self.session.click(sx, sy, 1, dwell=DWELL)
        try:
            self.session.wait_gui("window")
        except RuntimeError:
            return f"silo GUI never opened at ({sx}, {sy})"
        self.sleep(0.6)
        self.session.click(*SILO_LAUNCH)
        self.sleep(1.5)
        self.session.close_guis()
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
        deadline = self.clock() + timeout
        while self.clock() < deadline:
            self.sleep(15.0)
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


def _entity_size(entity: str) -> tuple[int, int]:
    from factorio_bot import gamedata

    return gamedata.load().entity_size(entity)


def _placing_item(entity: str) -> str:
    from factorio_bot import gamedata

    info = gamedata.load().entities.get(entity)
    return info.item if info else entity
