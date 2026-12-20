"""The mission engine's backend that plays over the network: no window, no keys, no mouse.

Same contract as live/actions.LiveBackend (``observe()`` plus one ``do_<kind>`` per step
kind, read back by the engine), different hands: every step is a few native input actions
(live/netverbs.py) sent through a session (live/netsession.py), and the world is read from
the headless server's memory (live/netstate.py). The step vocabulary, the expectations and
the engine are untouched.

What each step does, and what was seen on a real server, is in live/LAN.md.
"""

from __future__ import annotations

import math
import time

from live import netpower, selbox
from live.actions import (
    SELF_ORIENTING,
    _entity_size,
    _identity,
    _placing_item,
    _result_amount,
    under_building,
)
from live.engine import BackendError
from live.mission import EntitySpec, Step, WorldView
from live.netsession import SessionLost

#: Tiles. Placing and item transfers reach 10 in the game; stay well inside it.
BUILD_REACH = 8.0
TRANSFER_REACH = 6.0
#: Hand mining reaches 2.7 tiles (resources and trees); 2.0 leaves room for the walk's error.
MINE_REACH = 2.0
#: Seconds a read-back loop sleeps between looks (a read costs a few milliseconds).
POLL = 0.1
CRAFT_STALL = 45.0
MINE_STALL = 6.0
MINE_RELOCATIONS = 3
INSERT_ROUNDS = 4
RESEARCH_CONFIRM = 400.0
OBSERVE_TRIES = 3
#: A boiler holding this much fuel or less is dry; the guard looks every this many seconds.
POWER_LOW = 1
POWER_CHECK_EVERY = 60.0
POWER_MIN_COAL = 5
POWER_FILL = 20
#: A furnace holding this much fuel or less is dry; a dry one gets this much coal.
FURNACE_FILL = 5
FURNACES = ("stone-furnace", "steel-furnace")
#: Coal mined by hand when the guard finds a dry boiler or furnace and holds too little; the
#: time it may spend; how long it waits after a trip that brought none (no coal in reach).
COAL_TRIP = 40
COAL_TRIP_TIMEOUT = 90.0
COAL_RETRY_AFTER = 300.0
COAL_SEARCH_RADIUS = 120.0
#: After a repair or a top-up the character walks back when it was taken further than this.
HOME_TOLERANCE = 2.0


class NetBackend:
    def __init__(
        self,
        session,
        verbs,
        state,
        mover,
        research=None,
        radius: float = 24.0,
        log=print,
        sleep=time.sleep,
        clock=time.monotonic,
        wall=time.time,
        water=frozenset(),
        game_data=None,
    ):
        self.water = water  # (tx, ty) tiles of water: the oracle's, for pole placement
        self.game_data = game_data  # factorio_bot.gamedata; loaded when first needed
        self.session = session
        self.verbs = verbs
        self.state = state
        self.mover = mover
        self.research = research
        self.radius = radius
        self.log = log
        self.sleep = sleep
        self.clock = clock
        self.wall = wall
        self.launch_presses = 0
        self.power_topups = 0  # boilers fuelled by power_guard, a deviation from the plan
        self._power_checked = float("-inf")
        self.coal_mined = 0  # coal the guard mined by hand for boilers and furnaces
        self._coal_retry_at = float("-inf")
        #: every pole the repair placed that the plan did not ask for, and one record per repair
        self.pole_log: list[dict] = []
        self.repair_log: list[dict] = []
        self.bridge_poles: set[tuple[float, float]] = set()
        #: tiles a pole was refused on this run; the next plan avoids them
        self._refused: set[tuple[int, int]] = set()

    @property
    def deviations(self) -> dict:
        """What this backend did that the plan did not ask for (report.json ``deviations``)."""
        return {
            "power_topups": self.power_topups,
            "coal_mined": self.coal_mined,
            "power_poles": list(self.pole_log),
            "power_repairs": list(self.repair_log),
        }

    def deviation_note(self) -> str:
        """For the supervisor's progress lines."""
        if not (self.power_topups or self.pole_log):
            return ""
        return (
            f"deviations: {len(self.pole_log)} poles, {self.power_topups} fuel top-ups, "
            f"{self.coal_mined} coal mined"
        )

    # -- observation ---------------------------------------------------------------

    def pose(self) -> tuple[float, float]:
        return self.state.character_position()

    def _snapshot(self):
        for attempt in range(1, OBSERVE_TRIES + 1):
            try:
                snap = self.state.snapshot(radius=self.radius, contents=True)
                if snap is None:
                    raise BackendError("the player's character is not in the world")
                return snap
            except (OverflowError, ValueError, OSError) as exc:
                if attempt == OBSERVE_TRIES:
                    raise
                self.log(f"[netexec] the world read failed ({exc!r}); reading it again")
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
            progress = getattr(self.research, "progress", None)
            if progress is not None:
                rockets = progress.get("rockets_launched")
                production = progress.get("production")
                queue = list(progress.get("queue") or [])
        tick = self.session.tick
        return WorldView(
            x=snap.x,
            y=snap.y,
            tick=tick if tick is not None else snap.tick,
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

    def inventory(self) -> dict[str, int]:
        return self.state.read_inventory()

    # -- plumbing the engine calls ---------------------------------------------------------

    def prepare(self, step: Step) -> None:
        self.session.ensure()
        if self.clock() - self._power_checked >= POWER_CHECK_EVERY:
            self.power_guard()

    # -- wiring up the plan's missing pole chain -------------------------------------------

    #: Poles the repair keeps in hand at most, and where it looks for them (tiles around us).
    POWER_SCAN_RADIUS = 170.0
    POLE_ITEM = "small-electric-pole"
    #: A repair that fails to place a planned pole replans this often (new obstacle, refusal).
    POWER_REPLANS = 2

    def _gd(self):
        if self.game_data is None:
            from factorio_bot import gamedata

            self.game_data = gamedata.load()
        return self.game_data

    def _power_model(self):
        """(poles, sources, consumers, blocked tiles, reach, supply) read from the world."""
        gd = self._gd()
        here = self.pose()
        entities = self._entities_near(here[0], here[1], self.POWER_SCAN_RADIUS)
        small = gd.raw["poles"][self.POLE_ITEM]
        generators = set(gd.raw["generators"])
        electric = {
            n
            for n, i in gd.entities.items()
            if i.energy == "electric" and n != self.POLE_ITEM and n not in generators
        }

        def footprint(e, shrink: float):
            w, h = gd.entity_size(e.name)
            if e.direction in (4, 12):
                w, h = h, w
            return (
                e.x - w / 2 + shrink,
                e.y - h / 2 + shrink,
                e.x + w / 2 - shrink,
                e.y + h / 2 - shrink,
            )

        poles = [(e.x, e.y) for e in entities if e.name == self.POLE_ITEM]
        sources = [footprint(e, 0.15) for e in entities if e.name in generators]
        consumers = [footprint(e, 0.1) for e in entities if e.name in electric]
        blocked = netpower.blocked_tiles(entities, netpower.building_size(gd), self.water)
        return poles, sources, consumers, blocked, small["wire_reach"], small["supply_area"]

    def _pole_budget(self) -> tuple[int, int]:
        """(poles in hand, poles that could still be crafted from wood and copper cable/plate)."""
        inv = self.state.read_inventory()
        have = inv.get(self.POLE_ITEM, 0)
        crafts = min(
            inv.get("wood", 0),
            (inv.get("copper-cable", 0) + 2 * inv.get("copper-plate", 0)) // 2,
        )
        return have, 2 * crafts

    def power_repair(self, step: Step) -> int:
        """Wire the plan's disconnected pole groups to the generators; returns poles placed.

        The compiled plan lays its poles in clusters and never the chain between them (its
        ``layout_gaps`` say "power"): at m5-2211, 58 poles in two wire groups, 5 of them at the
        steam engines, and 25 drills with no pole at all, so a wait on plates could not end.
        This reads the poles, generators and consumers from the server's memory, plans the
        fewest extra poles (live/netpower.py), crafts what it needs from wood and copper cable
        and places them. A reported deviation (`pole_log`, `repair_log`); never touches a plan
        entity; says so, with numbers, when it cannot finish and does not retry in a loop."""
        placed_total = 0
        for _attempt in range(self.POWER_REPLANS + 1):
            try:
                model = self._power_model()
            except Exception as exc:  # a failed look must not fail the step that follows
                self.log(f"[netexec] power repair: {type(exc).__name__}: {exc}")
                return placed_total
            poles, sources, consumers, blocked, reach, supply = model
            have, craftable = self._pole_budget()
            budget = have + craftable
            plan = netpower.plan_bridges(
                poles,
                sources,
                consumers,
                reach,
                supply,
                lambda tx, ty, b=blocked: (tx, ty) in b or (tx, ty) in self._refused,
                budget,
            )
            if plan.reason:
                self.log(f"[netexec] power repair: {plan.reason}")
                return placed_total
            if not plan.new_poles:
                if plan.unjoined:
                    self._note_unfinished(step, plan, have, craftable)
                return placed_total
            need = len(plan.new_poles)
            record = {
                "step": step.id,
                "poles_planned": need,
                "groups_before": plan.groups_before,
                "groups_after_planned": plan.groups_after,
                "consumers_without_a_pole": plan.uncovered_consumers,
                "in_hand": have,
                "craftable": craftable,
                "unjoined": [
                    {"near": list(p), "serves": n, "why": why} for p, n, why in plan.unjoined
                ],
            }
            self.log(
                f"[netexec] power repair at {step.id}: {need} poles to wire {plan.groups_before} "
                f"pole groups ({plan.uncovered_consumers} consumers had no pole), "
                f"{have} in hand, {craftable} more craftable"
            )
            if need > have:
                self._craft_poles(need - have)
            ordered = self._by_travel(plan.new_poles)
            placed_here = 0
            failed = False
            for x, y in ordered:
                if self._place_bridge_pole(step, x, y):
                    placed_here += 1
                else:
                    failed = True
                    break  # the plan has to be redone around the tile that refused
            placed_total += placed_here
            groups_after = self._pole_groups()
            record["poles_placed"] = placed_here
            record["groups_after"] = groups_after
            for entry in self.pole_log[-placed_here:] if placed_here else []:
                entry["groups_before"] = plan.groups_before
                entry["groups_after"] = groups_after
            self.repair_log.append(record)
            if not failed:
                if plan.unjoined:
                    self._note_unfinished(step, plan, have, craftable)
                return placed_total
        self.log("[netexec] power repair: giving up after replanning; see deviations.power_repairs")
        return placed_total

    def _note_unfinished(self, step: Step, plan, have: int, craftable: int) -> None:
        for p, serves, why in plan.unjoined:
            self.log(
                f"[netexec] power repair: could not join the group near {p} ({serves} consumers): "
                f"{why}; poles in hand {have}, craftable {craftable}"
            )

    def _craft_poles(self, count: int) -> None:
        step = Step(
            id="power-repair-craft",
            kind="craft",
            params={"item": self.POLE_ITEM, "count": count},
            timeout=600.0,
        )
        self.log(f"[netexec] {self.do_craft(step)}")

    def _by_travel(self, points: list[tuple[float, float]]) -> list[tuple[float, float]]:
        """Visit order: nearest next from where we stand, so the walking stays short."""
        here = self.pose()
        left = list(points)
        out = []
        while left:
            nxt = min(left, key=lambda p: math.hypot(p[0] - here[0], p[1] - here[1]))
            left.remove(nxt)
            out.append(nxt)
            here = nxt
        return out

    def _pole_groups(self) -> int:
        try:
            poles, _s, _c, _b, reach, _sup = self._power_model()
        except Exception:
            return -1
        return len(netpower.wire_groups(poles, reach))

    def _place_bridge_pole(self, step: Step, x: float, y: float) -> bool:
        try:
            self.do_place(
                Step(
                    id=f"power-repair-{x}-{y}",
                    kind="place",
                    params={"entity": self.POLE_ITEM, "x": x, "y": y, "direction": 0},
                )
            )
        except (BackendError, SessionLost) as exc:
            self.log(f"[netexec] power repair: no pole at ({x}, {y}): {exc}")
            self._refused.add((math.floor(x), math.floor(y)))
            return False
        # a refused build leaves the pole in hand and no error behind: look for it
        down = any(
            e.name == self.POLE_ITEM and abs(e.x - x) < 0.1 and abs(e.y - y) < 0.1
            for e in self._entities_near(x, y, 1.0)
        )
        if not down:
            self.log(f"[netexec] power repair: the server refused a pole at ({x}, {y})")
            self._refused.add((math.floor(x), math.floor(y)))
            return False
        self.bridge_poles.add((x, y))
        self.pole_log.append({"step": step.id, "x": x, "y": y})
        return True

    def _go_home(self, home: tuple[float, float]) -> None:
        """Walk back to where a hook found us: the step that follows checks entities from there
        (m5-2211: the repair ended 140 tiles away and the wait's chest check failed)."""
        try:
            here = self.pose()
            if math.hypot(here[0] - home[0], here[1] - home[1]) > HOME_TOLERANCE:
                self.log(f"[netexec] walking back to ({home[0]:.1f}, {home[1]:.1f})")
                self.mover.goto(home[0], home[1], tol=1.0)
        except Exception as exc:  # a failed walk back must not fail the step that follows
            self.log(f"[netexec] walk back: {type(exc).__name__}: {exc}")

    def _gather_coal(self, want: int) -> int:
        """Mine coal by hand from the nearest patch; returns how many were gained."""
        if self.clock() < self._coal_retry_at:
            return 0
        before = self._count("coal")
        spot = self._richer_spot("coal", COAL_SEARCH_RADIUS)
        if spot is None:
            self.log("[netexec] fuel: no coal patch in the scan; cannot restock")
        else:
            self.log(f"[netexec] fuel: out of coal; mining {want} at {spot}")
            self.do_mine_resource(
                Step(
                    id="fuel-mine-coal",
                    kind="mine_resource",
                    params={"resource": "coal", "count": want, "x": spot[0], "y": spot[1]},
                    timeout=COAL_TRIP_TIMEOUT,
                )
            )
        got = self._count("coal") - before
        self.coal_mined += max(got, 0)
        if got <= 0:
            self._coal_retry_at = self.clock() + COAL_RETRY_AFTER
        return got

    def power_guard(self) -> int:
        """Put coal in boilers and furnaces that have run dry; returns how many were fuelled.

        The compiled plan fuels its first boiler by hand a few times and then assumes a coal
        loop feeds the boilers; live, nothing built so far routes coal to them (the plan's
        "layout gaps"), so the boiler starves and every machine on it stops (m5-1255: eight
        assemblers, 100 iron plates in, no gear in 150 s, the boiler's fuel slot empty). At
        m5-2211 two top-ups emptied the character's coal and the factory sat dry for 541k
        ticks, so with too little coal in hand it mines some (`coal_mined`) and walks back.
        Boilers first, then furnaces. A reported deviation from the plan (`power_topups`)."""
        self._power_checked = self.clock()
        fuelled = 0
        try:
            home = self.pose()
        except Exception as exc:
            self.log(f"[netexec] power guard: {type(exc).__name__}: {exc}")
            return 0
        try:
            view = self.observe()
            dry = [
                e
                for names in (("boiler",), FURNACES)
                for e in view.entities
                if e.name in names and sum((e.fuel or {}).values()) <= POWER_LOW
            ]
            if dry and view.count("coal") < POWER_MIN_COAL:
                self._gather_coal(COAL_TRIP)
                view = self.observe()
            for e in dry:
                coal = view.count("coal")
                if coal < POWER_MIN_COAL:
                    self.log(f"[netexec] {e.name} at ({e.x}, {e.y}) is dry and I hold {coal} coal")
                    break
                put = min(coal, POWER_FILL if e.name == "boiler" else FURNACE_FILL)
                self.log(f"[netexec] {e.name} at ({e.x}, {e.y}) is dry: putting {put} coal in")
                step = Step(
                    id=f"power-guard-{e.x}-{e.y}",
                    kind="insert",
                    params={"x": e.x, "y": e.y, "item": "coal", "count": put},
                )
                self.do_insert(step)
                self.power_topups += 1
                fuelled += 1
                view = self.observe()
        except Exception as exc:  # a failed top-up must not fail the step that came after it
            self.log(f"[netexec] power guard: {type(exc).__name__}: {exc}")
        self._go_home(home)
        return fuelled

    def before_wait(self, step: Step) -> None:
        """A wait is about machines producing: see that they have fuel and power first, then
        stand where the wait's checks expect us (the repair walks the whole factory)."""
        self.power_guard()
        home = self.pose()
        self.power_repair(step)
        self._go_home(home)

    def settle(self, step: Step) -> None:
        self.session.flush()

    def recover(self, step: Step, attempt: int) -> str:
        """Between two attempts: be connected, hold nothing, mine nothing, stand still."""
        self.session.ensure()
        self.verbs.stop_mining()
        self.verbs.stop_walking()
        self.verbs.close_gui()
        self.verbs.clear_cursor()
        self.session.flush()
        self.power_guard()  # a wait that timed out is most often a machine without power
        return f"attempt {attempt}: cleared the hand and stopped"

    # -- helpers -----------------------------------------------------------------------------

    def _flush(self) -> None:
        if not self.session.flush():
            reason = self.session.disconnected_reason
            if reason is not None:  # a dead link is not this step's fault: retry after a rejoin
                raise SessionLost(f"the session is gone ({reason})")
            raise BackendError("the server did not run past the actions we sent")

    def _clear_hand(self) -> None:
        self.verbs.clear_cursor()
        self._flush()

    def _near(self, x: float, y: float, reach: float) -> None:
        """Walk until (x, y) is within `reach` tiles, stopping short on the way there."""
        px, py = self.pose()
        d = math.hypot(x - px, y - py)
        if d <= reach:
            return
        f = max(0.0, (d - reach * 0.6) / d)
        self.log(f"[netexec] ({x:.1f}, {y:.1f}) is {d:.1f} tiles away; walking closer")
        self.mover.goto(px + (x - px) * f, py + (y - py) * f, tol=0.4)

    def _count(self, item: str) -> int:
        return self.state.read_inventory().get(item, 0)

    def _stable_count(self, item: str, tries: int = 10) -> int:
        """The count once two looks 0.1 s apart agree (stacks may still be moving)."""
        last = self._count(item)
        for _ in range(tries):
            self.sleep(POLL)
            now = self._count(item)
            if now == last:
                return now
            last = now
        return last

    def _entities_near(self, x: float, y: float, radius: float):
        for attempt in range(1, OBSERVE_TRIES + 1):
            try:
                return self.state.entities_near(x, y, radius)
            except (OverflowError, ValueError, OSError):
                if attempt == OBSERVE_TRIES:
                    raise
                self.sleep(0.2)
        return []

    def _slot_of(self, item: str, timeout: float = 1.5) -> int | None:
        """The slot holding `item`. A stack that was just moved (a cursor put back, a craft
        landing) is in neither place for a moment (seen live: the leftover of a transfer),
        so a miss is looked at again for a while before it counts."""
        deadline = self.clock() + timeout
        while True:
            slot = self.state.slot_of(item)
            if slot is not None or self.clock() >= deadline:
                return slot
            self.sleep(POLL / 2)

    def select_point(self, x: float, y: float) -> tuple[float, float]:
        """Where to point so that the entity at (x, y) is what gets selected (live/selbox.py)."""
        try:
            near = self._entities_near(x, y, 6.0)
        except (OverflowError, ValueError, OSError):
            return (x, y)
        candidates = [e for e in near if e.cls not in selbox.IGNORED_CLASSES]
        target = min(candidates, key=lambda e: math.hypot(e.x - x, e.y - y), default=None)
        if target is None or math.hypot(target.x - x, target.y - y) > 0.8:
            return (x, y)
        return selbox.pick_point(target, candidates)

    def _select(self, x: float, y: float) -> None:
        px, py = self.select_point(x, y)
        if (px, py) != (x, y):
            self.log(
                f"[netexec] ({x}, {y}) is under another entity's selection box: "
                f"pointing at ({px:.2f}, {py:.2f})"
            )
        self.verbs.select(px, py)

    def _pick_up(self, item: str) -> None:
        """Get the stack of `item` onto the cursor and prove it by memory."""
        slot = self._slot_of(item)
        if slot is None:
            raise BackendError(f"no {item} in a slot of the inventory ({self.state.read_slots()})")
        self.verbs.pick_up(item, slot, self.state.slot_extra_id(slot))
        self._flush()
        held = self.state.cursor_stack()
        if held is None or held[0] != item:
            raise BackendError(f"{item} did not reach the cursor (cursor: {held})")

    # -- steps --------------------------------------------------------------------------------

    def do_walk(self, step: Step) -> str:
        x, y = float(step.params["x"]), float(step.params["y"])
        tol = float(step.params.get("tol", 1.0))
        report = self.mover.goto(x, y, tol=tol)
        here = self.pose()
        if math.hypot(x - here[0], y - here[1]) > tol and self._clear_walk_blocker(x, y, here, tol):
            report = self.mover.goto(x, y, tol=tol)
            here = self.pose()
        return f"at ({here[0]:.2f}, {here[1]:.2f}) after {getattr(report, 'ticks', '?')} ticks"

    def _clear_walk_blocker(self, x: float, y: float, here: tuple[float, float], tol: float) -> int:
        """Mine a clearable tree/rock standing on the walk target (or directly ahead when stopped).

        A tree at the walk goal (seed 9812002 m3-0100: tree at (48.81, 27.19) blocks all 4 cells
        around (49.01, 27.04), leaving the nearest free spot 1.29 tiles away > tol 1.0; seed
        555555 m1-0011: tree on (62, -78)) keeps the character outside `tol` even when standing
        right beside it. Only mines entities already within mining reach of `here`."""
        dist_goal = math.hypot(x - here[0], y - here[1])
        near = self._entities_near(here[0], here[1], MINE_REACH + 0.5)
        natural = [
            e
            for e in near
            if e.cls in self.SITE_BLOCKERS
            and not e.name.startswith("crash-site")
            and math.hypot(e.x - here[0], e.y - here[1]) <= MINE_REACH
        ]
        if not natural:
            return 0
        if dist_goal <= tol + MINE_REACH:
            blockers = [e for e in natural if math.hypot(e.x - x, e.y - y) <= max(tol, 1.0) + 0.5]
            blockers.sort(key=lambda e: math.hypot(e.x - x, e.y - y))
        else:
            ux, uy = (x - here[0]) / dist_goal, (y - here[1]) / dist_goal
            blockers = [e for e in natural if (e.x - here[0]) * ux + (e.y - here[1]) * uy > 0.2]
            blockers.sort(key=lambda e: math.hypot(e.x - here[0], e.y - here[1]))
        if not blockers:
            return 0
        self._clear_hand()
        cleared = 0
        for e in blockers[:2]:
            self.log(
                f"[netexec] {e.name} at ({e.x:.2f}, {e.y:.2f}) blocks walk to ({x:.1f}, {y:.1f}): "
                "mining it"
            )
            if self._mine_entity(e.x, e.y, 30.0, only=e.name):
                cleared += 1
        return cleared

    def do_craft(self, step: Step) -> str:
        item = step.params["item"]
        count = int(step.params["count"])
        recipe = step.params.get("recipe") or item
        crafts = max(1, -(-count // _result_amount(recipe, item)))
        self._clear_hand()  # a held stack is not in the inventory the recipe draws on
        before = self._count(item)
        self.verbs.craft(recipe, crafts)
        self._flush()
        return self._await_crafted(item, before, count, crafts, float(step.timeout or 600.0))

    def _await_crafted(self, item: str, before: int, count: int, crafts: int, timeout: float):
        """Wait for the hand-crafting queue to deliver, watching the inventory."""
        deadline = self.clock() + timeout
        last, last_change = before, self.clock()
        while self.clock() < deadline:
            now = self._count(item)
            if now - before >= count:
                return f"crafted {now - before}x {item} ({crafts} crafts)"
            if now != last:
                last, last_change = now, self.clock()
            elif self.clock() - last_change > CRAFT_STALL:
                break  # nothing has come out for a long time: the queue is stuck or empty
            self.sleep(POLL)
        got = self._count(item) - before
        return f"queued {crafts} crafts of {item} but only {got}/{count} arrived"

    def do_place(self, step: Step) -> str:
        entity = step.params["entity"]
        x, y = float(step.params["x"]), float(step.params["y"])
        direction = int(step.params.get("direction", 0))
        item = step.params.get("item") or _placing_item(entity)
        self._clear_hand()
        self._near(x, y, BUILD_REACH)
        self._clear_site(entity, x, y, direction)
        self._near(x, y, BUILD_REACH)
        already = {
            (e.x, e.y)
            for e in self._entities_near(x, y, max(_entity_size(entity)) / 2 + 2.0)
            if e.name == entity
        }
        self._pick_up(item)
        try:
            # The GUI orients an offshore pump by itself as the pointer nears the shore; a
            # Build action must name a direction the water allows (live: the mission's 12
            # placed the pump, 0 was refused and left the pump in hand). So a self-orienting
            # building tries the planned direction first, then the others, until the
            # server takes the item.
            tries = [direction]
            if entity in SELF_ORIENTING:
                tries += [d for d in (0, 4, 8, 12) if d != direction]
            for attempt in tries:
                self.verbs.build(x, y, attempt)
                self._flush()
                held = self.state.cursor_stack()
                if held is None or held[0] != item or held[1] == 0:
                    break  # the item was used up: it is down
        finally:
            self._clear_hand()
        self._take_back_misplaced(entity, (x, y), direction, already)
        return f"built {entity} at ({x}, {y}) facing {direction}"

    #: Half-sides of what blocks a build, by engine class: a tree's collision box is 0.8 wide
    #: (oracle map), a rock about 2 across. Cliffs and water are not mined away.
    SITE_BLOCKERS = {"Tree": 0.4, "SimpleEntity": 1.0}

    def _clear_site(self, entity: str, x: float, y: float, direction: int) -> int:
        """Mine the trees and rocks that overlap the building's footprint; returns how many.

        The plan clears most of what is in the way, but not all of it: m5-1379 put a
        long-handed inserter on a tile a tree (collision box 0.8 wide, at y -62.0) overlapped by
        0.4, and the server refused the build. A step that places something may clear its site."""
        w, h = _entity_size(entity)
        if direction in (4, 12) and entity not in SELF_ORIENTING:
            w, h = h, w
        cleared = 0
        for e in self._entities_near(x, y, max(w, h) / 2 + 2.5):
            half = self.SITE_BLOCKERS.get(e.cls)
            if e.name == self.POLE_ITEM and (e.x, e.y) in self.bridge_poles:
                half = 0.15  # one of ours (power_repair): it may give way to the plan
            if half is None or e.name.startswith("crash-site"):
                continue
            if abs(e.x - x) < w / 2 + half and abs(e.y - y) < h / 2 + half:
                self.log(
                    f"[netexec] {e.name} at ({e.x}, {e.y}) is in the way of {entity}: mining it"
                )
                if self._mine_entity(e.x, e.y, 60.0, only=e.name):
                    cleared += 1
                    self.bridge_poles.discard((e.x, e.y))
        return cleared

    def _take_back_misplaced(self, entity, center, direction, already) -> None:
        """Mine back a building this placement put on the wrong spot or facing."""
        judge_facing = direction != 0 or entity in SELF_ORIENTING
        reach = max(_entity_size(entity)) / 2 + 2.0
        wrong = []
        for e in self._entities_near(center[0], center[1], reach):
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
            self._mine_entity(e.x, e.y, 30.0, only=e.name)
        raise BackendError(
            f"{entity} landed at {found}, not at {center} facing {direction}: taken back"
        )

    def do_rotate(self, step: Step) -> str:
        x, y = float(step.params["x"]), float(step.params["y"])
        steps = int(step.params.get("steps", 1))
        self._clear_hand()
        self._near(x, y, TRANSFER_REACH)
        for _ in range(steps):
            self._select(x, y)
            self.verbs.rotate()
            self._flush()
        return f"rotated at ({x}, {y}) x{steps}"

    def _mine_entity(self, x: float, y: float, timeout: float, only: str | None = None) -> bool:
        """Select one entity and mine until it is gone; True when it is."""
        before = {
            _identity(e)
            for e in self._entities_near(x, y, 0.45)
            if e.cls not in selbox.IGNORED_CLASSES and (only is None or e.name == only)
        }
        if not before:
            return True
        self._near(x, y, MINE_REACH)
        self._select(x, y)
        self.verbs.begin_mining()
        try:
            deadline = self.clock() + timeout
            while self.clock() < deadline:
                self.sleep(POLL)
                now = {_identity(e) for e in self._entities_near(x, y, 0.45)}
                if not (now & before):
                    return True
        finally:
            self.verbs.stop_mining()
            self._flush()
        return False

    def do_mine(self, step: Step) -> str:
        x, y = float(step.params["x"]), float(step.params["y"])
        tol = float(step.params.get("tol", 0.6))
        timeout = float(step.params.get("mine_timeout", step.timeout or 60.0))
        self._clear_hand()  # mining with a building in hand costs ~16 s per entity
        targets = selbox.targets_at(x, y, self._entities_near(x, y, max(tol, 1.0)), tol=tol)
        if not targets:
            return f"nothing to mine at ({x}, {y})"
        gone = [self._mine_entity(e.x, e.y, timeout, only=e.name) for e in targets]
        if all(gone):
            return f"mined out {len(targets)} entities at ({x}, {y})"
        return f"still something at ({x}, {y}) after {timeout:.0f}s"

    def do_mine_resource(self, step: Step) -> str:
        resource = step.params["resource"]
        count = int(step.params["count"])
        if "x" not in step.params:
            raise BackendError("mine_resource needs the tile to mine (x, y)")
        center = (float(step.params["x"]), float(step.params.get("y", 0.0)))
        before = self._count(resource)
        deadline = self.clock() + float(step.timeout or 120.0)
        self._clear_hand()
        home = self.pose()
        if math.hypot(center[0] - home[0], center[1] - home[1]) > MINE_REACH + 0.5:
            self.log(f"[netexec] {resource} at {center} is out of reach of {home}; walking there")
            self.mover.goto(center[0], center[1], tol=1.0)
            home = self.pose()
        tried = moves = 0
        try:
            while True:
                for tile in self._resource_tiles(resource, center):
                    if self.clock() >= deadline:
                        break
                    tried += 1
                    if self._mine_tile(tile, resource, before, count, deadline):
                        got = self._count(resource) - before
                        return f"mined {got}x {resource} from {tried} tile(s)"
                if self.clock() >= deadline or moves >= MINE_RELOCATIONS:
                    break
                spot = self._richer_spot(resource)
                if spot is None:
                    break
                moves += 1
                self.log(f"[netexec] no {resource} left in reach; moving to {spot}")
                self.mover.goto(spot[0], spot[1], tol=1.0)
                center = spot
        finally:
            if moves:
                self.mover.goto(home[0], home[1], tol=1.0)
        got = self._count(resource) - before
        return f"mined {got}/{count}x {resource} from {tried} tile(s)"

    def _mine_tile(self, tile, resource: str, before: int, count: int, deadline: float) -> bool:
        self.verbs.select(*tile)
        self.verbs.begin_mining()
        try:
            last = self._count(resource)
            last_change = self.clock()
            while self.clock() < deadline:
                self.sleep(POLL)
                now = self._count(resource)
                if now - before >= count:
                    return True
                if now != last:
                    last, last_change = now, self.clock()
                elif self.clock() - last_change > MINE_STALL:
                    return False  # this tile is empty (or was never reachable)
        finally:
            self.verbs.stop_mining()
            self._flush()
        return False

    def _resource_tiles(self, resource, center):
        here = self.pose()
        seen = self._entities_near(here[0], here[1], MINE_REACH + 3.0)
        tiles = sorted(
            {
                (e.x, e.y)
                for e in seen
                if e.name == resource
                and math.hypot(e.x - here[0], e.y - here[1]) <= MINE_REACH
                and not under_building(e.x, e.y, seen)
            },
            key=lambda t: (t[0] - center[0]) ** 2 + (t[1] - center[1]) ** 2,
        )
        return tiles or [center]

    def _richer_spot(self, resource: str, radius: float = 40.0):
        here = self.pose()
        tiles = {
            (e.x, e.y) for e in self._entities_near(here[0], here[1], radius) if e.name == resource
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

    def do_insert(self, step: Step) -> str:
        """Put `count` of an item into an entity (that many, or the whole stack)."""
        item = step.params["item"]
        x, y = float(step.params["x"]), float(step.params["y"])
        self._clear_hand()
        have = self._count(item)
        want = int(step.params.get("count") or have)
        if step.params.get("fill_to") is not None:
            fill_to = int(step.params["fill_to"])
            held = self.observe().holds(x, y, item)
            if held is None:
                raise BackendError(f"cannot read the {item} held at {(x, y)}")
            if held >= fill_to:
                return f"the entity at {(x, y)} already holds {item}={held}>={fill_to}"
            want = min(want, fill_to - held) if step.params.get("count") else fill_to - held
        if have < 1:
            raise BackendError(f"no {item} in the inventory ({self.state.read_inventory()})")
        self._near(x, y, TRANSFER_REACH)
        moved = 0
        for _round in range(INSERT_ROUNDS):
            left = want - moved
            if left <= 0:
                break
            self._pick_up(item)
            held = (self.state.cursor_stack() or (item, 0))[1]
            try:
                self._select(x, y)
                if left >= held:
                    self.verbs.insert_cursor()  # the whole stack in one action
                else:
                    for _i in range(left):
                        self.verbs.drop_one(x, y)  # exactly `left` items, one action each
                self._flush()
            finally:
                self._clear_hand()
            moved = have - self._stable_count(item)
            self.log(
                f"[netexec] insert {item}: round {_round + 1}, held {held}, moved {moved}/{want}"
            )
            if moved <= 0:
                break  # nothing went in: the entity is full or out of reach
        return f"moved {moved}/{want}x {item} into the entity at {(x, y)}"

    def do_take(self, step: Step) -> str:
        """Empty hand: everything the entity outputs goes to the player (not just `count`)."""
        x, y = float(step.params["x"]), float(step.params["y"])
        self._clear_hand()
        self._near(x, y, TRANSFER_REACH)
        self._select(x, y)
        self.verbs.take_all()
        self._flush()
        return f"took the output of the entity at {(x, y)} ({step.params.get('item')})"

    def do_set_recipe(self, step: Step) -> str:
        x, y = float(step.params["x"]), float(step.params["y"])
        recipe = str(step.params["recipe"])
        self._clear_hand()
        self._near(x, y, TRANSFER_REACH)
        self._select(x, y)
        self.verbs.open_selected()
        self._flush()
        self.verbs.set_recipe(recipe)
        self._flush()
        self.verbs.close_gui()
        self._flush()
        return f"set {recipe} on the machine at {(x, y)}"

    def do_research(self, step: Step) -> str:
        tech = str(step.params["tech"])
        timeout = float(step.params.get("confirm_timeout", RESEARCH_CONFIRM))
        self._clear_hand()
        started = self.wall()
        self.verbs.research(tech)
        self._flush()
        return self._await_research(tech, started, timeout)

    def _await_research(self, tech: str, started: float, timeout: float) -> str:
        refresh = getattr(self.research, "refresh", None)
        if refresh is None:
            return "queued (no research reader attached: unverifiable)"
        deadline = self.clock() + timeout
        while self.clock() < deadline:
            got = refresh()
            if got is not None and getattr(self.research, "progress_time", 0.0) > started:
                done, current = got
                if current == tech or tech in done:
                    return f"confirmed ({'researching' if current == tech else 'researched'})"
                queue = (getattr(self.research, "progress", None) or {}).get("queue") or []
                if tech in queue:
                    return f"confirmed (queued behind {current!r})"
                return f"other: the labs are on {current!r}"
            self.sleep(10.0)
        return f"queued, but no autosave confirmed it within {timeout:.0f}s"

    def do_stamp(self, step: Step) -> str:
        """Import a blueprint string onto the cursor and stamp it at ``(x, y)``."""
        blueprint = str(step.params["blueprint"])
        x, y = float(step.params["x"]), float(step.params["y"])
        direction = int(step.params.get("direction", 0))
        self._clear_hand()
        self.verbs.import_blueprint_string(blueprint)
        self._flush()
        self.verbs.build(x, y, direction=direction)
        self._clear_hand()
        self._flush()
        return f"stamped {len(blueprint)} chars of blueprint at {(x, y)}"

    def do_launch(self, step: Step) -> str:
        """Open the silo, send LaunchRocket, and wait for the launch count to rise."""
        x, y = float(step.params["x"]), float(step.params["y"])
        before = self._launch_count()
        self._clear_hand()
        self._near(x, y, TRANSFER_REACH)
        self._select(x, y)
        self.verbs.open_selected()
        self._flush()
        self.verbs.launch_rocket()
        self.verbs.close_gui()
        self._flush()
        self.launch_presses += 1
        return self._await_launch(before, float(step.timeout or 600.0))

    def _launch_count(self) -> int | None:
        refresh = getattr(self.research, "refresh", None)
        if refresh is None:
            return None
        refresh()
        progress = getattr(self.research, "progress", None)
        return None if progress is None else progress.get("rockets_launched")

    def _await_launch(self, before: int | None, timeout: float) -> str:
        if before is None:
            return "sent LaunchRocket (no launch-count reader attached: unverifiable)"
        deadline = self.clock() + timeout
        while self.clock() < deadline:
            self.sleep(15.0)
            now = self._launch_count()
            if now is not None and now > before:
                return f"launch observed: {before} -> {now} rockets in the game's statistics"
        return f"sent LaunchRocket; the count stayed at {before} for {timeout:.0f}s"

    def do_checkpoint(self, step: Step) -> str:
        return f"checkpoint {step.params['name']}"
