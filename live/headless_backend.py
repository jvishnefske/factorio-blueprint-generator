"""The third engine backend: the real game, headless, same duck-typed surface.

``live.engine.Engine`` dispatches every step to ``backend.do_<kind>`` and reads
the world through ``backend.observe() -> WorldView``. :class:`LiveBackend`
(live/actions.py) does that with synthetic input against a GUI session,
:class:`SimWorld` (live/simworld.py) with an idealised model, and this class
with the **real Factorio engine** running headless, so a compiled mission can be
checked against the game's own rules in minutes instead of hours::

    with HeadlessBackend.open() as backend:
        report = backend.engine().run(mission)

What it is for: fast, real-engine *plan validation*. Crafting, mining, placement
collision and reach, inserters-free item transfer, furnaces, boilers, labs and
the research queue are all the game's, not a reimplementation. What it is not:
a test of GUI reliability (no clicks, no pixels), and not achievements-eligible
(console use taints every save it touches, which is why everything lives under
its own root, see live/headless_server.py and live/HEADLESSBACKEND.md).

How an action maps to the game's own API. A headless server has no connected
client, hence no ``LuaPlayer``; the actions go through the *character entity's*
``LuaControl`` interface instead, which is the same code path a player's
character uses:

=============  ==============================================================
step           call
=============  ==============================================================
walk           ``walking_state`` steered every tick from an A* route over the
               real collision boxes (trees, rocks, water, our buildings)
craft          ``begin_crafting`` (queues missing intermediates itself), then
               the world runs until the crafting queue is empty
place          ``can_place_entity`` (reach + collision + resource/water rules)
               then ``create_entity``; the item leaves the inventory only on
               success
rotate         ``LuaEntity.rotate`` after a reach check
mine           ``mine_entity`` (instant in the API) then the real mining time
               (prototype mining_time / character mining speed) is simulated
mine_resource  ``mine_entity`` per ore, same time accounting
insert / take  ``LuaEntity.insert`` / the entity's inventories, after a reach
               check; the character's inventory is debited / credited
set_recipe     ``LuaEntity.set_recipe`` after enabled / category checks
research       ``LuaForce.add_research`` (the real queue)
stamp          ``LuaItemStack.import_stack`` + ``build_blueprint`` (ghosts)
launch         ``LuaEntity.launch_rocket``
=============  ==============================================================

Time is game time, simulated tick by tick, never wall time: ``clock`` and
``sleep`` for the Engine come from :meth:`HeadlessBackend.engine`, exactly like
``SimWorld``'s, so ``wait`` steps run the factory.

Two things a GUI player does implicitly are done here too, and counted so a plan
that depends on them can be seen: **walking into reach** before an action on a
far target (:attr:`HeadlessBackend.approaches`), as ``LiveBackend.aim`` does, and
the freeplay start kit (``remote.call("freeplay", "get_created_items")``).
"""

from __future__ import annotations

import json
import math
from pathlib import Path

from factorio_bot import gamedata
from live import oracle
from live.engine import BackendError, Engine
from live.mission import EntitySpec, Step, WorldView

TICKS_PER_SECOND = 60
#: Seconds of game time each action costs besides what the game itself
#: simulates (crafting, mining and walking take the time the game says). These
#: are SimWorld's constants, so a clock comparison between the two backends is
#: about the world, not about different action overheads.
ACTION_SECONDS = {
    "place": 0.2,
    "rotate": 0.2,
    "insert": 0.3,
    "take": 0.3,
    "set_recipe": 0.4,
    "research": 0.4,
    "stamp": 0.4,
    "launch": 1.0,
}
SETTLE_SECONDS = 0.2  # after every step, as SimWorld.settle
RUN_SPEED = 0.15  # tiles per tick, the character's base running speed
APPROACH_KEEP = 2.5  # tiles from the target to stop at when walking into reach
REACH_SLACK = 1.0  # walk closer when the target is within this of the reach limit
NATURAL_RADIUS = 24.0  # trees, rocks and cliffs this near the character are observed
WALK_PAD = 24  # tiles of margin round a walk in which obstacles are read
WALK_ATTEMPTS = 3
#: How close the steering gets to the last waypoint before it calls the walk done:
#: above one tick's run (0.15) so 8-way steering cannot circle it, small enough that
#: a goal moved off a tree by a fraction of a tile is still reached.
FINAL_TOLERANCE = 0.25
MINE_RESOURCE_BATCH = 1000  # the most ore one mining pass asks for
#: The tick a fresh game is set up at (see HeadlessBackend.new_game): a boot pauses
#: within ~0.3 s (~15 ticks) on an idle host; 10 s of margin for a loaded one.
START_TICK = 600
MINE_RELOCATIONS = 3  # walks to thicker ore before a mining order gives up (as LiveBackend)


# -- Lua building blocks --------------------------------------------------------
#
# One statement per line, no `--` comments (the console takes one line; see
# live/oracle.py). Each snippet runs inside HeadlessServer.query with a result
# table `R` in scope.


def lua_literal(value) -> str:
    """A Lua expression for a JSON-ish Python value."""
    if value is None:
        return "nil"
    if isinstance(value, bool):
        return "true" if value else "false"
    if isinstance(value, int):
        return str(value)
    if isinstance(value, float):
        return repr(value)
    if isinstance(value, str):
        escaped = value.replace("\\", "\\\\").replace('"', '\\"').replace("\n", "\\n")
        return f'"{escaped}"'
    if isinstance(value, dict):
        return (
            "{"
            + ", ".join(f"[{lua_literal(k)}] = {lua_literal(v)}" for k, v in value.items())
            + "}"
        )
    if isinstance(value, (list, tuple)):
        return "{" + ", ".join(lua_literal(v) for v in value) + "}"
    raise TypeError(f"no Lua literal for {type(value).__name__}")


#: The start of the game as a freeplay player gets it, minus the crash-site
#: cutscene: chart and generate the starting area, drop a character on the spawn
#: point and hand over the scenario's own start kit. `require` is not available
#: from the console, so the crash-site wreckage (the freeplay intro's ship) is
#: not created: the terrain the compiler planned on has none either.
SETUP_LUA = """
local s = game.surfaces[1]
local f = game.forces.player
f.chart(s, {{-200, -200}, {200, 200}})
s.request_to_generate_chunks({0, 0}, 9)
s.force_generate_chunk_requests()
s.daytime = 0.7
local spawn = f.get_spawn_position(s)
local pos = s.find_non_colliding_position("character", spawn, 50, 0.5)
local c = s.create_entity{name = "character", position = pos, force = f}
for name, count in pairs(remote.call("freeplay", "get_created_items")) do
  c.insert{name = name, count = count}
end
storage.char = c
storage.walk = {state = "idle"}
storage.watch = {craft = false}
R.x = c.position.x
R.y = c.position.y
R.kit = remote.call("freeplay", "get_created_items")
"""

#: The one per-tick handler: steers a walk along its waypoints, and ends a tick
#: run early (by zeroing ticks_to_run) when the walk is done or stuck or the
#: crafting queue has drained, so the game clock stops where the event happened.
TICK_HANDLER_LUA = """
local function steer()
  local w = storage.walk
  local c = storage.char
  if w and w.state == "walking" then
    local p = c.position
    local pt = w.pts[w.i]
    local last = (w.i == #w.pts)
    local tol = last and w.final_tol or w.leg_tol
    local dx = pt[1] - p.x
    local dy = pt[2] - p.y
    if dx * dx + dy * dy <= tol * tol then
      if last then
        c.walking_state = {walking = false, direction = defines.direction.north}
        w.state = "done"
        game.ticks_to_run = 0
      else
        w.i = w.i + 1
      end
      return
    end
    w.n = w.n + 1
    if w.n % 30 == 0 then
      local moved = (p.x - w.px) ^ 2 + (p.y - w.py) ^ 2
      if moved < 0.25 then
        c.walking_state = {walking = false, direction = defines.direction.north}
        w.state = "stuck"
        game.ticks_to_run = 0
        return
      end
      w.px = p.x
      w.py = p.y
    end
    local oct = math.floor(math.atan2(dy, dx) / (math.pi / 4) + 0.5) % 8
    local dirs = {defines.direction.east, defines.direction.southeast, defines.direction.south,
      defines.direction.southwest, defines.direction.west, defines.direction.northwest,
      defines.direction.north, defines.direction.northeast}
    c.walking_state = {walking = true, direction = dirs[oct + 1]}
  end
  local k = storage.watch
  if k and k.craft and c.crafting_queue_size == 0 then
    k.craft = false
    game.ticks_to_run = 0
  end
end
local function record()
  local tr = storage.trace
  if tr then
    local c = storage.char
    local ws = c.walking_state
    tr[#tr + 1] = {game.tick, c.position.x, c.position.y, ws.walking and ws.direction or -1,
      c.crafting_queue_size, c.mining_state.mining and 1 or 0}
  end
end
script.on_event(defines.events.on_tick, function()
  local ok, err = pcall(steer)
  if ok then ok, err = pcall(record) end
  if not ok then
    storage.tick_error = tostring(err)
    game.ticks_to_run = 0
  end
end)
R.installed = true
"""

#: The entity nearest (x, y) within tol that a step may act on, as `e`.
_NEAREST = """
local e = nil
local bd = nil
local around = s.find_entities_filtered{position = {__X__, __Y__}, radius = __TOL__ + 2}
for _, cand in pairs(around) do
  local skip = {character = true, ["entity-ghost"] = true, resource = true}
  if cand.valid and not skip[cand.type] then
    local d = math.sqrt((cand.position.x - __X__) ^ 2 + (cand.position.y - __Y__) ^ 2)
    if d <= __TOL__ and (bd == nil or d < bd) then
      e = cand
      bd = d
    end
  end
end
"""

_PRELUDE = """
local c = storage.char
local s = c.surface
local f = c.force
"""

#: Everything observe() needs, in one console line: the character, the player's
#: buildings and ghosts (oracle._BUILT_LUA, extended there with `fuel` and
#: `contents`), the trees/rocks/cliffs near the character, and the force's
#: research, production and launch count (oracle._PROGRESS_FIELDS_LUA verbatim,
#: so both dumps cannot drift apart).
OBSERVE_LUA = (
    _PRELUDE
    + """
local area = nil
"""
    + oracle._BUILT_LUA
    + oracle._PROGRESS_FIELDS_LUA
    + """
local inv = {}
for _, item in pairs(c.get_main_inventory().get_contents()) do
  inv[item.name] = (inv[item.name] or 0) + item.count
end
local ghosts = {}
for _, g in pairs(s.find_entities_filtered{type = "entity-ghost", force = f}) do
  table.insert(ghosts, {name = g.ghost_name, x = g.position.x, y = g.position.y,
    direction = g.direction})
end
local natural = {}
local near = s.find_entities_filtered{position = c.position, radius = __NATURAL_RADIUS__,
  type = {"tree", "simple-entity", "cliff"}}
for _, n in pairs(near) do
  table.insert(natural, {name = n.name, x = n.position.x, y = n.position.y})
end
R.tick = game.tick
R.x = c.position.x
R.y = c.position.y
R.inventory = inv
R.built = built
R.ghosts = ghosts
R.natural = natural
R.researched = data.researched
R.current = data.current
R.queue = data.queue
R.production = data.production
R.rockets_launched = data.rockets_launched
"""
)


#: How far from a collision box the character's centre must stay: its own
#: half-width (0.2) plus a little, so the spot is one it can really stand on.
STAND_CLEARANCE = 0.25


def point_is_free(point: tuple[float, float], boxes) -> bool:
    """True when no collision box (grown by the character's size) holds `point`."""
    x, y = point
    return not any(
        x0 - STAND_CLEARANCE <= x <= x1 + STAND_CLEARANCE
        and y0 - STAND_CLEARANCE <= y <= y1 + STAND_CLEARANCE
        for x0, y0, x1, y1 in boxes
    )


def _as_list(value) -> list:
    return value if isinstance(value, list) else []


def _as_dict(value) -> dict:
    return value if isinstance(value, dict) else {}


def parse_world(raw: dict) -> WorldView:
    """The WorldView for one observe() dump."""
    entities: list[EntitySpec] = []
    for n in _as_list(raw.get("natural")):
        entities.append(EntitySpec(name=n["name"], x=n["x"], y=n["y"], status="natural"))
    for e in _as_list(raw.get("built")):
        entities.append(
            EntitySpec(
                name=e["name"],
                x=e["x"],
                y=e["y"],
                direction=e.get("direction"),
                recipe=e.get("recipe"),
                contents={k: int(v) for k, v in _as_dict(e.get("contents")).items()},
                fuel={k: int(v) for k, v in _as_dict(e.get("fuel")).items()},
                status=e.get("status_name"),
            )
        )
    for g in _as_list(raw.get("ghosts")):
        entities.append(
            EntitySpec(
                name=f"{g['name']}-ghost",
                x=g["x"],
                y=g["y"],
                direction=g.get("direction"),
                status="ghost",
            )
        )
    return WorldView(
        x=float(raw.get("x", 0.0)),
        y=float(raw.get("y", 0.0)),
        tick=int(raw.get("tick", 0)),
        inventory={k: int(v) for k, v in _as_dict(raw.get("inventory")).items() if int(v) > 0},
        entities=entities,
        researched=frozenset(str(t) for t in _as_list(raw.get("researched"))),
        researching=raw.get("current") or None,
        research_queue=tuple(str(t) for t in _as_list(raw.get("queue"))),
        rockets_launched=int(raw.get("rockets_launched") or 0),
        production={k: float(v) for k, v in _as_dict(raw.get("production")).items()},
    )


class HeadlessBackend:
    """Engine backend over a real headless Factorio (see the module docstring)."""

    def __init__(self, console, gd=None, log=print, checkpoint_dir: Path | None = None):
        # `console` is a live.headless_server.HeadlessServer, or anything with
        # query(lua) -> dict, run_ticks(n) -> int and a `tick` attribute.
        self.console = console
        self.gd = gd or gamedata.load()
        self.log = log
        self.checkpoint_dir = Path(checkpoint_dir) if checkpoint_dir else None
        self.start_tick = int(getattr(console, "tick", 0))
        #: Walks taken to bring a target into reach: [(step id or "", tiles)].
        self.approaches: list[tuple[str, float]] = []
        #: Trigger technologies granted for hand-crafts: [(step id, tech)].
        self.triggers: list[tuple[str, str]] = []
        self._step_id = ""
        self.trace: list[str] = []

    #: A save of this backend holds the game at an exact tick and pose, so an
    #: Engine resuming on it needs no walk back (live/orch uses Engine.run's
    #: ``start_at``).
    exact_resume = True
    #: Columns of a per-tick trace record (see :meth:`trace_on`).
    TRACE_FIELDS = ("tick", "x", "y", "walk_dir", "craft_queue", "mining")

    # -- construction ---------------------------------------------------------

    @classmethod
    def open(cls, root: Path | None = None, seed: int | None = None, log=print) -> HeadlessBackend:
        """Boot a fresh game on a disposable copy of the seed's map."""
        from live import headless_server as hs

        root = root or hs.default_root()
        template = hs.ensure_base_save(root, seed or hs.SEED)
        run = hs.new_run_dir(root)
        server = hs.HeadlessServer(run, template, root=root).start()
        backend = cls(server, log=log, checkpoint_dir=run / "checkpoints")
        try:
            backend.new_game()
        except BaseException:
            server.stop()
            raise
        return backend

    @classmethod
    def boot(
        cls,
        run_dir: Path,
        save: Path,
        root: Path,
        log=print,
        state: dict | None = None,
        die_with_parent: bool = True,
    ) -> HeadlessBackend:
        """Boot a server in `run_dir` on a copy of `save`.

        Without `state`, `save` is a fresh map and the freeplay start is set up.
        With `state` (from :meth:`state` at the time `save` was taken), the game
        continues exactly where it was saved: the tick handler, which a save
        does not hold, is installed again, and the backend's own counters are
        restored. `die_with_parent`: the game dies with this process.
        """
        from live import headless_server as hs

        run_dir = hs.init_run_dir(run_dir, root)
        server = hs.HeadlessServer(run_dir, save, root=root, die_with_parent=die_with_parent)
        server.start()
        backend = cls(server, log=log, checkpoint_dir=run_dir / "checkpoints")
        try:
            if state is None:
                backend.new_game()
            else:
                backend.restore(state)
        except BaseException:
            server.stop()
            raise
        return backend

    def state(self) -> dict:
        """What a checkpoint needs besides the save to continue this backend exactly."""
        return {
            "tick": int(self.console.tick),
            "start_tick": self.start_tick,
            "approaches": [list(a) for a in self.approaches],
            "triggers": [list(t) for t in self.triggers],
            "step_id": self._step_id,
        }

    def restore(self, state: dict) -> None:
        """Continue from a save taken at `state` (see :meth:`boot`)."""
        tick = int(self.console.tick)
        if tick != int(state["tick"]):
            raise BackendError(f"the save is at tick {tick}, its state says {state['tick']}")
        got = self.console.query(
            "R.char = storage.char ~= nil and storage.char.valid "
            "R.walk = storage.walk and storage.walk.state or 'none'"
        )
        if not got.get("char"):
            raise BackendError("the save has no character of this backend (storage.char)")
        if got.get("walk") == "walking":
            raise BackendError("the save was taken in the middle of a walk")
        self.console.query(TICK_HANDLER_LUA)
        self.start_tick = int(state["start_tick"])
        self.approaches = [(str(a[0]), float(a[1])) for a in state.get("approaches", [])]
        self.triggers = [(str(t[0]), str(t[1])) for t in state.get("triggers", [])]
        self._step_id = str(state.get("step_id", ""))

    # -- per-tick trace -----------------------------------------------------------

    def trace_on(self) -> None:
        """Record one row per simulated tick (TRACE_FIELDS) in the game's storage.

        The rows live in the save until :meth:`trace_drain` takes them, so a
        checkpoint taken right after a drain carries an empty buffer and the
        trace of a resumed run continues without a gap or a repeat.
        """
        self.console.query("storage.trace = storage.trace or {} R.ok = true")

    def trace_drain(self) -> list[list]:
        """The rows recorded since the last drain (and empties the buffer)."""
        got = self.console.query("R.rows = storage.trace or {} storage.trace = {}")
        rows = got.get("rows") or []
        return rows if isinstance(rows, list) else []

    def __enter__(self) -> HeadlessBackend:
        return self

    def __exit__(self, *exc) -> None:
        self.close()

    def close(self) -> None:
        stop = getattr(self.console, "stop", None)
        if stop is not None:
            stop()

    def new_game(self, start_tick: int | None = None) -> dict:
        """The freeplay start: a character with the start kit on charted terrain.

        A fresh server runs unpaused from its boot until the first console
        command pauses it, a few ticks that depend on wall-clock timing (13 or
        17 in two otherwise identical runs). So the game is first run on to a
        fixed `start_tick` (default :data:`START_TICK`): every fresh game then
        starts from the same tick and state, which the orchestrator's
        determinism proof (two runs of one mission, identical tick by tick)
        relies on.
        """
        start_tick = START_TICK if start_tick is None else start_tick
        tick = int(getattr(self.console, "tick", 0))
        if tick < start_tick:
            self.console.run_ticks(start_tick - tick)
        elif tick > start_tick:
            self.log(
                f"[headless] the server booted past tick {start_tick} (at {tick}): "
                "this game's start is not tick-identical to other runs"
            )
        info = self.console.query(SETUP_LUA)
        self.console.query(TICK_HANDLER_LUA)
        self.start_tick = int(getattr(self.console, "tick", 0))
        return info

    def engine(self, journal=None, log=None) -> Engine:
        """An Engine wired to this backend's game clock (waits run the game)."""
        return Engine(
            self,
            journal=journal,
            log=log or self.log,
            clock=lambda: self.time,
            sleep=self.advance,
        )

    # -- time -----------------------------------------------------------------

    @property
    def time(self) -> float:
        """Game seconds since the game started."""
        return (int(self.console.tick) - self.start_tick) / TICKS_PER_SECOND

    def advance(self, seconds: float) -> None:
        """Simulate `seconds` of game time."""
        self.console.run_ticks(max(1, round(seconds * TICKS_PER_SECOND)))

    def settle(self, step: Step) -> None:
        self.advance(float(step.params.get("settle", SETTLE_SECONDS)))

    def _act(self, kind: str) -> None:
        self.advance(ACTION_SECONDS[kind])

    # -- observation ------------------------------------------------------------

    def observe(self) -> WorldView:
        return parse_world(
            self.console.query(OBSERVE_LUA.replace("__NATURAL_RADIUS__", repr(NATURAL_RADIUS)))
        )

    def _pose(self) -> tuple[float, float]:
        got = self.console.query("local c = storage.char R.x = c.position.x R.y = c.position.y")
        return float(got["x"]), float(got["y"])

    # -- reach --------------------------------------------------------------------

    def _ensure_reach(
        self, x: float, y: float, limit: float, clearance: float = 0.0, slack: float = REACH_SLACK
    ) -> str:
        """Walk until (x, y) is within `limit` of the character; returns what was done.

        ``LiveBackend.aim`` walks first whenever the click target is not in
        range, and a GUI player does the same, so this does too. Each walk is
        recorded in :attr:`approaches`: a plan that needs one has a walk step
        missing or mis-aimed.
        """
        px, py = self._pose()
        dist = math.hypot(x - px, y - py)
        if dist <= limit - slack:
            return ""
        keep = APPROACH_KEEP + clearance
        scale = max(0.0, (dist - keep) / dist)
        goal = (px + (x - px) * scale, py + (y - py) * scale)
        reached, detail = self._walk_to(goal[0], goal[1], tol=1.0)
        self.approaches.append((self._step_id, round(dist - keep, 1)))
        note = f"walked {dist - keep:.1f} tiles into reach ({detail})"
        if not reached:
            # Not a BackendError: that means "this backend can never do this step", and
            # a blocked walk may well work on the engine's retry.
            raise RuntimeError(
                f"({x}, {y}) is {dist:.1f} tiles away and walking there failed: {detail}"
            )
        return note

    def _limit(self, kind: str) -> float:
        ch = self.gd.character
        return {
            "build": float(ch.build_distance),
            "reach": float(ch.reach_distance),
            "resource": float(ch.resource_reach_distance) - 0.25,
        }[kind]

    # -- walking --------------------------------------------------------------------

    def _obstacles(
        self, a: tuple[float, float], b: tuple[float, float]
    ) -> tuple[set[tuple[int, int]], list[tuple[float, float, float, float]]]:
        """What the character cannot enter in the window round a walk, from the game.

        Returns the blocked grid cells (every cell a collision box touches, plus
        every water tile) and the collision boxes themselves, so a goal can be
        tested exactly instead of by the coarser cell.
        """
        from live.livenav import box_cells, walk_window

        x0, y0, w, h = walk_window(a, b, WALK_PAD)
        got = self.console.query(
            _PRELUDE
            + f"""
local area = {{{{{x0}, {y0}}}, {{{x0 + w}, {y0 + h}}}}}
local boxes = {{}}
for _, e in pairs(s.find_entities_filtered{{area = area, collision_mask = {{"player"}}}}) do
  if e.type ~= "character" then
    local b = e.bounding_box
    table.insert(boxes, {{b.left_top.x, b.left_top.y, b.right_bottom.x, b.right_bottom.y}})
  end
end
local tiles = {{}}
for _, t in pairs(s.find_tiles_filtered{{area = area, collision_mask = {{"player"}}}}) do
  table.insert(tiles, {{t.position.x, t.position.y}})
end
R.boxes = boxes
R.tiles = tiles
"""
        )
        blocked: set[tuple[int, int]] = set()
        boxes: list[tuple[float, float, float, float]] = []
        for x_lo, y_lo, x_hi, y_hi in _as_list(got.get("boxes")):
            boxes.append((x_lo, y_lo, x_hi, y_hi))
            blocked |= box_cells(
                (x_lo + x_hi) / 2, (y_lo + y_hi) / 2, (x_hi - x_lo) / 2, (y_hi - y_lo) / 2
            )
        for tx, ty in _as_list(got.get("tiles")):
            cell = (math.floor(tx), math.floor(ty))
            blocked.add(cell)
            boxes.append((cell[0], cell[1], cell[0] + 1, cell[1] + 1))
        return blocked, boxes

    def _route(
        self, start: tuple[float, float], goal: tuple[float, float]
    ) -> list[tuple[float, float]] | None:
        """Waypoints from `start` to `goal` round the game's obstacles, or None."""
        from live.livenav import nearest_free
        from live.nav import astar
        from live.octile import smooth

        blocked, boxes = self._obstacles(start, goal)
        here = (math.floor(start[0]), math.floor(start[1]))
        blocked.discard(here)
        aim = goal
        goal_cell = (math.floor(goal[0]), math.floor(goal[1]))
        if goal_cell in blocked:
            if point_is_free(goal, boxes):
                # A tree in the corner of the cell does not make the whole cell
                # unstandable: the game lets the character stand clear of its box.
                blocked.discard(goal_cell)
            else:
                aim = nearest_free(goal, blocked) or goal
        path = astar(here, (math.floor(aim[0]), math.floor(aim[1])), blocked)
        if path is None:
            return None
        points = smooth(path, blocked, clearance=1.0)[1:]
        if points:
            points[-1] = aim  # the last leg ends on the asked-for spot, not a cell centre
        else:
            points = [aim]  # same cell as the start: still walk the last stretch
        return points

    def _walk_to(self, x: float, y: float, tol: float) -> tuple[bool, str]:
        """Walk to (x, y); (reached within `tol`, a short account)."""
        start = self._pose()
        detail = ""
        for attempt in range(1, WALK_ATTEMPTS + 1):
            here = self._pose()
            if math.hypot(x - here[0], y - here[1]) <= tol:
                return True, detail or "already there"
            route = self._route(here, (x, y))
            if route is None:
                return False, f"no route from ({here[0]:.1f}, {here[1]:.1f}) round the obstacles"
            length = sum(
                math.hypot(b[0] - a[0], b[1] - a[1])
                for a, b in zip([here, *route], route, strict=False)
            )
            budget = int(length / RUN_SPEED * 1.6) + 120
            final_tol = FINAL_TOLERANCE
            self.console.query(
                _PRELUDE
                + f"""
storage.walk = {{state = "walking", pts = {lua_literal([list(p) for p in route])}, i = 1,
  leg_tol = 0.6, final_tol = {final_tol}, n = 0, px = c.position.x, py = c.position.y}}
"""
            )
            ticks = self.console.run_ticks(budget)
            state = self.console.query(
                "local c = storage.char local w = storage.walk "
                "R.state = w.state R.x = c.position.x R.y = c.position.y "
                "R.err = storage.tick_error storage.tick_error = nil "
                "c.walking_state = {walking = false, direction = defines.direction.north} "
                'w.state = "idle"'
            )
            if state.get("err"):
                raise RuntimeError(f"the per-tick walk handler failed: {state['err']}")
            detail = f"{state['state']} after {ticks} ticks"
            if math.hypot(x - state["x"], y - state["y"]) <= tol:
                return True, detail
            self.log(f"[headless] walk attempt {attempt}/{WALK_ATTEMPTS}: {detail}")
        end = self._pose()
        total = math.hypot(end[0] - start[0], end[1] - start[1])
        return (
            False,
            f"{detail}; ended {math.hypot(x - end[0], y - end[1]):.1f} from the goal "
            f"after {total:.0f} tiles",
        )

    # -- recovery -------------------------------------------------------------------

    def recover(self, step: Step, attempt: int) -> str:
        """Between retries: stop whatever the character was doing."""
        self.console.query(
            "local c = storage.char "
            "c.walking_state = {walking = false, direction = defines.direction.north} "
            'storage.walk = {state = "idle"} storage.watch = {craft = false} R.ok = true'
        )
        return "walk and craft watches cleared"

    # -- actions ----------------------------------------------------------------------

    def do_walk(self, step: Step) -> str:
        x, y = float(step.params["x"]), float(step.params["y"])
        self._step_id = step.id
        reached, detail = self._walk_to(x, y, float(step.params.get("tol", 1.0)))
        px, py = self._pose()
        verdict = "at" if reached else "stopped short at"
        return f"{verdict} ({px:.2f}, {py:.2f}): {detail}"

    def do_craft(self, step: Step) -> str:
        self._step_id = step.id
        item, count = step.params["item"], int(step.params["count"])
        recipe = step.params.get("recipe") or item
        info = self.gd.recipes.get(recipe)
        per = max(1, int(info.result_amount(item) or 1)) if info else 1
        clicks = max(1, -(-count // per))
        got = self.console.query(
            _PRELUDE
            + f"""
R.before = c.get_item_count({lua_literal(item)})
R.queued = c.begin_crafting{{count = {clicks}, recipe = {lua_literal(recipe)}}}
R.size = c.crafting_queue_size
storage.watch = {{craft = c.crafting_queue_size > 0}}
"""
        )
        queued = int(got["queued"])
        if queued < 1:
            return f"recipe {recipe!r} could not be queued (ingredients short or recipe locked)"
        timeout = float(step.timeout or 600.0)
        ran = self.console.run_ticks(int(timeout * TICKS_PER_SECOND))
        after = self.console.query(
            "local c = storage.char "
            f"R.now = c.get_item_count({lua_literal(item)}) R.left = c.crafting_queue_size "
            "storage.watch = {craft = false}"
        )
        made = int(after["now"]) - int(got["before"])
        if int(after["left"]) > 0:
            return (
                f"queued {queued} crafts of {item} but {after['left']} still queued "
                f"after {ran / 60:.0f}s"
            )
        granted = self._craft_triggers(item, made)
        extra = f"; trigger research {', '.join(granted)}" if granted else ""
        return f"crafted {made}x {item} ({queued} crafts, {ran / 60:.1f}s){extra}"

    def _craft_triggers(self, item: str, made: int) -> list[str]:
        """Grant the craft-item trigger technologies a player's hand-craft would.

        The game counts a *player's* crafting towards ``craft-item`` research
        triggers (automation-science-pack: craft a lab); this backend's
        character has no player, so its hand-crafts never count, while machine
        crafting does (the furnaces' plates grant steam-power and electronics).
        The backend keeps a per-item hand-craft tally in the save and grants a
        trigger technology whose prerequisites are done once the tally reaches
        its count. Every grant is recorded in :attr:`triggers`.
        """
        if made <= 0:
            return []
        got = self.console.query(
            _PRELUDE
            + f"""
storage.handcrafted = storage.handcrafted or {{}}
local n = (storage.handcrafted[{lua_literal(item)}] or 0) + {int(made)}
storage.handcrafted[{lua_literal(item)}] = n
R.granted = {{}}
for name, t in pairs(f.technologies) do
  local tr = t.prototype.research_trigger
  if tr and tr.type == "craft-item" and not t.researched then
    local it = type(tr.item) == "table" and tr.item.name or tr.item
    local ready = true
    for _, pre in pairs(t.prerequisites) do
      if not pre.researched then ready = false end
    end
    if it == {lua_literal(item)} and ready and n >= (tr.count or 1) then
      t.researched = true
      table.insert(R.granted, name)
    end
  end
end
"""
        )
        granted = sorted(str(g) for g in _as_list(got.get("granted")))
        self.triggers.extend((self._step_id, g) for g in granted)
        return granted

    def do_place(self, step: Step) -> str:
        entity = step.params["entity"]
        x, y = float(step.params["x"]), float(step.params["y"])
        direction = int(step.params.get("direction", 0))
        info = self.gd.entities.get(entity)
        item = step.params.get("item") or (info.item if info else entity)
        self._step_id = step.id
        size = max(self.gd.entity_size(entity, direction))
        note = self._ensure_reach(x, y, self._limit("build"), clearance=size / 2)
        got = self.console.query(
            _PRELUDE
            + f"""
local name = {lua_literal(entity)}
local pos = {{{x}, {y}}}
local dir = {direction}
R.have = c.get_item_count({lua_literal(item)})
if R.have < 1 then
  R.why = "no item"
else
  local ok = c.can_place_entity{{name = name, position = pos, direction = dir}}
  if not ok then
    local free = s.can_place_entity{{name = name, position = pos, direction = dir, force = f,
      build_check_type = defines.build_check_type.manual}}
    R.why = free and "out of reach" or "blocked"
  else
    local made = s.create_entity{{name = name, position = pos, direction = dir, force = f,
      build_check_type = defines.build_check_type.manual, raise_built = true}}
    if made then
      c.remove_item{{name = {lua_literal(item)}, count = 1}}
      R.placed = {{made.position.x, made.position.y, made.direction}}
    else
      R.why = "refused"
    end
  end
end
"""
        )
        self._act("place")
        if got.get("placed"):
            px, py, pd = got["placed"]
            return f"placed {entity} at ({px}, {py}) facing {pd}" + (f"; {note}" if note else "")
        why = got.get("why")
        if why == "no item":
            return f"no {item} in the inventory"
        return f"{entity} was not placed at ({x}, {y}): {why}" + (f"; {note}" if note else "")

    def _find(
        self, step: Step, kind: str, extra: str = "", tol: float | None = None
    ) -> tuple[str, dict]:
        """Walk into reach of the entity at the step's (x, y), look it up as `e`
        and run `extra` (Lua that fills R) with it in scope."""
        x, y = float(step.params["x"]), float(step.params["y"])
        tol = float(step.params.get("tol", 0.6)) if tol is None else tol
        self._step_id = step.id
        note = self._ensure_reach(x, y, self._limit(kind), clearance=1.0)
        lookup = (
            _NEAREST.replace("__X__", repr(x))
            .replace("__Y__", repr(y))
            .replace("__TOL__", repr(tol))
        )
        return note, self.console.query(_PRELUDE + lookup + extra)

    def do_rotate(self, step: Step) -> str:
        steps = int(step.params.get("steps", 1))
        note, got = self._find(
            step,
            "reach",
            f"""
if e then
  R.name = e.name
  R.before = e.direction
  R.reach = c.can_reach_entity(e)
  for _ = 1, {steps} do
    e.rotate{{reverse = false}}
  end
  R.after = e.direction
end
""",
        )
        self._act("rotate")
        if "name" not in got:
            return f"nothing at ({step.params['x']}, {step.params['y']}) to rotate"
        return f"{got['name']} turned {got['before']} -> {got['after']}"

    def do_mine(self, step: Step) -> str:
        """Hand-mine what stands at (x, y): a tree, a rock or one of our buildings."""
        note, got = self._find(
            step,
            "reach",
            """
if e then
  R.name = e.name
  local props = e.prototype.mineable_properties
  R.mining_time = props and props.mining_time or 0.5
  R.reach = c.can_reach_entity(e)
  if R.reach then
    R.ok = c.mine_entity(e, false)
  end
end
""",
        )
        if "name" not in got:
            return f"nothing to mine at ({step.params['x']}, {step.params['y']})"
        if not got.get("reach"):
            return f"{got['name']} is out of reach"
        if not got.get("ok"):
            return f"{got['name']} could not be mined (inventory full or not minable)"
        self.advance(float(got["mining_time"]) / self._mining_speed())
        return f"mined {got['name']} at ({step.params['x']}, {step.params['y']})"

    def _mining_speed(self) -> float:
        return float(self.gd.character.mining_speed) or 0.5

    def do_mine_resource(self, step: Step) -> str:
        """Hand-mine `count` ore, moving to thicker ore when the reachable tiles run out.

        The step names the tile to start from. A tile at the edge of a patch can
        hold a dozen ore and the character only reaches a couple of tiles, so,
        as LiveBackend does, a pass that comes up short walks to the nearest
        tile *inside* the patch (all eight neighbours the same ore), mines on
        from there, and walks home at the end.
        """
        resource, count = step.params["resource"], int(step.params["count"])
        if "x" not in step.params:
            raise BackendError("mine_resource needs the tile to mine (x, y)")
        x, y = float(step.params["x"]), float(step.params.get("y", 0.0))
        self._step_id = step.id
        deadline = self.time + float(step.timeout or 120.0)
        home = self._pose()
        have = self._count(resource)
        moves = passes = 0
        try:
            self._ensure_reach(x, y, self._limit("resource"), clearance=-1.5, slack=0.0)
            while True:
                passes += 1
                budget = (deadline - self.time) * self._mining_speed()
                seconds = self._mining_pass(
                    resource, count - (self._count(resource) - have), x, y, budget
                )
                self.advance(seconds / self._mining_speed())
                if self._count(resource) - have >= count or self.time >= deadline:
                    break
                spot = self._richer_spot(resource) if moves < MINE_RELOCATIONS else None
                if spot is None:
                    break
                moves += 1
                self.log(f"[headless] no {resource} left in reach; moving to {spot}")
                reached, detail = self._walk_to(spot[0], spot[1], tol=1.0)
                x, y = spot
                if not reached:
                    break
        finally:
            if moves:
                self._walk_to(home[0], home[1], tol=1.0)
        got = self._count(resource) - have
        return f"mined {got}/{count}x {resource} in {passes} pass(es)" + (
            f", relocated {moves}x" if moves else ""
        )

    def _count(self, item: str) -> int:
        got = self.console.query(
            f"local c = storage.char R.n = c.get_item_count({lua_literal(item)})"
        )
        return int(got["n"])

    def _mining_pass(self, resource: str, want: int, x: float, y: float, budget: float) -> float:
        """Mine up to `want` ore from the tiles in reach, nearest (x, y) first.

        Returns the mining time it used, in prototype mining-time units.
        """
        want = max(0, min(want, MINE_RESOURCE_BATCH))
        got = self.console.query(
            _PRELUDE
            + f"""
local name = {lua_literal(resource)}
local tiles = s.find_entities_filtered{{position = c.position, radius = c.resource_reach_distance,
  name = name}}
local function dist2(e)
  return (e.position.x - {x}) ^ 2 + (e.position.y - {y}) ^ 2
end
table.sort(tiles, function(a, b)
  return dist2(a) < dist2(b)
end)
local seconds = 0
local mined = 0
for _, tile in ipairs(tiles) do
  while tile.valid and mined < {want} do
    local t = tile.prototype.mineable_properties.mining_time
    local amount = tile.amount
    if seconds + t > {budget} then
      break
    end
    c.mine_entity(tile, false)
    if tile.valid and tile.amount >= amount then
      break
    end
    mined = mined + 1
    seconds = seconds + t
  end
  if mined >= {want} then
    break
  end
end
R.mined = mined
R.seconds = seconds
"""
        )
        return float(got["seconds"])

    def _richer_spot(self, resource: str, radius: float = 40.0) -> tuple[float, float] | None:
        """The nearest tile of `resource` that sits inside its patch (as LiveBackend)."""
        got = self.console.query(
            _PRELUDE
            + f"""
R.here = {{c.position.x, c.position.y}}
R.tiles = {{}}
for _, e in pairs(s.find_entities_filtered{{position = c.position, radius = {radius},
    name = {lua_literal(resource)}}}) do
  table.insert(R.tiles, {{e.position.x, e.position.y}})
end
"""
        )
        tiles = {(float(a), float(b)) for a, b in _as_list(got.get("tiles"))}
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
        here = got["here"]
        return min(pool, key=lambda t: (t[0] - here[0]) ** 2 + (t[1] - here[1]) ** 2)

    def do_insert(self, step: Step) -> str:
        item = step.params["item"]
        note, got = self._find(
            step,
            "reach",
            f"""
if e then
  R.name = e.name
  R.reach = c.can_reach_entity(e)
  R.have = c.get_item_count({lua_literal(item)})
  local want = {lua_literal(step.params.get("count"))} or R.have
  R.want = want
  if R.reach and R.have > 0 then
    R.moved = e.insert{{name = {lua_literal(item)}, count = math.min(want, R.have)}}
    if R.moved > 0 then
      c.remove_item{{name = {lua_literal(item)}, count = R.moved}}
    end
  end
end
""",
        )
        self._act("insert")
        if "name" not in got:
            return f"nothing at ({step.params['x']}, {step.params['y']}) to insert into"
        if int(got["have"]) < 1:
            return f"no {item} in the inventory"
        if not got.get("reach"):
            return f"{got['name']} is out of reach"
        return f"{got.get('moved', 0)}/{got['want']}x {item} moved into {got['name']}"

    def do_take(self, step: Step) -> str:
        item = step.params["item"]
        note, got = self._find(
            step,
            "reach",
            f"""
if e then
  R.name = e.name
  R.reach = c.can_reach_entity(e)
  local want = {lua_literal(step.params.get("count"))}
  local taken = 0
  if R.reach then
    for i = 1, e.get_max_inventory_index() do
      local inv = e.get_inventory(i)
      if inv and (want == nil or taken < want) then
        local have = inv.get_item_count({lua_literal(item)})
        local n = math.min(have, (want or have) - taken)
        if n > 0 then
          local put = c.insert{{name = {lua_literal(item)}, count = n}}
          if put > 0 then
            inv.remove{{name = {lua_literal(item)}, count = put}}
            taken = taken + put
          end
        end
      end
    end
  end
  R.taken = taken
end
""",
        )
        self._act("take")
        if "name" not in got:
            return f"nothing at ({step.params['x']}, {step.params['y']}) to take from"
        if not got.get("reach"):
            return f"{got['name']} is out of reach"
        if int(got["taken"]) < 1:
            return f"{got['name']} holds no {item}"
        return f"took {got['taken']}x {item} from {got['name']}"

    def do_set_recipe(self, step: Step) -> str:
        recipe = step.params["recipe"]
        note, got = self._find(
            step,
            "reach",
            f"""
if e then
  R.name = e.name
  R.reach = c.can_reach_entity(e)
  local rec = f.recipes[{lua_literal(recipe)}]
  R.known = rec ~= nil
  R.enabled = rec ~= nil and rec.enabled
  local cats = e.prototype.crafting_categories
  R.category_ok = rec ~= nil and cats ~= nil and cats[rec.category] == true
  if R.reach and R.enabled and R.category_ok then
    R.set = pcall(function() e.set_recipe({lua_literal(recipe)}) end)
  end
end
""",
        )
        self._act("set_recipe")
        if "name" not in got:
            return f"nothing at ({step.params['x']}, {step.params['y']}) to configure"
        if not got.get("known"):
            raise BackendError(f"unknown recipe {recipe!r}")
        if not got.get("category_ok"):
            return f"{got['name']} cannot craft {recipe!r}"
        if not got.get("enabled"):
            return f"{recipe!r} is not unlocked yet"
        if not got.get("reach"):
            return f"{got['name']} is out of reach"
        return (
            f"{got['name']} set to {recipe}"
            if got.get("set")
            else f"{got['name']} refused {recipe!r}"
        )

    def do_research(self, step: Step) -> str:
        tech = step.params["tech"]
        got = self.console.query(
            _PRELUDE
            + f"""
local t = f.technologies[{lua_literal(tech)}]
R.known = t ~= nil
if t then
  R.done = t.researched
  R.trigger = t.prototype.research_trigger ~= nil
  R.missing = {{}}
  for name, pre in pairs(t.prerequisites) do
    if not pre.researched then
      table.insert(R.missing, name)
    end
  end
  if not t.researched then
    R.added = f.add_research(t)
  end
end
"""
        )
        self._act("research")
        if not got.get("known"):
            raise BackendError(f"unknown technology {tech!r}")
        if got.get("done"):
            return f"{tech} already researched"
        if got.get("added"):
            return f"queued research {tech}"
        missing = _as_list(got.get("missing"))
        if missing:
            return f"{tech} is missing prerequisites {missing}"
        if got.get("trigger"):
            return f"{tech} is a trigger technology: the game grants it when its condition is met"
        return f"{tech} could not be queued"

    def do_stamp(self, step: Step) -> str:
        """Import a blueprint string and build it as ghosts at the anchor.

        A GUI player cannot import strings before construction robotics (every
        blueprint shortcut is locked, live/STATE.md R4); the API itself would
        not mind, so that rule is applied here to stay a faithful prediction.
        """
        x, y = float(step.params["x"]), float(step.params["y"])
        got = self.console.query(
            _PRELUDE
            + f"""
R.unlocked = f.technologies["construction-robotics"].researched
if R.unlocked then
  local inv = game.create_inventory(1)
  local stack = inv[1]
  R.imported = stack.import_stack({lua_literal(step.params["blueprint"])})
  local ghosts = stack.build_blueprint{{surface = s, force = f, position = {{{x}, {y}}}}}
  R.ghosts = #ghosts
  inv.destroy()
end
"""
        )
        self._act("stamp")
        if not got.get("unlocked"):
            return "blueprint import is locked until construction-robotics"
        return f"stamped {got.get('ghosts', 0)} ghosts at ({x}, {y})"

    def do_launch(self, step: Step) -> str:
        """Ask the rocket silo to launch (it needs its rocket parts and cargo)."""
        note, got = self._find(
            step,
            "reach",
            """
if e and e.name == "rocket-silo" then
  R.name = e.name
  R.parts = e.rocket_parts
  R.launched = e.launch_rocket()
end
""",
            tol=float(step.params.get("tol", 4.5)),
        )
        self._act("launch")
        if "name" not in got:
            return f"no rocket silo at ({step.params['x']}, {step.params['y']})"
        if not got.get("launched"):
            return f"the silo would not launch (rocket parts {got.get('parts')})"
        return "launch requested"

    def do_checkpoint(self, step: Step) -> str:
        """Record the world at a checkpoint: a JSON view, and a save beside it.

        The save is a console-tainted, achievements-off copy under this
        backend's own run directory; it is not part of any save library.
        """
        name = str(step.params["name"])
        view = self.observe()
        where = ""
        if self.checkpoint_dir is not None:
            self.checkpoint_dir.mkdir(parents=True, exist_ok=True)
            (self.checkpoint_dir / f"{name}.json").write_text(
                json.dumps({"achievements": False, **view.as_dict()}, indent=1)
            )
            where = f" ({self.checkpoint_dir / (name + '.json')})"
        return f"checkpoint {name} at tick {view.tick}{where}"


__all__ = ["HeadlessBackend", "lua_literal", "parse_world"]
