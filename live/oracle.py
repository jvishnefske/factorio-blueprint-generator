"""Map oracle: extract complete map knowledge from a COPY of a save file.

The bot plays its real save with achievements enabled, so that save must never
see a console command. This module copies the save into an isolated write-dir,
boots a headless server on THE COPY, injects one `/c` Lua command over the
server's stdin (tainting only the copy), and reads back a JSON dump written by
`helpers.write_file`. The pristine original is never opened for writing.

Quirks learned empirically (Factorio 2.0.77 headless):
  - The server accepts console input on stdin. A `/c` line must be a single
    line; multi-line Lua is collapsed to one line (no `--` comments allowed).
  - The FIRST `/c` from the server console is refused with
    "Using Lua console commands will disable achievements. Please repeat the
    command to proceed." — the identical command must be sent a second time.
  - Command usage is logged to the server's *stdout* (which we capture to
    server-stdout.log), NOT to factorio-current.log. Signature lines:
        [WARNING] Player <server> tried using the command "..."
        [WARNING] Using Lua console commands will disable achievements. ...
        [COMMAND] <server> (command): ...
  - Readiness: wait for the state change line "to(InGame)" in captured stdout
    before writing to stdin.
  - On SIGTERM the server saves the map back over the loaded save — harmless
    here because it only ever loads the copy.
"""

from __future__ import annotations

import functools
import json
import os
import shutil
import signal
import subprocess
import time
from pathlib import Path

FACTORIO_BIN = Path(
    "/nix/store/abpw0vjyakaln493j027lqhjp5r3scwq-factorio-space-age-2.0.77/bin/factorio"
)
FACTORIO_DATA = FACTORIO_BIN.parent.parent / "share" / "factorio" / "data"
PORT = 34997

ALLOWED_MODS = {"base", "space-age", "quality", "elevated-rails"}

# Markers in any captured log that prove a console command ran. Deliberately
# specific — bare "command" would false-positive on ordinary settings echoes.
COMMAND_MARKERS = (
    "[COMMAND]",
    "tried using the command",
    "Using Lua console commands will disable achievements",
)


# The player's own buildings, one dict per entity. Shared by the map dump below
# and by live/headless_backend.py's observe(); it expects `s` (the surface) and
# `area` (or nil: the whole surface) to be in scope and leaves the list in
# `built`. `fuel` and `contents` (every inventory but the fuel and burnt-result
# ones, merged; an inventory index means different things on different entities,
# so those two are skipped only on entities that actually have a fuel /
# burnt-result inventory) are the extension the headless backend needed for
# entity_contains / fuel read-backs; dump_map's consumers ignore keys they do not
# know, so the map dump just carries them too.
_BUILT_LUA = """
local status_names = {}
for k, v in pairs(defines.entity_status) do status_names[v] = k end
local built = {}
local built_filter = {force = "player"}
if area then built_filter.area = area end
for _, e in pairs(s.find_entities_filtered(built_filter)) do
  if e.type ~= "character" and e.type ~= "entity-ghost" then
    local entry = {name = e.name, type = e.type, x = e.position.x, y = e.position.y,
      direction = e.direction, status = e.status, status_name = status_names[e.status]}
    if e.type == "furnace" or e.type == "assembling-machine" then
      local rec = e.get_recipe()
      entry.recipe = rec and rec.name or nil
      local out = e.get_output_inventory()
      if out then
        entry.output = {}
        for _, item in pairs(out.get_contents()) do
          entry.output[item.name] = (entry.output[item.name] or 0) + item.count
        end
      end
      local src = e.get_inventory(defines.inventory.furnace_source)
      if src then
        entry.input = {}
        for _, item in pairs(src.get_contents()) do
          entry.input[item.name] = (entry.input[item.name] or 0) + item.count
        end
      end
      entry.crafting_progress = e.crafting_progress
    end
    local fuel_inv = e.get_fuel_inventory()
    local burnt_inv = e.get_burnt_result_inventory()
    if fuel_inv then
      entry.fuel = {}
      for _, item in pairs(fuel_inv.get_contents()) do
        entry.fuel[item.name] = (entry.fuel[item.name] or 0) + item.count
      end
    end
    entry.contents = {}
    for i = 1, e.get_max_inventory_index() do
      local inv = e.get_inventory(i)
      local is_fuel = fuel_inv ~= nil and i == defines.inventory.fuel
      local is_burnt = burnt_inv ~= nil and i == defines.inventory.burnt_result
      if inv and not is_fuel and not is_burnt then
        for _, item in pairs(inv.get_contents()) do
          entry.contents[item.name] = (entry.contents[item.name] or 0) + item.count
        end
      end
    end
    table.insert(built, entry)
  end
end
"""

# One statement per line; collapsed to a single `/c` line before sending, so
# no `--` comments and no line-sensitive syntax.
_DUMP_LUA = """
local s = game.surfaces["nauvis"]
local f = game.forces.player
local r = __RADIUS__
local p = game.players[1]
local pos
local inv = {}
local has_character = false
if p and p.valid and p.character then
  has_character = true
  pos = {x = p.position.x, y = p.position.y}
else
  local sp = f.get_spawn_position(s)
  pos = {x = sp.x, y = sp.y}
end
if p and p.valid then
  local main = p.get_main_inventory()
  if main then
    for _, item in pairs(main.get_contents()) do
      inv[item.name] = (inv[item.name] or 0) + item.count
    end
  end
end
local researched = {}
for name, tech in pairs(f.technologies) do
  if tech.researched then table.insert(researched, name) end
end
local area = {{pos.x - r, pos.y - r}, {pos.x + r, pos.y + r}}
local resources = {}
for _, e in pairs(s.find_entities_filtered{area = area, type = "resource"}) do
  table.insert(resources, {name = e.name, x = e.position.x, y = e.position.y, amount = e.amount})
end
local trees = {}
for _, e in pairs(s.find_entities_filtered{area = area, type = "tree"}) do
  local dx = e.position.x - pos.x
  local dy = e.position.y - pos.y
  table.insert(trees, {x = e.position.x, y = e.position.y, d = dx * dx + dy * dy, e = e})
end
table.sort(trees, function(a, b) return a.d < b.d end)
local trees_out = {}
for i = 1, math.min(__TREES_CAP__, #trees) do
  local box = trees[i].e.bounding_box
  trees_out[i] = {x = trees[i].x, y = trees[i].y,
    x0 = box.left_top.x, y0 = box.left_top.y,
    x1 = box.right_bottom.x, y1 = box.right_bottom.y}
end
local rocks = {}
for _, e in pairs(s.find_entities_filtered{area = area, type = "simple-entity"}) do
  if #rocks < __ROCKS_CAP__ and (string.find(e.name, "rock") or string.find(e.name, "stump")) then
    local box = e.bounding_box
    table.insert(rocks, {name = e.name, x = e.position.x, y = e.position.y,
      x0 = box.left_top.x, y0 = box.left_top.y,
      x1 = box.right_bottom.x, y1 = box.right_bottom.y})
  end
end
local wtiles = s.find_tiles_filtered{area = area, collision_mask = "water_tile"}
local step = math.max(1, math.ceil(#wtiles / __WATER_CAP__))
local water = {}
for i = 1, #wtiles, step do
  local t = wtiles[i]
  table.insert(water, {x = t.position.x, y = t.position.y})
end
local crash = {}
for _, e in pairs(s.find_entities_filtered{area = area}) do
  if string.sub(e.name, 1, 10) == "crash-site" then
    local box = e.bounding_box
    table.insert(crash, {name = e.name, x = e.position.x, y = e.position.y,
      x0 = box.left_top.x, y0 = box.left_top.y,
      x1 = box.right_bottom.x, y1 = box.right_bottom.y})
  end
end
local cliffs = {}
for _, e in pairs(s.find_entities_filtered{area = area, type = "cliff"}) do
  local box = e.bounding_box
  table.insert(cliffs, {x = e.position.x, y = e.position.y,
    x0 = box.left_top.x, y0 = box.left_top.y,
    x1 = box.right_bottom.x, y1 = box.right_bottom.y})
end
local nests = {}
for _, e in pairs(s.find_entities_filtered{area = area, force = "enemy"}) do
  if e.type == "unit-spawner" or e.type == "turret" then
    table.insert(nests, {name = e.name, x = e.position.x, y = e.position.y})
  end
end
local chars = {}
for _, e in pairs(s.find_entities_filtered{area = area, type = "character"}) do
  local cinv = {}
  local main = e.get_main_inventory()
  if main then
    for _, item in pairs(main.get_contents()) do
      table.insert(cinv, {name = item.name, count = item.count, quality = item.quality})
    end
  end
  table.insert(chars, {x = e.position.x, y = e.position.y, inventory = cinv})
end
__BUILT__
local ghosts = {}
for _, e in pairs(s.find_entities_filtered{area = area, type = "entity-ghost"}) do
  table.insert(ghosts, {name = e.ghost_name, type = e.ghost_type,
    x = e.position.x, y = e.position.y, direction = e.direction})
end
local data = {
  player = {position = pos, inventory = inv, researched = researched,
    has_character = has_character},
  characters = chars,
  built = built,
  ghosts = ghosts,
  resources = resources,
  trees = trees_out,
  rocks = rocks,
  water = water,
  water_total = #wtiles,
  crash_site = crash,
  cliffs = cliffs,
  nests = nests,
  ticks = game.tick,
}
helpers.write_file("oracle.json", helpers.table_to_json(data))
"""


def _dump_command(
    radius: int, trees_cap: int = 500, rocks_cap: int = 200, water_cap: int = 2000
) -> str:
    lua = (
        _DUMP_LUA.replace("__BUILT__", _BUILT_LUA)
        .replace("__RADIUS__", str(int(radius)))
        .replace("__TREES_CAP__", str(int(trees_cap)))
        .replace("__ROCKS_CAP__", str(int(rocks_cap)))
        .replace("__WATER_CAP__", str(int(water_cap)))
    )
    return collapse_command(lua)


def collapse_command(lua: str) -> str:
    """One `/c` console line from multi-line Lua (no `--` comments allowed in it)."""
    return "/c " + " ".join(line.strip() for line in lua.strip().splitlines()) + "\n"


def _server_settings() -> dict:
    return {
        "name": "oracle",
        "description": "factorio-bot map oracle",
        "visibility": {"public": False, "lan": False},
        "max_players": 1,
        "auto_pause": False,
        "require_user_verification": False,
        "autosave_interval": 0,
        "autosave_slots": 1,
        "non_blocking_saving": False,
    }


def _as_list(value: object) -> list:
    """table_to_json emits {} for empty Lua tables; normalize to []."""
    return value if isinstance(value, list) else []


def _die_with_parent(parent: int) -> None:
    """preexec_fn: the kernel SIGKILLs this child when its parent dies (PR_SET_PDEATHSIG).

    If the parent died between the fork and the prctl, the signal will never
    come (the child was already reparented), so the child exits at once.
    """
    import ctypes

    ctypes.CDLL(None, use_errno=True).prctl(1, signal.SIGKILL, 0, 0, 0)
    if os.getppid() != parent:
        os._exit(1)


def start_server(
    save_copy: Path,
    workdir: Path,
    port: int = PORT,
    settings: dict | None = None,
    die_with_parent: bool = False,
) -> tuple[subprocess.Popen, Path]:
    """Boot a headless server on `save_copy` with `workdir` as its write-dir.

    Returns (process, captured-stdout path). Nothing is waited for here: call
    :func:`wait_in_game` before writing to the process's stdin. The caller owns
    the process and must hand it to :func:`stop_server`. `die_with_parent`: the
    server is killed by the kernel if the calling process dies (even by kill -9),
    so a crashed worker never leaves a game behind.
    """
    workdir = Path(workdir).resolve()
    (workdir / "config.ini").write_text(
        f"[path]\nread-data={FACTORIO_DATA}\nwrite-data={workdir}\n"
    )
    (workdir / "server-settings.json").write_text(
        json.dumps(settings or _server_settings(), indent=2)
    )
    stdout_log = workdir / "server-stdout.log"
    cmd = [
        str(FACTORIO_BIN),
        "-c",
        str(workdir / "config.ini"),
        "--start-server",
        str(Path(save_copy).resolve()),
        "--server-settings",
        str(workdir / "server-settings.json"),
        "--port",
        str(port),
        "--bind",
        "127.0.0.1",
    ]
    with stdout_log.open("wb") as log:
        proc = subprocess.Popen(
            cmd,
            stdin=subprocess.PIPE,
            stdout=log,
            stderr=subprocess.STDOUT,
            preexec_fn=functools.partial(_die_with_parent, os.getpid())
            if die_with_parent
            else None,
        )
    return proc, stdout_log


def wait_in_game(proc: subprocess.Popen, stdout_log: Path, timeout: float = 120.0) -> None:
    """Block until the server reports `to(InGame)`: stdin is safe to use after."""
    _wait_for_log(stdout_log, "to(InGame)", proc, timeout=timeout)


def stop_server(proc: subprocess.Popen) -> None:
    """SIGTERM (the server saves the map back over its own copy), then reap it."""
    if proc.poll() is None:
        proc.send_signal(signal.SIGTERM)
        try:
            proc.wait(timeout=15)
        except subprocess.TimeoutExpired:
            proc.kill()
            proc.wait(timeout=15)


def _run_server_command(save_path: Path, workdir: Path, command: str, result_path: Path) -> None:
    """Boot a headless server on a COPY of the save, inject one /c command
    (twice: the first is refused with an achievements warning) and wait for
    `result_path` to appear. The original save is never modified."""
    save_path = Path(save_path).resolve()
    workdir = Path(workdir).resolve()
    (workdir / "saves").mkdir(parents=True, exist_ok=True)
    save_copy = workdir / "saves" / "oracle-copy.zip"
    shutil.copyfile(save_path, save_copy)
    result_path.unlink(missing_ok=True)

    proc, stdout_log = start_server(save_copy, workdir)
    try:
        wait_in_game(proc, stdout_log)
        assert proc.stdin is not None
        # First send trips the achievements warning; the repeat executes.
        proc.stdin.write(command.encode())
        proc.stdin.flush()
        time.sleep(0.5)
        proc.stdin.write(command.encode())
        proc.stdin.flush()
        _wait_for_file(result_path, proc, stdout_log, timeout=120.0)
    finally:
        stop_server(proc)


def _run_dump(save_path: Path, workdir: Path, command: str, result_name: str) -> dict:
    """`_run_server_command` for a dump: returns the parsed JSON the command
    wrote with helpers.write_file."""
    result_path = Path(workdir).resolve() / "script-output" / result_name
    _run_server_command(save_path, workdir, command, result_path)
    return json.loads(result_path.read_text())


def unlock_techs(save_path: Path, workdir: Path, techs: list[str]) -> Path:
    """FIXTURE BUILDER: a COPY of `save_path` with `techs` already researched.

    Only for lab experiments that need a mid-game unlock (R4 needs
    `construction-robotics`, which gates every blueprint shortcut). The copy
    is console-tainted by construction — achievements are disabled on it — so
    it must never be used for a real bot run, only to measure a GUI path.
    """
    lua = (
        "local f = game.forces.player "
        + " ".join(f'f.technologies["{t}"].researched = true' for t in techs)
        + ' game.server_save("unlocked")'
    )
    out = Path(workdir).resolve() / "saves" / "unlocked.zip"
    _run_server_command(save_path, workdir, "/c " + lua + "\n", out)
    return out


def dump_map(
    save_path: Path,
    workdir: Path,
    radius: int = 200,
    trees_cap: int = 500,
    rocks_cap: int = 200,
    water_cap: int = 2000,
) -> dict:
    """Extract map knowledge from a COPY of ``save_path``.

    Copies the save into ``workdir`` (an isolated Factorio write-dir created
    here), launches a headless server on the copy, injects the dump command
    via stdin (twice: the first is refused with an achievements warning), and
    returns the parsed oracle dict. The original save is never modified.
    """
    command = _dump_command(radius, trees_cap, rocks_cap, water_cap)
    raw = _run_dump(save_path, workdir, command, "oracle.json")
    player = raw.get("player", {})
    return {
        "player": {
            "position": player.get("position", {"x": 0, "y": 0}),
            "inventory": player.get("inventory") or {},
            "researched": _as_list(player.get("researched")),
            "has_character": bool(player.get("has_character")),
        },
        "resources": _as_list(raw.get("resources")),
        "trees": _as_list(raw.get("trees")),
        "rocks": _as_list(raw.get("rocks")),
        "water": _as_list(raw.get("water")),
        "water_total": int(raw.get("water_total", 0)),
        "characters": [
            {**c, "inventory": _as_list(c.get("inventory"))}
            for c in _as_list(raw.get("characters"))
        ],
        "crash_site": _as_list(raw.get("crash_site")),
        "cliffs": _as_list(raw.get("cliffs")),
        "nests": _as_list(raw.get("nests")),
        "built": [
            {**e, "output": dict(e.get("output") or {}), "input": dict(e.get("input") or {})}
            for e in _as_list(raw.get("built"))
        ],
        # Blueprint ghosts (R4): name is the ghost_name, i.e. what will be built.
        "ghosts": _as_list(raw.get("ghosts")),
        "ticks": int(raw.get("ticks", 0)),
    }


# Run-progress facts that memory does not give us (live/STATE.md): the force's
# technology set, what the labs are on, cumulative production, and the launch
# count. One statement per line, no comments (collapsed to a single /c line).
# The statistics and "finished" reads are wrapped in pcall so an API change
# costs those fields, not the whole dump.
_PROGRESS_FIELDS_LUA = """
local f = game.forces.player
local researched = {}
for name, tech in pairs(f.technologies) do
  if tech.researched then table.insert(researched, name) end
end
local cur = f.current_research
local production = {}
pcall(function()
  local stats = f.get_item_production_statistics("nauvis")
  for name, count in pairs(stats.input_counts) do production[name] = count end
end)
local queue = {}
pcall(function()
  for _, t in pairs(f.research_queue) do
    table.insert(queue, type(t) == "string" and t or t.name)
  end
end)
local finished = false
pcall(function() finished = game.finished or game.finished_but_continuing end)
local data = {
  researched = researched,
  current = cur and cur.name or nil,
  queue = queue,
  progress = f.research_progress,
  production = production,
  rockets_launched = f.rockets_launched,
  finished = finished,
  ticks = game.tick,
}
"""

# Every enemy spawner and worm on the charted surface. Enemies expand: a nest
# the first map dump never saw stood beside the plan's coal patch seven game
# hours later (run-20270101-103430, m5-0718), so a run reads them again from
# each autosave. Not part of _PROGRESS_FIELDS_LUA: the headless backend runs
# that on every observe, and this is a whole-surface search.
_NESTS_LUA = """
local nests = {}
pcall(function()
  local found = game.surfaces["nauvis"].find_entities_filtered{
    force = "enemy", type = {"unit-spawner", "turret"}}
  for _, e in pairs(found) do
    table.insert(nests, {name = e.name, x = e.position.x, y = e.position.y})
  end
end)
data.nests = nests
"""

_PROGRESS_LUA = (
    _PROGRESS_FIELDS_LUA
    + _NESTS_LUA
    + 'helpers.write_file("progress.json", helpers.table_to_json(data))\n'
)


def _progress_command() -> str:
    return collapse_command(_PROGRESS_LUA)


def normalize_progress(raw: dict) -> dict:
    """The progress dump with empty Lua tables and missing fields made regular."""
    production = raw.get("production")
    return {
        "researched": sorted(str(t) for t in _as_list(raw.get("researched"))),
        "current": raw.get("current") or None,
        "queue": [str(t) for t in _as_list(raw.get("queue"))],
        "progress": float(raw.get("progress") or 0.0),
        "production": (
            {str(k): float(v) for k, v in production.items()}
            if isinstance(production, dict)
            else {}
        ),
        "rockets_launched": int(raw.get("rockets_launched") or 0),
        "finished": bool(raw.get("finished")),
        "ticks": int(raw.get("ticks") or 0),
        "nests": [
            {"name": str(n.get("name", "")), "x": float(n["x"]), "y": float(n["y"])}
            for n in _as_list(raw.get("nests"))
        ],
    }


def dump_progress(save_path: Path, workdir: Path) -> dict:
    """Research, production and launch count from a COPY of ``save_path``.

    This is how a run's finish line is *observed*: the launch count comes out
    of the game's own force statistics in an autosave, never from the bot's
    belief that it pressed the button. Same save-copy mechanism as
    :func:`dump_map`, and much lighter (no entity or tile scans).
    """
    return normalize_progress(_run_dump(save_path, workdir, _progress_command(), "progress.json"))


_TILES_LUA = """
local s = game.surfaces["nauvis"]
local x0 = __X0__
local y0 = __Y0__
local w = __W__
local h = __H__
local names = {}
local index = {}
local grid = {}
for yy = 0, h - 1 do
  local row = {}
  for xx = 0, w - 1 do
    local n = s.get_tile(x0 + xx, y0 + yy).name
    local i = index[n]
    if not i then
      table.insert(names, n)
      i = #names
      index[n] = i
    end
    row[xx + 1] = i
  end
  grid[yy + 1] = row
end
helpers.write_file("tiles.json", helpers.table_to_json({x0 = x0, y0 = y0, w = w, h = h, names = names, grid = grid}))
"""  # noqa: E501


def dump_tiles(save_path: Path, workdir: Path, x0: int, y0: int, w: int, h: int) -> dict:
    """Ground-truth tile NAMES for the rectangle [x0, x0+w) x [y0, y0+h).

    Same save-copy headless mechanism as dump_map. Returns {"x0", "y0", "w",
    "h", "names": [..], "grid": [[1-based name index per tile]]}. Reading a
    tile generates its chunk server-side, so any rectangle works.
    """
    lua = (
        _TILES_LUA.replace("__X0__", str(int(x0)))
        .replace("__Y0__", str(int(y0)))
        .replace("__W__", str(int(w)))
        .replace("__H__", str(int(h)))
    )
    raw = _run_dump(save_path, workdir, collapse_command(lua), "tiles.json")
    return {
        "x0": int(raw["x0"]),
        "y0": int(raw["y0"]),
        "w": int(raw["w"]),
        "h": int(raw["h"]),
        "names": _as_list(raw.get("names")),
        "grid": _as_list(raw.get("grid")),
    }


def _wait_for_log(log_path: Path, needle: str, proc: subprocess.Popen, timeout: float) -> None:
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        if log_path.exists() and needle in log_path.read_text(errors="replace"):
            return
        if proc.poll() is not None:
            raise RuntimeError(f"factorio exited early (code {proc.returncode}); see {log_path}")
        time.sleep(0.3)
    raise TimeoutError(f"'{needle}' never appeared in {log_path} within {timeout}s")


def _wait_for_file(path: Path, proc: subprocess.Popen, log_path: Path, timeout: float) -> None:
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        if path.exists():
            time.sleep(0.5)  # let the write finish
            return
        if proc.poll() is not None:
            raise RuntimeError(f"factorio exited early (code {proc.returncode}); see {log_path}")
        time.sleep(0.3)
    raise TimeoutError(f"no {path.name} after {timeout}s; see {log_path}")


def assert_pristine(workdir: Path) -> None:
    """Raise if the bot's real workdir shows any console-command taint.

    Scans every ``*.log`` at the top of ``workdir`` (factorio-current.log,
    plus any captured stdout like game.log / server-stdout.log — command
    usage is echoed to stdout, not to factorio-current.log) for command
    markers, and verifies mods/mod-list.json enables nothing beyond
    base/space-age/quality/elevated-rails.
    """
    workdir = Path(workdir).resolve()
    logs = sorted(workdir.glob("*.log"))
    for log_path in logs:
        text = log_path.read_text(errors="replace")
        for lineno, line in enumerate(text.splitlines(), start=1):
            for marker in COMMAND_MARKERS:
                if marker in line:
                    raise RuntimeError(
                        f"console command detected in {log_path}:{lineno}: {line.strip()[:200]}"
                    )

    mod_list = workdir / "mods" / "mod-list.json"
    if mod_list.exists():
        mods = json.loads(mod_list.read_text()).get("mods", [])
        enabled = {m["name"] for m in mods if m.get("enabled")}
        extra = enabled - ALLOWED_MODS
        if extra:
            raise RuntimeError(f"unexpected mods enabled in {mod_list}: {sorted(extra)}")
