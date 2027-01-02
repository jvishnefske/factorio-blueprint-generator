"""Spike (card t_0490c7d9): once the M5/M6 plant runs, how long until biters come,
and how many gun turrets hold them?

On a COPY of a live autosave (oracle server, console: tainted by design) the
plan's polluting machines are emulated: every game second each planned machine
site emits its prototype's pollution (as if all ran at full duty, the worst
case). Nothing else changes: terrain and trees absorb as in the real game,
spawners turn what reaches them into attack groups.

With TURRETS > 0, every 32-tile cell that holds an emission site or a building
gets that many gun turrets with 100 firearm magazines each (script-placed: this
sizes a defence, it does not test the bot building one).

Usage: python pollution_spike.py SAVE MISSION.json OUT.json MAX_WALL_S SCALE TURRETS STOP_AT_LOST
"""

import json
import sys
import tempfile
import time
from pathlib import Path

from live import oracle

PER_MIN = {
    "boiler": 30,
    "burner-mining-drill": 12,
    "electric-mining-drill": 10,
    "stone-furnace": 2,
    "steel-furnace": 4,
    "assembling-machine-1": 4,
    "assembling-machine-2": 3,
    "chemical-plant": 4,
    "oil-refinery": 6,
    "pumpjack": 10,
}

SETUP = """
local sites = __SITES__
local s = game.surfaces["nauvis"]
if not storage.spike_done then
  storage.spike_done = true
  storage.spike_t0 = game.tick
  storage.spike_turrets = 0
  local per_cell = __TURRETS__
  if per_cell > 0 then
    local cells = {}
    for _, p in pairs(sites) do
      local cx, cy = math.floor(p[1] / 32), math.floor(p[2] / 32)
      cells[cx .. ":" .. cy] = {cx, cy}
    end
    for _, e in pairs(s.find_entities_filtered{force = "player"}) do
      if e.type ~= "character" then
        local cx, cy = math.floor(e.position.x / 32), math.floor(e.position.y / 32)
        cells[cx .. ":" .. cy] = {cx, cy}
      end
    end
    for _, c in pairs(cells) do
      for i = 1, per_cell do
        local want = {c[1] * 32 + 16, c[2] * 32 + 16}
        local pos = s.find_non_colliding_position("gun-turret", want, 14, 1)
        if pos then
          local t = s.create_entity{name = "gun-turret", position = pos, force = "player"}
          if t then
            t.insert{name = "firearm-magazine", count = 100}
            storage.spike_turrets = storage.spike_turrets + 1
          end
        end
      end
    end
  end
end
script.on_nth_tick(60, function()
  local surface = game.surfaces["nauvis"]
  for _, p in pairs(sites) do surface.pollute({p[1], p[2]}, p[3]) end
end)
game.speed = 500
local setup = {tick = storage.spike_t0, sites = #sites, turrets = storage.spike_turrets}
helpers.write_file("setup.json", helpers.table_to_json(setup))
"""

DUMP = """
local s = game.surfaces["nauvis"]
local polluted, maxp = 0, 0
for _, e in pairs(s.find_entities_filtered{force = "enemy", type = "unit-spawner"}) do
  local p = s.get_pollution(e.position)
  if p > 0 then polluted = polluted + 1 end
  if p > maxp then maxp = p end
end
local built = 0
local damaged = 0
for _, e in pairs(s.find_entities_filtered{force = "player"}) do
  if e.name ~= "gun-turret" and e.type ~= "character" then
    built = built + 1
    local ok, r = pcall(function() return e.get_health_ratio() end)
    if ok and r and r < 1 then damaged = damaged + 1 end
  end
end
local losses, total, turrets_lost = {}, 0, 0
pcall(function()
  for k, v in pairs(game.forces.player.get_kill_count_statistics("nauvis").output_counts) do
    losses[k] = v
    if k == "gun-turret" then turrets_lost = v else total = total + v end
  end
end)
local turrets, ammo = 0, 0
for _, t in pairs(s.find_entities_filtered{name = "gun-turret", force = "player"}) do
  turrets = turrets + 1
  ammo = ammo + t.get_item_count("firearm-magazine")
end
local kills = {}
pcall(function()
  local st = game.forces.player.get_kill_count_statistics("nauvis")
  for k, v in pairs(st.input_counts) do kills[k] = v end
end)
local chunks = 0
for c in s.get_chunks() do
  if s.get_pollution({c.x * 32 + 16, c.y * 32 + 16}) > 0 then chunks = chunks + 1 end
end
helpers.write_file("dump-__K__.json", helpers.table_to_json({
  tick = game.tick, spawners_polluted = polluted, max_spawner_pollution = maxp,
  built = built, damaged = damaged, losses = losses, lost = total,
  turrets = turrets, turrets_lost = turrets_lost, ammo = ammo, kills = kills,
  polluted_chunks = chunks, total_pollution = s.get_total_pollution(),
  evolution = game.forces.enemy.get_evolution_factor("nauvis")}))
"""


def send(proc, lua):
    proc.stdin.write(oracle.collapse_command(lua).encode())
    proc.stdin.flush()


def wait_file(path, proc, timeout=180):
    end = time.monotonic() + timeout
    while time.monotonic() < end:
        if path.exists():
            time.sleep(0.5)
            return json.loads(path.read_text())
        if proc.poll() is not None:
            raise RuntimeError("server died")
        time.sleep(0.3)
    raise TimeoutError(path)


def main(argv):
    save, mission, out, max_wall = Path(argv[1]), Path(argv[2]), Path(argv[3]), float(argv[4])
    scale, turrets, stop_at = float(argv[5]), int(argv[6]), int(argv[7])
    sites, per_min = [], 0.0
    for step in json.loads(mission.read_text())["steps"]:
        rate = PER_MIN.get(step["params"].get("entity")) if step["kind"] == "place" else None
        if rate:
            sites.append((step["params"]["x"], step["params"]["y"], rate * scale / 60.0))
            per_min += rate * scale
    lua_sites = "{" + ",".join(f"{{{x},{y},{r:.5f}}}" for x, y, r in sites) + "}"
    rows = []
    with tempfile.TemporaryDirectory(prefix="pollute-") as tmp:
        work = Path(tmp)
        (work / "saves").mkdir()
        copy = work / "saves" / "copy.zip"
        copy.write_bytes(save.read_bytes())
        proc, log = oracle.start_server(copy, work, die_with_parent=True)
        try:
            oracle.wait_in_game(proc, log)
            setup_lua = SETUP.replace("__SITES__", lua_sites).replace("__TURRETS__", str(turrets))
            send(proc, setup_lua)
            time.sleep(0.5)
            send(proc, setup_lua)
            so = work / "script-output"
            time.sleep(2.0)
            setup = wait_file(so / "setup.json", proc)
            t0 = setup["tick"]
            print("setup", json.dumps(setup), flush=True)
            wall0, k = time.monotonic(), 0
            while time.monotonic() - wall0 < max_wall:
                time.sleep(30)
                k += 1
                send(proc, DUMP.replace("__K__", str(k)))
                row = wait_file(so / f"dump-{k}.json", proc)
                row["game_min"] = round((row["tick"] - t0) / 3600, 1)
                rows.append(row)
                out.write_text(
                    json.dumps(
                        {"sites": len(sites), "per_min": per_min, "setup": setup, "rows": rows}
                    )
                )
                print(json.dumps(row), flush=True)
                if row["lost"] >= stop_at:
                    break
        finally:
            oracle.stop_server(proc)


if __name__ == "__main__":
    main(sys.argv)
