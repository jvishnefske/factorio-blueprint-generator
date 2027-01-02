"""Spike (card t_0490c7d9): what do biters actually do to our live runs?

Reads each save on a COPY through the oracle (never the original) and dumps
evolution, pollution reach, nests, enemy units, and the player force's losses.
Usage: python threat_spike.py OUT.json LABEL=SAVE ...
"""

import json
import math
import sys
import tempfile
from pathlib import Path

from live import oracle

LUA = """
local s = game.surfaces["nauvis"]
local data = {tick = game.tick}
pcall(function() data.evolution = game.forces.enemy.get_evolution_factor("nauvis") end)
pcall(function()
  local ms = game.map_settings
  data.settings = {
    pollution_enabled = ms.pollution.enabled,
    expansion_enabled = ms.enemy_expansion.enabled,
    expansion_min_cooldown = ms.enemy_expansion.min_expansion_cooldown,
    expansion_max_cooldown = ms.enemy_expansion.max_expansion_cooldown,
    expansion_max_distance = ms.enemy_expansion.max_expansion_distance,
    evo_time = ms.enemy_evolution.time_factor,
    evo_pollution = ms.enemy_evolution.pollution_factor,
    evo_destroy = ms.enemy_evolution.destroy_factor,
    peaceful = s.peaceful_mode,
  }
end)
local nests = {}
for _, e in pairs(s.find_entities_filtered{force = "enemy", type = {"unit-spawner", "turret"}}) do
  local p = s.get_pollution(e.position)
  table.insert(nests, {name = e.name, x = e.position.x, y = e.position.y, pollution = p})
end
data.nests = nests
local units = {}
for _, e in pairs(s.find_entities_filtered{force = "enemy", type = "unit"}) do
  table.insert(units, {name = e.name, x = e.position.x, y = e.position.y})
end
data.units = units
local built = {}
local damaged = {}
for _, e in pairs(s.find_entities_filtered{force = "player"}) do
  if e.type ~= "character" then
    table.insert(built, {name = e.name, x = e.position.x, y = e.position.y})
    local ok, ratio = pcall(function() return e.get_health_ratio() end)
    if ok and ratio and ratio < 1 then
      table.insert(damaged, {name = e.name, x = e.position.x, y = e.position.y, health = ratio})
    end
  end
end
data.built = built
data.damaged = damaged
local chunks = {}
for c in s.get_chunks() do
  local p = s.get_pollution({c.x * 32 + 16, c.y * 32 + 16})
  if p > 0 then table.insert(chunks, {x = c.x, y = c.y, p = p}) end
end
data.pollution_chunks = chunks
pcall(function() data.total_pollution = s.get_total_pollution() end)
pcall(function()
  local st = game.forces.player.get_kill_count_statistics("nauvis")
  local kills, losses = {}, {}
  for n, c in pairs(st.input_counts) do kills[n] = c end
  for n, c in pairs(st.output_counts) do losses[n] = c end
  data.player_kills = kills
  data.player_losses = losses
end)
pcall(function()
  local st = game.forces.enemy.get_kill_count_statistics("nauvis")
  local kills, losses = {}, {}
  for n, c in pairs(st.input_counts) do kills[n] = c end
  for n, c in pairs(st.output_counts) do losses[n] = c end
  data.enemy_kills = kills
  data.enemy_losses = losses
end)
local chars = {}
for _, e in pairs(s.find_entities_filtered{type = "character"}) do
  table.insert(chars, {x = e.position.x, y = e.position.y, health = e.get_health_ratio()})
end
data.characters = chars
helpers.write_file("threat.json", helpers.table_to_json(data))
"""


def lst(v):
    return v if isinstance(v, list) else []


def summarise(raw: dict) -> dict:
    nests = lst(raw.get("nests"))
    built = lst(raw.get("built"))
    units = lst(raw.get("units"))
    spawners = [n for n in nests if "spawner" in n["name"]]

    def nearest(points, x, y):
        return min((math.hypot(p["x"] - x, p["y"] - y) for p in points), default=None)

    dists = sorted(
        ((nearest(nests, b["x"], b["y"]), b) for b in built if nests), key=lambda t: t[0]
    )
    polluted = [n for n in spawners if n.get("pollution", 0) > 0]
    chunks = lst(raw.get("pollution_chunks"))
    cloud = max((math.hypot(c["x"] * 32 + 16, c["y"] * 32 + 16) for c in chunks), default=0.0)
    unit_near = [u for u in units if built and nearest(built, u["x"], u["y"]) < 32]
    return {
        "tick": raw.get("tick"),
        "game_hours": round((raw.get("tick") or 0) / 216000, 2),
        "evolution": raw.get("evolution"),
        "settings": raw.get("settings"),
        "nests": len(nests),
        "spawners": len(spawners),
        "built": len(built),
        "min_nest_to_built": round(dists[0][0], 1) if dists else None,
        "closest_built": dists[0][1] if dists else None,
        "built_within_48": sum(1 for d, _ in dists if d < 48),
        "built_within_64": sum(1 for d, _ in dists if d < 64),
        "built_within_96": sum(1 for d, _ in dists if d < 96),
        "polluted_chunks": len(chunks),
        "total_pollution": raw.get("total_pollution"),
        "cloud_reach_from_origin": round(cloud, 0),
        "spawners_in_pollution": len(polluted),
        "max_spawner_pollution": max((n["pollution"] for n in polluted), default=0),
        "enemy_units": len(units),
        "enemy_units_within_32_of_built": len(unit_near),
        "damaged": lst(raw.get("damaged")),
        "player_losses": raw.get("player_losses") or {},
        "player_kills": raw.get("player_kills") or {},
        "enemy_kills": raw.get("enemy_kills") or {},
        "enemy_losses": raw.get("enemy_losses") or {},
        "characters": lst(raw.get("characters")),
    }


def main(argv):
    out = Path(argv[1])
    results = json.loads(out.read_text()) if out.exists() else {}
    for arg in argv[2:]:
        label, save = arg.split("=", 1)
        if label in results:
            continue
        with tempfile.TemporaryDirectory(prefix="threat-") as tmp:
            try:
                raw = oracle._run_dump(
                    Path(save), Path(tmp), oracle.collapse_command(LUA), "threat.json"
                )
            except Exception as exc:
                print(label, "FAILED", repr(exc), flush=True)
                continue
        (out.parent / f"raw-{label}.json").write_text(json.dumps(raw))
        results[label] = {"save": save, **summarise(raw)}
        out.write_text(json.dumps(results, indent=1))
        brief = {k: v for k, v in results[label].items() if k not in ("settings", "closest_built")}
        print(label, json.dumps(brief), flush=True)


if __name__ == "__main__":
    main(sys.argv)
