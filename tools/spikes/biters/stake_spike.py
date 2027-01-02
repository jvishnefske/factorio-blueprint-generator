"""Spike (card t_0490c7d9): does a cheap player building keep enemy expansion away?

On a COPY of a live autosave (oracle server, console: tainted by design), the
expansion cooldown is shortened, the game sped up, and every 6th chunk in both
axes gets `n` wooden chests ("stakes"). After `ticks` game ticks the new nests
are dumped with their chunk distance to the nearest stake chunk. The control
arm places nothing; its nests are measured against the same (virtual) grid.

Usage: python stake_spike.py SAVE OUT.json ARM_NAME N_CHESTS TICKS
"""

import json
import sys
import tempfile
import time
from pathlib import Path

from live import oracle

SETUP = """
local s = game.surfaces["nauvis"]
local ms = game.map_settings.enemy_expansion
ms.min_expansion_cooldown = 1800
ms.max_expansion_cooldown = 1800
local n = __N__
local stakes = {}
local placed = 0
for c in s.get_chunks() do
  if c.x % 6 == 0 and c.y % 6 == 0 then
    table.insert(stakes, {x = c.x, y = c.y})
    for i = 1, n do
      local want = {c.x * 32 + 16 + (i - 1) % 4 * 2, c.y * 32 + 16 + math.floor((i - 1) / 4) * 2}
      local pos = s.find_non_colliding_position("wooden-chest", want, 12, 1)
      if pos and s.create_entity{name = "wooden-chest", position = pos, force = "player"} then
        placed = placed + 1
      end
    end
  end
end
local nests = {}
for _, e in pairs(s.find_entities_filtered{force = "enemy", type = {"unit-spawner", "turret"}}) do
  table.insert(nests, {name = e.name, x = e.position.x, y = e.position.y})
end
storage.spike_tick0 = game.tick
game.speed = 500
local setup = {tick = game.tick, stakes = stakes, placed = placed, nests = nests}
helpers.write_file("setup.json", helpers.table_to_json(setup))
"""

DUMP = """
local s = game.surfaces["nauvis"]
local nests = {}
for _, e in pairs(s.find_entities_filtered{force = "enemy", type = {"unit-spawner", "turret"}}) do
  table.insert(nests, {name = e.name, x = e.position.x, y = e.position.y})
end
local chests = s.count_entities_filtered{name = "wooden-chest", force = "player"}
local losses = {}
pcall(function()
  local st = game.forces.player.get_kill_count_statistics("nauvis")
  for k, v in pairs(st.output_counts) do losses[k] = v end
end)
local dump = {tick = game.tick, nests = nests, chests = chests, losses = losses}
helpers.write_file("dump-__K__.json", helpers.table_to_json(dump))
"""


def send(proc, lua):
    cmd = oracle.collapse_command(lua).encode()
    proc.stdin.write(cmd)
    proc.stdin.flush()


def wait_file(path, proc, timeout=120):
    end = time.monotonic() + timeout
    while time.monotonic() < end:
        if path.exists():
            time.sleep(0.5)
            return json.loads(path.read_text())
        if proc.poll() is not None:
            raise RuntimeError("server died")
        time.sleep(0.3)
    raise TimeoutError(path)


def key(n):
    return (round(n["x"], 1), round(n["y"], 1))


def main(argv):
    save, out, arm, n, ticks = Path(argv[1]), Path(argv[2]), argv[3], int(argv[4]), int(argv[5])
    results = json.loads(out.read_text()) if out.exists() else {}
    with tempfile.TemporaryDirectory(prefix="stake-") as tmp:
        work = Path(tmp)
        (work / "saves").mkdir()
        copy = work / "saves" / "copy.zip"
        copy.write_bytes(save.read_bytes())
        proc, log = oracle.start_server(copy, work, die_with_parent=True)
        try:
            oracle.wait_in_game(proc, log)
            setup_lua = SETUP.replace("__N__", str(n))
            send(proc, setup_lua)
            time.sleep(0.5)
            send(proc, setup_lua)
            so = work / "script-output"
            setup = wait_file(so / "setup.json", proc)
            t0, wall0, k, last = setup["tick"], time.monotonic(), 0, None
            while True:
                time.sleep(20)
                k += 1
                send(proc, DUMP.replace("__K__", str(k)))
                last = wait_file(so / f"dump-{k}.json", proc)
                done = last["tick"] - t0
                print(
                    arm,
                    "ticks",
                    done,
                    "ups",
                    round(done / (time.monotonic() - wall0)),
                    "nests",
                    len(last["nests"]),
                    flush=True,
                )
                if done >= ticks or time.monotonic() - wall0 > 420:
                    break
        finally:
            oracle.stop_server(proc)
    lst = lambda v: v if isinstance(v, list) else []  # noqa: E731
    old = {key(x) for x in lst(setup["nests"])}
    new = [x for x in lst(last["nests"]) if key(x) not in old]
    stakes = [(c["x"], c["y"]) for c in lst(setup["stakes"])]
    hist = {}
    for x in new:
        cx, cy = int(x["x"] // 32), int(x["y"] // 32)
        d = min(max(abs(cx - sx), abs(cy - sy)) for sx, sy in stakes)
        hist[d] = hist.get(d, 0) + 1
    results[arm] = {
        "chests_per_stake": n,
        "stakes": len(stakes),
        "chests_placed": setup["placed"],
        "chests_left": last["chests"],
        "ticks": last["tick"] - t0,
        "nests_before": len(old),
        "nests_gone": len(old - {key(x) for x in lst(last["nests"])}),
        "new_nests": len(new),
        "new_spawners": sum(1 for x in new if "spawner" in x["name"]),
        "new_by_chunk_distance_to_stake": dict(sorted(hist.items())),
        "losses": last["losses"] if isinstance(last["losses"], dict) else {},
        "new": new,
    }
    out.write_text(json.dumps(results, indent=1))
    print(arm, json.dumps({k: v for k, v in results[arm].items() if k != "new"}), flush=True)


if __name__ == "__main__":
    main(sys.argv)
