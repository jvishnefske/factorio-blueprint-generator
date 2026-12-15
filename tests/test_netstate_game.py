"""Live ``-m game`` tests of live/netstate.py and live/netresearch.py on a real
headless server (stdin closed, protocol-only client, memory read from outside).

Ground truth for the entity scan is servermem's independent Tree scan (a vtable
scan of the whole heap, no chunk grid involved); for the inventory it is
servermem.character_inventory; for research it is the oracle's own dump of the
server's autosave. UDP ports are fixed in the 34320-34329 block reserved for
this module.
"""

from __future__ import annotations

import json
import math
import os
import shutil
import time
from pathlib import Path

import pytest

from live import netproto as P
from live import netresearch, netserver, oracle
from live.netclient import NetClient
from live.netstate import ClientTick, ServerState
from live.servermem import (
    SYM_ITEM_INDEX,
    TREE_VTABLE,
    ServerMemory,
    character_inventory,
    prototype_ids,
    vtable_ptr,
)

STATE_PORT = 34324
RESEARCH_PORT = 34325
ORACLE_PORT = 34326
FIXTURE_ORACLE_PORT = 34327
BUILD_ORACLE_PORT = 34328
BUILD_PORT = 34329

# Buildings placed by the game itself (a console-tainted FIXTURE save: the bot cannot place
# buildings through a verified verb yet) and dumped from the Lua API as ground truth.
BUILDINGS_LUA = """
local s = game.surfaces[1]
local out = {}
local function mk(name, x, y, dir)
  local p = s.find_non_colliding_position(name, {x, y}, 30, 0.5)
  local e = s.create_entity{name = name, position = p, direction = dir, force = "player"}
  return e
end
local function inv_total(e)
  local t = {}
  for i = 1, e.get_max_inventory_index() do
    local inv = e.get_inventory(i)
    if inv then
      for _, st in pairs(inv.get_contents()) do t[st.name] = (t[st.name] or 0) + st.count end
    end
  end
  local f = e.get_fuel_inventory()
  local fuel = {}
  if f then
    for _, st in pairs(f.get_contents()) do fuel[st.name] = (fuel[st.name] or 0) + st.count end
  end
  return t, fuel
end
local ents = {}
local f = mk("stone-furnace", 6, 6)
f.get_fuel_inventory().insert{name = "coal", count = 7}
f.get_inventory(defines.inventory.furnace_source).insert{name = "iron-ore", count = 10}
ents[#ents + 1] = f
local d = mk("burner-mining-drill", 12, 12, defines.direction.east)
d.get_fuel_inventory().insert{name = "coal", count = 4}
ents[#ents + 1] = d
local c = mk("wooden-chest", 18, 18)
c.insert{name = "iron-plate", count = 33}
c.insert{name = "copper-plate", count = 5}
ents[#ents + 1] = c
local a = mk("assembling-machine-1", 24, 24)
a.set_recipe("iron-gear-wheel")
a.insert{name = "iron-plate", count = 8}
ents[#ents + 1] = a
local b = mk("boiler", 30, 30, defines.direction.south)
b.get_fuel_inventory().insert{name = "wood", count = 9}
ents[#ents + 1] = b
local belt = mk("transport-belt", 36, 36, defines.direction.west)
ents[#ents + 1] = belt
local f2 = mk("stone-furnace", 8, 12)
f2.get_fuel_inventory().insert{name = "coal", count = 2}
ents[#ents + 1] = f2
local data = {}
for _, e in pairs(ents) do
  local t, fuel = inv_total(e)
  local recipe = nil
  pcall(function() local r = e.get_recipe() if r then recipe = r.name end end)
  pcall(function()
    if e.type == "furnace" then
      local r = e.previous_recipe
      if r then recipe = r.name end
    end
  end)
  data[#data + 1] = {
    name = e.name, x = e.position.x, y = e.position.y, direction = e.direction,
    recipe = recipe, contents = t, fuel = fuel,
  }
end
helpers.write_file("truth.json", helpers.table_to_json(data))
game.server_save("fixture")
"""
BUILDINGS_SEED = 31337


def link_template(root: Path) -> None:
    """Reuse the already --create'd template instead of generating a map again."""
    existing = netserver.default_root() / "base"
    if existing.exists() and not (root / "base").exists():
        (root / "base").symlink_to(existing)


def wait_for(predicate, timeout: float, what: str):
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        value = predicate()
        if value:
            return value
        time.sleep(0.2)
    raise AssertionError(f"timed out waiting for {what}")


def walk_to(client, state, x, y, tol=2.0, timeout=60.0):
    """Closed-loop walk on the state's own position reads."""
    t0 = time.monotonic()
    walking, sent = None, 0.0
    while time.monotonic() - t0 < timeout:
        px, py = state.character_position()
        dx, dy = x - px, y - py
        d = math.hypot(dx, dy)
        if d < tol:
            break
        vec = (dx / d * 0.9999, dy / d * 0.9999)
        # re-sent every second: an action sent before the join completes is dropped
        if (
            walking is None
            or abs(vec[0] - walking[0]) + abs(vec[1] - walking[1]) > 0.1
            or time.monotonic() - sent > 1.0
        ):
            client.act(P.ACTION["StartWalking"], vec)
            walking, sent = vec, time.monotonic()
        time.sleep(0.03)
    client.act(P.ACTION["StopWalking"])
    time.sleep(0.3)
    return state.character_position()


@pytest.mark.game
def test_server_state_against_ground_truth(tmp_path):
    link_template(tmp_path)
    with netserver.PristineServer(root=tmp_path, port=STATE_PORT) as srv:
        mem = ServerMemory(srv.pid)
        client = NetClient(("127.0.0.1", srv.port), "netstate", log=lambda *_: None)
        client.join()
        client.start_background()
        st = None
        try:
            wait_for(mem.characters, 30, "the Character")
            wait_for(lambda: (client.last_server_tick or 0) > 300, 30, "five seconds of play")
            st = ServerState.attach(srv.pid, tick=ClientTick(client), log=lambda *_: None)

            # entities: the same trees as servermem's heap-wide Tree scan
            snap = st.snapshot(radius=64.0, contents=True)
            assert snap is not None and (snap.x, snap.y) == mem.characters()[0][1:]
            tree_vptr = vtable_ptr(srv.pid, TREE_VTABLE)
            truth = {(x, y) for _a, x, y in mem.entities(tree_vptr)}
            near = {p for p in truth if math.hypot(p[0] - snap.x, p[1] - snap.y) <= 64.0}
            got = {(e.x, e.y) for e in snap.entities if e.cls == "Tree"}
            assert got == near and len(got) > 50
            names = {e.name for e in snap.entities}
            assert "crash-site-spaceship" in names and "character" in names
            assert any(e.cls == "ResourceEntity" for e in snap.entities)

            # inventory equals servermem's, name for name
            ids = prototype_ids(mem, SYM_ITEM_INDEX)
            by_id = {v: k for k, v in ids.items()}
            char = mem.characters()[0][0]
            truth_inv = {by_id[i]: n for i, n in character_inventory(mem, char).items()}
            assert snap.inventory == truth_inv and truth_inv
            assert snap.tick is not None and snap.tick > 0

            # walking and mining: snapshots follow
            tx, ty = min(near, key=lambda p: math.hypot(p[0] - snap.x, p[1] - snap.y))
            x1, y1 = walk_to(client, st, tx, ty)
            assert math.hypot(x1 - snap.x, y1 - snap.y) > 5
            assert (x1, y1) == mem.position(char)
            s0 = st.snapshot(radius=24.0, contents=True)
            tx, ty = min(
                ((e.x, e.y) for e in s0.entities if e.cls == "Tree"),
                key=lambda p: math.hypot(p[0] - s0.x, p[1] - s0.y),
            )
            client.act(P.ACTION["SelectedEntityChanged"], (round(tx * 256), round(ty * 256)))
            client.act(P.ACTION["BeginMining"])
            wood = wait_for(
                lambda: st.read_inventory().get("wood", 0) > s0.inventory.get("wood", 0), 20, "wood"
            )
            client.act(P.ACTION["StopMining"])
            assert wood
            s1 = st.snapshot(radius=24.0, contents=True)
            assert s1.tick >= s0.tick
            assert not any((e.x, e.y) == (tx, ty) and e.cls == "Tree" for e in s1.entities)
            truth_inv = {by_id[i]: n for i, n in character_inventory(mem, char).items()}
            assert s1.inventory == truth_inv
            assert st.slot_of("wood") is not None and st.cursor_stack() is None

            # latency: radius 24 with contents, in a forest
            times = []
            for _ in range(200):
                t0 = time.perf_counter()
                st.snapshot(radius=24.0, contents=True)
                times.append((time.perf_counter() - t0) * 1000)
            times.sort()
            print(f"snapshot r24 contents n={len(s1.entities)} p95={times[189]:.2f} ms")
            assert times[189] < 25.0
        finally:
            if st is not None:
                st.close()
            client.stop_background()
            client.leave()
            mem.close()
        srv.check_pristine()


@pytest.mark.game
def test_net_research_reads_the_servers_autosave(tmp_path):
    link_template(tmp_path)
    settings = netserver.server_settings()
    settings["autosave_interval"] = 1  # minutes of game time; whole minutes only
    old_port = oracle.PORT
    with netserver.PristineServer(root=tmp_path, port=RESEARCH_PORT, settings=settings) as srv:
        client = NetClient(("127.0.0.1", srv.port), "netstate", log=lambda *_: None)
        client.join()
        client.start_background()
        try:
            research = netresearch.NetResearch(
                srv.dir, scratch=tmp_path / "oracle", port=ORACLE_PORT, log=print
            )
            assert research() is None  # nothing written yet
            wait_for(research.newest_autosave, 150, "the first autosave")
            researched, current = research.refresh()
        finally:
            client.stop_background()
            client.leave()
    assert old_port == oracle.PORT
    assert researched == frozenset() and current is None  # freeplay start: nothing yet
    assert research.progress["queue"] == [] and research.progress["rockets_launched"] == 0
    assert 3000 <= research.progress["ticks"] <= 4200  # one minute of game time
    assert abs(research.progress_time - time.time()) < 300
    assert not (tmp_path / "oracle" / "saves" / "oracle-copy.zip").exists()


@pytest.mark.game
def test_net_research_decodes_researched_technologies(tmp_path, monkeypatch):
    """A save with technologies unlocked, planted as the server's autosave."""
    link_template(tmp_path)
    template = netserver.ensure_template(tmp_path)
    monkeypatch.setattr(oracle, "PORT", FIXTURE_ORACLE_PORT)
    fixture = oracle.unlock_techs(template, tmp_path / "fixture", ["automation", "logistics"])
    server_dir = tmp_path / "srv"
    (server_dir / "saves").mkdir(parents=True)
    planted = server_dir / "saves" / "_autosave1.zip"
    planted.write_bytes(Path(fixture).read_bytes())
    os.utime(planted, (time.time() - 10, time.time() - 10))
    research = netresearch.NetResearch(server_dir, scratch=tmp_path / "oracle")
    researched, current = research()
    assert {"automation", "logistics"} <= researched and current is None


@pytest.mark.game
def test_server_state_decodes_buildings_placed_by_the_game(tmp_path, monkeypatch):
    """Furnace, drill, chest, assembler, boiler, belt: name/position/direction/recipe/
    contents/fuel against the Lua API's own dump of the same entities."""
    link_template(tmp_path)
    template = netserver.ensure_template(tmp_path)
    monkeypatch.setattr(oracle, "PORT", BUILD_ORACLE_PORT)
    work = tmp_path / "fixture"
    command = "/c " + " ".join(ln.strip() for ln in BUILDINGS_LUA.strip().splitlines()) + "\n"
    oracle._run_server_command(template, work, command, work / "saves" / "fixture.zip")
    truth = json.loads((work / "script-output" / "truth.json").read_text())
    root = tmp_path / "bld"
    (root / "base").mkdir(parents=True)
    shutil.copyfile(work / "saves" / "fixture.zip", root / "base" / f"proto-{BUILDINGS_SEED}.zip")
    with netserver.PristineServer(root=root, port=BUILD_PORT, seed=BUILDINGS_SEED) as srv:
        client = NetClient(("127.0.0.1", srv.port), "netstate", log=lambda *_: None)
        client.join()
        client.start_background()
        mem = ServerMemory(srv.pid)
        st = None
        try:
            wait_for(mem.characters, 30, "the Character")
            st = ServerState.attach(srv.pid, tick=ClientTick(client), log=lambda *_: None)
            snap = st.snapshot(radius=60.0, contents=True)
            by = {}
            for t in truth:
                hits = [
                    e
                    for e in snap.entities
                    if e.name == t["name"] and (e.x, e.y) == (t["x"], t["y"])
                ]
                assert len(hits) == 1, f"{t['name']} at {t['x']},{t['y']}: {hits}"
                assert hits[0].direction in (None, t["direction"]), (t, hits[0])
                by[(t["name"], t["x"], t["y"])] = hits[0]
            drill = by[("burner-mining-drill", 12, 12)]
            # a burner machine moves its first item into its energy buffer on the first
            # tick: the inventory holds one fewer than was inserted, never more
            assert drill.direction == 4 and drill.contents["coal"] in (3, 4)
            assert drill.fuel == drill.contents
            chest = by[("wooden-chest", 18.5, 18.5)]
            assert chest.contents == {"iron-plate": 33, "copper-plate": 5} and chest.fuel == {}
            asm = by[("assembling-machine-1", 24.5, 24.5)]
            assert asm.recipe == "iron-gear-wheel" and asm.contents == {"iron-plate": 8}
            boiler = by[("boiler", 30.5, 30)]
            assert boiler.contents["wood"] in (8, 9) and boiler.fuel == boiler.contents
            assert by[("transport-belt", 36.5, 36.5)].direction == 12
            idle = by[("stone-furnace", 8, 12)]
            assert idle.contents["coal"] in (1, 2) and idle.fuel == idle.contents
            assert idle.recipe is None
            # the working furnace has been smelting since the save loaded: the ore is
            # conserved (ore + plates, one piece being inside the running craft),
            # and coal can only have gone down
            furnace = by[("stone-furnace", 6, 6)]
            held = furnace.contents
            assert held.get("iron-ore", 0) + held.get("iron-plate", 0) in (9, 10)
            assert 0 < held["coal"] <= 7 and furnace.fuel == {"coal": held["coal"]}
            assert furnace.recipe == "iron-plate" and furnace.direction == 0
        finally:
            if st is not None:
                st.close()
            client.stop_background()
            client.leave()
            mem.close()
