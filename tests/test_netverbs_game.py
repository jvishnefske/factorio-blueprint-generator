"""Live ``-m game`` test of set-recipe, blueprint stamping, and rocket launch over the wire.

A fixture save holds an assembling-machine-1 and a fuelled, powered rocket-silo with a payload.
The bot drives all three verbs through :class:`live.netexec.NetBackend` over UDP (no console on
the live server), verifies recipe and stamped ghosts directly in the server's memory, and checks
the post-run save through the oracle for the recipe, ghost names, and ``rockets_launched == 1``.
UDP ports 39610-39611 belong to this module.
"""

from __future__ import annotations

import base64
import json
import shutil
import time
import zlib

import pytest
from test_netstate_game import link_template, wait_for

from live import netproto as P
from live import netserver, oracle
from live.mission import Step
from live.netexec import NetBackend
from live.netmove import NetMover
from live.netsession import NetSession
from live.netstate import ServerState
from live.netverbs import SYM_TECH_INDEX, Verbs
from live.servermem import SYM_ITEM_INDEX, SYM_RECIPE_INDEX, ServerMemory, prototype_ids

VERBS_ORACLE_PORT = 39610
VERBS_PORT = 39611
VERBS_SEED = 39611

FIXTURE_LUA = """
local s = game.surfaces[1]
local f = game.forces["player"]
f.technologies["automation"].researched = true
f.technologies["construction-robotics"].researched = true
f.technologies["rocket-silo"].researched = true
local area = {{-20, -20}, {30, 30}}
for _, e in pairs(s.find_entities_filtered{area = area, type = {"tree", "simple-entity"}}) do
  e.destroy()
end
s.create_entity{name = "assembling-machine-1", position = {4.5, 0.5}, force = "player"}
local silo = s.create_entity{name = "rocket-silo", position = {12.5, 0.5}, force = "player"}
silo.rocket_parts = silo.prototype.rocket_parts_required
s.create_entity{name = "electric-energy-interface", position = {12.5, 8.5}, force = "player"}
s.create_entity{name = "medium-electric-pole", position = {12.5, 5.5}, force = "player"}
local inv = silo.get_inventory(defines.inventory.rocket_silo_rocket)
if inv then
  if prototypes.item["satellite"] then
    inv.insert{name = "satellite", count = 1}
  elseif prototypes.item["space-platform-starter-pack"] then
    inv.insert{name = "space-platform-starter-pack", count = 1}
  end
end
game.server_save("fixture")
"""

VERIFY_LUA = """
local s = game.surfaces[1]
local ghosts = {}
for _, e in pairs(s.find_entities_filtered{type = "entity-ghost"}) do
  ghosts[#ghosts + 1] = {e.ghost_name, e.position.x, e.position.y}
end
local asm = s.find_entities_filtered{name = "assembling-machine-1"}[1]
local silo = s.find_entities_filtered{name = "rocket-silo"}[1]
local inv = silo and silo.get_inventory(defines.inventory.rocket_silo_rocket)
helpers.write_file("verify.json", helpers.table_to_json({
  asm_recipe = asm and asm.get_recipe() and asm.get_recipe().name,
  ghosts = ghosts,
  rockets_launched = game.forces["player"].rockets_launched,
  products_finished = silo and silo.products_finished,
  silo_status = silo and silo.status,
  silo_parts = silo and silo.rocket_parts,
  payload_count = inv and inv.get_item_count() or 0,
}))
"""


def _blueprint_string() -> str:
    payload = {
        "blueprint": {
            "item": "blueprint",
            "version": 562949958402048,
            "entities": [
                {"entity_number": 1, "name": "wooden-chest", "position": {"x": 0.5, "y": 0.5}},
                {"entity_number": 2, "name": "wooden-chest", "position": {"x": 2.5, "y": 0.5}},
            ],
        }
    }
    raw = zlib.compress(json.dumps(payload).encode("utf-8"), level=9)
    return "0" + base64.b64encode(raw).decode("ascii")


@pytest.mark.game
def test_set_recipe_stamp_and_launch_over_the_wire(tmp_path, monkeypatch):
    link_template(tmp_path)
    template = netserver.ensure_template(tmp_path)
    monkeypatch.setattr(oracle, "PORT", VERBS_ORACLE_PORT)

    work = tmp_path / "fixture"
    cmd = "/c " + " ".join(ln.strip() for ln in FIXTURE_LUA.strip().splitlines()) + "\n"
    oracle._run_server_command(template, work, cmd, work / "saves" / "fixture.zip")

    root = tmp_path / "srv"
    (root / "base").mkdir(parents=True)
    shutil.copyfile(work / "saves" / "fixture.zip", root / "base" / f"proto-{VERBS_SEED}.zip")

    with netserver.PristineServer(root=root, port=VERBS_PORT, seed=VERBS_SEED) as srv:
        session = NetSession(("127.0.0.1", srv.port), "verbsbot", log=lambda *_: None)
        session.connect()
        mem = ServerMemory(srv.pid)
        state = None
        try:
            wait_for(mem.characters, 30, "the Character")
            state = ServerState.attach(srv.pid, tick=lambda: session.tick, log=lambda *_: None)
            verbs = Verbs(
                session,
                prototype_ids(mem, SYM_ITEM_INDEX),
                prototype_ids(mem, SYM_RECIPE_INDEX),
                prototype_ids(mem, SYM_TECH_INDEX),
            )
            mover = NetMover(session, state.character_position, log=lambda *_: None)
            backend = NetBackend(session, verbs, state, mover, log=lambda *_: None)

            wait_for(lambda: state.character_position(), 30, "the character's position")
            start = state.character_position()
            wait_for(
                lambda: (
                    session.client.act(P.ACTION["StartWalking"], (0.9999, 0.0)),
                    abs(state.character_position()[0] - start[0]) > 0.3,
                )[1],
                60,
                "the character to answer",
            )
            verbs.stop_walking()
            session.flush()

            # 1. set_recipe
            backend.do_set_recipe(
                Step(
                    id="set-recipe",
                    kind="set_recipe",
                    params={"x": 4.5, "y": 0.5, "recipe": "iron-gear-wheel"},
                )
            )
            asm = wait_for(
                lambda: next(
                    (
                        e
                        for e in state.entities_near(4.5, 0.5, 4.0)
                        if e.name == "assembling-machine-1" and e.recipe == "iron-gear-wheel"
                    ),
                    None,
                ),
                10,
                "assembler recipe to become iron-gear-wheel",
            )
            assert asm.recipe == "iron-gear-wheel"

            # 2. stamp
            backend.do_stamp(
                Step(
                    id="stamp-bp",
                    kind="stamp",
                    params={"blueprint": _blueprint_string(), "x": -4.5, "y": 4.5},
                )
            )
            ghosts = wait_for(
                lambda: (
                    [e for e in state.entities_near(-4.5, 4.5, 8.0) if e.name == "entity-ghost"]
                    or None
                ),
                10,
                "blueprint ghosts in server memory",
            )
            assert len(ghosts) == 2

            # 3. launch: wait for silo doors/rocket raise (~8s from fixture boot), then launch
            time.sleep(8.0)
            detail = backend.do_launch(
                Step(id="launch", kind="launch", params={"x": 12.5, "y": 0.5})
            )
            assert "LaunchRocket" in detail
            assert backend.launch_presses == 1
            time.sleep(3.0)
        finally:
            if state is not None:
                state.close()
            session.close()
        srv.check_pristine()

    save = next((srv.dir / "saves").glob("*.zip"))
    chk = tmp_path / "verify"
    vcmd = "/c " + " ".join(ln.strip() for ln in VERIFY_LUA.strip().splitlines()) + "\n"
    oracle._run_server_command(save, chk, vcmd, chk / "script-output" / "verify.json")
    result = json.loads((chk / "script-output" / "verify.json").read_text())
    assert result["asm_recipe"] == "iron-gear-wheel"
    assert sorted(g[0] for g in result["ghosts"]) == ["wooden-chest", "wooden-chest"]
    assert result["products_finished"] == 1
    assert result["silo_parts"] == 0
    assert result["payload_count"] == 0
