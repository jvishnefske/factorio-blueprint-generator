"""Live ``-m game`` test of the executor's power repair on a real headless server.

A fixture save (made by a console-tainted server, like tests/test_netstate_game.py) holds a
steam engine with a pole at it, an assembler with a pole of its own 30 tiles away, a chest of
poles beside the spawn: the plan's situation at m5-2211 in miniature. The bot takes the poles
from the chest over the wire, plans, walks, places poles, and the pole groups read back from
the server's memory are one. UDP ports 34330-34331 are this module's."""

from __future__ import annotations

import shutil

import pytest
from test_netstate_game import link_template, wait_for

from factorio_bot import gamedata
from live import netpower, netserver, oracle
from live import netproto as P
from live.mission import Step
from live.netexec import NetBackend
from live.netmove import NetMover
from live.netsession import NetSession
from live.netstate import ServerState
from live.netverbs import SYM_TECH_INDEX, Verbs
from live.servermem import SYM_ITEM_INDEX, SYM_RECIPE_INDEX, ServerMemory, prototype_ids

POWER_ORACLE_PORT = 34330
POWER_PORT = 34331
POWER_SEED = 31338

POWER_LUA = """
local s = game.surfaces[1]
local function mk(name, x, y, dir)
  local p = s.find_non_colliding_position(name, {x, y}, 30, 0.5)
  return s.create_entity{name = name, position = p, direction = dir, force = "player"}
end
local area = {{-5, -5}, {70, 40}}
for _, e in pairs(s.find_entities_filtered{area = area, type = {"tree", "simple-entity"}}) do
  e.destroy()
end
mk("steam-engine", 20, 20, defines.direction.north)
s.create_entity{name = "small-electric-pole", position = {23.5, 20.5}, force = "player"}
mk("assembling-machine-1", 54, 20)
s.create_entity{name = "small-electric-pole", position = {57.5, 20.5}, force = "player"}
local chest = s.create_entity{name = "wooden-chest", position = {4.5, 4.5}, force = "player"}
chest.insert{name = "small-electric-pole", count = 30}
game.server_save("fixture")
"""


@pytest.mark.game
def test_the_power_repair_wires_two_pole_groups_on_a_real_server(tmp_path, monkeypatch):
    link_template(tmp_path)
    template = netserver.ensure_template(tmp_path)
    monkeypatch.setattr(oracle, "PORT", POWER_ORACLE_PORT)
    work = tmp_path / "fixture"
    command = "/c " + " ".join(ln.strip() for ln in POWER_LUA.strip().splitlines()) + "\n"
    oracle._run_server_command(template, work, command, work / "saves" / "fixture.zip")
    root = tmp_path / "pw"
    (root / "base").mkdir(parents=True)
    shutil.copyfile(work / "saves" / "fixture.zip", root / "base" / f"proto-{POWER_SEED}.zip")
    logs: list[str] = []
    with netserver.PristineServer(root=root, port=POWER_PORT, seed=POWER_SEED) as srv:
        session = NetSession(("127.0.0.1", srv.port), "powerbot", log=lambda *_: None)
        session.connect()
        mem = ServerMemory(srv.pid)
        state = None
        try:
            wait_for(mem.characters, 30, "the Character")
            state = ServerState.attach(srv.pid, tick=lambda: session.tick, log=lambda *_: None)
            items = prototype_ids(mem, SYM_ITEM_INDEX)
            verbs = Verbs(
                session,
                items,
                prototype_ids(mem, SYM_RECIPE_INDEX),
                prototype_ids(mem, SYM_TECH_INDEX),
            )
            mover = NetMover(session, state.character_position, log=lambda *_: None)
            backend = NetBackend(session, verbs, state, mover, log=logs.append)
            wait_for(lambda: state.character_position(), 30, "the character's position")
            # nothing moves for the first seconds after joining: nudge until it does
            start = state.character_position()
            wait_for(
                lambda: (
                    session.client.act(P.ACTION["StartWalking"], (0.9999, 0.0)),
                    abs(state.character_position()[0] - start[0]) > 0.3,
                )[1],
                60,
                "the character to answer",
            )
            take = Step(
                id="take-poles",
                kind="take",
                params={"x": 4.5, "y": 4.5, "item": "small-electric-pole", "count": 30},
                expect=[],
            )
            backend.do_take(take)
            assert backend.state.read_inventory().get("small-electric-pole") == 30

            gd = gamedata.load()
            small = gd.raw["poles"]["small-electric-pole"]

            def groups():
                ents = state.entities_near(40.0, 20.0, 60.0)
                poles = [(e.x, e.y) for e in ents if e.name == "small-electric-pole"]
                return poles, len(netpower.wire_groups(poles, small["wire_reach"]))

            before_poles, before_groups = groups()
            assert before_groups == 2 and len(before_poles) == 2
            wait = Step(id="wait-for-power", kind="wait", params={"poll": 1.0}, expect=[])
            placed = backend.power_repair(wait)
            after_poles, after_groups = groups()
            assert placed >= 3, logs
            assert after_groups == 1, (logs, after_poles)
            assert len(after_poles) == 2 + placed
            assert len(backend.pole_log) == placed
            assert all(e["step"] == "wait-for-power" for e in backend.pole_log)
            assert backend.deviations["power_poles"] == backend.pole_log
            assert backend.power_repair(wait) == 0  # already wired: nothing more is placed
        finally:
            if state is not None:
                state.close()
            session.close()
            mem.close()
