"""Two bots on a real headless server running the race scenario (-m game)."""

import time

import pytest

from live import netserver, race
from live.netsession import NetSession
from live.netstate import ServerState

pytestmark = pytest.mark.game


def test_two_bots_two_spawns_one_state_each(tmp_path):
    srv = netserver.PristineServer(root=tmp_path, name="race", scenario="race")
    race.render_scenario(srv.dir / "scenarios" / "race", 2)
    sessions = []
    with srv:
        try:
            for name in ("botA", "botB"):
                s = NetSession(("127.0.0.1", srv.port), name)
                s.connect()
                sessions.append(s)
                time.sleep(2)
            for s in sessions:
                s.wait_ticks(120)
            pos = []
            for slot, s in enumerate(sessions, 1):
                st = ServerState.attach(srv.pid, tick=s.tick, hint=race.spawn_pos(slot))
                pos.append(st.character_position())
                st.close()
            assert abs(pos[0][0]) < 5 and abs(pos[1][0] - race.spawn_pos(2)[0]) < 5
            assert race.mirror_ok(srv.log_text())
            srv.check_pristine()
        finally:
            for s in sessions:
                s.close()


def test_time_limit_ends_the_race_as_a_draw(tmp_path):
    srv = netserver.PristineServer(root=tmp_path, name="race-limit", scenario="race")
    race.render_scenario(srv.dir / "scenarios" / "race", 2, limit_ticks=900)
    sessions = []
    with srv:
        try:
            for name in ("botA", "botB"):
                s = NetSession(("127.0.0.1", srv.port), name)
                s.connect()
                sessions.append(s)
            deadline = time.monotonic() + 60
            result = None
            while result is None and time.monotonic() < deadline:
                time.sleep(1)
                result = race.parse_result(srv.log_text())
            assert result is not None and result["reason"] == "limit"
            assert result.get("winner") is None and race.outcome(result, 1) == 0.0
            assert [r["slot"] for r in result["ranking"]] == [1, 2]
        finally:
            for s in sessions:
                s.close()
