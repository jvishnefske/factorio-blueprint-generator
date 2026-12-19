"""Offline tests of live/race.py and the multi-character pick of ServerState."""

import pytest

from live import netstate as N
from live import race


def test_render_rewrites_the_three_lines(tmp_path):
    d = race.render_scenario(tmp_path / "race", 4, goal="logistics", limit_ticks=1234)
    lua = (d / "control.lua").read_text()
    assert "local N = 4 -- @N" in lua
    assert 'local GOAL = "logistics" -- @GOAL' in lua
    assert "local LIMIT = 1234 -- @LIMIT" in lua
    assert (d / "description.json").exists()


@pytest.mark.parametrize("n,goal", [(1, "automation"), (2, 'x"; os.exit() --')])
def test_render_rejects_bad_input(tmp_path, n, goal):
    with pytest.raises(ValueError):
        race.render_scenario(tmp_path / "r", n, goal=goal)


def test_spawn_spacing_matches_lua():
    lua = (race.SCENARIO_DIR / "control.lua").read_text()
    assert f"local SPACING = {race.SPACING} " in lua
    assert race.spawn_pos(1) == (0.0, 0.0) and race.spawn_pos(3) == (2 * race.SPACING, 0.0)


def test_parse_result_and_outcome():
    log = '  3.0 Script @__level__/control.lua:1: RACE_RESULT {"winner":2,"ranking":[],"reason":"goal"}\n'
    r = race.parse_result("noise\n" + log)
    assert r["winner"] == 2
    assert (race.outcome(r, 2), race.outcome(r, 1)) == (1.0, -1.0)
    assert race.outcome({"winner": None}, 1) == 0.0
    assert race.parse_result("no result yet") is None


def test_mirror_flag():
    assert race.mirror_ok('RACE_MIRROR {"ok":true,"slots":2}')
    assert not race.mirror_ok('RACE_MIRROR {"ok":false}')
    assert not race.mirror_ok("")


def test_character_pick_follows_the_hint(monkeypatch):
    st = object.__new__(N.ServerState)
    st.mem = type("M", (), {"characters": lambda self: [(10, 0.0, 0.0), (20, 1024.0, 0.0)]})()
    monkeypatch.setattr(N.ServerState, "_surface_of", lambda self, a, x, y: 1)
    st._last_pos = race.spawn_pos(2)
    assert st._find_character() == 20
    st._last_pos = race.spawn_pos(1)
    assert st._find_character() == 10
