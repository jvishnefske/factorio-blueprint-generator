"""Tests for the headless-Factorio verification harness (verify/run.py).

The @pytest.mark.game test launches a real headless server and measures the
output rate of a tiny hand-built blueprint: one assembling-machine-2 making
iron-gear-wheel, fed from a south-flowing iron-plate belt lane and emptying
onto a south-flowing output lane. Machine-limited rate: 0.75 / 0.5s = 1.5/s.
"""

from __future__ import annotations

import sys
from pathlib import Path

import pytest

REPO_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO_ROOT / "verify"))

import run as verify_run  # noqa: E402

from factorio_bot.blueprint import Entity, S, W, assemble, encode  # noqa: E402

GEAR_RATE = 0.75 / 0.5  # assembling-machine-2 speed / recipe energy = 1.5 crafts/s


def hand_built_gear_blueprint() -> str:
    """One AM2 crafting iron-gear-wheel between two south-flowing belt lanes.

    Input lane at x=0 (head tile (0,0)), output lane at x=6 (tail tile (6,6)).
    Two fast inserters feed the machine (one cannot sustain 3 plates/s), one
    extracts. NOTE the in-game convention: an inserter's blueprint direction
    points at its PICKUP tile; it drops on the opposite side.
    """
    entities: list[Entity] = []
    for y in range(7):
        entities.append(Entity("transport-belt", 0.5, y + 0.5, direction=S))
        entities.append(Entity("transport-belt", 6.5, y + 0.5, direction=S))
    entities.append(Entity("assembling-machine-2", 3.5, 3.5, recipe="iron-gear-wheel"))
    # Input inserters: pick from belt at x=0 (west), drop into the machine.
    entities.append(Entity("fast-inserter", 1.5, 2.5, direction=W))
    entities.append(Entity("fast-inserter", 1.5, 3.5, direction=W))
    # Output inserter: pick from the machine (west), drop onto belt at x=6.
    entities.append(Entity("fast-inserter", 5.5, 3.5, direction=W))
    entities.append(Entity("medium-electric-pole", 1.5, 1.5))
    entities.append(Entity("medium-electric-pole", 5.5, 1.5))
    return encode(assemble(entities, "verify gear test", ["iron-gear-wheel"]))


def gear_spec(ticks: int = 5400) -> dict:
    return {
        "bp": hand_built_gear_blueprint(),
        "ticks": ticks,
        "inputs": [{"item": "iron-plate", "x": 0, "y": 0, "dir": "S"}],
        "output": {"item": "iron-gear-wheel", "x": 6, "y": 6},
    }


# ---------------------------------------------------------------- unit tests


def test_lua_literal_scalars_and_escaping():
    assert verify_run.lua_literal(True) == "true"
    assert verify_run.lua_literal(False) == "false"
    assert verify_run.lua_literal(3) == "3"
    assert verify_run.lua_literal(1.5) == "1.5"
    assert verify_run.lua_literal('a"b\\c\nd') == '"a\\"b\\\\c\\nd"'
    assert verify_run.lua_literal([]) == "{}"
    assert verify_run.lua_literal({}) == "{}"


def test_lua_literal_nested():
    lua = verify_run.lua_literal({"inputs": [{"item": "iron-plate", "x": 0}]})
    assert '["inputs"]' in lua
    assert '["item"] = "iron-plate"' in lua
    assert '["x"] = 0' in lua


def test_compute_local_min():
    bp = hand_built_gear_blueprint()
    assert verify_run.compute_local_min(bp) == {"x": 0.5, "y": 0.5}


def test_make_spec_lua_contains_everything():
    spec = gear_spec()
    lua = verify_run.make_spec_lua(spec, ticks=1234, speed=7)
    assert lua.startswith("return {")
    assert lua.endswith("}\n")
    assert '["bp"] = "0' in lua
    assert '["ticks"] = 1234' in lua
    assert '["speed"] = 7' in lua
    assert '["local_min"]' in lua
    assert '["item"] = "iron-gear-wheel"' in lua
    assert '["research_all"] = false' in lua


def test_make_config_ini(tmp_path):
    ini = verify_run.make_config_ini(tmp_path)
    assert ini.splitlines()[0] == "[path]"
    assert f"write-data={tmp_path}" in ini
    assert "read-data=/nix/store/" in ini


def test_server_settings_do_not_pause():
    settings = verify_run.make_server_settings()
    assert settings["auto_pause"] is False
    assert settings["visibility"] == {"public": False, "lan": False}


def test_prepare_workdir(tmp_path):
    verify_run.prepare_workdir(tmp_path, gear_spec(), ticks=600, speed=10)
    scenario = tmp_path / "scenarios" / "verify"
    assert (scenario / "control.lua").exists()
    assert (scenario / "spec.lua").read_text().startswith("return {")
    assert (tmp_path / "config.ini").exists()
    assert (tmp_path / "server-settings.json").exists()


def test_evaluate():
    ok = {"ok": True, "rate_per_sec": 1.4}
    assert verify_run.evaluate(ok, None, 0.1)
    assert verify_run.evaluate(ok, 1.5, 0.1)  # 1.4 >= 0.9 * 1.5
    assert not verify_run.evaluate(ok, 1.6, 0.1)
    assert not verify_run.evaluate({"ok": False, "rate_per_sec": 99.0}, 1.0, 0.1)


# ---------------------------------------------------------------- game test


@pytest.mark.game
def test_gear_blueprint_rate_in_game(tmp_path):
    if not verify_run.FACTORIO_BIN.exists():
        pytest.skip("factorio binary not available")
    result = verify_run.run_verification(
        gear_spec(ticks=5400), workdir=tmp_path / "wd", timeout=150.0
    )
    assert result["ok"], result
    # Empty Lua tables serialize as {} rather than []; accept either.
    assert not result["failed_revives"], result
    assert result["machines_working"] >= 1, result
    assert result["power_starved_entities"] == 0, result
    measured = result["rate_per_sec"]
    assert measured == pytest.approx(GEAR_RATE, rel=0.2), result
