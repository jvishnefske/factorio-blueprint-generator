"""Unit tests for the pure half of the oracle's run-progress dump."""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from live import oracle  # noqa: E402


def test_progress_command_is_one_console_line_without_comments():
    cmd = oracle._progress_command()
    assert cmd.startswith("/c ") and cmd.endswith("\n")
    assert cmd.count("\n") == 1
    assert "--" not in cmd  # a Lua comment would swallow the rest of the line
    for needed in (
        "rockets_launched",
        "current_research",
        "research_queue",
        "input_counts",
        "progress.json",
    ):
        assert needed in cmd


def test_normalize_progress_regularizes_empty_lua_tables():
    """table_to_json writes {} for an empty table, whatever it was meant to be."""
    out = oracle.normalize_progress({"researched": {}, "production": {}, "ticks": 7})
    assert out == {
        "researched": [],
        "current": None,
        "queue": [],
        "progress": 0.0,
        "production": {},
        "rockets_launched": 0,
        "finished": False,
        "ticks": 7,
        "nests": [],
    }


def test_normalize_progress_keeps_what_the_game_reported():
    out = oracle.normalize_progress(
        {
            "researched": ["steam-power", "automation"],
            "current": "logistics",
            "queue": ["stone-wall", "military"],
            "progress": 0.25,
            "production": {"iron-plate": 100, "copper-plate": 12},
            "rockets_launched": 1,
            "finished": True,
            "ticks": 216000,
        }
    )
    assert out["researched"] == ["automation", "steam-power"]
    assert out["current"] == "logistics"
    assert out["queue"] == ["stone-wall", "military"]
    assert out["production"] == {"iron-plate": 100.0, "copper-plate": 12.0}
    assert out["rockets_launched"] == 1
    assert out["finished"] is True


def test_dump_progress_runs_the_command_on_a_copy(monkeypatch, tmp_path):
    seen = {}

    def fake_run_dump(save, workdir, command, result_name):
        seen.update(save=save, workdir=workdir, command=command, result=result_name)
        return {"researched": ["automation"], "rockets_launched": 2, "ticks": 5}

    monkeypatch.setattr(oracle, "_run_dump", fake_run_dump)
    out = oracle.dump_progress(tmp_path / "a.zip", tmp_path / "w")
    assert seen["result"] == "progress.json"
    assert seen["command"] == oracle._progress_command()
    assert out["rockets_launched"] == 2 and out["researched"] == ["automation"]


def test_the_progress_dump_lists_the_enemy_nests():
    """Enemies expand: the nest that killed the character at m5-0718 was not
    on the fresh map's dump. Every autosave dump reads them again."""
    cmd = oracle._progress_command()
    assert 'force = "enemy"' in cmd and "unit-spawner" in cmd and "data.nests = nests" in cmd
    # ... but not in the fields the headless backend runs on every observe
    assert "nests" not in oracle._PROGRESS_FIELDS_LUA
    out = oracle.normalize_progress(
        {"nests": [{"name": "spitter-spawner", "x": -174.5, "y": 173.5}, {"x": 1, "y": 2}]}
    )
    assert out["nests"] == [
        {"name": "spitter-spawner", "x": -174.5, "y": 173.5},
        {"name": "", "x": 1.0, "y": 2.0},
    ]
    assert oracle.normalize_progress({"nests": {}})["nests"] == []
    assert oracle.normalize_progress({})["nests"] == []
