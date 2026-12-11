"""Unit tests for the speedrun driver's own logic (live/speedrun.py), no game."""

import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from factorio_bot import gamedata  # noqa: E402
from live import compiler as co  # noqa: E402
from live import speedrun  # noqa: E402
from live.simworld import SimMap  # noqa: E402

GD = gamedata.load()


def test_no_arguments_means_the_supervised_run(monkeypatch):
    """The documented entry point: `python live/speedrun.py` and nothing else."""
    seen = {}

    def fake_run(args):
        seen["args"] = args
        return 7

    monkeypatch.setattr(speedrun, "cmd_run", fake_run)
    assert speedrun.main([]) == 7
    args = seen["args"]
    assert args.command == "run"
    assert args.through == "M10"  # all the way to the launch
    assert args.workdir is None and args.display is None and args.save is None


def test_explicit_commands_still_dispatch(monkeypatch):
    monkeypatch.setattr(speedrun, "cmd_sim", lambda args: 3)
    assert speedrun.main(["sim", "--through", "M1"]) == 3
    with pytest.raises(SystemExit):
        speedrun.main(["frobnicate"])


def test_default_workdir_is_a_stamped_directory_under_the_cache(monkeypatch, tmp_path):
    monkeypatch.setenv("FBOT_RUNS", str(tmp_path))
    path = speedrun.default_workdir(now=0)
    assert path.parent == tmp_path
    assert path.name.startswith("run-19") and len(path.name) == len("run-YYYYmmdd-HHMMSS")
    monkeypatch.delenv("FBOT_RUNS")
    monkeypatch.setenv("HOME", str(tmp_path / "home"))
    assert ".cache/factorio-bot/runs" in str(speedrun.default_workdir(now=0))
    assert ".factorio/" not in str(speedrun.default_workdir(now=0))


def test_tee_prints_and_appends_with_a_timestamp(tmp_path):
    echoed = []
    say = speedrun.Tee(tmp_path / "logs" / "run.log", echo=echoed.append, clock=lambda: 0)
    say("[speedrun] hello")
    say("[speedrun] again")
    lines = (tmp_path / "logs" / "run.log").read_text().splitlines()
    assert lines == echoed
    assert len(lines) == 2 and lines[0].endswith("[speedrun] hello")
    assert lines[0][2] == ":" and lines[0][5] == ":"  # HH:MM:SS


def test_compile_furthest_reaches_the_target_when_the_map_allows():
    said = []
    mission, reached, shortfall = speedrun.compile_furthest(
        SimMap.nauvis_like(), co.Config(), "M2", said.append
    )
    assert reached == "M2" and shortfall is None
    assert mission.milestones() == ["M1", "M2"]
    assert said == []


def test_compile_furthest_falls_back_and_says_why():
    """No stone on the map: M2 needs furnaces, so the plan stops at M1 - and
    the reason is returned for the report rather than swallowed."""
    terrain = SimMap.nauvis_like()
    terrain.resources = {t: n for t, n in terrain.resources.items() if n != "stone"}
    said = []
    mission, reached, shortfall = speedrun.compile_furthest(
        terrain, co.Config(), "M3", said.append
    )
    assert reached == "M1"
    assert mission.milestones() == ["M1"]
    assert shortfall.startswith("M3: CompileError") and "stone" in shortfall
    assert len(said) == 2  # M3 and M2 each reported


def test_compile_furthest_refuses_a_map_nothing_compiles_on():
    with pytest.raises(co.CompileError, match="nothing compiles"):
        speedrun.compile_furthest(SimMap(), co.Config(), "M2", lambda *_: None)
    with pytest.raises(co.CompileError, match="unknown milestone"):
        speedrun.compile_furthest(SimMap.nauvis_like(), co.Config(), "M99", lambda *_: None)


def test_craftable_is_decided_from_the_inventory_at_hand():
    craftable = speedrun.make_craftable(GD)
    assert craftable("stone-furnace", {"stone": 5}) is True
    assert craftable("stone-furnace", {"stone": 4}) is False  # would need mining
    assert craftable("iron-gear-wheel", {"iron-plate": 2}) is True
    assert craftable("iron-gear-wheel", {}) is False  # plates come from a furnace
    assert craftable("iron-plate", {"iron-ore": 5}) is False  # not a hand recipe
    assert craftable("no-such-item", {}) is False
