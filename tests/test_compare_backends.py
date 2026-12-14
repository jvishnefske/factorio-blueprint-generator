"""The backend comparison tools: live/headless_run.py and tools/compare_backends.py."""

import json
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "tools"))

import compare_backends as cb  # noqa: E402

from live import compiler as co  # noqa: E402
from live import headless_run as hr  # noqa: E402
from live.mission import Mission  # noqa: E402


def step(sid, kind="craft", status="verified", inv=None, ents=None, duration=1.0):
    delta = {}
    if inv:
        delta["inventory"] = inv
    if ents:
        delta["entities"] = {"added": [{"name": n} for n in ents]}
    return {"step": sid, "kind": kind, "status": status, "delta": delta, "duration": duration}


def report(steps, **final):
    world = {
        "inventory": {},
        "researched": [],
        "researching": None,
        "rockets_launched": 0,
        "entities": [],
        "production": {},
        **final,
    }
    return {
        "report": {"steps": steps, "counts": {"verified": len(steps)}},
        "final": world,
        "game_seconds": 10,
    }


def test_step_diff_reports_status_inventory_and_entity_differences():
    sim = {
        "a": step("a", inv={"wood": 4}),
        "b": step("b", inv={"coal": 6}),
        "c": step("c", ents=["stone-furnace"]),
        "d": step("d"),
    }
    real = {
        "a": step("a", inv={"wood": 4}),
        "b": step("b", inv={"coal": 5}),
        "c": step("c", ents=["boiler"], status="failed"),
        "z": step("z"),
    }
    rows = {r["step"]: r for r in cb.diff_steps(sim, real)}
    assert set(rows) == {"b", "c"}  # a matches, d and z are on one side only
    assert rows["b"]["inventory"] == ({"coal": 6}, {"coal": 5})
    assert rows["c"]["status"] == ("verified", "failed") and "entities" in rows["c"]


def test_final_diff_finds_research_entities_recipes_and_production():
    sim = report(
        [],
        inventory={"wood": 1},
        researched=["automation"],
        entities=[
            {"name": "lab", "x": 1.0, "y": 1.0, "status": "working", "recipe": None},
            {"name": "assembling-machine-1", "x": 5.0, "y": 5.0, "recipe": "pipe"},
            {"name": "tree-01", "x": 9.0, "y": 9.0, "status": "natural"},
        ],
        production={"iron-plate": 100.0, "gear": 3.0},
    )
    real = report(
        [],
        inventory={"wood": 2},
        researched=[],
        entities=[
            {"name": "assembling-machine-1", "x": 5.04, "y": 5.0, "recipe": "iron-gear-wheel"},
            {"name": "tree-07", "x": 9.0, "y": 9.0, "status": "natural"},
        ],
        production={"iron-plate": 90.0, "gear": 3.2},
    )
    diff = cb.final_diff(sim, real)
    assert diff["inventory"] == {"wood": (1, 2)}
    assert diff["researched"] == {"only_sim": ["automation"], "only_headless": []}
    assert diff["entities"]["only_sim"] == [("lab", 1.0, 1.0)]  # natural clutter is ignored
    assert diff["entity_recipes"] == {
        "('assembling-machine-1', 5.0, 5.0)": ("recipe", "pipe", "iron-gear-wheel")
    }
    assert diff["production"] == {"iron-plate": (100.0, 90.0)}  # 0.2 of a gear is noise
    assert cb.final_diff(sim, sim) == {}


def test_timing_ranks_the_biggest_disagreements_first():
    sim = report([step("a", duration=1.0), step("b", duration=50.0)])
    real = report([step("a", duration=1.2), step("b", duration=10.0)])
    assert [r[0] for r in cb.timing(sim, real)] == ["b", "a"]


def test_the_journal_keeps_the_last_entry_per_step(tmp_path):
    path = tmp_path / "journal.jsonl"
    path.write_text(
        json.dumps({"step": "a", "status": "failed"})
        + "\n\n"
        + json.dumps({"step": "a", "status": "verified"})
        + "\n"
    )
    assert cb.load_journal(str(path))["a"]["status"] == "verified"


def test_main_prints_the_three_way_comparison(tmp_path, capsys):
    sim = report([step("a", inv={"wood": 4})])
    real = report([step("a", inv={"wood": 3})])
    (tmp_path / "s.json").write_text(json.dumps(sim))
    (tmp_path / "h.json").write_text(json.dumps(real))
    (tmp_path / "j.jsonl").write_text(json.dumps(step("a", inv={"wood": 4})) + "\n")
    rc = cb.main(
        [
            "--sim",
            str(tmp_path / "s.json"),
            "--headless",
            str(tmp_path / "h.json"),
            "--journal",
            str(tmp_path / "j.jsonl"),
        ]
    )
    out = capsys.readouterr().out
    assert rc == 0 and "1 of 1 compared steps differ" in out
    assert out.count("compared steps differ") == 2  # sim vs headless, and headless vs the GUI


@pytest.fixture(scope="module")
def m1_json(tmp_path_factory) -> Path:
    mission = co.Compiler().compile(through="M1")
    return mission.save(tmp_path_factory.mktemp("m") / "m1.json")


def test_the_run_cli_slices_by_milestone(m1_json):
    mission = Mission.load(m1_json)
    only = hr.sliced(mission, ["M1"])
    assert len(only) == len(mission) and only.name.endswith(":M1")
    assert len(hr.sliced(mission, ["M9"])) == 0
    assert hr.sliced(mission, None) is mission


def test_the_run_cli_runs_a_mission_on_the_sim_and_writes_the_outcome(m1_json, tmp_path, capsys):
    out = tmp_path / "sim.json"
    rc = hr.main(["--mission", str(m1_json), "--backend", "sim", "--out", str(out), "--quiet"])
    data = json.loads(out.read_text())
    assert rc == 0 and data["report"]["ok"] and data["game_seconds"] > 0
    assert "inventory" in data["final"] and "on the sim backend" in capsys.readouterr().out
