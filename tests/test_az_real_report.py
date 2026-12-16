"""az/real/report.py: tables from a loop's ledger."""

from __future__ import annotations

import json

from az.real import report
from az.real.ledger import Ledger


def seeded(tmp_path):
    led = Ledger(tmp_path / "ledger.jsonl")
    led.append(
        {
            "id": "a",
            "status": "ok",
            "meta": {"stage": "plan-screen", "role": "cand", "pristine": True},
            "result": {"ok": True, "goal_time_s": 1600.0, "moves": 50, "recoveries": 0},
            "wall_s": 1700.0,
        }
    )
    led.append(
        {
            "id": "b",
            "status": "ok",
            "meta": {"stage": "plan-screen", "role": "cand", "pristine": True},
            "result": {"ok": True, "goal_time_s": 1620.0, "moves": 50, "recoveries": 1},
        }
    )
    led.append({"id": "c", "status": "failed", "meta": {"pristine": False}, "result": None})
    led.append({"id": "d", "status": "ok", "result": {"ok": True, "goal_time_s": 5.0}})
    led.retract("d", "harness")
    return led


def test_episode_rows_and_summary(tmp_path):
    rows = report.episode_rows(seeded(tmp_path).records())
    assert {r["id"] for r in rows} == {"a", "b", "c"}
    by = {r["id"]: r for r in rows}
    assert (
        by["a"]["goal_s"] == 1600.0 and by["c"]["goal_s"] is None and by["c"]["pristine"] is False
    )
    s = report.pristine_summary(rows, "plan-screen", "cand")
    assert s["n"] == 2 and s["mean"] == 1610.0
    assert report.pristine_summary(rows, "none", "x") is None


def test_markdown_table_and_plan_rows():
    t = report.markdown_table(["x", "y"], [[1, 2.345], ["a", None]])
    assert t.splitlines()[0] == "| x | y |" and "| 1 | 2.3 |" in t
    rec = {
        "round": 1,
        "ref_pred_s": 1675.0,
        "ref_real_s": 1688.0,
        "candidates": [1],
        "best": {"predicted_s": 1659.0, "real_s": 1611.0},
        "confirmed": {
            "n": 5,
            "mean_gain": 80.0,
            "ci": [70.0, 90.0],
            "p_value": 0.03,
            "wins": 5,
            "promote": True,
        },
    }
    bare = {"round": 2, "ref_pred_s": 1.0, "candidates": [], "note": "no new plan"}
    rows = report.plan_round_rows([json.dumps(rec), json.dumps(bare)])
    assert rows[0][0] == 1 and rows[0][8] == "[70.0, 90.0]" and rows[0][-1] is True
    assert rows[1][3] == 0 and rows[1][8] == ""


def test_cli_prints_both_tables(tmp_path, capsys, monkeypatch):
    seeded(tmp_path)
    (tmp_path / "plans.jsonl").write_text(
        json.dumps({"round": 1, "ref_pred_s": 1.0, "candidates": []}) + "\n"
    )
    monkeypatch.setattr("factorio_bot.safepath.SCRATCH_ROOT", str(tmp_path.parent))
    assert report.main([str(tmp_path)]) == 0
    out = capsys.readouterr().out
    assert (
        "| a | plan-screen | cand | True | ok | 1600.0 |" in out and "reference predicted s" in out
    )
