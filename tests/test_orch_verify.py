"""live/orch/verify.py: what counts as two identical runs."""

from __future__ import annotations

import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from live.orch import verify  # noqa: E402


def job(tmp: Path, name: str, final: dict, steps: list[dict]) -> Path:
    d = tmp / name
    d.mkdir()
    (d / "final.json").write_text(json.dumps(final))
    lines = [json.dumps(s) for s in steps] + ['{"step": "torn']
    (d / "journal.jsonl").write_text("\n".join(lines))
    return d


FINAL = {
    "tick": 900,
    "inventory": {"gear": 2},
    "entities": [{"name": "lab", "x": 1.5, "y": 2.5, "status": 1}],
}
STEPS = [
    {"step": "a", "status": "failed", "tick0": 1, "tick1": 2, "t": 5.0},
    {"step": "a", "status": "verified", "verdict": "pass", "tick0": 2, "tick1": 9, "t": 6.0},
]


def test_identical_runs_have_no_differences_whatever_their_wall_times(tmp_path):
    other = [dict(s, t=s["t"] + 100, duration=3.0) for s in STEPS]
    a, b = job(tmp_path, "a", FINAL, STEPS), job(tmp_path, "b", FINAL, other)
    assert verify.compare(a, b) == []
    assert verify.summary(a) == {
        "tick": 900,
        "entities": 1,
        "inventory_items": 2,
        "steps": {"verified": 1},
    }
    assert verify.main([str(a), str(b)]) == 0


def test_every_kind_of_difference_is_named(tmp_path, capsys):
    final_b = {
        "tick": 901,
        "inventory": {"gear": 3},
        "entities": [
            {"name": "lab", "x": 1.5, "y": 2.5, "status": 2},
            {"name": "boiler", "x": 0.0, "y": 0.0},
        ],
    }
    final_a = dict(FINAL, entities=FINAL["entities"] + [{"name": "pipe", "x": 3, "y": 3}])
    steps_b = [dict(STEPS[1], tick1=10), {"step": "z", "status": "verified"}]
    a, b = job(tmp_path, "a", final_a, STEPS), job(tmp_path, "b", final_b, steps_b)
    diffs = verify.compare(a, b)
    text = "\n".join(diffs)
    assert "final.tick: 900 != 901" in text and "final.inventory" in text
    assert "entity only in A: ('pipe', 3, 3)" in text
    assert "entity only in B: ('boiler', 0.0, 0.0)" in text
    assert "entity ('lab', 1.5, 2.5)" in text
    assert "step z only in B" in text and "step a.tick1: 9 != 10" in text
    assert verify.main([str(a), str(b)]) == 1
    assert "differences" in capsys.readouterr().out


def test_a_missing_journal_is_an_empty_one_and_usage_is_checked(tmp_path):
    a = tmp_path / "a"
    a.mkdir()
    (a / "final.json").write_text(json.dumps(FINAL))
    assert verify.summary(a)["steps"] == {}
    assert verify.main([]) == 2
