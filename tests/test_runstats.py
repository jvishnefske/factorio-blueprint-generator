"""Run statistics for build-order comparisons (live/runstats.py)."""

import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from live import mission as m  # noqa: E402
from live import speedrun  # noqa: E402
from live.engine import StepResult  # noqa: E402
from live.runstats import RunStats  # noqa: E402


def feed(stats, now, milestone, kind, duration, status="verified"):
    now[0] += duration
    step = m.Step(id="s", kind=kind, params={}, expect=[m.has_item("x", 1)], milestone=milestone)
    stats.on_step(step, StepResult(step_id="s", kind=kind, status=status, duration=duration))


def test_time_is_split_by_milestone_and_kind():
    now = [0.0]
    stats = RunStats(clock=lambda: now[0])
    feed(stats, now, "M1", "walk", 10)
    feed(stats, now, "M1", "craft", 5)
    feed(stats, now, "M2", "wait", 100)
    feed(stats, now, "M2", "walk", 2.5)
    feed(stats, now, "M3", "walk", 1, status="failed")  # not reached
    out = stats.as_dict(hand_craft_seconds=4.0)
    assert out["milestone_end_s"] == {"M1": 15.0, "M2": 117.5}
    assert out["walk_s"] == 13.5 and out["wait_s"] == 100.0 and out["craft_step_s"] == 5.0
    assert out["hand_craft_s"] == 4.0
    assert out["by_milestone"]["M2"] == {"wait": 100.0, "walk": 2.5}
    assert list(out["by_milestone"]) == ["M1", "M2", "M3"]
    assert "hand_craft_s" not in stats.as_dict()


def test_the_sim_command_reports_the_stats(tmp_path):
    report = tmp_path / "r.json"
    assert speedrun.main(["sim", "--through", "M1", "--report", str(report)]) == 0
    stats = json.loads(report.read_text())["stats"]
    assert stats["milestone_end_s"]["M1"] > 0
    assert stats["walk_s"] > 0 and stats["hand_craft_s"] > 0


def test_the_calibrated_sim_command_takes_longer_than_the_idealised_one(tmp_path):
    plain, tuned = tmp_path / "p.json", tmp_path / "c.json"
    assert speedrun.main(["sim", "--through", "M1", "--report", str(plain)]) == 0
    assert speedrun.main(["sim", "--through", "M1", "--report", str(tuned), "--calibrated"]) == 0
    fast = tmp_path / "f.json"
    argv = ["sim", "--through", "M1", "--report", str(fast), "--calibrated", "--speed", "10"]
    assert speedrun.main(argv) == 0

    def m1(path):
        return json.loads(path.read_text())["stats"]["milestone_end_s"]["M1"]

    assert m1(plain) < m1(tuned) < m1(fast)
