"""The planner comparison bench (live/bench_planner.py) and the --ore option."""

import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from live import bench_planner as bench  # noqa: E402
from live import speedrun  # noqa: E402


def report(rockets=1, aborted=None):
    return {
        "rockets_launched": rockets,
        "stats": {
            "milestone_end_s": {"M3": 1762.7, "M5": 10231.7, "M8": 48305.2, "M10": 61412.4},
            "walk_s": 4978.0,
            "hand_craft_s": 2408.0,
        },
        "report": {
            "counts": {"verified": 12459, "failed": 0},
            "aborted_at": aborted,
            "steps": [
                {"kind": "walk", "duration": 1762.7, "status": "verified", "milestone": "M3"},
                {"kind": "checkpoint", "duration": 0.0, "status": "verified", "milestone": "M3"},
                {"kind": "wait", "duration": 8469.0, "status": "verified", "milestone": "M5"},
                {"kind": "checkpoint", "duration": 0.0, "status": "verified", "milestone": "M5"},
                {"kind": "wait", "duration": 38073.5, "status": "verified", "milestone": "M8"},
                {"kind": "checkpoint", "duration": 0.0, "status": "verified", "milestone": "M8"},
                {"kind": "walk", "duration": 500.0, "status": "verified", "milestone": "M8"},
                {"kind": "launch", "duration": 12607.2, "status": "verified", "milestone": "M10"},
                {
                    "kind": "checkpoint",
                    "duration": 0.0,
                    "status": "verified" if rockets else "failed",
                    "milestone": "M10",
                },
            ],
        },
    }


def test_rows_and_table():
    rows = [bench.row("default", report()), bench.row("lp", report(rockets=0, aborted="m9-1"))]
    # milestone = its checkpoint (M8 here ends 500 s before its last step)
    assert rows[0]["M8"] == 48305.2 and rows[0]["rocket"] == 61412.4
    assert rows[1]["rocket"] is None
    text = bench.table(rows)
    assert "| default | 1763 | 10232 | 48305 | 61412 | 4978 | 2408 | 12459 | 0 | - |" in text
    assert "| lp |" in text and "m9-1" in text


def test_the_sim_command_carries_planner_and_ore(tmp_path):
    cmd = bench.sim_command("lp", "M5", tmp_path / "r.json", "iron-ore=600")
    assert cmd[cmd.index("--planner") + 1] == "lp"
    assert cmd[cmd.index("--ore") + 1] == "iron-ore=600"
    assert "--ore" not in bench.sim_command("default", "M5", tmp_path / "r.json", None)


def test_main_runs_both_planners(monkeypatch, tmp_path):
    class Proc:
        def __init__(self, cmd, stdout, stderr):
            self.cmd, self.returncode = cmd, 0
            path = Path(cmd[cmd.index("--report") + 1])
            if "lp" not in cmd:
                path.write_text(json.dumps(report()))
            else:
                self.returncode = 1  # no report written

        def wait(self):
            return self.returncode

    monkeypatch.setattr(bench.subprocess, "Popen", Proc)
    monkeypatch.chdir(tmp_path)
    assert bench.main(["--out", "bench", "--through", "M1"]) == 0
    text = (tmp_path / "bench" / "table.md").read_text()
    assert "| default | 1763" in text and "no report (exit 1)" in text


def test_parse_ore_and_finite_terrain():
    assert speedrun.parse_ore(None) is None
    assert speedrun.parse_ore("iron-ore=600, coal=900") == {"iron-ore": 600, "coal": 900}

    class Args:
        oracle = None
        seed = 424242
        ore = "iron-ore=600"

    terrain = speedrun.load_terrain(Args())
    assert terrain.amount((28, -4)) == 900


def test_the_sim_command_can_ask_for_calibrated_timings(tmp_path):
    assert "--calibrated" in bench.sim_command("lp", "M5", tmp_path / "r.json", None, True)
    assert "--calibrated" not in bench.sim_command("lp", "M5", tmp_path / "r.json", None)
