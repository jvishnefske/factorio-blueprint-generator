"""Unit tests for mission route metrics (live/routemetric.py, C10 step 1)."""

from __future__ import annotations

import json

from live.mission import Mission, Step
from live.routemetric import format_table, route_metrics, step_milestone
from live.speedrun import write_report


def _walk(step_id: str, x: float, y: float, milestone: str = "") -> Step:
    return Step(id=step_id, kind="walk", params={"x": x, "y": y}, milestone=milestone)


def test_empty_mission_has_zero_totals():
    m = Mission(name="empty", steps=[])
    got = route_metrics(m)
    assert got["total"] == {
        "walks": 0,
        "distance_tiles": 0.0,
        "short_walks": 0,
        "revisits": 0,
        "revisit_pct": 0.0,
        "round_trips": 0,
    }
    assert got["by_milestone"] == {}


def test_counts_distance_short_walks_revisits_and_round_trips():
    steps = [
        _walk("m1-0001-walk", 30.0, 0.0),  # 30t from (0,0) -> departs (0,0)
        Step(id="m1-0002-craft", kind="craft", params={"item": "wooden-chest", "count": 1}),
        _walk("m1-0003-walk", 31.0, 0.0),  # 1t (short + revisit of (30,0))
        _walk("m2-0004-walk", 1.0, 0.0),  # 30t (round trip back near (0,0); not revisit of stops)
        _walk("m2-0005-walk", 30.5, 0.0),  # 29.5t (revisit of (30,0) + round trip back near (31,0))
        _walk("custom-walk", 31.0, 0.0),  # 0.5t short + revisit, milestone='other'
        Step(id="m2-0006-walk", kind="walk", params={}),  # missing coords: ignored
    ]
    got = route_metrics(Mission(name="demo", steps=steps))

    assert got["by_milestone"]["M1"] == {
        "walks": 2,
        "distance_tiles": 31.0,
        "short_walks": 1,
        "revisits": 1,
        "revisit_pct": 50.0,
        "round_trips": 0,
    }
    assert got["by_milestone"]["M2"] == {
        "walks": 2,
        "distance_tiles": 59.5,
        "short_walks": 0,
        "revisits": 1,
        "revisit_pct": 50.0,
        "round_trips": 2,
    }
    assert got["by_milestone"]["other"]["walks"] == 1
    assert got["total"]["walks"] == 5
    assert got["total"]["distance_tiles"] == 91.0
    assert got["total"]["short_walks"] == 2
    assert got["total"]["revisits"] == 3
    assert got["total"]["round_trips"] == 2


def test_revisit_window_forgets_stops_older_than_twelve():
    # Stop 0 at (0, 0), then 13 stops far away (> 4 tiles apart), then return to (0, 0):
    # (0, 0) has scrolled out of the 12-stop window.
    steps = [_walk("m1-0001-walk", 0.0, 0.0)]
    for i in range(1, 14):
        steps.append(_walk(f"m1-{i + 1:04d}-walk", float(i * 10), 0.0))
    steps.append(_walk("m1-0015-walk", 0.0, 0.0))
    got = route_metrics(Mission(name="window", steps=steps))
    assert got["total"]["revisits"] == 0


def test_step_milestone_prefers_explicit_attribute_then_id_prefix():
    assert step_milestone(_walk("foo", 1.0, 2.0, milestone="m4")) == "M4"
    assert step_milestone(_walk("m10-0001-walk", 1.0, 2.0)) == "M10"
    assert step_milestone(_walk("unnamed", 1.0, 2.0)) == "other"


def test_format_table_renders_milestones_and_total():
    m = Mission(name="t", steps=[_walk("m1-0001-walk", 10.0, 0.0)])
    table = format_table(route_metrics(m))
    assert "| M1 |" in table
    assert "| **total** |" in table
    assert "10.0" in table


def test_write_report_includes_route_metrics(tmp_path):
    class FakeReport:
        def as_dict(self):
            return {"ok": True}

    m = Mission(name="rep", steps=[_walk("m1-0001-walk", 12.0, 0.0)])
    out = write_report(tmp_path / "report.json", m, FakeReport())
    data = json.loads(out.read_text())
    assert data["route_metrics"]["total"]["walks"] == 1
    assert data["route_metrics"]["total"]["distance_tiles"] == 12.0
