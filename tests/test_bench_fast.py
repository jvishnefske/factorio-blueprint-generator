"""The pure parts of the fast-mode benchmark (live/bench_fast.py)."""

from __future__ import annotations

import json
import os
from types import SimpleNamespace

import pytest

from live import bench_fast as bf


def test_main_creates_private_bench_before_save_under_permissive_umask(tmp_path, monkeypatch):
    from live import lab, rig

    monkeypatch.chdir(tmp_path)
    bench = tmp_path / "private" / "bench"
    calls = []

    def create_save(path):
        assert path == bench
        assert path.stat().st_mode & 0o777 == 0o700
        assert path.parent.stat().st_mode & 0o777 == 0o700
        save = path / "source.zip"
        save.write_bytes(b"save")
        return save

    class FakeRig:
        def __init__(self, path, **kwargs):
            assert path == bench
            self.pose = SimpleNamespace(read=lambda: (1, 2))

        def boot(self, save):
            assert save.read_bytes() == b"save"
            calls.append("boot")

        def close(self):
            calls.append("close")

    monkeypatch.setattr(lab, "create_save", create_save)
    monkeypatch.setattr(rig, "LiveRig", FakeRig)
    monkeypatch.setattr(bf, "bench_speed", lambda *args, **kwargs: {"speed": 2})
    monkeypatch.setattr(bf, "force_speed", lambda *args, **kwargs: None)
    previous = os.umask(0)
    try:
        assert bf.main([str(bench), "--speeds", "2"]) == 0
    finally:
        os.umask(previous)
    assert json.loads((bench / "bench-fast.json").read_text()) == [{"speed": 2}]
    assert calls == ["boot", "close"]


def test_stats_are_over_absolute_values():
    s = bf.stats([-3, 1, 2, 0])
    assert s == {"n": 4, "p50": 1.0, "p95": 3.0, "max": 3.0}
    assert bf.stats([]) == {"n": 0}
    assert bf.stats([5])["p50"] == 5.0


def test_hold_error_converts_displacement_back_to_ticks():
    assert bf.hold_error_ticks(30 * bf.CARDINAL, 30) == pytest.approx(0.0)
    assert bf.hold_error_ticks(-33 * bf.CARDINAL, 30) == pytest.approx(3.0)  # walked left, 3 late
    assert bf.hold_error_ticks(28 * bf.CARDINAL, 30) == pytest.approx(-2.0)


def test_residual_spread_is_zero_when_pose_and_tick_agree():
    pairs = [(t, (t + 2) * bf.CARDINAL) for t in range(10)]  # constant 2-tick latency
    assert bf.residual_spread(pairs) == pytest.approx(0.0)
    pairs.append((10, 14 * bf.CARDINAL))  # one read a tick off
    assert bf.residual_spread(pairs) == pytest.approx(2.0)
    assert bf.residual_spread([]) == 0.0


def test_fmt():
    assert bf.fmt(None) == "-"
    assert bf.fmt(1.234) == "1.23"
    assert bf.fmt(1.234, 0) == "1"
    assert bf.fmt(7) == "7"


def row(**over):
    base = {
        "speed": 8,
        "record": True,
        "ups": 478.4,
        "max_jump": 5,
        "hold": bf.stats([3, 7]),
        "goto": bf.stats([0.36, 0.49]),
        "goto_wall": bf.stats([0.5]),
        "nav_misses": 0,
        "sensor_spread": 1.0,
        "gui_ms": bf.stats([76.4]),
        "gui_ticks": bf.stats([36]),
        "gui_misses": 0,
        "wait_over": bf.stats([1, 4]),
    }
    base.update(over)
    return base


def test_table_has_one_row_per_measurement_and_every_column():
    text = bf.table([row(), row(speed=1, record=False, ups=60.0)])
    lines = text.splitlines()
    assert len(lines) == 4
    assert lines[0].count("|") == len(bf.TABLE_COLUMNS) + 1
    assert "| 8 | on | 478 (480) | 5 | 3/7 | 0.36/0.49 | 0.5 | 0 | 1.0 | 76 (36) | 0 | 4 |" in text
    assert lines[3].startswith("| 1 | off | 60 (60) |")


def test_a_missing_measurement_is_a_dash_not_a_crash():
    broken = row()
    del broken["goto"]
    broken["gui_ms"] = {"n": 0}
    text = bf.table([broken])
    cells = text.splitlines()[2].split(" | ")
    assert cells[5] == "-" and cells[9] == "-"
