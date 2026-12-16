from __future__ import annotations

import pytest

from live.scale import procstat
from live.scale.rows import INSTANCE_FIELDS, instance_row, step_row


def ps(pid, rss, pss, sc=1, sd=2, pc=3, pd=4, anon=5, vm=100, thr=7, fds=8):
    return procstat.ProcSample(pid, 1, rss, pss, sc, sd, pc, pd, anon, 0, vm, thr, fds, 0, 0)


def rec(instances, starts=(10.0, 20.0)):
    sys_ = procstat.SysSample(30_000, 11, 12, 13, 64_000, 1.5, 1.0, 1.0, 2)
    return {
        "n": len(instances),
        "t": 123.456,
        "sys": sys_,
        "baseline_avail_kb": 40_000,
        "instances": instances,
        "start_s": list(starts),
    }


def test_instance_row_sums_the_processes():
    row = instance_row(
        "headless", 2, {"id": "i000", "procs": [ps(1, 100, 60), ps(2, 50, 20)], "ups": 59.5}
    )
    assert row["procs"] == 2
    assert row["rss_kb"] == 150
    assert row["pss_kb"] == 80
    assert row["private_kb"] == 14
    assert row["shared_kb"] == 6
    assert row["anon_kb"] == 10
    assert row["threads"] == 14
    assert row["fds"] == 16
    assert row["ups"] == 59.5
    assert set(row) == set(INSTANCE_FIELDS)


def test_step_row_totals_ups_and_system_delta():
    r = rec(
        [
            {"id": "a", "procs": [ps(1, 100, 60)], "ups": 60.0},
            {"id": "b", "procs": [ps(2, 100, 40)], "ups": 50.0},
            {"id": "c", "procs": [ps(3, 10, 10)], "ups": None},
        ]
    )
    row = step_row("x11", r, 1.234)
    assert row["n"] == 3
    assert row["sum_rss_kb"] == 210
    assert row["sum_pss_kb"] == 110
    assert row["system_used_kb"] == 10_000
    assert row["mem_available_kb"] == 30_000
    assert (row["ups_min"], row["ups_median"], row["ups_mean"]) == (50.0, 55.0, 55.0)
    assert row["start_s_mean"] == 15.0
    assert row["group_cpu_cores"] == 1.23
    assert row["load1"] == 1.5
    assert row["t_wall"] == 123.5
    assert row["notes"] == ""


def test_extra_processes_count_in_sums_not_in_n():
    r = rec([{"id": "a", "procs": [ps(1, 100, 60)], "ups": 60.0}])
    row = step_row("shared", r, None, extra=[ps(9, 400, 300)], notes="shared server")
    assert row["n"] == 1
    assert row["sum_rss_kb"] == 500
    assert row["sum_pss_kb"] == 360
    assert row["group_cpu_cores"] is None
    assert row["notes"] == "shared server"


def test_no_ups_and_no_starts():
    row = step_row("x11", rec([{"id": "a", "procs": [], "ups": None}], starts=()), 0.0)
    assert row["ups_min"] is None
    assert row["start_s_mean"] is None
    assert row["sum_rss_kb"] == 0
    assert row["group_cpu_cores"] == pytest.approx(0.0)
