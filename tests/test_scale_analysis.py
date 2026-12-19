"""live.scale.analysis: fits, marginal costs, sharing factor, CSV, summary table."""

from __future__ import annotations

import pytest

from live.scale import analysis as an

FIXED_KB = 2048 * 1024  # 2 GiB shared one-time cost
PER_KB = 1024 * 1024  # 1 GiB per instance
PSS_PER_KB = 900 * 1024
RSS_PER_KB = 1500 * 1024


def make_row(mode="shared", n=1, **over):
    row = {
        "mode": mode,
        "n": n,
        "t_wall": 100.0 + n,
        "sum_rss_kb": RSS_PER_KB * n,
        "sum_pss_kb": PSS_PER_KB * n,
        "sum_private_kb": 800 * 1024 * n,
        "sum_shared_kb": 700 * 1024 * n,
        "sum_anon_kb": 600 * 1024 * n,
        "sum_vmsize_kb": 4000 * 1024 * n,
        "sum_threads": 12 * n,
        "sum_fds": 30 * n,
        "mem_available_kb": 40_000_000 - (FIXED_KB + PER_KB * n),
        "baseline_available_kb": 40_000_000,
        "system_used_kb": FIXED_KB + PER_KB * n,
        "cached_kb": 5_000_000,
        "shmem_kb": 1_000_000,
        "swap_used_kb": 0,
        "load1": 1.25,
        "group_cpu_cores": 0.5 * n,
        "ups_min": 60.0,
        "ups_median": 60.0,
        "ups_mean": 60.0,
        "start_s_mean": 12.5,
        "notes": "",
    }
    row.update(over)
    return row


def ramp(mode="shared", ns=(1, 2, 3, 4), **over):
    return [make_row(mode, n, **over) for n in ns]


# ------------------------------------------------------------------------- CSV


def test_csv_fields_pinned():
    assert an.CSV_FIELDS[:2] == ["mode", "n"]
    assert an.CSV_FIELDS[-1] == "notes"
    assert len(an.CSV_FIELDS) == 24
    assert len(set(an.CSV_FIELDS)) == 24
    assert set(make_row()) == set(an.CSV_FIELDS)


def test_csv_round_trip(tmp_path):
    rows = [
        make_row("shared", 1, notes='first, with a comma and "quotes"'),
        make_row("copy", 2, ups_min=None, ups_median=None, ups_mean=None, start_s_mean=None),
        make_row("copy", 3, ups_min=54.5, load1=0.1),
    ]
    path = tmp_path / "steps.csv"
    an.write_rows(path, rows)
    assert path.read_text().splitlines()[0] == ",".join(an.CSV_FIELDS)
    back = an.read_rows(path)
    assert back == rows
    assert isinstance(back[0]["n"], int)
    assert isinstance(back[0]["sum_pss_kb"], int)
    assert isinstance(back[0]["t_wall"], float)
    assert isinstance(back[0]["ups_min"], float)
    assert back[1]["ups_min"] is None
    assert back[2]["ups_min"] == 54.5


def test_csv_missing_keys_become_none_and_empty_notes(tmp_path):
    path = tmp_path / "partial.csv"
    an.write_rows(path, [{"mode": "x", "n": 2}])
    (row,) = an.read_rows(path)
    assert row["mode"] == "x"
    assert row["n"] == 2
    assert row["sum_pss_kb"] is None
    assert row["t_wall"] is None
    assert row["notes"] == ""


def test_csv_empty_and_unknown_key(tmp_path):
    path = tmp_path / "empty.csv"
    an.write_rows(path, [])
    assert an.read_rows(path) == []
    with pytest.raises(ValueError, match="bogus"):
        an.write_rows(path, [{"mode": "x", "bogus": 1}])


def test_csv_integral_float_in_int_column(tmp_path):
    path = tmp_path / "f.csv"
    an.write_rows(path, [{"mode": "x", "n": 3.0, "sum_pss_kb": 12.0}])
    (row,) = an.read_rows(path)
    assert row["n"] == 3
    assert isinstance(row["n"], int)
    assert row["sum_pss_kb"] == 12


# ------------------------------------------------------------------------- fits


def test_fit_linear_exact_line():
    f = an.fit_linear([0, 1, 2, 3], [5, 7, 9, 11])
    assert f.slope == pytest.approx(2.0)
    assert f.intercept == pytest.approx(5.0)
    assert f.r2 == pytest.approx(1.0)


def test_fit_linear_noisy():
    f = an.fit_linear([1, 2, 3, 4], [2.1, 3.9, 6.2, 7.8])
    assert f.slope == pytest.approx(1.94)
    assert f.intercept == pytest.approx(0.15)
    assert 0.99 < f.r2 < 1.0


def test_fit_linear_uncorrelated_has_low_r2():
    f = an.fit_linear([1, 2, 3, 4], [1, -1, -1, 1])
    assert f.slope == pytest.approx(0.0)
    assert f.r2 == pytest.approx(0.0)


def test_fit_linear_too_few_points():
    assert an.fit_linear([], []) == an.Fit(0.0, 0.0, 0.0)
    assert an.fit_linear([3], [42]) == an.Fit(0.0, 42.0, 0.0)


def test_fit_linear_zero_variance_in_x():
    assert an.fit_linear([2, 2, 2], [1, 2, 6]) == an.Fit(0.0, 3.0, 0.0)


def test_fit_linear_constant_y():
    f = an.fit_linear([1, 2, 3], [7, 7, 7])
    assert f.slope == pytest.approx(0.0)
    assert f.intercept == pytest.approx(7.0)
    assert f.r2 == 1.0


def test_fit_linear_length_mismatch():
    with pytest.raises(ValueError, match="differ in length"):
        an.fit_linear([1, 2], [1])


# ------------------------------------------------------------- marginal / sharing


def test_marginal_costs():
    rows = [make_row(n=n) for n in (4, 1, 2)]  # unordered on purpose
    rows[0]["system_used_kb"] += 3 * 1024  # the jump from 2 to 4 costs 1.5 MB more per instance
    got = an.marginal_costs(rows)
    assert [(g["n_from"], g["n"], g["delta_n"]) for g in got] == [(1, 2, 1), (2, 4, 2)]
    assert got[0]["mode"] == "shared"
    assert got[0]["delta_pss_per_inst_kb"] == PSS_PER_KB
    assert got[0]["delta_system_per_inst_kb"] == PER_KB
    assert got[1]["delta_pss_per_inst_kb"] == PSS_PER_KB
    assert got[1]["delta_system_per_inst_kb"] == PER_KB + 1536


def test_marginal_costs_skips_non_increasing_steps():
    rows = [make_row(n=1), make_row(n=1), make_row(n=3)]
    got = an.marginal_costs(rows)
    assert [(g["n_from"], g["n"]) for g in got] == [(1, 3)]
    assert got[0]["delta_system_per_inst_kb"] == PER_KB
    assert an.marginal_costs([make_row(n=1)]) == []
    assert an.marginal_costs([]) == []


def test_sharing_factor():
    assert an.sharing_factor(3000, 1000) == 3.0
    assert an.sharing_factor(500, 1000) == 0.5
    assert an.sharing_factor(3000, 0) is None
    assert an.sharing_factor(3000, -5) is None


def test_shared_vs_private():
    rows = ramp(ns=(0, 1, 2, 4, 8))
    fits = an.shared_vs_private(rows)
    assert set(fits) == {"system", "pss", "rss"}
    assert fits["system"].intercept == pytest.approx(FIXED_KB)
    assert fits["system"].slope == pytest.approx(PER_KB)
    assert fits["system"].r2 == pytest.approx(1.0)
    assert fits["pss"].slope == pytest.approx(PSS_PER_KB)
    assert fits["pss"].intercept == pytest.approx(0.0, abs=1e-3)
    assert fits["rss"].slope == pytest.approx(RSS_PER_KB)


# ---------------------------------------------------------------- stable n


def test_max_stable_n():
    rows = [
        make_row(n=1, ups_min=60.0),
        make_row(n=2, ups_min=55.0),  # exactly at the floor counts
        make_row(n=3, ups_min=54.99),
        make_row(n=4, ups_min=59.0),  # a later step above the floor counts too
    ]
    assert an.max_stable_n(rows) == 4
    assert an.max_stable_n(rows[:3]) == 2
    assert an.max_stable_n(rows[:3], ups_floor=54.0) == 3
    assert an.max_stable_n(rows[:3], ups_floor=61.0) == 0


def test_max_stable_n_none_ups_is_stable_and_empty():
    rows = [make_row(n=1, ups_min=30.0), make_row(n=5, ups_min=None)]
    assert an.max_stable_n(rows) == 5
    assert an.max_stable_n([make_row(n=2, ups_min=10.0)]) == 0
    assert an.max_stable_n([]) == 0
    assert an.max_stable_n([{"n": 7}]) == 7  # no ups_min key at all


# ------------------------------------------------------------------------ table


def test_markdown_table_values():
    rows = ramp("shared", ns=(1, 2, 4), ups_min=58.5)
    rows[-1]["ups_min"] = 50.0
    table = an.markdown_table({"shared": rows})
    lines = table.splitlines()
    assert lines[0].startswith("| mode | max n | max stable n |")
    assert lines[1] == "|" + "|".join(["---"] * 10) + "|"
    cells = [c.strip() for c in lines[2].strip("|").split("|")]
    assert cells == [
        "shared",
        "4",  # largest n measured
        "2",  # n=4 ran at 50 UPS, under the 55 floor
        "1500.0",  # RSS per instance at n=4
        "900.0",  # PSS per instance
        "1024.0",  # mean marginal system cost
        "50.0",  # ups_min at max n
        "2048.0",  # fixed MB
        "1024.0",  # per-instance MB
        f"{(RSS_PER_KB * 4) / (FIXED_KB + PER_KB * 4):.2f}",
    ]
    assert cells[-1] == "0.98"
    assert table.endswith("\n")


def test_markdown_table_several_modes_and_floor():
    table = an.markdown_table(
        {"a": ramp("a", ns=(1, 2), ups_min=57.0), "b": ramp("b", ns=(1, 2), ups_min=57.0)},
        ups_floor=58.0,
    )
    lines = table.splitlines()
    assert len(lines) == 4
    assert lines[2].startswith("| a | 2 | 0 |")
    assert lines[3].startswith("| b | 2 | 0 |")


def test_markdown_table_missing_values():
    one = make_row("solo", 1, ups_min=None, system_used_kb=0)
    zero = make_row("base", 0, ups_min=None)
    table = an.markdown_table({"solo": [one], "base": [zero], "none": []})
    solo, base, none = (
        [c.strip() for c in ln.strip("|").split("|")] for ln in table.splitlines()[2:]
    )
    # single step: no marginal cost, no ups, no sharing factor (system delta is 0)
    assert solo[:3] == ["solo", "1", "1"]
    assert solo[5] == "-"
    assert solo[6] == "-"
    assert solo[9] == "-"
    assert solo[3] == "1500.0"
    assert solo[4] == "900.0"
    # n = 0: no per-instance figures
    assert base[:3] == ["base", "0", "0"]
    assert base[3] == "-"
    assert base[4] == "-"
    assert none == ["none", "0", "0", "-", "-", "-", "-", "-", "-", "-"]
