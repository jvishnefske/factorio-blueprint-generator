"""az/real/measure.py: the pure R0 analysis."""

from __future__ import annotations

import json

import pytest

from az.real import measure as me


def jline(step, t0, t1, status="verified", attempts=1):
    return json.dumps(
        {"step": step, "status": status, "tick0": t0, "tick1": t1, "attempts": attempts}
    )


def make_run(root, name, ticks, m3, complete=True, recoveries=0, control=800):
    d = root / name
    d.mkdir()
    lines = [jline(f"s{i}", control + t - 5, control + t) for i, t in enumerate(ticks)]
    lines.insert(1, jline("s1", 0, 0, status="failed"))  # a failed attempt, then the retry
    lines.append("not json")
    (d / "journal.jsonl").write_text("\n".join(lines) + "\n")
    rep = {
        "complete": complete,
        "milestone_ticks": {"M1": control + 100, "M2": control + 500, "M3": m3},
        "recoveries": [{}] * recoveries,
        "wall_seconds": 12.0,
        "pristine": True,
    }
    (d / "report.json").write_text(json.dumps(rep))
    return d


def test_load_journal_keeps_the_last_entry_per_step(tmp_path):
    p = tmp_path / "j.jsonl"
    p.write_text(
        "\n".join([jline("a", 1, 2, "failed"), jline("a", 3, 4), "", "{bad", jline("b", 5, 6)])
    )
    rows = me.load_journal(p)
    assert [r["step"] for r in rows] == ["a", "b"] and rows[0]["status"] == "verified"
    assert rows[0]["tick1"] == 4


def test_first_control_tick_and_ticks_by_step(tmp_path):
    p = tmp_path / "j.jsonl"
    p.write_text(jline("a", 829, 900) + "\n" + jline("b", 900, 950, "failed") + "\n")
    rows = me.load_journal(p)
    assert me.first_control_tick(rows) == 829
    assert me.milestone_steps(rows) == {"a": 900}


def test_compare_runs_counts_identical_steps_and_the_first_divergence():
    got = me.compare_runs(
        {
            "r1": {"a": 1, "b": 5, "c": 9, "only1": 1},
            "r2": {"a": 1, "b": 6, "c": 9},
            "r3": {"a": 1, "b": 5, "c": 12},
        }
    )
    assert got["common_steps"] == 3 and got["identical_steps"] == 1
    assert got["first_divergence"] == "b" and got["max_spread_ticks"] == 3
    assert got["spread_by_step"] == {"a": 0, "b": 1, "c": 3}


def test_compare_runs_all_identical():
    got = me.compare_runs({"a": {"x": 1}, "b": {"x": 1}})
    assert got["identical_steps"] == 1 and got["first_divergence"] is None


def test_summarize_ticks_units():
    s = me.summarize_ticks("M3", [600.0, 660.0, 720.0])
    assert s["mean_s"] == 11.0 and s["min_s"] == 10.0 and s["max_s"] == 12.0
    assert s["std_ticks"] == 60.0 and not s["identical"] and s["n"] == 3
    assert me.summarize_ticks("x", [5.0, 5.0])["identical"]


def test_r0_table_end_to_end(tmp_path):
    a = make_run(tmp_path, "run1", [10, 20, 30], m3=1000)
    b = make_run(tmp_path, "run2", [10, 25, 30], m3=1090, recoveries=2)
    c = make_run(tmp_path, "run3", [10, 20, 30], m3=None, complete=False)
    table = me.r0_table([a, b, c])
    rows = {r["run"]: r for r in table["rows"]}
    assert rows["run2"]["recoveries"] == 2 and rows["run1"]["M3_since_control"] == 195
    assert rows["run3"]["complete"] is False
    m3 = table["summary"]["M3_since_control"]
    assert m3["n"] == 2 and m3["mean_ticks"] == pytest.approx(240.0)
    assert table["compare"]["first_divergence"] == "s1"


def test_cli_writes_json_and_csv(tmp_path, capsys, monkeypatch):
    from az.real import measure

    root = tmp_path / "r0"
    root.mkdir()
    make_run(root, "run1", [10, 20], m3=900)
    make_run(root, "run2", [10, 21], m3=910)
    monkeypatch.setattr("factorio_bot.safepath.SCRATCH_ROOT", str(tmp_path))
    out = tmp_path / "out"
    assert measure.main(["r0", str(root), "--out", str(out)]) == 0
    assert (out / "r0.json").exists() and (out / "r0.csv").read_text().startswith("run,")
    assert "M3" in capsys.readouterr().out
    me.write_csv(tmp_path / "empty.csv", [])
    assert not (tmp_path / "empty.csv").exists()


def test_first_researched_bisects_and_returns_the_bracket():
    calls = []

    def dump(p):
        calls.append(p)
        n = int(p)
        return {
            "researched": ["automation", "electric-mining-drill"] if n >= 6 else ["automation"],
            "ticks": n * 1000,
            "progress": 0.5,
            "current": "electric-mining-drill",
        }

    saves = [str(i) for i in range(10)]
    got = me.first_researched(saves, {"automation", "electric-mining-drill"}, dump)
    assert (got["lo"], got["hi"]) == (5000, 6000)
    assert got["prev"]["progress"] == 0.5
    assert len(calls) < 10  # bisection, not a scan


def test_first_researched_edges():
    def dump_yes(p):
        return {"researched": ["a"], "ticks": 10}

    assert me.first_researched([], {"a"}, dump_yes) is None
    assert me.first_researched(["x"], {"b"}, dump_yes) is None
    first = me.first_researched(["x", "y"], {"a"}, dump_yes)
    assert first["lo"] is None and first["hi"] == 10 and first["prev"] is None


def test_extrapolate_finish_from_two_readings():
    a = {"ticks": 1000, "progress": 0.5, "current": "t"}
    b = {"ticks": 1600, "progress": 0.8, "current": "t"}
    assert me.extrapolate_finish(a, b, (1600, 3000)) == pytest.approx(2000.0)
    assert me.extrapolate_finish(a, b, (1600, 1900)) is None  # outside the bracket
    assert me.extrapolate_finish(None, b, (0, 9)) is None
    assert me.extrapolate_finish(a, {**b, "current": "other"}, (0, 9999)) is None
    assert me.extrapolate_finish(a, {**b, "progress": 0.5}, (0, 9999)) is None
    assert me.extrapolate_finish(a, {**b, "progress": 1.0}, (0, 9999)) is None


def test_first_researched_also_returns_the_reading_before_the_previous():
    def dump(p):
        n = int(p)
        return {"researched": ["a"] if n >= 4 else [], "ticks": n * 100, "progress": n / 10}

    got = me.first_researched([str(i) for i in range(6)], {"a"}, dump)
    assert got["prev"]["ticks"] == 300 and got["prev2"]["ticks"] == 200


def test_finish_ticks_counts_from_control_and_skips_unrefined_runs():
    got = me.finish_ticks(
        {
            "run1": {"control_tick": 100, "bracket": {"finish_tick_estimate": 1100.0}},
            "run2": {"control_tick": 100, "bracket": {"finish_tick_estimate": None}},
            "run3": {"control_tick": 100, "bracket": None},
        }
    )
    assert got == {"run1": 1000.0}


def test_cli_adds_the_refined_finish_when_brackets_exist(tmp_path, capsys, monkeypatch):
    root = tmp_path / "r0b"
    root.mkdir()
    make_run(root, "run1", [10, 20], m3=900)
    make_run(root, "run2", [10, 21], m3=910)
    (root / "r0-brackets.json").write_text(
        json.dumps(
            {
                "run1": {"control_tick": 5, "bracket": {"finish_tick_estimate": 605.0}},
                "run2": {"control_tick": 5, "bracket": {"finish_tick_estimate": 665.0}},
            }
        )
    )
    monkeypatch.setattr("factorio_bot.safepath.SCRATCH_ROOT", str(tmp_path))
    assert me.main(["r0", str(root)]) == 0
    out = json.loads(capsys.readouterr().out)
    assert out["finish"]["mean_ticks"] == 630.0 and out["finish"]["n"] == 2
