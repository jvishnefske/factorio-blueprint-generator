import json

from live import perf


def _report(d, name, flat_extra=None, **rep):
    p = d / name / "report.json"
    p.parent.mkdir(parents=True)
    p.write_text(json.dumps({**(flat_extra or {}), **rep}))


def test_provenance_names_this_commit(tmp_path):
    class A:
        seed = 7
        through = "M3"

    p = perf.provenance(A())
    assert len(p["git_commit"]) == 40
    assert p["seed"] == 7 and p["through"] == "M3"
    assert isinstance(p["git_dirty"], bool)


def test_collect_rows_and_csv(tmp_path):
    _report(tmp_path, "run-1", {"git_commit": "a" * 40, "seed": 424242, "through": "M3"},
            milestone_ticks={"M1": 10, "M3": 30}, furthest_milestone="M3",
            recoveries=[{}, {}], wall_seconds=5.0)  # fmt: skip
    _report(tmp_path, "run-2")  # an old report with no provenance still loads
    (tmp_path / "run-3").mkdir()
    (tmp_path / "run-3" / "report.json").write_text("{half")
    rows = perf.collect(tmp_path)
    assert [r["run"] for r in rows] == ["run-1", "run-2"]
    assert rows[0]["commit"] == "a" * 10 and rows[0]["M3"] == 30 and rows[0]["recoveries"] == 2
    assert rows[1]["commit"] == ""
    perf.write_csv(rows, tmp_path / "o.csv")
    assert (tmp_path / "o.csv").read_text().startswith("run,commit,dirty")


def test_nested_report_shape(tmp_path):
    p = tmp_path / "run-9" / "report.json"
    p.parent.mkdir()
    p.write_text(json.dumps({"report": {"milestone_ticks": {"M1": 5}}}))
    assert perf.row(p)["M1"] == 5


def test_fast_column_is_the_runs_game_speed_or_empty(tmp_path):
    _report(tmp_path, "run-a", {"fast": 8, "through": "M3"},
            milestone_ticks={"M1": 11, "M10": 99})  # fmt: skip
    _report(tmp_path, "run-b", {"fast": None, "pristine": True})
    _report(tmp_path, "run-c")
    rows = {r["run"]: r for r in perf.collect(tmp_path)}
    assert rows["run-a"]["fast"] == 8
    assert rows["run-b"]["fast"] == "" and rows["run-c"]["fast"] == ""
    # the milestone columns still line up after the new column
    assert rows["run-a"]["M1"] == 11 and rows["run-a"]["M10"] == 99
    assert rows["run-a"]["through"] == "M3" and rows["run-a"]["furthest"] == ""
    assert set(rows["run-a"]) == set(perf.FIELDS)
    perf.write_csv(list(rows.values()), tmp_path / "o.csv")
    header, first = (tmp_path / "o.csv").read_text().splitlines()[:2]
    assert ",through,fast,furthest," in header
    assert first.split(",")[header.split(",").index("fast")] == "8"
