from __future__ import annotations

import csv
import json
import os
import subprocess
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from live import perf


def _report(d: Path, name: str, flat_extra: dict[str, Any] | None = None, **rep: Any) -> Path:
    p = d / name / "report.json"
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(json.dumps({**(flat_extra or {}), **rep}))
    return p


def _git_run(repo: Path, *args: str, env: dict[str, str] | None = None) -> str:
    full_env = {**os.environ, **(env or {})}
    out = subprocess.run(
        ["git", "-C", str(repo), *args],
        capture_output=True,
        text=True,
        check=True,
        env=full_env,
    )
    return out.stdout.strip()


def _commit(repo: Path, filename: str, content: str, when: str) -> str:
    (repo / filename).write_text(content)
    _git_run(repo, "add", filename)
    env = {"GIT_AUTHOR_DATE": when, "GIT_COMMITTER_DATE": when}
    _git_run(repo, "commit", "-m", f"add {filename}", env=env)
    return _git_run(repo, "rev-parse", "HEAD")


def _init_repo(repo: Path) -> None:
    repo.mkdir(parents=True, exist_ok=True)
    _git_run(repo, "init", "-b", "main")
    _git_run(repo, "config", "user.name", "Test")
    _git_run(repo, "config", "user.email", "test@example.com")


def _local_iso(y: int, mo: int, d: int, h: int, mi: int, s: int) -> str:
    return datetime(y, mo, d, h, mi, s).astimezone().isoformat()


def _utc_iso(y: int, mo: int, d: int, h: int, mi: int, s: int) -> str:
    return datetime(y, mo, d, h, mi, s).astimezone().astimezone(UTC).strftime("%Y-%m-%dT%H:%M:%SZ")


def test_provenance_names_this_commit() -> None:
    class A:
        seed = 7
        through = "M3"

    p = perf.provenance(A())
    assert len(p["git_commit"]) == 40
    assert p["seed"] == 7 and p["through"] == "M3"
    assert isinstance(p["git_dirty"], bool)


def test_collect_rows_and_csv(tmp_path: Path) -> None:
    _report(
        tmp_path,
        "run-1",
        {"git_commit": "a" * 40, "seed": 424242, "through": "M3"},
        milestone_ticks={"M1": 10, "M3": 30},
        furthest_milestone="M3",
        recoveries=[{}, {}],
        wall_seconds=5.0,
    )
    _report(tmp_path, "run-2")  # an old report with no provenance still loads
    (tmp_path / "run-3").mkdir()
    (tmp_path / "run-3" / "report.json").write_text("{half")
    rows = perf.collect(tmp_path)
    assert [r["run"] for r in rows] == ["run-1", "run-2"]
    assert rows[0]["commit"] == "a" * 10 and rows[0]["M3"] == 30 and rows[0]["recoveries"] == 2
    assert rows[0]["commit_inferred"] == 0
    assert rows[1]["commit"] == ""
    perf.write_csv(rows, tmp_path / "o.csv")
    assert (tmp_path / "o.csv").read_text().startswith("run,commit,dirty")


def test_nested_report_shape_and_checkpoint_fields(tmp_path: Path) -> None:
    p = tmp_path / "run-9" / "report.json"
    p.parent.mkdir()
    p.write_text(
        json.dumps(
            {
                "mission": "speedrun-m5",
                "git_commit": "b" * 40,
                "git_dirty": True,
                "seed": 0,
                "fast": 10,
                "wall_seconds": 42.5,
                "from_checkpoint": {
                    "dir": "/tmp/checkpoints/M1-run-20261213-213438",
                    "milestone": "M1",
                    "run_id": "run-20261213-213438",
                    "fast": 10,
                    "pristine": False,
                    "skipped_steps": 25,
                },
                "report": {
                    "milestone_ticks": {"M1": 5, "M2": 20},
                    "plan": {"asked_through": "M5"},
                    "stopped_at": "m3-0010-place",
                    "recoveries": [{"attempt": 1}],
                },
            }
        )
    )
    r = perf.row(p)
    assert r["M1"] == 5 and r["M2"] == 20
    assert r["commit"] == "b" * 10 and r["dirty"] is True
    assert r["seed"] == 0
    assert r["through"] == "M5"
    assert r["fast"] == 10
    assert r["from_checkpoint"] == "M1:run-20261213-213438"
    assert r["wall_seconds"] == 42.5
    assert r["stopped_at"] == "m3-0010-place"
    assert r["recoveries"] == 1
    assert set(r) == set(perf.FIELDS)


def test_fast_column_is_the_runs_game_speed_or_empty(tmp_path: Path) -> None:
    _report(
        tmp_path,
        "run-a",
        {"fast": 8, "through": "M3"},
        milestone_ticks={"M1": 11, "M10": 99},
    )
    _report(tmp_path, "run-b", {"fast": None, "pristine": True})
    _report(tmp_path, "run-c")
    rows = {r["run"]: r for r in perf.collect(tmp_path)}
    assert rows["run-a"]["fast"] == 8
    assert rows["run-b"]["fast"] == "" and rows["run-c"]["fast"] == ""
    assert rows["run-a"]["M1"] == 11 and rows["run-a"]["M10"] == 99
    assert rows["run-a"]["through"] == "M3" and rows["run-a"]["furthest"] == ""
    assert set(rows["run-a"]) == set(perf.FIELDS)
    perf.write_csv(list(rows.values()), tmp_path / "o.csv")
    header, first = (tmp_path / "o.csv").read_text().splitlines()[:2]
    assert ",through,fast,furthest," in header
    assert first.split(",")[header.split(",").index("fast")] == "8"


def test_backfill_infers_from_first_parent_and_never_overwrites(tmp_path: Path) -> None:
    repo = tmp_path / "repo"
    _init_repo(repo)
    c1 = _commit(repo, "a.txt", "1", _local_iso(2026, 6, 15, 10, 0, 0))
    # Side branch commit at 10:30 merged at 11:00: --first-parent should NOT pick side commit
    _git_run(repo, "checkout", "-b", "side")
    _commit(repo, "side.txt", "s", _local_iso(2026, 6, 15, 10, 30, 0))
    _git_run(repo, "checkout", "main")
    env_merge = {
        "GIT_AUTHOR_DATE": _utc_iso(2026, 6, 15, 11, 0, 0),
        "GIT_COMMITTER_DATE": _utc_iso(2026, 6, 15, 11, 0, 0),
    }
    _git_run(repo, "merge", "--no-ff", "side", "-m", "merge side", env=env_merge)
    c2 = _git_run(repo, "rev-parse", "HEAD")
    c3 = _commit(repo, "b.txt", "3", _local_iso(2026, 6, 15, 12, 0, 0))

    runs = tmp_path / "runs"
    _report(runs, "run-20260615-095959")  # before first commit -> no match
    _report(runs, "run-20260615-104500")  # after side (10:30), before merge -> must match c1
    _report(runs, "run-20260615-110000")  # exact match to UTC-stamped merge c2
    _report(runs, "run-20260615-123000", {"git_commit": "deadbeef99" + "0" * 30})  # stamped
    _report(runs, "run-20260615-130000")  # after c3 -> matches c3
    _report(runs, "run-notatimestamp")  # unparseable id -> no match

    plain = {r["run"]: r for r in perf.collect(runs, backfill=False, repo=repo)}
    assert plain["run-20260615-104500"]["commit"] == ""
    assert plain["run-20260615-104500"]["commit_inferred"] == 0

    filled = {r["run"]: r for r in perf.collect(runs, backfill=True, repo=repo)}
    assert filled["run-20260615-095959"]["commit"] == ""
    assert filled["run-20260615-095959"]["commit_inferred"] == 0
    assert filled["run-20260615-104500"]["commit"] == c1[:10]
    assert filled["run-20260615-104500"]["commit_inferred"] == 1
    assert filled["run-20260615-110000"]["commit"] == c2[:10]
    assert filled["run-20260615-110000"]["commit_inferred"] == 1
    assert filled["run-20260615-123000"]["commit"] == "deadbeef99"
    assert filled["run-20260615-123000"]["commit_inferred"] == 0
    assert filled["run-20260615-130000"]["commit"] == c3[:10]
    assert filled["run-20260615-130000"]["commit_inferred"] == 1
    assert filled["run-notatimestamp"]["commit"] == ""
    assert filled["run-notatimestamp"]["commit_inferred"] == 0


def test_filter_rows_defaults_to_newest_seed_and_supports_filters(tmp_path: Path) -> None:
    _report(tmp_path, "run-20260615-010000", {"seed": 111, "through": "M3", "fast": None})
    _report(tmp_path, "run-20260615-020000", {"seed": 222, "through": "M3", "fast": 10})
    _report(tmp_path, "run-20260615-030000", {"seed": 222, "through": "M5", "fast": None})
    _report(tmp_path, "run-20260615-040000", {"seed": 222, "through": "M3", "fast": 8})

    rows = perf.collect(tmp_path)
    # Default: same seed as newest run (222)
    default_runs = [r["run"] for r in perf.filter_rows(rows)]
    assert default_runs == [
        "run-20260615-020000",
        "run-20260615-030000",
        "run-20260615-040000",
    ]
    assert [r["run"] for r in perf.filter_rows(rows, seed=111)] == ["run-20260615-010000"]
    assert len(perf.filter_rows(rows, seed="all")) == 4
    assert [r["run"] for r in perf.filter_rows(rows, through="m5")] == ["run-20260615-030000"]
    assert [r["run"] for r in perf.filter_rows(rows, fast="10")] == ["run-20260615-020000"]
    assert [r["run"] for r in perf.filter_rows(rows, fast="none")] == ["run-20260615-030000"]
    assert [r["run"] for r in perf.filter_rows(rows, fast="true")] == [
        "run-20260615-020000",
        "run-20260615-040000",
    ]
    assert [r["run"] for r in perf.filter_rows(rows, through="M3", fast="8")] == [
        "run-20260615-040000"
    ]


def test_plot_git_order_milestones_dirty_hollow_stops_and_second_panel(tmp_path: Path) -> None:
    import matplotlib.pyplot as plt

    repo = tmp_path / "repo"
    _init_repo(repo)
    c1 = _commit(repo, "f1", "1", _local_iso(2026, 6, 15, 10, 0, 0))
    c2 = _commit(repo, "f2", "2", _local_iso(2026, 6, 15, 11, 0, 0))
    c3 = _commit(repo, "f3", "3", _local_iso(2026, 6, 15, 12, 0, 0))

    # Intentionally scramble file order vs git order: run-1 is c3, run-2 is c1, run-3 is c2
    runs = tmp_path / "runs"
    _report(
        runs,
        "run-20260615-120500",
        {"git_commit": c3, "git_dirty": False, "seed": 42, "through": "M10"},
        milestone_ticks={"M1": 100, "M5": 500, "M10": 1000},
        wall_seconds=30.0,
        recoveries=[],
    )
    _report(
        runs,
        "run-20260615-121000",
        {"git_commit": c1, "git_dirty": True, "seed": 42, "through": "M10"},
        milestone_ticks={"M1": 150, "M5": 600},
        stopped_at="m6-0123-place",
        wall_seconds=10.0,
        recoveries=[{}, {}, {}],
    )
    _report(
        runs,
        "run-20260615-121500",
        {"git_commit": c2, "git_dirty": False, "seed": 42, "through": "M10"},
        milestone_ticks={"M1": 120, "M4": 800},
        stopped_at="m9-0400-wait",
        wall_seconds=20.0,
        recoveries=[{}],
    )

    rows = perf.collect(runs)
    ordered = perf.order_by_git(rows, repo=repo)
    assert [r["commit"] for r in ordered] == [c1[:10], c2[:10], c3[:10]]

    fig = perf.make_figure(rows, repo=repo)
    try:
        # 2 main panels + 1 twin axis for recoveries
        assert len(fig.axes) == 3
        ax_top, ax_bot, ax_rec = fig.axes

        # X-axis labels are in git commit order (c1, c2, c3), not file order (c3, c1, c2)
        assert [t.get_text() for t in ax_bot.get_xticklabels()] == [c1[:10], c2[:10], c3[:10]]

        # Exactly the milestones present in the data, in canonical order
        assert [line.get_label() for line in ax_top.lines] == ["M1", "M5", "M4", "M10"]

        # Dirty run (c1) has hollow markers (empty facecolors) and clean runs have filled markers
        hollow_collections = [col for col in ax_top.collections if len(col.get_facecolors()) == 0]
        filled_collections = [col for col in ax_top.collections if len(col.get_facecolors()) > 0]
        assert len(hollow_collections) >= 2  # M1 and M5 both have a dirty point at x=0
        assert len(filled_collections) >= 1

        # Early-stop markers ("stopped early") exist at x=0 (c1) and x=1 (c2)
        stop_cols = [col for col in ax_top.collections if col.get_label() == "stopped early"]
        assert len(stop_cols) == 1
        assert [int(pt[0]) for pt in stop_cols[0].get_offsets()] == [0, 1]

        # Legend includes dirty tree and stopped early
        legend_texts = [t.get_text() for t in ax_top.get_legend().get_texts()]
        assert "dirty tree" in legend_texts
        assert "stopped early" in legend_texts

        # Second panel plots wall_seconds and recoveries in git order
        assert list(ax_bot.lines[0].get_ydata()) == [10.0, 20.0, 30.0]
        assert list(ax_rec.lines[0].get_ydata()) == [3.0, 1.0, 0.0]
    finally:
        plt.close(fig)

    out_png = tmp_path / "out.png"
    perf.plot(rows, out_png, repo=repo)
    assert out_png.read_bytes().startswith(b"\x89PNG")


def test_main_cli_end_to_end_and_empty_plot(tmp_path: Path, monkeypatch) -> None:
    monkeypatch.chdir(tmp_path)  # CLI paths must lie in the checkout or the cwd
    repo = tmp_path / "repo"
    _init_repo(repo)
    c1 = _commit(repo, "x.txt", "1", _local_iso(2026, 6, 15, 10, 0, 0))

    runs = tmp_path / "runs"
    _report(
        runs,
        "run-20260615-100500",
        {"seed": 424242, "through": "M3", "fast": 10},
        milestone_ticks={"M1": 50},
        wall_seconds=12.0,
        recoveries=[],
    )
    _report(
        runs,
        "run-20260615-101000",
        {"seed": 999999, "through": "M3", "fast": 10},
        milestone_ticks={"M1": 60},
    )
    _report(
        runs,
        "run-20260615-101500",
        {"seed": 424242, "through": "M3", "fast": None},
        milestone_ticks={"M1": 40},
        wall_seconds=25.0,
        recoveries=[],
    )

    out = tmp_path / "perf_out"
    rc = perf.main(
        [
            str(runs),
            str(out),
            "--backfill",
            "--fast",
            "10",
            "--through",
            "M3",
            "--repo",
            str(repo),
        ]
    )
    assert rc == 0
    with out.with_suffix(".csv").open() as f:
        csv_rows = list(csv.DictReader(f))
    assert len(csv_rows) == 1
    assert csv_rows[0]["run"] == "run-20260615-100500"
    assert csv_rows[0]["commit"] == c1[:10]
    assert csv_rows[0]["commit_inferred"] == "1"
    assert out.with_suffix(".png").read_bytes().startswith(b"\x89PNG")

    # Empty plot should not crash
    empty_png = tmp_path / "empty.png"
    perf.plot([], empty_png, repo=repo)
    assert empty_png.read_bytes().startswith(b"\x89PNG")
