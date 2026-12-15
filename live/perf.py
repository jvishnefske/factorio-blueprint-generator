"""Per-commit performance history of speedrun runs.

`provenance()` is stamped into every run report; `main()` turns a pile of
`report.json` files into one CSV row per run and, if matplotlib is present,
a two-panel plot of milestone game ticks and wall time / recoveries ordered
by git commit.
"""

from __future__ import annotations

import argparse
import csv
import json
import re
import subprocess
import sys
from datetime import datetime
from pathlib import Path
from typing import Any

REPO = Path(__file__).resolve().parent.parent
if str(REPO) not in sys.path:
    sys.path.insert(0, str(REPO))
#: The scratch tree live runs are recorded under (the default `runs` is in it).
SCRATCH_ROOT = Path.home() / ".hermes" / "cache" / "scratch"
MILESTONES: tuple[str, ...] = ("M1", "M2", "M3", "M5", "M6", "M7", "M8", "M4", "M9", "M10")
FIELDS: list[str] = [
    "run", "commit", "dirty", "commit_inferred", "seed", "through", "fast",
    "furthest", "stopped_at", "from_checkpoint",
    "wall_seconds", "game_ticks", "recoveries", "verified_steps", "total_steps",
    *MILESTONES,
]  # fmt: skip
_RUN_TS_RE = re.compile(r"^run-(\d{8}-\d{6})(?:\D|$)")
_FAST_OFF = {"none", "off", "false", "0", "pristine", ""}
_FAST_ON = {"true", "yes", "on", "only"}


def _git(*args: str, repo: Path | None = None) -> str:
    # The checkout is the child's working directory, never an argv element:
    # git's argv holds only the fixed subcommands of this module.
    out = subprocess.run(
        ["git", *args], cwd=repo or REPO, capture_output=True, text=True, check=False
    )
    return out.stdout.strip() if out.returncode == 0 else ""


def provenance(args: Any = None) -> dict[str, Any]:
    """Commit, dirty flag, seed, through and argv of this run."""
    return {
        "git_commit": _git("rev-parse", "HEAD") or None,
        "git_dirty": bool(_git("status", "--porcelain", "--untracked-files=no")),
        "seed": getattr(args, "seed", None),
        "through": getattr(args, "through", None),
        "argv": list(sys.argv),
    }


def _pick(*vals: Any) -> Any:
    for v in vals:
        if v is not None:
            return v
    return ""


def _checkpoint_label(fc: Any) -> str:
    if not fc:
        return ""
    if isinstance(fc, dict):
        ms = fc.get("milestone") or ""
        rid = fc.get("run_id") or ""
        if ms and rid:
            return f"{ms}:{rid}"
        if ms or rid:
            return str(ms or rid)
        return Path(fc["dir"]).name if fc.get("dir") else ""
    return str(fc)


def row(path: Path) -> dict[str, Any]:
    data = json.loads(path.read_text())
    rep = data["report"] if isinstance(data.get("report"), dict) else data
    ticks = rep.get("milestone_ticks") or {}
    plan = rep.get("plan") if isinstance(rep.get("plan"), dict) else {}
    commit = _pick(data.get("git_commit"), rep.get("git_commit"))
    fc = data.get("from_checkpoint")
    if fc is None:
        fc = rep.get("from_checkpoint")
    return {
        "run": path.parent.name,
        "commit": str(commit)[:10] if commit else "",
        "dirty": _pick(data.get("git_dirty"), rep.get("git_dirty")),
        "commit_inferred": 0,
        "seed": _pick(data.get("seed"), rep.get("seed")),
        "through": _pick(data.get("through"), rep.get("through"), plan.get("asked_through")),
        "fast": _pick(data.get("fast"), rep.get("fast")),
        "furthest": _pick(rep.get("furthest_milestone"), data.get("furthest_milestone")),
        "stopped_at": _pick(rep.get("stopped_at"), data.get("stopped_at")),
        "from_checkpoint": _checkpoint_label(fc),
        "wall_seconds": _pick(rep.get("wall_seconds"), data.get("wall_seconds")),
        "game_ticks": _pick(rep.get("game_ticks"), data.get("game_ticks")),
        "recoveries": len(rep.get("recoveries") or []),
        "verified_steps": _pick(rep.get("verified_steps"), data.get("verified_steps")),
        "total_steps": _pick(rep.get("total_steps"), data.get("total_steps")),
        **{m: ("" if ticks.get(m) is None else ticks[m]) for m in MILESTONES},
    }


def _parse_run_time(run_id: str) -> datetime | None:
    m = _RUN_TS_RE.match(run_id)
    if not m:
        return None
    try:
        return datetime.strptime(m.group(1), "%Y%m%d-%H%M%S").astimezone()
    except ValueError:
        return None


def _first_parent_log(repo: Path | None = None) -> list[tuple[str, datetime]]:
    text = _git("log", "--first-parent", "--format=%H %cI", repo=repo)
    out: list[tuple[str, datetime]] = []
    for line in text.splitlines():
        parts = line.split(None, 1)
        if len(parts) != 2:
            continue
        try:
            out.append((parts[0], datetime.fromisoformat(parts[1])))
        except ValueError:
            continue
    return out


def backfill_commits(rows: list[dict[str, Any]], repo: Path | None = None) -> list[dict[str, Any]]:
    """Infer missing commits from run-YYYYMMDD-HHMMSS against first-parent git log."""
    history = _first_parent_log(repo=repo)
    out: list[dict[str, Any]] = []
    for r in rows:
        item = dict(r)
        if not item.get("commit"):
            ts = _parse_run_time(str(item.get("run") or ""))
            if ts is not None:
                for sha, cdt in history:
                    if cdt <= ts:
                        item["commit"] = sha[:10]
                        item["commit_inferred"] = 1
                        break
        out.append(item)
    return out


def collect(
    runs_dir: Path, *, backfill: bool = False, repo: Path | None = None
) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    for p in sorted(runs_dir.glob("run-*/report.json")):
        try:
            rows.append(row(p))
        except (ValueError, OSError):
            continue  # a half-written report is not a data point
    return backfill_commits(rows, repo=repo) if backfill else rows


def _match_fast(row_fast: Any, spec: str | int | float | bool) -> bool:
    if isinstance(spec, bool):
        return (row_fast != "") if spec else (row_fast == "")
    text = str(spec).strip().lower()
    if text in {"any", "all"}:
        return True
    if text in _FAST_OFF:
        return row_fast == ""
    if text in _FAST_ON:
        return row_fast != ""
    if row_fast == "":
        return False
    try:
        return float(row_fast) == float(text)
    except (TypeError, ValueError):
        return str(row_fast).strip().lower() == text


def filter_rows(
    rows: list[dict[str, Any]],
    *,
    seed: str | int | None = None,
    through: str | None = None,
    fast: str | int | float | bool | None = None,
) -> list[dict[str, Any]]:
    """Keep comparable runs; default seed matches the newest run."""
    if not rows:
        return []
    out = list(rows)
    if seed is None:
        newest = max(out, key=lambda r: str(r.get("run") or ""))
        target = str(newest.get("seed", ""))
        out = [r for r in out if str(r.get("seed", "")) == target]
    elif str(seed).strip().lower() not in {"all", "any"}:
        target = str(seed)
        out = [r for r in out if str(r.get("seed", "")) == target]
    if through is not None:
        want = through.strip().upper()
        out = [r for r in out if str(r.get("through", "")).strip().upper() == want]
    if fast is not None:
        out = [r for r in out if _match_fast(r.get("fast", ""), fast)]
    return out


def order_by_git(rows: list[dict[str, Any]], repo: Path | None = None) -> list[dict[str, Any]]:
    """Order rows oldest-to-newest by git commit; unknown commits stay at the end."""
    if not rows:
        return []
    commits = _git("log", "--first-parent", "--reverse", "--format=%H", repo=repo).splitlines()
    rank = {sha[:10]: i for i, sha in enumerate(commits) if sha}
    wanted = {str(r.get("commit") or "")[:10] for r in rows if r.get("commit")}
    if wanted - set(rank):
        all_commits = _git(
            "log", "--all", "--date-order", "--reverse", "--format=%H", repo=repo
        ).splitlines()
        rank = {sha[:10]: i for i, sha in enumerate(all_commits) if sha}

    def _key(pair: tuple[int, dict[str, Any]]) -> tuple[int, int, str, int]:
        idx, r = pair
        c = str(r.get("commit") or "")[:10]
        if c and c in rank:
            return (0, rank[c], str(r.get("run") or ""), idx)
        return (1, idx, str(r.get("run") or ""), idx)

    return [r for _, r in sorted(enumerate(rows), key=_key)]


def write_csv(rows: list[dict[str, Any]], out: Path) -> None:
    with out.open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=FIELDS)
        w.writeheader()
        w.writerows(rows)


def _is_dirty(r: dict[str, Any]) -> bool:
    v = r.get("dirty")
    return v is True or (isinstance(v, str) and v.strip().lower() in {"true", "1", "yes"})


def _stop_y(r: dict[str, Any]) -> float:
    vals = [float(r[m]) for m in MILESTONES if r.get(m, "") != "" and r.get(m) is not None]
    if vals:
        return max(vals)
    gt = r.get("game_ticks", "")
    return float(gt) if gt != "" and gt is not None else 0.0


def _plot_series(
    ax: Any,
    ordered: list[dict[str, Any]],
    key: str,
    *,
    label: str,
    color: Any = None,
    linestyle: str = "-",
    marker: str = "o",
) -> bool:
    pts = [
        (i, float(r[key]), _is_dirty(r))
        for i, r in enumerate(ordered)
        if r.get(key, "") != "" and r.get(key) is not None
    ]
    if not pts:
        return False
    (line,) = ax.plot(
        [x for x, _, _ in pts],
        [y for _, y, _ in pts],
        color=color,
        linestyle=linestyle,
        label=label,
    )
    c = line.get_color()
    for is_dirty in (False, True):
        sub = [(x, y) for x, y, d in pts if d is is_dirty]
        if not sub:
            continue
        xs, ys = zip(*sub, strict=True)
        if is_dirty:
            ax.scatter(
                xs, ys, facecolors="none", edgecolors=c, marker=marker, linewidths=1.5, zorder=3
            )
        else:
            ax.scatter(xs, ys, color=c, marker=marker, zorder=3)
    return True


def make_figure(rows: list[dict[str, Any]], repo: Path | None = None) -> Any:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.lines import Line2D

    ordered = order_by_git(rows, repo=repo)
    fig, (ax_top, ax_bot) = plt.subplots(
        2, 1, figsize=(10, 7), sharex=True, gridspec_kw={"height_ratios": [2, 1]}
    )

    for m in MILESTONES:
        _plot_series(ax_top, ordered, m, label=m)

    stops = [
        (i, _stop_y(r), str(r["stopped_at"])) for i, r in enumerate(ordered) if r.get("stopped_at")
    ]
    if stops:
        sx, sy, _ = zip(*stops, strict=True)
        ax_top.scatter(
            sx,
            sy,
            marker="x",
            color="tab:red",
            s=55,
            linewidths=1.8,
            zorder=4,
            label="stopped early",
        )
        for x, y, lbl in stops:
            ax_top.annotate(
                lbl,
                (x, y),
                xytext=(0, 6),
                textcoords="offset points",
                fontsize=6,
                ha="center",
                color="tab:red",
            )

    ax_top.set_ylabel("game tick at milestone (lower is faster)")
    handles, labels = ax_top.get_legend_handles_labels()
    if any(_is_dirty(r) for r in ordered):
        handles.append(
            Line2D(
                [],
                [],
                marker="o",
                linestyle="none",
                color="0.4",
                markerfacecolor="none",
                label="dirty tree",
            )
        )
        labels.append("dirty tree")
    if handles:
        ax_top.legend(handles, labels, fontsize=8, loc="best")

    _plot_series(ax_bot, ordered, "wall_seconds", label="wall_seconds", color="tab:blue")
    ax_bot.set_ylabel("wall seconds", color="tab:blue")

    ax_rec = ax_bot.twinx()
    if _plot_series(
        ax_rec,
        ordered,
        "recoveries",
        label="recoveries",
        color="tab:orange",
        linestyle="--",
        marker="s",
    ):
        ax_rec.set_ylim(bottom=-0.2)
    ax_rec.set_ylabel("recoveries", color="tab:orange")

    bh, bl = ax_bot.get_legend_handles_labels()
    rh, rl = ax_rec.get_legend_handles_labels()
    if bh or rh:
        ax_bot.legend(bh + rh, bl + rl, fontsize=8, loc="best")

    ax_bot.set_xticks(range(len(ordered)))
    ax_bot.set_xticklabels([r["commit"] or "?" for r in ordered], rotation=60, fontsize=7)
    ax_bot.set_xlabel("commit (git order)")
    fig.tight_layout()
    return fig


def plot(rows: list[dict[str, Any]], out: Path, repo: Path | None = None) -> None:
    import matplotlib.pyplot as plt

    fig = make_figure(rows, repo=repo)
    try:
        fig.savefig(out, dpi=120)
    finally:
        plt.close(fig)


def _parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(description="Turn speedrun report.json files into CSV + plot.")
    ap.add_argument(
        "runs",
        nargs="?",
        type=Path,
        default=SCRATCH_ROOT / "fbot" / "runs",
        help="directory containing run-*/report.json",
    )
    ap.add_argument("out", nargs="?", type=Path, default=Path("perf"), help="output prefix")
    ap.add_argument(
        "--backfill",
        action="store_true",
        help="infer missing git_commit from run-YYYYMMDD-HHMMSS against git log",
    )
    ap.add_argument(
        "--seed",
        default=None,
        help="filter by seed (default: seed of newest run; 'all' for any)",
    )
    ap.add_argument("--through", default=None, help="filter by --through milestone (e.g. M3)")
    ap.add_argument(
        "--fast",
        default=None,
        help="filter by fast speed (e.g. 10, 'none' for pristine, 'true' for any fast)",
    )
    ap.add_argument("--repo", type=Path, default=None, help="git checkout for backfill/ordering")
    return ap


def main(argv: list[str] | None = None) -> int:
    args = _parser().parse_args(sys.argv[1:] if argv is None else argv)
    from factorio_bot.safepath import confined

    # Paths stay in the checkout, the cwd or the scratch tree the runs live in.
    args.runs = confined(args.runs, SCRATCH_ROOT)
    args.out = confined(args.out)
    args.repo = confined(args.repo) if args.repo is not None else None
    rows = collect(args.runs, backfill=args.backfill, repo=args.repo)
    rows = filter_rows(rows, seed=args.seed, through=args.through, fast=args.fast)
    write_csv(rows, args.out.with_suffix(".csv"))
    print(f"{len(rows)} runs -> {args.out.with_suffix('.csv')}")
    try:
        plot(rows, args.out.with_suffix(".png"), repo=args.repo)
        print(f"plot -> {args.out.with_suffix('.png')}")
    except ImportError:
        print("matplotlib missing: CSV only")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
