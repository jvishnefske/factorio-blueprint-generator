"""Per-commit performance history of speedrun runs.

`provenance()` is stamped into every run report; `main()` turns a pile of
`report.json` files into one CSV row per run and, if matplotlib is present,
a plot of milestone game ticks against run order (labelled by commit).
Runs only compare when the seed and `--through` match, so those are columns
to filter on, not assumptions.
"""

from __future__ import annotations

import csv
import json
import subprocess
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parent.parent
FIELDS = [
    "run", "commit", "dirty", "seed", "through", "fast", "furthest", "stopped_at",
    "wall_seconds", "game_ticks", "recoveries", "verified_steps", "total_steps",
    "M1", "M2", "M3", "M5", "M6", "M7", "M8", "M4", "M9", "M10",
]  # fmt: skip


def _git(*args: str) -> str:
    out = subprocess.run(
        ["git", "-C", str(REPO), *args], capture_output=True, text=True, check=False
    )
    return out.stdout.strip() if out.returncode == 0 else ""


def provenance(args=None) -> dict:
    """Commit, dirty flag, seed, through and argv of this run."""
    return {
        "git_commit": _git("rev-parse", "HEAD") or None,
        "git_dirty": bool(_git("status", "--porcelain", "--untracked-files=no")),
        "seed": getattr(args, "seed", None),
        "through": getattr(args, "through", None),
        "argv": list(sys.argv),
    }


def row(path: Path) -> dict:
    data = json.loads(path.read_text())
    rep = data.get("report", data)  # supervisor reports are flat, write_report nests
    ticks = rep.get("milestone_ticks") or {}
    return {
        "run": path.parent.name,
        "commit": (data.get("git_commit") or "")[:10],
        "dirty": data.get("git_dirty", ""),
        "seed": data.get("seed", ""),
        "through": data.get("through", ""),
        "fast": data.get("fast") or "",  # game.speed of a --fast run; "" = default run
        "furthest": rep.get("furthest_milestone", ""),
        "stopped_at": rep.get("stopped_at") or "",
        "wall_seconds": rep.get("wall_seconds", ""),
        "game_ticks": rep.get("game_ticks", ""),
        "recoveries": len(rep.get("recoveries") or []),
        "verified_steps": rep.get("verified_steps", ""),
        "total_steps": rep.get("total_steps", ""),
        **{m: ticks.get(m, "") for m in FIELDS[FIELDS.index("M1") :]},
    }


def collect(runs_dir: Path) -> list[dict]:
    rows = []
    for p in sorted(runs_dir.glob("run-*/report.json")):
        try:
            rows.append(row(p))
        except (ValueError, OSError):
            continue  # a half-written report is not a data point
    return rows


def write_csv(rows: list[dict], out: Path) -> None:
    with out.open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=FIELDS)
        w.writeheader()
        w.writerows(rows)


def plot(rows: list[dict], out: Path) -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, ax = plt.subplots(figsize=(10, 5))
    for m in ("M1", "M2", "M3"):
        pts = [(i, r[m]) for i, r in enumerate(rows) if r[m] != ""]
        if pts:
            ax.plot(*zip(*pts, strict=True), marker="o", label=m)
    ax.set_xticks(range(len(rows)))
    ax.set_xticklabels([r["commit"] or "?" for r in rows], rotation=60, fontsize=7)
    ax.set_ylabel("game tick at milestone (lower is faster)")
    ax.legend()
    fig.tight_layout()
    fig.savefig(out, dpi=120)


def main(argv: list[str] | None = None) -> int:
    argv = sys.argv[1:] if argv is None else argv
    runs = Path(argv[0]) if argv else Path.home() / ".hermes/cache/scratch/fbot/runs"
    out = Path(argv[1]) if len(argv) > 1 else Path("perf")
    rows = collect(runs)
    write_csv(rows, out.with_suffix(".csv"))
    print(f"{len(rows)} runs -> {out.with_suffix('.csv')}")
    try:
        plot(rows, out.with_suffix(".png"))
        print(f"plot -> {out.with_suffix('.png')}")
    except ImportError:
        print("matplotlib missing: CSV only")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
