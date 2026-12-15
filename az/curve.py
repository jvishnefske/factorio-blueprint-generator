"""Plot the learning curve a loop run wrote (``python -m az.curve RUN_DIR [--out PNG]``).

Two panels: game seconds to the milestone (self-play mean/best and the candidate's
fixed-seed evaluation, against the incumbent and the reference lines), and the training
losses. matplotlib is imported when a plot is drawn, so the module stays importable
without it.
"""

from __future__ import annotations

import argparse
import csv
import sys
from pathlib import Path

from az.world import COMPILER_M3_S as COMPILER_S


def read(path: Path) -> list[dict[str, float | None]]:
    rows = []
    with path.open() as fh:
        for raw in csv.DictReader(fh):
            rows.append({k: (float(v) if v not in ("", None) else None) for k, v in raw.items()})
    return rows


def series(rows: list[dict], key: str) -> tuple[list[float], list[float]]:
    pts = [(r["iteration"], r[key]) for r in rows if r.get(key) is not None]
    return [p[0] for p in pts], [p[1] for p in pts]


def plot(run: Path, out: Path, reference_s: float | None = None) -> Path:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    rows = read(run / "loop.csv")
    fig, (top, bottom) = plt.subplots(2, 1, figsize=(8, 7), sharex=True)
    for key, label in (
        ("selfplay_mean_s", "self-play mean"),
        ("selfplay_best_s", "self-play best"),
        ("cand_eval_mean_s", "candidate eval mean"),
        ("inc_eval_mean_s", "incumbent eval mean"),
    ):
        xs, ys = series(rows, key)
        top.plot(xs, ys, marker="o", label=label)
    top.axhline(COMPILER_S, color="tab:red", linestyle="--", label="compiler mission (SimWorld)")
    if reference_s:
        top.axhline(reference_s, color="tab:gray", linestyle=":", label="scripted reference plan")
    top.set_ylabel("game seconds to M3")
    top.legend(fontsize=8)
    for key in ("policy_loss", "value_loss", "val_policy_loss", "val_value_loss"):
        xs, ys = series(rows, key)
        bottom.plot(xs, ys, marker="o", label=key)
    bottom.set_yscale("log")
    bottom.set_xlabel("iteration")
    bottom.set_ylabel("loss")
    bottom.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(out, dpi=110)
    plt.close(fig)
    return out


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("run", type=Path)
    ap.add_argument("--out", type=Path)
    ap.add_argument("--reference", type=float, help="the scripted reference plan's seconds")
    args = ap.parse_args(argv)
    print(plot(args.run, args.out or args.run / "curve.png", args.reference))
    return 0


if __name__ == "__main__":
    sys.exit(main())
