"""Real-game measurements for docs/AZ-REAL.md: R0 noise analysis, R1 branching costs.

R0 (``python -m az.real.measure r0 ROOT``): ROOT holds ``run1/ run2/ ...``, each a finished
``python -m live.lan run --through M3`` of the SAME plan on the SAME seed-424242 map. Every
run's journal gives each step's game ticks, so the report says how many steps are
bit-identical across runs and where they first diverge, and the autosaves archived by the
watcher give a bracket for the tick the last technology finished (the supervisor's own M3
tick is quantised by the autosave cadence and the oracle's lag, so it is shown beside it,
not used as the clock).

Pure functions here are tested; the oracle pass over archived saves and the live R1 probes
need a game (the ``-m game`` and real-run paths).
"""

from __future__ import annotations

import argparse
import csv
import json
import sys
from pathlib import Path

from az.real import stats

TICKS_PER_S = 60.0


def load_journal(path: Path) -> list[dict]:
    """The verified steps of a journal, in order, one entry per step id (last wins)."""
    rows: dict[str, dict] = {}
    order: list[str] = []
    for line in Path(path).read_text().splitlines():
        line = line.strip()
        if not line:
            continue
        try:
            e = json.loads(line)
        except json.JSONDecodeError:
            continue
        sid = e.get("step")
        if sid is None:
            continue
        if sid not in rows:
            order.append(sid)
        rows[sid] = {
            "step": sid,
            "status": e.get("status"),
            "attempts": e.get("attempts", 1),
            "tick0": e.get("tick0"),
            "tick1": e.get("tick1"),
        }
    return [rows[s] for s in order]


def milestone_steps(journal_rows: list[dict], mission_steps: list[dict] | None = None) -> dict:
    """Step id -> tick1 for every step (used to compare runs)."""
    return {r["step"]: r["tick1"] for r in journal_rows if r["status"] == "verified"}


def compare_runs(ticks_by_run: dict[str, dict[str, int]]) -> dict:
    """How alike are the runs' step-by-step ticks (relative to each run's first control tick)?

    Returns: steps common to all runs, how many have the same tick in every run, the first
    step whose ticks differ, and the spread (max - min) of the tick at selected steps."""
    runs = sorted(ticks_by_run)
    common = [s for s in ticks_by_run[runs[0]] if all(s in ticks_by_run[r] for r in runs)]
    same = 0
    first_diff = None
    spread = {}
    for s in common:
        vals = [ticks_by_run[r][s] for r in runs]
        if len(set(vals)) == 1:
            same += 1
        elif first_diff is None:
            first_diff = s
        spread[s] = max(vals) - min(vals)
    return {
        "runs": runs,
        "common_steps": len(common),
        "identical_steps": same,
        "first_divergence": first_diff,
        "max_spread_ticks": max(spread.values()) if spread else 0,
        "spread_by_step": spread,
    }


def summarize_ticks(name: str, ticks: list[float]) -> dict:
    s = stats.summarize(ticks)
    return {
        "metric": name,
        "n": int(s["n"]),
        "mean_ticks": s["mean"],
        "std_ticks": s["std"],
        "min_ticks": s["min"],
        "max_ticks": s["max"],
        "mean_s": s["mean"] / TICKS_PER_S,
        "std_s": s["std"] / TICKS_PER_S,
        "min_s": s["min"] / TICKS_PER_S,
        "max_s": s["max"] / TICKS_PER_S,
        "identical": stats.all_identical(ticks),
    }


def read_report(run: Path) -> dict:
    return json.loads((Path(run) / "report.json").read_text())


def first_control_tick(journal_rows: list[dict]) -> int:
    """Game tick of the first step: the freeplay character's first moment of control."""
    return int(journal_rows[0]["tick0"])


def r0_table(run_dirs: list[Path]) -> dict:
    """The R0 numbers for finished runs: per-run rows and the summary of each metric."""
    rows = []
    ticks_by_run: dict[str, dict[str, int]] = {}
    for d in run_dirs:
        rep = read_report(d)
        jr = load_journal(d / "journal.jsonl")
        t0 = first_control_tick(jr)
        ms = rep.get("milestone_ticks", {})
        rows.append(
            {
                "run": d.name,
                "complete": bool(rep.get("complete")),
                "recoveries": len(rep.get("recoveries") or []),
                "control_tick": t0,
                "M1": ms.get("M1"),
                "M2": ms.get("M2"),
                "M3": ms.get("M3"),
                "M3_since_control": (ms["M3"] - t0) if ms.get("M3") is not None else None,
                "wall_s": rep.get("wall_seconds"),
                "pristine": rep.get("pristine"),
            }
        )
        ticks_by_run[d.name] = {r["step"]: r["tick1"] - t0 for r in jr if r["status"] == "verified"}
    done = [r for r in rows if r["complete"] and r["M3"] is not None]
    summary = {}
    for key in ("M1", "M2", "M3", "M3_since_control"):
        vals = [float(r[key]) for r in done if r[key] is not None]
        if len(vals) >= 1:
            summary[key] = summarize_ticks(key, vals)
    return {
        "rows": rows,
        "summary": summary,
        "compare": compare_runs(ticks_by_run) if len(ticks_by_run) > 1 else None,
    }


def first_researched(saves: list[Path], techs: set[str], dump) -> dict | None:
    """Bracket of the first archived autosave (chronological `saves`) whose dump shows every
    tech in `techs` researched, by bisection (research only ever grows).

    `dump(path) -> {"researched": [...], "ticks": n, "progress": p, "current": c}``.
    Returns {"lo": tick of the last save before, "hi": tick of the first save showing it,
    "prev": that earlier dump (progress of the tech still running), "hi_dump": ...}, or None
    when no save shows it."""
    if not saves:
        return None

    def has(i: int) -> dict | None:
        d = dump(saves[i])
        return d if techs <= set(d.get("researched", ())) else None

    lo, hi = -1, len(saves)  # saves[lo] does not show it (or lo == -1); saves[hi] does
    hi_dump = None
    while hi - lo > 1:
        mid = (lo + hi) // 2
        d = has(mid)
        if d is not None:
            hi, hi_dump = mid, d
        else:
            lo = mid
    if hi == len(saves):
        return None
    prev = dump(saves[lo]) if lo >= 0 else None
    prev2 = dump(saves[lo - 1]) if lo >= 1 else None
    hi_dump = hi_dump or dump(saves[hi])
    return {
        "lo": prev["ticks"] if prev else None,
        "hi": hi_dump["ticks"],
        "prev": prev,
        "prev2": prev2,
        "hi_dump": hi_dump,
    }


def extrapolate_finish(prev2: dict | None, prev: dict | None, bracket: tuple) -> float | None:
    """The tick the running technology finished, from two earlier readings of its progress.

    Both readings must be of the same technology, the later one still short of done; the
    progress is linear in time while the labs are fed (a constant lab count), so the line
    through them reaches 1.0 at the finish. None when it does not fall inside `bracket`."""
    if not prev or not prev2 or prev.get("current") != prev2.get("current"):
        return None
    dt = prev["ticks"] - prev2["ticks"]
    dp = prev["progress"] - prev2["progress"]
    if dt <= 0 or dp <= 0 or prev["progress"] >= 1.0:
        return None
    est = prev["ticks"] + (1.0 - prev["progress"]) * dt / dp
    return est if bracket[0] <= est <= bracket[1] else None


def finish_ticks(brackets: dict) -> dict[str, float]:
    """Run -> tick the last technology finished, counted from the first control tick, for the
    runs whose bracket could be refined by extrapolating the technology's progress."""
    out = {}
    for run, info in brackets.items():
        br = info.get("bracket") or {}
        est = br.get("finish_tick_estimate")
        if est is not None:
            out[run] = float(est) - float(info["control_tick"])
    return out


def write_csv(path: Path, rows: list[dict]) -> None:
    if not rows:
        return
    with Path(path).open("w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=(__doc__ or "").splitlines()[0])
    sub = ap.add_subparsers(dest="cmd", required=True)
    r0 = sub.add_parser("r0", help="noise table of finished repeated runs")
    r0.add_argument("root", type=Path)
    r0.add_argument("--out", type=Path, help="write r0.json and r0.csv here")
    args = ap.parse_args(argv)
    if args.cmd == "r0":
        from factorio_bot.safepath import SCRATCH_ROOT, confined

        root = confined(args.root, SCRATCH_ROOT)
        runs = sorted(p for p in root.glob("run[0-9]*") if (p / "report.json").exists())
        table = r0_table(runs)
        bpath = root / "r0-brackets.json"
        if bpath.exists():
            fin = finish_ticks(json.loads(bpath.read_text()))
            if fin:
                table["finish"] = {
                    "per_run_ticks": fin,
                    **summarize_ticks("finish_since_control", list(fin.values())),
                }
        print(json.dumps({k: v for k, v in table.items() if k != "rows"}, indent=1, default=str))
        if args.out:
            out = confined(args.out, SCRATCH_ROOT)
            out.mkdir(parents=True, exist_ok=True)
            (out / "r0.json").write_text(json.dumps(table, indent=1, default=str))
            write_csv(out / "r0.csv", table["rows"])
    return 0


if __name__ == "__main__":
    sys.exit(main())
