"""Tables for docs/AZ-REAL.md from a loop's ledger: ``python -m az.real.report ROOT``.

Everything printed is read from ``ledger.jsonl`` and ``plans.jsonl`` of the run: the real
outcome of every episode (game seconds to both technologies researched), the screened plan
rounds and their paired pristine confirmations.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

from az.real import jobs, stats
from az.real.ledger import Ledger


def episode_rows(records: list[dict]) -> list[dict]:
    """One row per final episode record: id, stage/role, pristine?, outcome, recoveries."""
    rows = []
    for rid, rec in jobs.final_records(records).items():
        res = rec.get("result") or {}
        meta = rec.get("meta") or {}
        rows.append(
            {
                "id": rid,
                "stage": meta.get("stage", ""),
                "role": meta.get("role", ""),
                "pristine": bool(meta.get("pristine", res.get("pristine", False))),
                "status": rec.get("status"),
                "goal_s": jobs.outcome_s(rec) if rec.get("status") == "ok" else None,
                "moves": res.get("moves"),
                "recoveries": res.get("recoveries"),
                "wall_s": rec.get("wall_s"),
            }
        )
    return rows


def pristine_summary(rows: list[dict], stage: str, role: str) -> dict | None:
    xs = [
        r["goal_s"]
        for r in rows
        if r["stage"] == stage and r["role"] == role and r["pristine"] and r["goal_s"]
    ]
    return stats.summarize(xs) if xs else None


def markdown_table(headers: list[str], body: list[list]) -> str:
    def cell(x) -> str:
        return f"{x:.1f}" if isinstance(x, float) else str(x)

    lines = ["| " + " | ".join(headers) + " |", "|" + "---|" * len(headers)]
    lines += ["| " + " | ".join(cell(x) for x in row) + " |" for row in body]
    return "\n".join(lines)


def plan_round_rows(plan_lines: list[str]) -> list[list]:
    out = []
    for line in plan_lines:
        r = json.loads(line)
        conf = r.get("confirmed") or {}
        best = r.get("best") or {}
        out.append(
            [
                r["round"],
                r.get("ref_pred_s"),
                r.get("ref_real_s", ""),
                len(r.get("candidates", [])),
                best.get("predicted_s", ""),
                best.get("real_s", ""),
                conf.get("n", ""),
                conf.get("mean_gain", ""),
                f"[{conf['ci'][0]:.1f}, {conf['ci'][1]:.1f}]" if conf else "",
                conf.get("p_value", ""),
                conf.get("wins", ""),
                conf.get("promote", ""),
            ]
        )
    return out


PLAN_HEADERS = [
    "round",
    "reference predicted s",
    "reference real s",
    "plans played",
    "best predicted s",
    "best real s",
    "pairs",
    "mean gain s",
    "90 % CI",
    "p",
    "pair wins",
    "significant",
]


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=(__doc__ or "").splitlines()[0])
    ap.add_argument("root", type=Path)
    args = ap.parse_args(argv)
    from factorio_bot.safepath import SCRATCH_ROOT, confined

    root = confined(args.root, SCRATCH_ROOT)
    rows = episode_rows(Ledger(root / "ledger.jsonl").records())
    print(
        markdown_table(
            ["id", "stage", "role", "pristine", "status", "goal s", "moves", "recoveries"],
            [
                [
                    r["id"],
                    r["stage"],
                    r["role"],
                    r["pristine"],
                    r["status"],
                    r["goal_s"] or "",
                    r["moves"],
                    r["recoveries"],
                ]
                for r in sorted(rows, key=lambda r: r["id"])
            ],
        )
    )
    plans = root / "plans.jsonl"
    if plans.exists():
        print()
        print(markdown_table(PLAN_HEADERS, plan_round_rows(plans.read_text().splitlines())))
    return 0


if __name__ == "__main__":
    sys.exit(main())
