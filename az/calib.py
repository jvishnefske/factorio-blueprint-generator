"""How far the macro-world and SimWorld disagree, over random legal plans.

``python -m az.calib --plans 40 --length 40 --seed 1`` draws random plans that
the macro-world's mask allows, replays each in SimWorld (az/executor.py) and
reports, per action kind: how often SimWorld refused an action the mask let
through (a legality disagreement), and the signed difference in the seconds the
action took. ``--fit`` writes the mean per-kind extra seconds as the overhead
table the macro-world adds (``MacroGame(plan, overhead=...)``).
"""

from __future__ import annotations

import argparse
import json
import statistics
import sys
from collections import defaultdict

import numpy as np

from az import executor, guide, macro, sites, world
from factorio_bot.safepath import SCRATCH_ROOT, confined

#: Actions drawn by a random plan, weighted so that plans reach the interesting
#: states (building, fuelling, loading) and not only walking and waiting.
KIND_WEIGHT = {
    "mine": 2.0,
    "craft": 3.0,
    "build_pair": 3.0,
    "build_smelter": 3.0,
    "build_power": 3.0,
    "build_lab": 3.0,
    "fuel_pairs": 3.0,
    "fuel_boiler": 2.0,
    "load": 3.0,
    "take": 3.0,
    "insert_packs": 3.0,
    "queue": 3.0,
    "wait": 1.0,
}


def random_plan(
    game: macro.MacroGame, rng: np.random.Generator, length: int, prefix: list[int] | None = None
) -> tuple[list[int], list[float]]:
    """A random legal macro plan and the macro-world's clock after each action.

    `prefix` actions are played first (the late-game states random play never reaches
    are reached by cutting the reference plan at a random point and then wandering).
    """
    weights = np.array([KIND_WEIGHT[a.kind] for a in macro.ACTIONS])
    s = macro.initial_state()
    plan, clock = [], []
    for a in prefix or []:
        s, _r, done = game.step(s, a)
        plan.append(a)
        clock.append(s.t)
        if done:
            return plan, clock
    for _ in range(length):
        mask = game.legal_mask(s)
        if not mask.any():
            break
        p = np.where(mask, weights, 0.0)
        a = int(rng.choice(len(p), p=p / p.sum()))
        s, _r, done = game.step(s, a)
        plan.append(a)
        clock.append(s.t)
        if done:
            break
    return plan, clock


def compare(site_plan: sites.SitePlan, actions: list[int], clock: list[float]) -> dict:
    """Replay `actions`; returns per-action rows and where SimWorld refused."""
    ex = executor.Executor(site_plan)
    rows, refused = [], None
    prev_sim = prev_mac = 0.0
    for i, act in enumerate(actions):
        a = macro.ACTIONS[act]
        try:
            tr = ex.run_action(a)
        except executor.ReplayError as exc:
            refused = {"index": i, "action": a.label(), "error": str(exc)}
            break
        rows.append(
            {
                "kind": a.kind,
                "label": a.label(),
                "sim_dt": tr.t1 - prev_sim,
                "macro_dt": clock[i] - prev_mac,
            }
        )
        prev_sim, prev_mac = tr.t1, clock[i]
        if ex.goal_reached:
            rows.pop()  # the macro-world stops the clock mid-action at the goal
            break
    return {"rows": rows, "refused": refused, "sim_t": prev_sim, "macro_t": prev_mac}


def summarise(results: list[dict]) -> dict:
    by_kind: dict[str, list[float]] = defaultdict(list)
    refusals: dict[str, int] = defaultdict(int)
    total = n = 0
    rel = []
    for res in results:
        for row in res["rows"]:
            by_kind[row["kind"]].append(row["sim_dt"] - row["macro_dt"])
            n += 1
        if res["refused"]:
            refusals[res["refused"]["action"].split("(")[0]] += 1
        total += len(res["rows"]) + (1 if res["refused"] else 0)
        if res["sim_t"] > 0:
            rel.append((res["sim_t"] - res["macro_t"]) / res["sim_t"])
    kinds = {
        k: {
            "n": len(v),
            "mean_extra_s": round(statistics.fmean(v), 3),
            "max_abs_s": round(max(abs(x) for x in v), 3),
        }
        for k, v in sorted(by_kind.items())
    }
    return {
        "plans": len(results),
        "actions_run": n,
        "actions_offered": total,
        "refused": sum(1 for r in results if r["refused"]),
        "refused_by_kind": dict(refusals),
        "per_kind": kinds,
        "plan_time_rel_error_mean": round(statistics.fmean(rel), 4) if rel else None,
        "plan_time_rel_error_max_abs": round(max(abs(x) for x in rel), 4) if rel else None,
    }


def fit_overhead(summary: dict) -> dict[str, float]:
    """Mean extra seconds per action kind that the macro-world should add."""
    return {
        k: v["mean_extra_s"]
        for k, v in summary["per_kind"].items()
        if abs(v["mean_extra_s"]) > 0.05
    }


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--plans", type=int, default=20)
    ap.add_argument("--length", type=int, default=40)
    ap.add_argument("--seed", type=int, default=1)
    ap.add_argument(
        "--from-reference", action="store_true", help="start each plan from a cut of the reference"
    )
    ap.add_argument("--out", help="write the summary JSON here (under the scratch root)")
    ap.add_argument("--overhead", help="JSON file of per-kind overhead seconds to apply")
    ap.add_argument("--fit", help="write the fitted overhead table here")
    args = ap.parse_args(argv)
    site_plan = sites.plan_sites(world.real_map(True))
    overhead_path = confined(args.overhead, SCRATCH_ROOT) if args.overhead else None
    overhead = json.loads(overhead_path.read_text()) if overhead_path else {}
    game = macro.MacroGame(site_plan, overhead)
    rng = np.random.default_rng(args.seed)
    reference = guide.reference_actions()
    results = []
    for i in range(args.plans):
        cut = int(rng.integers(0, len(reference))) if args.from_reference else 0
        actions, clock = random_plan(game, rng, args.length, reference[:cut])
        results.append(compare(site_plan, actions, clock))
        print(f"plan {i}: {len(actions)} actions, refused={results[-1]['refused']}", flush=True)
    summary = summarise(results)
    print(json.dumps(summary, indent=1))
    if args.out:
        out = confined(args.out, SCRATCH_ROOT)
        out.write_text(json.dumps({"summary": summary, "results": results}, indent=1))
    if args.fit:
        confined(args.fit, SCRATCH_ROOT).write_text(json.dumps(fit_overhead(summary), indent=1))
    return 0


if __name__ == "__main__":
    sys.exit(main())
