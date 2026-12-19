"""Judge plans in SimWorld: ``python -m az.validate RUN_DIR`` (or ``--plan best_plan.json``).

A plan found in the macro-world counts only after it replays here: every compiler step
verifies and both M3 technologies finish. The report puts the macro-world's prediction,
SimWorld's time, the scripted reference plan and the compiler's own mission side by side.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

from az import executor, guide, macro, sites, world
from az.world import COMPILER_M3_S as COMPILER_S
from factorio_bot.safepath import SCRATCH_ROOT, confined


def macro_time(plan: sites.SitePlan, actions: list[int]) -> float | None:
    """The macro-world's game seconds to the goal for `actions` (None: illegal or short)."""
    game = macro.MacroGame(plan)
    s = macro.initial_state()
    for a in actions:
        if not game.legal_mask(s)[a]:
            return None
        s, _r, done = game.step(s, a)
        if done:
            return s.done_t
    return None


def judge(plan: sites.SitePlan, actions: list[int]) -> dict:
    res = executor.replay(plan, actions)
    return {
        "actions": len(actions),
        "macro_s": macro_time(plan, actions),
        "simworld_s": res.goal_time,
        "verified": res.ok,
        "error": res.error,
    }


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("run", nargs="?", type=Path, help="a loop run directory (reads best_plan.json)")
    ap.add_argument("--plan", type=Path, help="a JSON file with an 'actions' list of action ids")
    ap.add_argument("--out", type=Path, help="write the comparison JSON here")
    args = ap.parse_args(argv)
    src = args.plan or (args.run / "best_plan.json" if args.run else None)
    if src is None:
        ap.error("give a run directory or --plan")
    site_plan = sites.plan_sites(world.real_map(True))
    found = json.loads(confined(src, SCRATCH_ROOT).read_text())
    report = {
        "compiler_mission_s": COMPILER_S,
        "reference": judge(site_plan, guide.reference_actions()),
        "found": judge(site_plan, [int(a) for a in found["actions"]]),
        "found_where": found.get("where"),
    }
    print(json.dumps(report, indent=1))
    if args.out:
        confined(args.out, SCRATCH_ROOT).write_text(json.dumps(report, indent=1))
    return 0 if report["found"]["verified"] else 1


if __name__ == "__main__":
    sys.exit(main())
