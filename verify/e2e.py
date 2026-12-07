"""Generate a blueprint with the real pipeline and verify it in headless Factorio.

Usage:
    python verify/e2e.py --output electronic-circuit --rate 3 \
        --inputs iron-plate,copper-plate --tech packs:red,green [--mode belts]
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO_ROOT))

from factorio_bot import gamedata, layout, solver, techstate  # noqa: E402
from verify import run as harness  # noqa: E402


def build_spec(gd, plan, bp_string: str, report: dict, ticks: int) -> dict:
    inputs = []
    for name, info in report["io"]["inputs"].items():
        if info["kind"] == "pipe":
            x, y = info["tile"]
            inputs.append({"fluid": name, "x": x, "y": y})
        elif info["kind"] == "belt":
            x, y = info["tile"]
            inputs.append({"item": name, "x": x, "y": y, "dir": "S"})
        # bots-mode "requester" inputs have no lane to feed; the scenario has
        # no bot network, so those runs verify buildability and power only.
    out = report["io"]["output"]
    spec = {"bp": bp_string, "inputs": inputs, "ticks": ticks}
    if out["kind"] == "belt":
        ox, oy = out["tile"]
        spec["output"] = {"item": out["item"], "x": ox, "y": oy}
    return spec


def add_research(spec: dict, tech) -> None:
    """Research the plan's tech set in the scenario so force bonuses match."""
    if tech.researched == frozenset(tech.gd.techs):
        spec["research_all"] = True
    else:
        spec["research"] = sorted(tech.researched)


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--output", required=True)
    ap.add_argument("--rate", type=float, required=True)
    ap.add_argument("--inputs", default="")
    ap.add_argument("--tech", default="all")
    ap.add_argument("--modules", choices=["none", "prod", "speed"], default="none")
    ap.add_argument("--mode", choices=["belts", "bots"], default="belts")
    ap.add_argument("--ticks", type=int, default=9000)
    ap.add_argument("--tolerance", type=float, default=0.9)
    ap.add_argument("--keep", action="store_true")
    args = ap.parse_args(argv)

    gd = gamedata.load()
    tech = techstate.TechState.from_spec(gd, args.tech)
    declared = frozenset(x.strip() for x in args.inputs.split(",") if x.strip())
    plan = solver.solve(gd, tech, args.output, args.rate, inputs=declared, modules=args.modules)
    bp_string, report = layout.build_blueprint(gd, plan, mode=args.mode)
    print(f"generated: {report['label']}, footprint {report['footprint']}", file=sys.stderr)
    for w in plan.warnings:
        print(f"warning: {w}", file=sys.stderr)

    spec = build_spec(gd, plan, bp_string, report, args.ticks)
    add_research(spec, tech)
    result = harness.run_verification(spec, workdir=harness.DEFAULT_WORKDIR)
    print(json.dumps(result, indent=2))
    if "output" not in spec:
        ok = (
            bool(result.get("ok"))
            and not result.get("failed_revives")
            and result.get("power_starved_entities", 1) == 0
        )
        print(f"{'PASS' if ok else 'FAIL'}: build-only (no belt output lane to measure)")
        return 0 if ok else 1
    measured = result.get("rate_per_sec", 0)
    ok = measured >= args.tolerance * args.rate
    print(
        f"{'PASS' if ok else 'FAIL'}: measured {measured:.3f}/s, "
        f"target {args.rate}/s (tolerance {args.tolerance})"
    )
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
