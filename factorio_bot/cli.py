"""Command-line interface: generate a production blueprint.

Example:
    factorio-bot generate --output electronic-circuit --rate 3 \
        --inputs iron-plate,copper-plate --tech packs:red,green --modules none
"""

from __future__ import annotations

import argparse
import json
import sys

from . import gamedata, layout, solver, techstate


def _parse_args(argv: list[str] | None) -> argparse.Namespace:
    ap = argparse.ArgumentParser(prog="factorio-bot")
    sub = ap.add_subparsers(dest="cmd", required=True)

    gen = sub.add_parser("generate", help="generate a production blueprint")
    gen.add_argument("--output", required=True, help="target item name")
    gen.add_argument("--rate", type=float, required=True, help="target items/sec")
    gen.add_argument(
        "--inputs",
        default="",
        help="comma-separated items/fluids supplied externally (belted/piped in)",
    )
    gen.add_argument(
        "--tech",
        default="all",
        help='"all", "start", "packs:red,green,...", or comma-separated tech names',
    )
    gen.add_argument("--modules", choices=["none", "prod", "speed"], default="none")
    gen.add_argument("--mode", choices=["belts", "bots"], default="belts")
    gen.add_argument("--max-row", type=int, default=12, help="max machines per row")
    gen.add_argument("--roboports", action="store_true", help="bots mode: include roboports")
    gen.add_argument("--json", action="store_true", help="emit full JSON report")
    gen.add_argument("--plan-only", action="store_true", help="print the plan, no blueprint")

    items = sub.add_parser("items", help="list producible items under a tech state")
    items.add_argument("--tech", default="all")
    items.add_argument("--filter", default="")

    dec = sub.add_parser("decode", help="decode a blueprint string to JSON (stdin or arg)")
    dec.add_argument("string", nargs="?")

    tui = sub.add_parser("tui", help="interactive planner: belts of output -> blueprint book")
    tui.add_argument("--file", default="fbot-plan.json", help="plan save file")
    tui.add_argument("--out", default="fbot-book.txt", help="blueprint book output file")

    opt = sub.add_parser("optimize", help="LP optimizer (scipy): rates / research")
    opt_sub = opt.add_subparsers(dest="opt_cmd", required=True)

    rates = opt_sub.add_parser("rates", help="min machines/power for target rates")
    rates.add_argument(
        "--targets", required=True, help="item:rate,... e.g. petroleum-gas:45,plastic-bar:2"
    )
    rates.add_argument("--inputs", default="", help="external items/fluids")
    rates.add_argument("--tech", default="all")
    rates.add_argument("--modules", choices=["none", "prod", "speed"], default="none")
    rates.add_argument("--objective", choices=["machines", "power", "raw"], default="machines")
    rates.add_argument("--json", action="store_true")

    res = opt_sub.add_parser("research", help="speedrun plan: labs, pack factory, order")
    res.add_argument(
        "--goal",
        default="rocket-silo",
        help="comma-separated goal tech names (default: rocket-silo — launch one rocket)",
    )
    res.add_argument("--start", default="start", help="starting tech state spec")
    res.add_argument("--time", type=float, default=None, help="time budget seconds")
    res.add_argument("--labs", type=int, default=None, help="lab count (default: 10)")
    res.add_argument("--lab", default="lab", help="lab entity (lab, biolab)")
    res.add_argument("--modules", choices=["none", "prod", "speed"], default="none")
    res.add_argument("--inputs", default="", help="extra external items for the pack factory")
    res.add_argument("--json", action="store_true")

    return ap.parse_args(argv)


def _plan_lines(plan) -> list[str]:
    lines = [f"target: {plan.target} @ {plan.rate}/s   [{plan.kit.belt}]"]
    for st in plan.stages:
        mods = f" +{len(st.modules)}x{st.modules[0]}" if st.modules else ""
        fuel = f" fuel={st.fuel}@{st.fuel_rate:.2f}/s" if st.fuel else ""
        lines.append(
            f"  {st.recipe}: {st.machines}x {st.machine}{mods}"
            f" ({st.machines_exact:.2f} exact, {st.crafts_per_sec:.2f} crafts/s){fuel}"
        )
    lines.append(
        "inputs: " + ", ".join(f"{k} {v:g}/s" for k, v in sorted(plan.external_inputs.items()))
    )
    if plan.byproducts:
        lines.append(
            "byproducts: " + ", ".join(f"{k} {v:g}/s" for k, v in sorted(plan.byproducts.items()))
        )
    for w in plan.warnings:
        lines.append(f"warning: {w}")
    return lines


def main(argv: list[str] | None = None) -> int:
    args = _parse_args(argv)
    gd = gamedata.load()

    if args.cmd == "decode":
        from . import blueprint

        text = args.string or sys.stdin.read().strip()
        print(json.dumps(blueprint.decode(text), indent=2))
        return 0

    if args.cmd == "tui":
        from .tui import app

        return app.main(args.file, args.out)

    if args.cmd == "optimize":
        return _optimize(args, gd)

    tech = techstate.TechState.from_spec(gd, args.tech)

    if args.cmd == "items":
        names = sorted(
            {
                res.name
                for rec_name in tech.unlocked_recipes
                for res in gd.recipes[rec_name].results
                if args.filter in res.name
            }
        )
        print("\n".join(names))
        return 0

    inputs = frozenset(x.strip() for x in args.inputs.split(",") if x.strip())
    plan = solver.solve(gd, tech, args.output, args.rate, inputs=inputs, modules=args.modules)

    if args.plan_only:
        print("\n".join(_plan_lines(plan)))
        return 0

    kwargs = {"max_row": args.max_row}
    if args.mode == "bots":
        kwargs = {"roboports": args.roboports}
    bp_string, report = layout.build_blueprint(gd, plan, mode=args.mode, **kwargs)

    if args.json:
        print(
            json.dumps(
                {
                    "blueprint": bp_string,
                    "plan": _plan_lines(plan),
                    "report": report,
                },
                indent=2,
            )
        )
    else:
        print("\n".join(_plan_lines(plan)), file=sys.stderr)
        fw, fh = report["footprint"]
        print(f"footprint: {fw}x{fh} tiles", file=sys.stderr)
        print(bp_string)
    return 0


def _print_lp(sol) -> None:
    print(f"status: {sol.status}   objective({sol.objective}): {sol.objective_value:g}")
    print(f"machines: {sol.total_machines}   power: {sol.total_power_w / 1e6:.2f} MW")
    for line in sol.lines:
        mods = f" +{len(line.modules)}x{line.modules[0]}" if line.modules else ""
        print(
            f"  {line.recipe:34s} {line.machines:>4}x {line.machine}{mods}"
            f"  ({line.machines_exact:g} exact, {line.crafts_per_sec:g} crafts/s)"
        )
    if sol.raw_inputs:
        print("raw: " + ", ".join(f"{k} {v:g}/s" for k, v in sorted(sol.raw_inputs.items())))
    if sol.surpluses:
        print("surplus: " + ", ".join(f"{k} {v:g}/s" for k, v in sorted(sol.surpluses.items())))
    for w in sol.warnings:
        print(f"warning: {w}")


def _optimize(args, gd) -> int:
    from dataclasses import asdict

    from . import lp

    inputs = frozenset(x.strip() for x in args.inputs.split(",") if x.strip())
    if args.opt_cmd == "rates":
        targets = {}
        for part in args.targets.split(","):
            name, _, rate = part.strip().partition(":")
            targets[name] = float(rate or 1)
        tech = techstate.TechState.from_spec(gd, args.tech)
        sol = lp.optimize_rates(
            gd, tech, targets, inputs=inputs, modules=args.modules, objective=args.objective
        )
        if args.json:
            print(json.dumps(asdict(sol), indent=2))
        else:
            _print_lp(sol)
        return 0 if sol.status == "optimal" else 1

    start = techstate.TechState.from_spec(gd, args.start)
    goal = [t.strip() for t in args.goal.split(",") if t.strip()]
    labs = args.labs if (args.labs or args.time) else 10
    plan = lp.research_plan(
        gd,
        start,
        goal,
        time_seconds=args.time,
        labs=labs,
        lab=args.lab,
        modules=args.modules,
        inputs=inputs,
    )
    if args.json:
        print(json.dumps(asdict(plan), indent=2))
        return 0
    print(
        f"goal: {', '.join(plan.goal)}   labs: {plan.labs}x {plan.lab}   "
        f"time: {plan.time_seconds:g}s ({plan.time_seconds / 60:.1f} min)"
    )
    print(
        "packs: "
        + ", ".join(f"{k} {v:g} ({plan.pack_rates[k]:g}/s)" for k, v in plan.pack_totals.items())
    )
    print("research order:")
    for step in plan.order:
        tag = "  (trigger)" if step.lab_seconds == 0 else ""
        print(f"  {step.finish_time:>8.1f}s  {step.tech}{tag}")
    print("pack factory (LP, sized at goal tech):")
    _print_lp(plan.factory)
    return 0


if __name__ == "__main__":
    sys.exit(main())
