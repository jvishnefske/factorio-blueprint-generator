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


if __name__ == "__main__":
    sys.exit(main())
