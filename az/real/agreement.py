"""G2 evidence: real features against the surrogate's, feature by feature, on one real state.

    python -m az.real.agreement --root LAN --workdir W --port P --oracle-port O \
        --moves 14 --out f.json

Plays the first `--moves` actions of the scripted reference plan on a real pristine server,
then writes the 172 features of the corrected real state, of the uncorrected surrogate's
rollout of the same actions, and what separates them. Game-touching: run for real.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

from az import guide, macro, sites
from az import world as world_mod
from az.real import obs
from az.real.env import EnvConfig, RealEnv
from az.real.rig import RigConfig
from factorio_bot.safepath import SCRATCH_ROOT, confined

NAMES = (
    ["time"]
    + [f"loc:{n}" for n in sites.LOC_NAMES]
    + [f"inv:{n}" for n in macro.ITEMS]
    + ["res:steam", "res:electronics", "res:pack", "res:automation", "res:e-drill"]
    + [
        "queued:automation",
        "queued:e-drill",
        "labs/2",
        "power",
        "boiler_coal",
        "lab_packs",
        "units",
    ]
    + [
        f"{k}:{f}"
        for k in macro.KINDS
        for f in ("pairs", "drill_s", "furn_s", "plates", "smelters", "sm_plates")
    ]
    + [
        "smelter_ore",
        "smelter_fuel",
        "moves",
        "made_iron",
        "made_copper",
        "lab_crafted",
        "auto_progress",
    ]
)


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=(__doc__ or "").splitlines()[0])
    ap.add_argument("--root", type=Path, required=True)
    ap.add_argument("--workdir", type=Path, required=True)
    ap.add_argument("--port", type=int, required=True)
    ap.add_argument("--oracle-port", type=int, required=True)
    ap.add_argument("--moves", type=int, default=14)
    ap.add_argument("--out", type=Path, required=True)
    args = ap.parse_args(argv)
    cfg = EnvConfig(
        RigConfig(
            workdir=confined(args.workdir, SCRATCH_ROOT),
            port=args.port,
            oracle_port=args.oracle_port,
            root=confined(args.root, SCRATCH_ROOT),
        )
    )
    env = RealEnv(cfg, sites.plan_sites(world_mod.real_map(True)))
    try:
        env.reset()
        out = None
        for a in guide.reference_actions()[: args.moves]:
            out = env.step(a)
            if not out.info["ok"]:
                raise RuntimeError(out.info["failure"])
        base_mask = macro.MacroGame.legal_mask(env.game, env.model)
        model = macro.features(env.model, base_mask)
        rows = []
        for i in range(macro.N_STATE_FEATURES):
            name = NAMES[i] if i < len(NAMES) else f"reserved{i}"
            rows.append(
                {
                    "i": i,
                    "name": name,
                    "real": float(out.features[i]),
                    "model": float(model[i]),
                    "abs_diff": abs(float(out.features[i]) - float(model[i])),
                    "unobservable": obs.UNOBSERVABLE.get(i),
                }
            )
        report = {
            "moves": args.moves,
            "real_game_s": env.macro.t,
            "model_game_s": env.model.t,
            "agreement": obs.feature_agreement(out.features, model),
            "unobservable": {str(k): v for k, v in obs.UNOBSERVABLE.items()},
            "rows": rows,
            "inventory_real": {k: float(env.macro.have(k)) for k in macro.ITEMS},
            "inventory_model": {k: float(env.model.have(k)) for k in macro.ITEMS},
        }
        Path(confined(args.out, SCRATCH_ROOT)).write_text(json.dumps(report, indent=1))
        print(json.dumps({k: report[k] for k in ("moves", "real_game_s", "model_game_s")}))
    finally:
        env.close()
    return 0


if __name__ == "__main__":
    sys.exit(main())
