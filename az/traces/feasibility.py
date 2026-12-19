"""Can the compiler's mission be played on this seed? (cheap, offline, no game)

The oracle's map of a seed is extracted once (3-4 s on a copy of the fresh save), the mission
is compiled against it, and every step that must remove a natural entity (the first tree chop)
is checked against the map: the compiler aims at a tile centre, the server's tree stands up
to ~0.7 tiles from it, and the executor only accepts an entity within the step's tolerance.
Measured on six seeds (docs/AZ-TRACES.md, T0): the check predicts exactly the three seeds
whose first chop failed live (11, 3333, 44444). It does not predict a walk that stalls at an
obstacle (555555), so a seed that passes can still fail live; that is data, not hidden.
"""

from __future__ import annotations

import json
import math
import time
from pathlib import Path

#: What the start kit is on a fresh map (az/world.START, repeated so this module is light).
START_KIT = {"burner-mining-drill": 1, "stone-furnace": 1, "wood": 1}
MAP_RADIUS = 300


def natural_points(db: dict) -> list[tuple[float, float]]:
    """Positions of the trees and rocks a mine step can target."""
    return [(float(t["x"]), float(t["y"])) for t in (*db.get("trees", ()), *db.get("rocks", ()))]


def screen_mission(steps, db: dict) -> list[dict]:
    """The steps whose natural target is not within tolerance of any entity on the map.

    `steps` are live.mission.Step objects. A step is checked when it is a ``mine`` with a
    position whose ``expect`` asks for a tree/rock to be gone AND for an item gain (a chop)."""
    points = natural_points(db)
    bad = []
    for step in steps:
        if step.kind != "mine" or "x" not in step.params:
            continue
        wants_natural = any(
            c.kind == "no_entity_at"
            and any(w in str(c.args.get("name", "")) for w in ("tree", "rock"))
            for c in step.expect
        )
        # a clearing step is accepted once the thing is gone; only a step that must also
        # YIELD (the first chop must give wood) fails when nothing stands in reach
        needs_yield = any(c.kind == "item_delta" for c in step.expect)
        wants_natural = wants_natural and needs_yield
        if not wants_natural:
            continue
        x, y = float(step.params["x"]), float(step.params["y"])
        tol = float(step.params.get("tol", 0.6))
        d = min((math.hypot(px - x, py - y) for px, py in points), default=math.inf)
        if d > tol:
            bad.append({"step": step.id, "nearest": round(d, 3), "tol": tol})
    return bad


def probe_seed(root: Path, seed: int, oracle_port: int, say=lambda m: None) -> dict:
    """Map extraction time, compile time and outcome, and the screen, for one seed."""
    from live import compiler as co
    from live import lan, oracle
    from live.simworld import SimMap
    from live.speedrun import compile_furthest

    rec: dict = {"seed": seed}
    cache = Path(root) / "map" / f"map-{seed}-r{MAP_RADIUS}.json"
    rec["map_cached"] = cache.exists()
    old_port, oracle.PORT = oracle.PORT, oracle_port  # own port: the default is shared
    try:
        t0 = time.monotonic()
        db = lan.oracle_map(Path(root), seed, say)
        rec["map_extract_s"] = round(time.monotonic() - t0, 2)
    finally:
        oracle.PORT = old_port
    rec["n_resources"] = len(db.get("resources", []))
    t1 = time.monotonic()
    cfg = co.Config(
        labs=12, start_inventory=dict(START_KIT), hand_craft_limit=co.Config.hand_craft_limit
    )
    try:
        mission, reached, shortfall = compile_furthest(SimMap.from_oracle(db), cfg, "M3", say)
    except (co.CompileError, KeyError, ValueError, IndexError) as exc:
        rec.update(compile_s=round(time.monotonic() - t1, 3), compiled=False, why=str(exc))
        return rec
    rec.update(
        compile_s=round(time.monotonic() - t1, 3),
        compiled=True,
        compiled_through=reached,
        shortfall=shortfall,
        steps=len(mission),
    )
    rec["screen"] = screen_mission(mission.steps, db)
    rec["playable_by_screen"] = reached == "M3" and not rec["screen"]
    return rec


def write_probe(path: Path, rec: dict) -> None:
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    Path(path).write_text(json.dumps(rec, indent=1, sort_keys=True))
