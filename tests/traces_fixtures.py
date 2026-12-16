"""Synthetic traces for the offline-analysis tests (az/traces features, labels, signal).

`make_trace` writes one episode with TraceWriter into a directory and reads it back with
Trace.open, so the tests exercise the real reader. The state is noise (per-seed offsets plus
a random walk per trace; the base grows on a fixed schedule (`entities="scheduled"`: a pole every
8 steps, a drill pair every 6, the plant a quarter in) or as random walks around a built base
(`"random"`, what the signal tests use: no one-off event, so no label follows from the step
index or from what has already been built); `plant` decides what, if anything, a label depends on:

    none           outcomes, durations and states are mutually independent
    coal-fail      a step fails (outcome != accepted) with p=0.9 when the coal in the inventory
                   before it is under 100, else p=0.05: a state signal beyond progress
    iron-ticks     a step takes 60 + 5 * iron-plate + noise ticks: a regression signal
    progress-only  a step takes 60 + 20 * step-index ticks: the time to the end is a function of
                   the step index alone
"""

from __future__ import annotations

from pathlib import Path

import numpy as np

from az.traces.format import Trace, TraceWriter

KINDS = ("walk", "craft", "place", "insert", "take", "mine_resource", "wait", "set_recipe")


def _entities(poles: int, drills: int, plant: bool, labs: int = 0) -> list[dict]:
    """A base: (once built) engine, boiler and pump, a pole line, drill+furnace pairs."""
    ents: list[dict] = []
    if plant:
        ents += [
            {"name": "offshore-pump", "cls": "pump", "x": -8.0, "y": 0.0, "dir": 0},
            {"name": "boiler", "cls": "boiler", "x": -4.0, "y": 0.0, "dir": 0, "fuel": {"coal": 3}},
            {"name": "steam-engine", "cls": "generator", "x": 0.0, "y": 0.0, "dir": 4},
        ]
    for p in range(poles):
        ents.append({"name": "small-electric-pole", "cls": "pole", "x": 3.5 + 6.0 * p, "y": 2.5})
    for lab in range(labs):
        ents.append({"name": "lab", "cls": "lab", "x": 3.5 + 6.0 * lab, "y": 5.5, "dir": 0})
    for d in range(drills):
        ents.append(
            {
                "name": "burner-mining-drill",
                "cls": "drill",
                "x": 30.0 + 3.0 * d,
                "y": 20.0,
                "dir": 0,
                "fuel": {"coal": d % 3},
            }
        )
        ents.append(
            {
                "name": "stone-furnace",
                "cls": "furnace",
                "x": 30.0 + 3.0 * d,
                "y": 23.0,
                "dir": None,
                "recipe": "iron-plate" if d % 2 else None,
                "fuel": {"coal": 2},
                "contents": {"iron-ore": d},
            }
        )
    return ents


def make_trace(
    root: Path,
    seed: int,
    idx: int = 0,
    *,
    n_steps: int = 60,
    plant: str = "none",
    rng_seed: int = 0,
    macro: bool = False,
    closed: bool = True,
    success: bool = True,
    role: str = "train",
    entities: str = "scheduled",
) -> Trace:
    rng = np.random.default_rng([rng_seed, seed, idx])
    d = Path(root) / f"trace-{seed}-{idx}"
    off = np.random.default_rng([rng_seed, seed]).integers(-20, 21, size=4)
    base = {"poles": 0, "drills": 0, "plant": False, "labs": 0}
    if entities == "random":
        base.update(poles=20 + int(off[0]) // 4, drills=10, plant=True, labs=5)
    header = {
        "trace_id": f"t-{seed}-{idx}",
        "seed": seed,
        "map_gen": {},
        "game": "2.0.x",
        "pristine": True,
        "speed": 1.0,
        "plan": {
            "id": "p",
            "kind": "scripted" if macro else "compiler",
            "name": "synthetic",
            "through": "M3",
            "n_steps": n_steps,
            "perturbation": None,
        },
        "code": "test",
        "host": {},
        "recorder": {},
        "role": role,
        "epoch": 0,
    }
    w = TraceWriter(d, header)
    tick = 0
    macro_every = 4
    snap_ticks = [0]
    state = {"coal": 0, "iron-plate": 0}
    steps = []

    def grow(i_after: int) -> None:
        if entities == "scheduled":
            n = i_after + 1
            base.update(poles=n // 8, drills=n // 6, plant=n >= n_steps // 4)
        else:
            for key in ("poles", "drills", "labs"):
                base[key] += int(rng.integers(-1, 2)) * int(rng.random() < 0.15)

    def snapshot(i_after: int, tick_now: int, st: dict) -> None:
        researched = ["steam-power"] if i_after > n_steps // 3 else []
        w.add_snapshot(
            {
                "tick": tick_now,
                "wall": tick_now / 60.0,
                "after_step": i_after,
                "pos": [float(rng.integers(-50, 50)), float(rng.integers(-50, 50))],
                "inventory": {k: int(v) for k, v in st.items() if v},
                "cursor": None,
                "entities": _entities(base["poles"], base["drills"], base["plant"], base["labs"]),
                "natural": {"tree": int(rng.integers(0, 30)), "rock": int(rng.integers(0, 5))},
                "resources": {"iron-ore": int(rng.integers(0, 200)), "coal": 40},
                "resource_tiles": [["iron-ore", 10.0, 12.0]],
                "research": {
                    "researched": researched,
                    "current": "automation" if i_after > n_steps // 2 else None,
                    "queue": [],
                    "progress": 0.5 if i_after > n_steps // 2 else None,
                    "age_s": 3.0,
                },
                "radius": 100,
            }
        )

    def walk(st: dict) -> dict:
        """The next inventory: a random walk (the change does not depend on the level)."""
        return {k: v + int(round(rng.normal(0.0, 3.0))) for k, v in st.items()}

    state = {
        "coal": 100 + int(off[0]) + int(rng.integers(-5, 6)),
        "iron-plate": 100 + int(off[1]) + int(rng.integers(-5, 6)),
        "copper-plate": 50 + int(off[2]) + int(rng.integers(-5, 6)),
        "stone": 30 + int(off[3]) + int(rng.integers(-5, 6)),
    }
    grow(-1)
    snapshot(-1, 0, state)
    for i in range(n_steps):
        kind = KINDS[int(rng.integers(0, len(KINDS)))]
        if plant == "iron-ticks":
            dur = 60 + 5 * state["iron-plate"] + int(rng.integers(0, 30))
        elif plant == "progress-only":
            dur = 60 + 20 * i
        else:
            dur = int(60 * np.exp(rng.normal(1.0, 0.5)))
        p_fail = 0.2
        if plant == "coal-fail":
            p_fail = 0.9 if state["coal"] < 100 else 0.05
        failed = bool(rng.random() < p_fail)
        tag = "M1" if i < n_steps // 3 else ("M2" if i < 2 * n_steps // 3 else "M3")
        nxt = walk(state)
        rec = {
            "step": f"s{i}",
            "kind": kind,
            "params": {"count": int(rng.integers(1, 20)), "x": 5.0, "y": 7.0},
            "milestone": tag,
            "status": "failed" if failed else "verified",
            "outcome": "failed" if failed else "accepted",
            "attempts": 1,
            "wall_s": float(dur / 60.0 * (1.0 + rng.random())),
            "tick0": tick,
            "tick1": tick + dur,
            "detail": "",
            "delta": {"inventory": {k: nxt[k] - state[k] for k in nxt}},
            "snap_before": i,
            "snap_after": i + 1,
            "deviations": 0,
            "macro": None,
        }
        if macro:
            rec["macro"] = {"index": i // macro_every, "action": int(i // macro_every) % 108}
        w.add_step(rec)
        steps.append(rec)
        tick += dur
        state = nxt
        grow(i)
        snapshot(i, tick, state)
        snap_ticks.append(tick)
    if macro:
        for j in range(n_steps // macro_every):
            feats = rng.random(172).astype(np.float32)
            w.macro_step(
                {
                    "features": feats,
                    "mask": np.zeros(108, bool),
                    "action": j % 108,
                    "label": f"a{j}",
                    "t0": 0.0,
                    "t1": 1.0,
                    "ok": True,
                }
            )
    w.pos(0, 0.0, 0.0)
    if closed:
        ms = {"M1": snap_ticks[n_steps // 3], "M2": snap_ticks[2 * n_steps // 3]}
        if success:
            ms["M3"] = tick
        w.close({"milestone_ticks": ms, "outcome": "ok" if success else "timeout"})
    else:
        w.flush_arrays()
    return Trace.open(d)


def make_corpus(
    root: Path,
    train_seeds,
    heldout_seeds,
    *,
    per_seed: int = 2,
    n_steps: int = 60,
    plant: str = "none",
    rng_seed: int = 0,
    success: bool | str = True,
    entities: str = "random",
):
    """Traces for the two seed sets. `success="random"` draws per-trace success."""

    def build(seeds, role):
        out = []
        for s in seeds:
            for j in range(per_seed):
                ok = (
                    bool(np.random.default_rng([rng_seed, s, j, 99]).random() < 0.5)
                    if success == "random"
                    else bool(success)
                )
                out.append(
                    make_trace(
                        root,
                        s,
                        j,
                        n_steps=n_steps,
                        plant=plant,
                        rng_seed=rng_seed,
                        role=role,
                        success=ok,
                        entities=entities,
                    )
                )
        return out

    return build(train_seeds, "train"), build(heldout_seeds, "heldout")
