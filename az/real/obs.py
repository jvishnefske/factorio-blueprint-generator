"""What the real server tells us, mapped onto the macro-world's state (172 features).

The macro-world (az/macro.py) is a surrogate. Its state is *corrected* by what the real
server shows after every real action: the inventory, the buffers of the machines the bot
built, the steam plant's fuel, the labs' packs, the game clock and where the character
stands are overwritten with the real values; what the server does not let us read between
autosaves (research progress, the plates a machine produced in total) keeps the surrogate's
own propagated value. :func:`correct` is that map, :func:`feature_agreement` the proof that
real and model features agree, feature by feature.

Pure: ``RealObs`` is plain data, built by az/real/env.py from the server's memory.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field

import numpy as np

from az import macro, sites

#: Anchors closer than this (tiles) make the character "at" that site.
AT_SITE = 9.0


@dataclass
class MachineRead:
    """One furnace/drill/boiler/lab as read from the server (None = not found)."""

    fuel: int = 0  # items in the fuel slot (coal)
    ore: int = 0
    plates: int = 0
    packs: int = 0


@dataclass
class RealObs:
    """Everything read from the real server after an action, in game units."""

    tick: int  # game ticks since the episode started
    pos: tuple[float, float]
    inventory: dict[str, int]
    researched: frozenset[str] = frozenset()
    queue: tuple[str, ...] = ()
    #: parallel to the executor's pair list: (drill read, furnace read), None if not seen
    pairs: list[tuple[MachineRead | None, MachineRead | None]] = field(default_factory=list)
    smelters: list[MachineRead | None] = field(default_factory=list)
    labs: list[MachineRead | None] = field(default_factory=list)
    boiler: MachineRead | None = None


def reconcile_fuel(model_s: float, items: int, per_item_s: float) -> float:
    """Burn time left, given the item count the server shows.

    The server shows whole items in the fuel slot, not the energy left in the item being
    burnt, so the real value lies in [items * per, (items + 1) * per]. The model's own value
    is kept when it is inside that band (it knows the fraction) and snapped to the band's
    nearest edge when it is not."""
    lo = items * per_item_s
    return min(max(model_s, lo), lo + per_item_s)


def nearest_anchor(pos: tuple[float, float], plan: sites.SitePlan, default: int) -> int:
    best, best_d = default, AT_SITE
    for i, (ax, ay) in enumerate(plan.anchors):
        d = math.hypot(pos[0] - ax, pos[1] - ay)
        if d < best_d:
            best, best_d = i, d
    return best


def research_bits(researched: frozenset[str]) -> int:
    names = ("steam-power", "electronics", "automation-science-pack", *macro.TECHS)
    return sum(1 << i for i, n in enumerate(names) if n in researched)


def correct(prior: macro.MacroState, obs: RealObs, plan: sites.SitePlan) -> macro.MacroState:
    """The surrogate's state `prior` (already advanced by the surrogate for the action just
    taken) with every observable overwritten by the real reading."""
    c = macro.consts()
    s = prior.clone()
    s.t = obs.tick / 60.0
    s.loc = nearest_anchor(obs.pos, plan, prior.loc)
    for item, i in macro.IDX.items():
        s.inv[i] = float(obs.inventory.get(item, 0))
    real_bits = research_bits(obs.researched)
    goal_bits = macro.B_AUTO | macro.B_EDRILL
    # the two goal techs count only when the server showed them finished; the surrogate's
    # earlier unlocks (steam, electronics, packs) stand because their triggers are exact
    s.researched = (prior.researched & ~goal_bits) | real_bits
    unseen = [
        t
        for t, bit in zip(macro.TECHS, (macro.B_AUTO, macro.B_EDRILL), strict=True)
        if prior.researched & bit and not real_bits & bit
    ]
    if unseen:  # the surrogate finished a technology the server has not shown yet
        s.done_t = None
        s.queue = tuple(unseen) + tuple(t for t in prior.queue if t not in unseen)
        s.units = max(prior.units, 0.98 * c.units[unseen[0]])
    pairs = []
    for i, p in enumerate(prior.pairs):
        kind, loc, ds, fs, ore, plates, made = p
        read = obs.pairs[i] if i < len(obs.pairs) else (None, None)
        drill, furnace = read
        if drill is not None:
            ds = reconcile_fuel(ds, drill.fuel, c.drill_s_per_coal)
        if furnace is not None:
            fs = reconcile_fuel(fs, furnace.fuel, c.furnace_s_per_coal)
            made += max(0.0, furnace.plates - plates)
            ore, plates = float(furnace.ore), float(furnace.plates)
        pairs.append((kind, loc, ds, fs, ore, plates, made))
    s.pairs = tuple(pairs)
    smelters = []
    for i, m in enumerate(prior.smelters):
        kind, fs, ore, plates = m
        read = obs.smelters[i] if i < len(obs.smelters) else None
        if read is not None:
            fs = reconcile_fuel(fs, read.fuel, c.furnace_s_per_coal)
            ore, plates = float(read.ore), float(read.plates)
        smelters.append((kind, fs, ore, plates))
    s.smelters = tuple(smelters)
    if obs.boiler is not None and s.power:
        s.boiler_j = min(
            max(s.boiler_j, obs.boiler.fuel * c.coal_j), (obs.boiler.fuel + 1) * c.coal_j
        )
    if obs.labs and any(lab is not None for lab in obs.labs):
        packs = [0.0, 0.0]
        for i, lab in enumerate(obs.labs[:2]):
            packs[i] = float(lab.packs) if lab is not None else prior.lab_packs[i]
        s.lab_packs = (packs[0], packs[1])
    if obs.queue and not unseen:
        s.queue = tuple(t for t in obs.queue if t in macro.TECHS and t not in obs.researched)
    return s


#: Features the real server cannot give directly, with what stands in for them.
UNOBSERVABLE = {
    36: "research progress (units): only an autosave read has it (up to a minute old); "
    "the surrogate's own integration is kept",
    55: "automation progress: same as 36",
    52: "plates made (iron): the production counter is only in an autosave; the surrogate's "
    "count, corrected by the plates seen in furnaces, is kept",
    53: "plates made (copper): same as 52",
    51: "moves/160: the env counts them",
    38: "drill fuel seconds (iron): whole coal items are read, the item being burnt is not; "
    "the surrogate's fraction is kept inside the real band",
    44: "drill fuel seconds (copper): same as 38",
    39: "furnace fuel seconds (iron): same as 38",
    45: "furnace fuel seconds (copper): same as 38",
    50: "smelter fuel seconds: same as 38",
    34: "boiler fuel energy: same as 38",
}


def feature_agreement(real: np.ndarray, model: np.ndarray) -> dict:
    """Compare two 172-float feature vectors: the mask must match exactly; the state part is
    reported per feature. Returns max/mean abs diff of the state part, the differing features
    and the mask bits that differ."""
    if real.shape != model.shape:
        raise ValueError(f"shapes {real.shape} and {model.shape} differ")
    n = macro.N_STATE_FEATURES
    d = np.abs(real[:n].astype(np.float64) - model[:n].astype(np.float64))
    mask_diff = [int(i) for i in np.flatnonzero(real[n:] != model[n:])]
    return {
        "state_max_abs": float(d.max()),
        "state_mean_abs": float(d.mean()),
        "differs": {int(i): float(d[i]) for i in np.flatnonzero(d > 1e-6)},
        "mask_differs": mask_diff,
        "mask_agree": len(mask_diff) == 0,
    }
