"""The macro-world: a compact, fast surrogate of SimWorld for the first milestones.

Why it exists (docs/AZ.md, "Feasibility"): a SimWorld state costs 40-50 ms to
deep-copy and a primitive step 20-30 ms (a wait far more), so a search of 64
simulations per move would spend minutes per move. The macro-world keeps only
what decides the time to the M3 goal (both first technologies researched):
the inventory, a few machine groups with fuel and buffers, the steam plant and
one lab queue. A state is a handful of floats and tuples; ``clone`` costs
microseconds and a step well under a millisecond.

It is not a second source of truth. Every constant comes from the game data
(the same file SimWorld reads), and ``az/executor.py`` replays any macro action
sequence in the real SimWorld; ``az/calib.py`` measures how far the two
disagree over random legal plans. A plan only counts after that replay.

Actions are the compiler's own verified primitives at the granularity the
mission uses them (mine N of a resource, craft N of an item, place a drill+
furnace pair, fuel, load, take, insert packs, queue research, wait), each
walking to its site first. The legality mask encodes what the primitive's
preconditions would check, so a masked-in action always has a chance to verify.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from functools import lru_cache

import numpy as np

from az import sites
from factorio_bot import gamedata, techstate

# -- the action table ------------------------------------------------------------

RESOURCES = ("iron-ore", "copper-ore", "coal", "stone")
MINE_COUNTS = (3, 5, 8, 10, 15, 20, 30, 40, 60)
CRAFTS = (
    ("stone-furnace", (1, 2, 4, 6, 8)),
    ("burner-mining-drill", (1, 2, 3)),
    ("offshore-pump", (1,)),
    ("boiler", (1,)),
    ("steam-engine", (1,)),
    ("small-electric-pole", (2,)),
    ("lab", (1, 2)),
    ("automation-science-pack", (5, 10, 15, 20, 25, 40)),
)
FUEL_COUNTS = (2, 3, 5, 8, 10, 20)
BOILER_COUNTS = (5, 10, 20, 40)
LOAD_COUNTS = (5, 10, 15, 20, 30, 40, 50)
WAIT_SECONDS = (5, 10, 20, 30, 60, 90, 120, 180, 240)
KINDS = ("iron", "copper")
PLATE_OF = {"iron": "iron-plate", "copper": "copper-plate"}
TECHS = ("automation", "electric-mining-drill")
GOAL = TECHS


@dataclass(frozen=True)
class Action:
    """One macro action: a kind and up to two small integer/str parameters."""

    kind: str
    a: str | int = ""
    b: int = 0

    def label(self) -> str:
        return f"{self.kind}({self.a},{self.b})" if self.b else f"{self.kind}({self.a})"


def build_actions() -> list[Action]:
    acts: list[Action] = []
    acts += [Action("mine", r, n) for r in RESOURCES for n in MINE_COUNTS]
    acts += [Action("craft", item, n) for item, counts in CRAFTS for n in counts]
    acts += [Action("build_pair", k) for k in KINDS]
    acts += [Action("build_smelter", k) for k in KINDS]
    acts += [Action("build_power"), Action("build_lab")]
    acts += [Action("fuel_pairs", k, n) for k in KINDS for n in FUEL_COUNTS]
    acts += [Action("fuel_boiler", "", n) for n in BOILER_COUNTS]
    acts += [Action("load", k, n) for k in KINDS for n in LOAD_COUNTS]
    acts += [Action("take", f"{src}:{k}") for src in ("pair", "smelter") for k in KINDS]
    acts += [Action("insert_packs"), Action("queue", "automation"), Action("queue", TECHS[1])]
    acts += [Action("wait", "", s) for s in WAIT_SECONDS]
    return acts


ACTIONS = build_actions()
N_ACTIONS = len(ACTIONS)
ACTION_INDEX = {(a.kind, a.a, a.b): i for i, a in enumerate(ACTIONS)}


def action_id(kind: str, a: str | int = "", b: int = 0) -> int:
    return ACTION_INDEX[(kind, a, b)]


# -- constants from the game data --------------------------------------------------

#: Inventory slots the macro-world tracks.
ITEMS = (
    "iron-ore",
    "copper-ore",
    "coal",
    "stone",
    "wood",
    "iron-plate",
    "copper-plate",
    "stone-furnace",
    "burner-mining-drill",
    "offshore-pump",
    "boiler",
    "steam-engine",
    "small-electric-pole",
    "lab",
    "automation-science-pack",
    "pipe",
)
IDX = {n: i for i, n in enumerate(ITEMS)}
RAW = frozenset({"iron-plate", "copper-plate", "stone", "wood", "coal"})

T_SCALE = 3600.0  # seconds: rewards and value targets are divided by this
MAX_MOVES = 160
MAX_TIME = 7200.0
TRUNCATION_PENALTY = 1.0  # added (in T_SCALE units) when the episode is cut short

MAX_PAIRS = {"iron": sites.MAX_IRON_PAIRS, "copper": sites.MAX_COPPER_PAIRS}

# Seconds the primitives spend besides walking and their payload (SimWorld).
PLACE_S = 0.2
INSERT_S = 0.3
TAKE_S = 0.3
QUEUE_S = 0.4

#: Pack-units a finished technology wastes in SimWorld: a substep overshoots the
#: unit count and the packs spent on the overshoot are gone (measured: 35 packs
#: for 35 units stopped 0.002 units short of electric-mining-drill).
RESEARCH_WASTE = 0.01

#: Seconds added per action kind for what the macro model does not see (the short
#: walks between entities, tree clearing, rounding); the mean SimWorld-minus-macro
#: difference over 2968 actions of 60 random plans (``python -m az.calib --fit``,
#: seed 3). Validated on 60 other plans (seed 4): 0 refusals, mean plan-time error
#: -0.05%, worst 0.45%.
FITTED_OVERHEAD = {
    "build_lab": 1.28,
    "build_pair": 0.06,
    "build_power": 3.89,
    "craft": 0.14,
    "fuel_pairs": 0.73,
    "insert_packs": 0.17,
    "load": 0.43,
    "mine": 0.18,
    "queue": 0.2,
    "take": 0.47,
}

ORE_CAP = 50.0  # a furnace's source slot
PLATE_CAP = 100.0  # its output slot


@dataclass(frozen=True)
class Consts:
    walk_speed: float
    mine_s: float  # seconds per hand-mined unit (mining_time / mining_speed)
    drill_rate: float  # ore per second of a burner drill
    furnace_rate: float  # plates per second of a stone furnace
    drill_s_per_coal: float
    furnace_s_per_coal: float
    coal_j: float
    lab_unit_s: float
    lab_w: float
    units: dict  # tech -> unit count
    recipes: dict


@lru_cache(maxsize=1)
def consts() -> Consts:
    gd = gamedata.load()
    coal = gd.fuel_value("coal")
    drill = gd.drills["burner-mining-drill"]
    furnace_w = gd.entities["stone-furnace"].energy_usage
    smelt = gd.recipes["iron-plate"].energy
    return Consts(
        walk_speed=gd.character.running_speed * 60,
        mine_s=gd.minables["iron-ore"].mining_time / gd.character.mining_speed,
        drill_rate=drill["mining_speed"] / gd.minables["iron-ore"].mining_time,
        furnace_rate=1.0 / smelt,
        drill_s_per_coal=coal / drill["energy_usage"],
        furnace_s_per_coal=coal / furnace_w,
        coal_j=coal,
        lab_unit_s=gd.techs["automation"].unit_time / gd.labs["lab"]["speed"],
        lab_w=gd.labs["lab"]["energy_usage"],
        units={t: gd.techs[t].unit_count for t in TECHS},
        recipes=gd.recipes,
    )


@lru_cache(maxsize=4096)
def craft_cost(item: str, n: int) -> tuple[tuple[tuple[str, int], ...], float, int]:
    """(raw materials, seconds, stone furnaces made on the way) to hand-craft `n` of `item`.

    Raw means the items the macro-world tracks as inventory (plates, stone,
    wood); every other ingredient is crafted on the way, like the game's
    crafting queue. A furnace the recipe tree needs is counted separately: the
    game uses furnaces already in the inventory first (a boiler or a drill eats
    the spare one), so the caller applies the stock (:func:`craft_plan`).
    """
    c = consts()
    raw: dict[str, int] = {}
    seconds = 0.0
    furnaces = 0

    def go(name: str, count: int, top: bool) -> None:
        nonlocal seconds, furnaces
        if name in RAW:
            raw[name] = raw.get(name, 0) + count
            return
        rec = c.recipes[name]
        per = rec.result_amount(name) or 1
        crafts = math.ceil(count / per)
        if name == "stone-furnace" and not top:
            furnaces += crafts
            return
        seconds += crafts * rec.energy
        for ing in rec.ingredients:
            go(ing.name, int(ing.amount * crafts), False)

    go(item, n, True)
    return tuple(sorted(raw.items())), seconds, furnaces


def craft_plan(item: str, n: int, furnace_stock: float) -> tuple[dict[str, int], float, int]:
    """Raw needs, seconds and furnaces taken from stock for crafting `n` of `item`."""
    raw, seconds, furnaces = craft_cost(item, n)
    need = dict(raw)
    used = min(int(furnace_stock), furnaces)
    made = furnaces - used  # furnaces crafted from stone on the way
    fur = c_furnace()
    if made:
        need["stone"] = need.get("stone", 0) + made * fur[0]
        seconds += made * fur[1]
    return need, seconds, used


@lru_cache(maxsize=1)
def c_furnace() -> tuple[int, float]:
    rec = consts().recipes["stone-furnace"]
    return int(rec.ingredients[0].amount), rec.energy


@lru_cache(maxsize=64)
def _unlocked(mask: int) -> frozenset[str]:
    names = ("steam-power", "electronics", "automation-science-pack", *TECHS)
    got = frozenset(t for i, t in enumerate(names) if mask >> i & 1)
    return frozenset(techstate.TechState(gd=gamedata.load(), researched=got).unlocked_recipes)


# -- the state ---------------------------------------------------------------------

# researched bits
B_STEAM, B_ELEC, B_PACK, B_AUTO, B_EDRILL = 1, 2, 4, 8, 16


class MacroState:
    """One macro-world state; ``clone`` is the only copy and it is cheap.

    pairs: tuples (kind, loc, drill_s, furnace_s, ore, plates, produced)
    smelters: tuples (kind, furnace_s, ore, plates)
    """

    __slots__ = (
        "t",
        "loc",
        "inv",
        "pairs",
        "smelters",
        "made_iron",
        "made_copper",
        "lab_crafted",
        "researched",
        "queue",
        "units",
        "power",
        "boiler_j",
        "labs",
        "lab_packs",
        "moves",
        "done_t",
    )

    def __init__(self) -> None:
        self.t = 0.0
        self.loc = sites.SPAWN
        self.inv = [0.0] * len(ITEMS)
        self.pairs: tuple = ()
        self.smelters: tuple = ()
        self.made_iron = 0.0
        self.made_copper = 0.0
        self.lab_crafted = False
        self.researched = 0
        self.queue: tuple = ()
        self.units = 0.0
        self.power = False
        self.boiler_j = 0.0
        self.labs = 0
        self.lab_packs = (0.0, 0.0)
        self.moves = 0
        self.done_t: float | None = None

    def clone(self) -> MacroState:
        s = MacroState.__new__(MacroState)
        s.t = self.t
        s.loc = self.loc
        s.inv = self.inv[:]
        s.pairs = self.pairs
        s.smelters = self.smelters
        s.made_iron = self.made_iron
        s.made_copper = self.made_copper
        s.lab_crafted = self.lab_crafted
        s.researched = self.researched
        s.queue = self.queue
        s.units = self.units
        s.power = self.power
        s.boiler_j = self.boiler_j
        s.labs = self.labs
        s.lab_packs = self.lab_packs
        s.moves = self.moves
        s.done_t = self.done_t
        return s

    def have(self, item: str) -> float:
        return self.inv[IDX[item]]

    @property
    def done(self) -> bool:
        return self.done_t is not None


def initial_state(start: dict[str, int] | None = None) -> MacroState:
    from az.world import START

    s = MacroState()
    for k, v in (start or START).items():
        if k in IDX:
            s.inv[IDX[k]] = float(v)
    return s


# -- machine integration -------------------------------------------------------------


def _run_furnace(
    drill_s: float,
    furn_s: float,
    ore: float,
    plates: float,
    dt: float,
    drilled: bool,
    c: Consts,
) -> tuple[float, float, float, float]:
    """Advance one drill+furnace (or a bare furnace) by `dt`; returns the new buffers.

    Piecewise-linear: segments end where a fuel runs out, the ore buffer empties
    or fills, or the output slot fills.
    """
    d, f = c.drill_rate, c.furnace_rate
    left = dt
    for _ in range(16):
        if left <= 1e-9:
            break
        d_on = drilled and drill_s > 1e-9 and ore < ORE_CAP - 1e-9
        f_on = furn_s > 1e-9 and plates < PLATE_CAP - 1e-9 and (ore > 1e-9 or d_on)
        if not d_on and not f_on:
            break
        rate_in = d if d_on else 0.0
        rate_out = (f if ore > 1e-9 else min(f, rate_in)) if f_on else 0.0
        seg = left
        if d_on:
            seg = min(seg, drill_s)
        if f_on:
            seg = min(seg, furn_s, (PLATE_CAP - plates) / rate_out if rate_out > 0 else seg)
        net = rate_in - rate_out
        if net > 1e-12 and d_on:
            seg = min(seg, (ORE_CAP - ore) / net)
        elif net < -1e-12 and ore > 1e-9:
            seg = min(seg, ore / -net)
        seg = max(seg, 1e-6)
        ore = max(0.0, ore + net * seg)
        plates += rate_out * seg
        if d_on:
            drill_s = max(0.0, drill_s - seg)
        if f_on:
            furn_s = max(0.0, furn_s - seg)
        left -= seg
    return drill_s, furn_s, ore, plates


def _run_labs(s: MacroState, dt: float, c: Consts) -> float:
    """Advance research by `dt` (mutates `s`); returns the time the goal was reached, or -1."""
    left = dt
    elapsed = 0.0
    packs = list(s.lab_packs)
    for _ in range(64):
        if left <= 1e-9 or not s.queue or not s.power or s.boiler_j <= 1e-9:
            break
        on = [i for i in range(s.labs) if packs[i] > 1e-9]
        if not on:
            break
        rate = len(on) / c.lab_unit_s  # units per second
        tech = s.queue[0]
        seg = min(
            left,
            (c.units[tech] + RESEARCH_WASTE - s.units) / rate,
            s.boiler_j / (c.lab_w * len(on)),
        )
        seg = min(seg, min(packs[i] for i in on) * c.lab_unit_s)
        seg = max(seg, 1e-9)
        s.units += rate * seg
        s.boiler_j = max(0.0, s.boiler_j - c.lab_w * len(on) * seg)
        for i in on:
            packs[i] = max(0.0, packs[i] - seg / c.lab_unit_s)
        left -= seg
        elapsed += seg
        if s.units >= c.units[tech] + RESEARCH_WASTE - 1e-7:
            s.queue = s.queue[1:]
            s.units = 0.0
            s.researched |= B_AUTO if tech == "automation" else B_EDRILL
            if s.researched & B_AUTO and s.researched & B_EDRILL and s.done_t is None:
                s.lab_packs = tuple(packs)
                return elapsed
    s.lab_packs = tuple(packs)
    return -1.0


def _grant_triggers(s: MacroState) -> None:
    if not s.researched & B_STEAM and math.floor(s.made_iron) >= 50:
        s.researched |= B_STEAM
    if not s.researched & B_ELEC and math.floor(s.made_copper) >= 10:
        s.researched |= B_ELEC
    if (
        not s.researched & B_PACK
        and s.lab_crafted
        and s.researched & B_STEAM
        and s.researched & B_ELEC
    ):
        s.researched |= B_PACK


def advance(s: MacroState, dt: float) -> None:
    """Let `dt` seconds of game time pass (machines, labs, triggers); mutates `s`."""
    if dt <= 0 or s.done:
        return
    c = consts()
    hit = _run_labs(s, dt, c)
    if hit >= 0:
        dt = hit
        s.done_t = s.t + hit
    if s.pairs:
        out = []
        for kind, loc, ds, fs, ore, plates, made in s.pairs:
            ds, fs, ore, plates2 = _run_furnace(ds, fs, ore, plates, dt, True, c)
            out.append((kind, loc, ds, fs, ore, plates2, made + max(0.0, plates2 - plates)))
            if kind == "iron":
                s.made_iron += max(0.0, plates2 - plates)
            else:
                s.made_copper += max(0.0, plates2 - plates)
        s.pairs = tuple(out)
    if s.smelters:
        out = []
        for kind, fs, ore, plates in s.smelters:
            _, fs, ore, plates2 = _run_furnace(0.0, fs, ore, plates, dt, False, c)
            out.append((kind, fs, ore, plates2))
            if kind == "iron":
                s.made_iron += max(0.0, plates2 - plates)
            else:
                s.made_copper += max(0.0, plates2 - plates)
        s.smelters = tuple(out)
    s.t += dt
    _grant_triggers(s)


def _walk(s: MacroState, dest: int, plan: sites.SitePlan) -> float:
    if s.loc == dest:
        return 0.0
    dt = plan.dist(s.loc, dest) / consts().walk_speed
    s.loc = dest
    return dt


# -- the game ----------------------------------------------------------------------


class MacroGame:
    """The ``az.mcts.Game`` over :class:`MacroState` (deterministic, pure)."""

    n_actions = N_ACTIONS

    def __init__(self, plan: sites.SitePlan, overhead: dict[str, float] | None = None):
        self.plan = plan
        #: Seconds added per action kind for what the macro model does not see
        #: (extra short walks between entities, tree clearing); fitted in az/calib.py.
        self.overhead = FITTED_OVERHEAD if overhead is None else overhead
        self._c = consts()

    # -- legality ----------------------------------------------------------------

    def legal_mask(self, s: MacroState) -> np.ndarray:
        mask = np.zeros(N_ACTIONS, dtype=bool)
        if s.done:
            return mask
        iron_pairs = sum(1 for p in s.pairs if p[0] == "iron")
        copper_pairs = sum(1 for p in s.pairs if p[0] == "copper")
        n_smelters = {k: sum(1 for m in s.smelters if m[0] == k) for k in KINDS}
        pair_n = {"iron": iron_pairs, "copper": copper_pairs}
        coal = s.have("coal")
        for i, a in enumerate(ACTIONS):
            k = a.kind
            if k == "mine":
                ok = True
            elif k == "craft":
                ok = self._craft_legal(s, a.a, a.b)
            elif k == "build_pair":
                ok = (
                    s.have("burner-mining-drill") >= 1
                    and s.have("stone-furnace") >= 1
                    and pair_n[a.a] < MAX_PAIRS[a.a]
                )
            elif k == "build_smelter":
                ok = s.have("stone-furnace") >= 1 and sum(n_smelters.values()) < sites.MAX_SMELTERS
            elif k == "build_power":
                ok = (
                    not s.power
                    and s.have("offshore-pump") >= 1
                    and s.have("boiler") >= 1
                    and s.have("steam-engine") >= 1
                    and s.have("iron-plate") >= 1
                )
            elif k == "build_lab":
                need_poles = 2 if s.labs == 0 else 0
                ok = (
                    s.power
                    and s.labs < len(self.plan.lab_tiles)
                    and s.have("lab") >= 1
                    and s.have("small-electric-pole") >= need_poles
                )
            elif k == "fuel_pairs":
                n = sum(1 for p in s.pairs if p[0] == a.a)
                ok = n > 0 and coal >= 2 * a.b * n
            elif k == "fuel_boiler":
                ok = s.power and coal >= a.b
            elif k == "load":
                m = n_smelters[a.a]
                each = math.ceil(a.b / m) if m else 0
                ok = (
                    m > 0
                    and each <= ORE_CAP
                    and s.have(f"{a.a}-ore") >= a.b
                    and coal >= m * _load_coal(each)
                )
            elif k == "take":
                ok = self._takeable(s, a.a) >= 1
            elif k == "insert_packs":
                ok = s.labs > 0 and s.have("automation-science-pack") >= 1
            elif k == "queue":
                bit = B_AUTO if a.a == "automation" else B_EDRILL
                ok = bool(s.researched & B_PACK) and not s.researched & bit and a.a not in s.queue
            else:  # wait
                ok = True
            mask[i] = ok
        return mask

    def _craft_legal(self, s: MacroState, item: str, n: int) -> bool:
        if item not in _unlocked(s.researched):
            return False
        need = self._craft_need(s, item, n)
        return need is not None

    def _craft_need(self, s: MacroState, item: str, n: int):
        """(raw needs, seconds, furnaces from stock), or None if the craft is impossible."""
        un = _unlocked(s.researched)
        if any(name not in un for name in _intermediates(item)):
            return None
        need, sec, used = craft_plan(item, n, s.have("stone-furnace"))
        for name, amount in need.items():
            if amount > 0 and s.have(name) < amount:
                return None
        return need, sec, used

    def _takeable(self, s: MacroState, spec: str) -> float:
        src, kind = spec.split(":")
        if src == "pair":
            return sum(math.floor(p[5]) for p in s.pairs if p[0] == kind)
        return sum(math.floor(m[3]) for m in s.smelters if m[0] == kind)

    # -- transition ----------------------------------------------------------------

    def step(self, s: MacroState, action: int) -> tuple[MacroState, float, bool]:
        n = s.clone()
        t0 = n.t
        a = ACTIONS[action]
        getattr(self, f"_do_{a.kind}")(n, a)
        n.moves += 1
        extra = self.overhead.get(a.kind, 0.0)
        if extra:
            advance(n, extra)
        dt = (n.done_t if n.done else n.t) - t0
        if n.done:
            n.t = n.done_t
            return n, -dt / T_SCALE, True
        if n.t >= MAX_TIME or n.moves >= MAX_MOVES:
            return n, -dt / T_SCALE - TRUNCATION_PENALTY, True
        return n, -dt / T_SCALE, False

    def _go(self, s: MacroState, dest: int) -> None:
        advance(s, _walk(s, dest, self.plan))

    def _do_mine(self, s: MacroState, a: Action) -> None:
        loc = {
            "iron-ore": sites.HUB,
            "copper-ore": sites.COPPER,
            "coal": sites.COAL,
            "stone": sites.STONE,
        }[a.a]
        self._go(s, loc)
        s.inv[IDX[a.a]] += a.b
        advance(s, a.b * self._c.mine_s)

    def _do_craft(self, s: MacroState, a: Action) -> None:
        need, sec, used = self._craft_need(s, a.a, a.b)
        for name, amount in need.items():
            if amount > 0:
                s.inv[IDX[name]] -= amount
        s.inv[IDX["stone-furnace"]] -= used
        per = self._c.recipes[a.a].result_amount(a.a) or 1
        got = math.ceil(a.b / per) * per
        s.inv[IDX[a.a]] += got
        if a.a == "lab":
            s.lab_crafted = True
        advance(s, sec)

    def _do_build_pair(self, s: MacroState, a: Action) -> None:
        k = sum(1 for p in s.pairs if p[0] == a.a)
        loc = sites.HUB if a.a == "iron" else sites.CPAIR
        self._go(s, loc)
        s.inv[IDX["burner-mining-drill"]] -= 1
        s.inv[IDX["stone-furnace"]] -= 1
        s.pairs = (*s.pairs, (a.a, loc, 0.0, 0.0, 0.0, 0.0, 0.0))
        advance(s, 2 * PLACE_S + self.plan.clear_s.get(f"{a.a}-pair-{k}", 0.0))

    def _do_build_smelter(self, s: MacroState, a: Action) -> None:
        k = len(s.smelters)
        self._go(s, sites.SMELT)
        s.inv[IDX["stone-furnace"]] -= 1
        s.smelters = (*s.smelters, (a.a, 0.0, 0.0, 0.0))
        advance(s, PLACE_S + self.plan.clear_s.get(f"smelter-{k}", 0.0))

    def _do_build_power(self, s: MacroState, a: Action) -> None:
        self._go(s, sites.POWER)
        s.inv[IDX["iron-plate"]] -= 1
        for name in ("offshore-pump", "boiler", "steam-engine"):
            s.inv[IDX[name]] -= 1
        s.power = True
        advance(s, 0.5 + 4 * PLACE_S + self.plan.clear_s.get("power", 0.0))

    def _do_build_lab(self, s: MacroState, a: Action) -> None:
        self._go(s, sites.POWER)
        poles = 2 if s.labs == 0 else 0
        s.inv[IDX["lab"]] -= 1
        s.inv[IDX["small-electric-pole"]] -= poles
        s.labs += 1
        advance(s, (1 + poles) * PLACE_S)

    def _do_fuel_pairs(self, s: MacroState, a: Action) -> None:
        c = self._c
        loc = sites.HUB if a.a == "iron" else sites.CPAIR
        self._go(s, loc)
        out, n = [], 0
        for p in s.pairs:
            if p[0] == a.a:
                n += 1
                p = (
                    p[0],
                    p[1],
                    p[2] + a.b * c.drill_s_per_coal,
                    p[3] + a.b * c.furnace_s_per_coal,
                    *p[4:],
                )
            out.append(p)
        s.pairs = tuple(out)
        s.inv[IDX["coal"]] -= 2 * a.b * n
        advance(s, 2 * n * INSERT_S)

    def _do_fuel_boiler(self, s: MacroState, a: Action) -> None:
        self._go(s, sites.POWER)
        s.inv[IDX["coal"]] -= a.b
        s.boiler_j += a.b * self._c.coal_j
        advance(s, INSERT_S)

    def _do_load(self, s: MacroState, a: Action) -> None:
        c = self._c
        self._go(s, sites.SMELT)
        idx = [i for i, m in enumerate(s.smelters) if m[0] == a.a]
        base, rem = divmod(a.b, len(idx))
        out = list(s.smelters)
        spent_coal = 0
        for j, i in enumerate(idx):
            ore_each = base + (1 if j < rem else 0)
            coal_each = _load_coal(ore_each)
            kind, fs, ore, plates = out[i]
            out[i] = (kind, fs + coal_each * c.furnace_s_per_coal, ore + ore_each, plates)
            spent_coal += coal_each
        s.smelters = tuple(out)
        s.inv[IDX[f"{a.a}-ore"]] -= a.b
        s.inv[IDX["coal"]] -= spent_coal
        advance(s, 2 * len(idx) * INSERT_S)

    def _do_take(self, s: MacroState, a: Action) -> None:
        src, kind = a.a.split(":")
        n_taken = 0
        if src == "pair":
            self._go(s, sites.HUB if kind == "iron" else sites.CPAIR)
            out = []
            for p in s.pairs:
                if p[0] == kind and math.floor(p[5]) >= 1:
                    got = math.floor(p[5])
                    s.inv[IDX[PLATE_OF[kind]]] += got
                    p = (*p[:5], p[5] - got, p[6])
                    n_taken += 1
                out.append(p)
            s.pairs = tuple(out)
        else:
            self._go(s, sites.SMELT)
            out = []
            for m in s.smelters:
                if m[0] == kind and math.floor(m[3]) >= 1:
                    got = math.floor(m[3])
                    s.inv[IDX[PLATE_OF[kind]]] += got
                    m = (m[0], m[1], m[2], m[3] - got)
                    n_taken += 1
                out.append(m)
            s.smelters = tuple(out)
        advance(s, n_taken * TAKE_S)

    def _do_insert_packs(self, s: MacroState, a: Action) -> None:
        self._go(s, sites.POWER)
        total = int(s.have("automation-science-pack"))
        base, rem = divmod(total, s.labs)
        packs = list(s.lab_packs)
        for i in range(s.labs):
            packs[i] += base + (1 if i < rem else 0)
        s.lab_packs = tuple(packs)
        s.inv[IDX["automation-science-pack"]] = 0.0
        advance(s, s.labs * INSERT_S)

    def _do_queue(self, s: MacroState, a: Action) -> None:
        if not s.queue:
            s.units = 0.0
        s.queue = (*s.queue, a.a)
        advance(s, QUEUE_S)

    def _do_wait(self, s: MacroState, a: Action) -> None:
        advance(s, float(a.b))

    # -- features --------------------------------------------------------------------

    def features(self, s: MacroState) -> np.ndarray:
        return features(s, self.legal_mask(s))


def _load_coal(ore_each: int) -> int:
    """Coal put into one smelter for `ore_each` ore (the compiler's fuel_for rule)."""
    c = consts()
    secs = ore_each / c.furnace_rate
    return max(2, math.ceil(secs / c.furnace_s_per_coal) + 2)


@lru_cache(maxsize=256)
def _intermediates(item: str) -> tuple[str, ...]:
    c = consts()
    out: list[str] = [item]

    def go(name: str) -> None:
        for ing in c.recipes[name].ingredients:
            if ing.name not in RAW:
                out.append(ing.name)
                go(ing.name)

    go(item)
    return tuple(out)


N_STATE_FEATURES = 64
N_FEATURES = N_STATE_FEATURES + N_ACTIONS


def _lg(x: float) -> float:
    return math.log1p(max(0.0, x)) / 5.0


def features(s: MacroState, mask: np.ndarray) -> np.ndarray:
    """Fixed-size float32 vector: state features (log-scaled counts) then the mask."""
    f = np.zeros(N_FEATURES, dtype=np.float32)
    f[0] = s.t / T_SCALE
    f[1 + s.loc] = 1.0  # 1..8
    for i, v in enumerate(s.inv):  # 9..24
        f[9 + i] = _lg(v)
    for b in range(5):  # 25..29: steam, electronics, pack, automation, e-drill
        f[25 + b] = 1.0 if s.researched >> b & 1 else 0.0
    f[30] = 1.0 if "automation" in s.queue else 0.0
    f[31] = 1.0 if "electric-mining-drill" in s.queue else 0.0
    f[32] = s.labs / 2.0
    f[33] = 1.0 if s.power else 0.0
    f[34] = _lg(s.boiler_j / consts().coal_j)
    f[35] = _lg(sum(s.lab_packs))
    c = consts()
    f[36] = s.units / 25.0
    for k, kind in enumerate(KINDS):
        ps = [p for p in s.pairs if p[0] == kind]
        f[37 + 6 * k] = len(ps) / MAX_PAIRS[kind]
        f[38 + 6 * k] = _lg(min((p[2] for p in ps), default=0.0))
        f[39 + 6 * k] = _lg(min((p[3] for p in ps), default=0.0))
        f[40 + 6 * k] = _lg(sum(p[5] for p in ps))
        sm = [m for m in s.smelters if m[0] == kind]
        f[41 + 6 * k] = len(sm) / sites.MAX_SMELTERS
        f[42 + 6 * k] = _lg(sum(m[3] for m in sm))
    f[49] = _lg(sum(m[2] for m in s.smelters))
    f[50] = _lg(min((m[1] for m in s.smelters), default=0.0))
    f[51] = min(1.0, s.moves / MAX_MOVES)
    f[52] = _lg(s.made_iron)
    f[53] = _lg(s.made_copper)
    f[54] = 1.0 if s.lab_crafted else 0.0
    f[55] = min(1.0, c.units["automation"] and s.units / c.units["automation"])
    f[N_STATE_FEATURES:] = mask
    return f


# -- the value target ---------------------------------------------------------------


def value_target(time_to_go: float) -> float:
    """Normalised time-to-go in (-1, 0]: -time_to_go / T_SCALE, clipped."""
    return max(-1.0, -time_to_go / T_SCALE)
