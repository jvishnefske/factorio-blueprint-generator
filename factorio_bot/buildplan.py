"""Time-indexed build-order planner: a MILP over discrete build actions.

`lp.optimize_rates` sizes a *steady-state* factory. A speedrun is not in
steady state: what is built first is what pays for everything after it, so
capacity compounds. This module plans the growth itself.

The run is cut into periods of `period` seconds. Each **action** is a unit of
building the character can do - a pair of drills on one patch, a furnace
column, a science cell, a lab, a steam engine - with:

- a cost: items taken out of stock, and character seconds (crafting, placing);
- a location (a **site**: a patch, the base), so building it means a trip;
- prerequisites: technologies that must be researched before it goes down;
- an output: item rates per unit while it runs (negative = consumption), its
  electric draw (negative = supply), and the ore it takes from its site.

Technologies are researched by labs (an action too) at the data's unit cost,
consuming packs from stock as they progress. **Goals** (milestones) are sets
of technologies, built units and cumulative production; the objective is the
weighted sum of the times at which they are first met.

Variables per period t (``n`` cumulative units built, ``u`` units running,
``q`` research progress in [0, 1], ``r``/``g`` researched/goal-met binaries,
``S`` item stock, ``v`` site-visited binaries) and constraints:

- stock balance: S[t] = S[t-1] + period * rates . u[t] - cost . (n[t]-n[t-1])
  - packs . (q[t]-q[t-1]) - once . (y[t]-y[t-1]) >= 0  (what is built is paid
  for from what was made; ``y`` flips to 1 with an action's first unit, which
  pays its one-off cost - the buffers a new kind of module fills);
- a unit runs only once it stood at the start of the period: u[t] <= n[t-1];
- character time, cumulative: labour . n[t] + the round trips to every site
  visited so far <= t periods (the walking term is sequence-dependent in
  reality; a round trip per visited site is its upper bound, and the ordering
  pass below shortens it; cumulative, because idle time can be spent crafting
  ahead and one unit may take longer than a period);
- power: draw . u[t] <= 0 (generators carry negative draw);
- finite ore: total mined from a site <= its ore, and its drill slots;
- techs: an action needs its techs researched before the period starts,
  research needs its prerequisites researched, labs cap progress per period;
- goals: met only once every one of their terms holds.

Solved with scipy.optimize.milp (HiGHS). Determinism: same problem, same
answer - the solver runs with a node limit and a relative gap, never a wall
clock, so the plan cannot depend on how loaded the host is.

What it does not model, plainly: logistics (as in the simulator, one shared
pool), sub-period timing (everything inside one period is "at its end"), and
the exact walking tour (handled by :func:`order_builds` afterwards).
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field

#: Walking speed used for trip costs, tiles per second (the character's
#: 0.15 tiles/tick running speed; live/octile.py measures 38/256 per tick).
WALK_TILES_PER_SECOND = 8.9


@dataclass(frozen=True)
class Site:
    name: str
    x: float
    y: float
    resource: str | None = None
    ore: float = math.inf  # total ore left on the site (inf: unbounded)
    slots: int | None = None  # drill units that fit (None: unbounded)


@dataclass(frozen=True)
class Action:
    name: str
    site: str
    cost: dict = field(default_factory=dict)  # item -> count per unit
    labour: float = 0.0  # character seconds per unit, excluding walking
    rates: dict = field(default_factory=dict)  # item -> per second per running unit
    power: float = 0.0  # watts per running unit (negative: supply)
    techs: frozenset = frozenset()
    ore: float = 0.0  # ore/s drawn from the site per running unit
    max_units: int = 50
    initial: int = 0  # units already standing when the plan starts
    lab_speed: float = 0.0  # research units*seconds per second per running unit
    kind: str = ""  # free-form tag for the consumer (compiler front-end)
    params: dict = field(default_factory=dict)
    # A factory module that runs whenever it stands (its inserters pull from
    # the shared pool whether or not the plan would like it to idle): the
    # plan must keep it fed. Labs and generators are not: they follow demand.
    always_on: bool = False
    # Items taken once, when the first unit goes down: the shared buffers a
    # new kind of module fills before its product flows (ten stacks of each
    # intermediate on the bus, in the simulator's model of belts and chests).
    once_cost: dict = field(default_factory=dict)


@dataclass(frozen=True)
class Tech:
    name: str
    prerequisites: frozenset = frozenset()
    packs: dict = field(default_factory=dict)  # pack -> total count
    work: float = 0.0  # units * unit time (lab-seconds at speed 1)


@dataclass(frozen=True)
class Goal:
    name: str
    weight: float = 1.0
    techs: frozenset = frozenset()
    units: dict = field(default_factory=dict)  # action -> units standing
    produced: dict = field(default_factory=dict)  # item -> cumulative production


@dataclass
class Problem:
    actions: list[Action]
    techs: list[Tech]
    goals: list[Goal]
    sites: list[Site]
    base: tuple[float, float] = (0.0, 0.0)
    stock: dict = field(default_factory=dict)  # item -> count at the start
    researched: frozenset = frozenset()
    period: float = 600.0
    periods: int = 60
    labour_share: float = 0.9  # of each period the character can spend building

    def site(self, name: str) -> Site:
        for s in self.sites:
            if s.name == name:
                return s
        raise KeyError(name)

    def trip_seconds(self, site: str) -> float:
        """Round trip from the base to a site, at running speed (octile metric)."""
        return 2.0 * _octile(self.site(site), self.base) / WALK_TILES_PER_SECOND


@dataclass
class Order:
    """One entry of the ordered build plan the compiler consumes."""

    period: int
    kind: str  # "build" | "research"
    name: str  # action or tech name
    units: int = 0
    site: str = ""

    def as_dict(self) -> dict:
        out = {"period": self.period, "kind": self.kind, "name": self.name}
        if self.kind == "build":
            out.update(units=self.units, site=self.site)
        return out


@dataclass
class Plan:
    status: str
    objective: float
    period: float
    goal_times: dict[str, float]  # goal -> seconds from the plan's start (inf: not met)
    builds: dict[str, list[int]]  # action -> units built in each period
    running: dict[str, list[float]]
    research_done: dict[str, int]  # tech -> period it completes
    research_start: dict[str, int]  # tech -> first period with progress
    orders: list[Order]
    walk_seconds: float  # the ordered tour's walking, all periods
    labour_seconds: float

    def as_dict(self) -> dict:
        return {
            "status": self.status,
            "objective": round(self.objective, 3),
            "period_s": self.period,
            "goal_times_s": {
                k: (None if math.isinf(v) else round(v, 1)) for k, v in self.goal_times.items()
            },
            "research_order": sorted(self.research_done, key=lambda k: self.research_done[k]),
            "orders": [o.as_dict() for o in self.orders],
            "walk_s": round(self.walk_seconds, 1),
            "labour_s": round(self.labour_seconds, 1),
        }


class PlanError(RuntimeError):
    pass


def _milp():
    try:
        from scipy.optimize import Bounds, LinearConstraint, milp
        from scipy.sparse import coo_matrix
    except ImportError as exc:  # pragma: no cover - only without scipy
        raise RuntimeError("the build planner needs scipy (pip install scipy)") from exc
    return milp, LinearConstraint, Bounds, coo_matrix


class _Index:
    """Column bookkeeping: name -> column, with bounds and integrality."""

    def __init__(self):
        self.lo: list[float] = []
        self.hi: list[float] = []
        self.integral: list[int] = []
        self.cols: dict[tuple, int] = {}

    def add(self, key: tuple, lo: float, hi: float, integral: bool) -> int:
        col = len(self.lo)
        self.cols[key] = col
        self.lo.append(lo)
        self.hi.append(hi)
        self.integral.append(1 if integral else 0)
        return col

    def __getitem__(self, key: tuple) -> int:
        return self.cols[key]

    def __len__(self) -> int:
        return len(self.lo)


class _Rows:
    def __init__(self):
        self.r: list[int] = []
        self.c: list[int] = []
        self.v: list[float] = []
        self.lo: list[float] = []
        self.hi: list[float] = []

    def add(self, terms: dict[int, float], lo: float, hi: float) -> None:
        row = len(self.lo)
        for col, val in terms.items():
            if val:
                self.r.append(row)
                self.c.append(col)
                self.v.append(val)
        self.lo.append(lo)
        self.hi.append(hi)


def _add(terms: dict[int, float], col: int, val: float) -> None:
    terms[col] = terms.get(col, 0.0) + val


def solve(
    problem: Problem, node_limit: int = 20000, mip_rel_gap: float = 0.02, disp: bool = False
) -> Plan:
    """Build and solve the MILP; returns the plan with an ordered build list."""
    milp, LinearConstraint, Bounds, coo_matrix = _milp()
    P, T, dt = problem, problem.periods, problem.period
    actions = P.actions
    techs = [k for k in P.techs if k.name not in P.researched]
    tech_names = {k.name for k in techs}
    items = sorted(
        {i for a in actions for i in (*a.cost, *a.rates, *a.once_cost)}
        | {i for k in techs for i in k.packs}
        | {i for g in P.goals for i in g.produced}
    )
    sites_used = sorted({a.site for a in actions})
    idx = _Index()
    for a in actions:
        for t in range(1, T + 1):
            idx.add(("n", a.name, t), a.initial, max(a.initial, a.max_units), True)
            idx.add(("u", a.name, t), 0.0, max(a.initial, a.max_units), False)
    for k in techs:
        for t in range(1, T + 1):
            idx.add(("q", k.name, t), 0.0, 1.0, False)
            idx.add(("r", k.name, t), 0.0, 1.0, True)
    for g in P.goals:
        for t in range(1, T + 1):
            idx.add(("g", g.name, t), 0.0, 1.0, True)
    once = [a for a in actions if a.once_cost]
    for a in once:
        for t in range(1, T + 1):
            # 1 once the first unit stands (fixed to 1 if one stood at the start)
            idx.add(("y", a.name, t), 1.0 if a.initial else 0.0, 1.0, True)
    for i in items:
        for t in range(1, T + 1):
            idx.add(("S", i, t), 0.0, math.inf, False)
    for s in sites_used:
        for t in range(1, T + 1):
            idx.add(("v", s, t), 0.0, 1.0, True)

    rows = _Rows()

    def n(a: Action, t: int) -> tuple[int | None, float]:
        """(column, constant) for n[a, t]; t = 0 is the initial count."""
        return (None, float(a.initial)) if t == 0 else (idx[("n", a.name, t)], 0.0)

    def tech_done(name: str, t: int) -> tuple[int | None, float]:
        if name not in tech_names:
            return (None, 1.0 if name in P.researched else 0.0)
        return (None, 0.0) if t == 0 else (idx[("r", name, t)], 0.0)

    def q(k: Tech, t: int) -> tuple[int | None, float]:
        return (None, 0.0) if t == 0 else (idx[("q", k.name, t)], 0.0)

    def put(terms: dict[int, float], ref: tuple[int | None, float], coef: float) -> float:
        """Add coef * ref to terms; returns the constant part times coef."""
        col, const = ref
        if col is None:
            return coef * const
        _add(terms, col, coef)
        return 0.0

    for t in range(1, T + 1):
        for a in actions:
            # monotone builds; a unit runs only once it stands
            terms: dict[int, float] = {}
            c = put(terms, n(a, t), 1.0) + put(terms, n(a, t - 1), -1.0)
            rows.add(terms, -c, math.inf)
            terms = {idx[("u", a.name, t)]: 1.0}
            c = put(terms, n(a, t - 1), -1.0)
            rows.add(terms, -c if a.always_on else -math.inf, -c)
            # techs before the period starts
            for tech in sorted(a.techs):
                terms = {}
                c = put(terms, n(a, t), 1.0)
                c += put(terms, tech_done(tech, t - 1), -float(max(a.initial, a.max_units)))
                rows.add(terms, -math.inf, -c)
        for k in techs:
            terms = {}
            c = put(terms, q(k, t), 1.0) + put(terms, q(k, t - 1), -1.0)
            rows.add(terms, -c, math.inf)  # progress never goes back
            rows.add({idx[("r", k.name, t)]: 1.0, idx[("q", k.name, t)]: -1.0}, -math.inf, 0.0)
            if t > 1:
                rows.add(
                    {idx[("r", k.name, t)]: 1.0, idx[("r", k.name, t - 1)]: -1.0}, 0.0, math.inf
                )
            for pre in sorted(k.prerequisites):
                # k makes progress in a period only if its prerequisites are
                # done by that period's end: the labs' capacity bounds the work
                # of both. Requiring them a period earlier made a 15-deep chain
                # take 15 periods however many labs stood idle.
                terms = {idx[("q", k.name, t)]: 1.0}
                c = put(terms, tech_done(pre, t), -1.0)
                rows.add(terms, -math.inf, -c)
        # labs: progress this period within the labs' capacity
        terms = {}
        for k in techs:
            if k.work > 0:
                put(terms, q(k, t), k.work)
                put(terms, q(k, t - 1), -k.work)
        for a in actions:
            if a.lab_speed > 0:
                _add(terms, idx[("u", a.name, t)], -a.lab_speed * dt)
        if terms:
            rows.add(terms, -math.inf, 0.0)
        # stock balance per item
        for i in items:
            terms = {idx[("S", i, t)]: 1.0}
            const = 0.0
            if t > 1:
                _add(terms, idx[("S", i, t - 1)], -1.0)
            else:
                const += float(P.stock.get(i, 0.0))
            for a in actions:
                if a.rates.get(i):
                    _add(terms, idx[("u", a.name, t)], -dt * a.rates[i])
                if a.cost.get(i):
                    const -= put(terms, n(a, t), a.cost[i])
                    const -= put(terms, n(a, t - 1), -a.cost[i])
            for k in techs:
                if k.packs.get(i):
                    const -= put(terms, q(k, t), k.packs[i])
                    const -= put(terms, q(k, t - 1), -k.packs[i])
            for a in once:
                if a.once_cost.get(i) and not a.initial:
                    _add(terms, idx[("y", a.name, t)], a.once_cost[i])
                    if t > 1:
                        _add(terms, idx[("y", a.name, t - 1)], -a.once_cost[i])
            rows.add(terms, const, const)
        for a in once:
            # y[t] is 1 once any unit stands, and never goes back
            terms = {idx[("n", a.name, t)]: 1.0, idx[("y", a.name, t)]: -float(a.max_units)}
            rows.add(terms, -math.inf, 0.0)
            if t > 1:
                rows.add(
                    {idx[("y", a.name, t)]: 1.0, idx[("y", a.name, t - 1)]: -1.0}, 0.0, math.inf
                )
        # power
        terms = {idx[("u", a.name, t)]: a.power for a in actions if a.power}
        if terms:
            rows.add(terms, -math.inf, 0.0)
        # character time, cumulative: what is built by the end of period t,
        # plus a round trip per visited site, fits in t periods of hands. The
        # cumulative form lets idle time be spent crafting ahead (stock first,
        # then one trip) and lets one unit take longer than a period.
        terms = {}
        const = 0.0
        for a in actions:
            if a.labour:
                const += put(terms, n(a, t), a.labour)
                const -= a.labour * a.initial
        for s in sites_used:
            trip = P.trip_seconds(s)
            if trip > 0:
                for tau in range(1, t + 1):
                    _add(terms, idx[("v", s, tau)], trip)
            visit: dict[int, float] = {idx[("v", s, t)]: -1000.0}
            vc = 0.0
            for a in actions:
                if a.site == s:
                    vc += put(visit, n(a, t), 1.0)
                    vc += put(visit, n(a, t - 1), -1.0)
            rows.add(visit, -math.inf, -vc)
        rows.add(terms, -math.inf, P.labour_share * dt * t - const)
        # goals
        for g in P.goals:
            gcol = idx[("g", g.name, t)]
            if t > 1:
                rows.add({gcol: 1.0, idx[("g", g.name, t - 1)]: -1.0}, 0.0, math.inf)
            for tech in sorted(g.techs):
                terms = {gcol: 1.0}
                c = put(terms, tech_done(tech, t), -1.0)
                rows.add(terms, -math.inf, -c)
            for aname, units in sorted(g.units.items()):
                a = next(x for x in actions if x.name == aname)
                terms = {gcol: float(units)}
                c = put(terms, n(a, t), -1.0)
                rows.add(terms, -math.inf, -c)
            for item, amount in sorted(g.produced.items()):
                terms = {gcol: float(amount)}
                for tau in range(1, t + 1):
                    for a in actions:
                        if a.rates.get(item, 0.0) > 0:
                            _add(terms, idx[("u", a.name, tau)], -dt * a.rates[item])
                rows.add(terms, -math.inf, 0.0)
    # finite ore and drill slots, over the whole horizon
    for s in P.sites:
        miners = [a for a in actions if a.site == s.name and a.ore > 0]
        if miners and not math.isinf(s.ore):
            terms = {}
            for a in miners:
                for t in range(1, T + 1):
                    _add(terms, idx[("u", a.name, t)], dt * a.ore)
            rows.add(terms, -math.inf, s.ore)
        if miners and s.slots is not None:
            rows.add({idx[("n", a.name, T)]: 1.0 for a in miners}, -math.inf, float(s.slots))

    # objective: weighted time to each goal, plus small tie-breakers
    c = [0.0] * len(idx)
    for g in P.goals:
        for t in range(1, T + 1):
            c[idx[("g", g.name, t)]] -= g.weight * dt
    for a in actions:
        # build nothing that is not needed, and earlier rather than later
        c[idx[("n", a.name, T)]] += 1e-3 * (a.labour + 1.0)
    for s in sites_used:
        for t in range(1, T + 1):
            c[idx[("v", s, t)]] += 1e-3
    for k in techs:
        for t in range(1, T + 1):
            c[idx[("q", k.name, t)]] -= 1e-4  # research early when it is free to

    A = coo_matrix((rows.v, (rows.r, rows.c)), shape=(len(rows.lo), len(idx))).tocsr()
    res = milp(
        c,
        constraints=LinearConstraint(A, rows.lo, rows.hi),
        integrality=idx.integral,
        bounds=Bounds(idx.lo, idx.hi),
        options={"disp": disp, "node_limit": node_limit, "mip_rel_gap": mip_rel_gap},
    )
    if res.x is None:
        raise PlanError(f"build planner found no feasible plan: {res.message}")
    x = res.x
    const_obj = sum(g.weight * dt * T for g in P.goals)

    def val(key: tuple) -> float:
        return float(x[idx[key]])

    builds = {
        a.name: [
            int(round(val(("n", a.name, t)) - (a.initial if t == 1 else val(("n", a.name, t - 1)))))
            for t in range(1, T + 1)
        ]
        for a in actions
    }
    running = {a.name: [round(val(("u", a.name, t)), 4) for t in range(1, T + 1)] for a in actions}
    research_done = {}
    research_start = {}
    for k in techs:
        for t in range(1, T + 1):
            if k.name not in research_start and val(("q", k.name, t)) > 1e-6:
                research_start[k.name] = t
            if val(("r", k.name, t)) > 0.5:
                research_done[k.name] = t
                break
    goal_times = {}
    for g in P.goals:
        goal_times[g.name] = math.inf
        for t in range(1, T + 1):
            if val(("g", g.name, t)) > 0.5:
                goal_times[g.name] = t * dt
                break
    orders, walk = order_builds(P, builds, research_start, research_done)
    labour = sum(a.labour * sum(builds[a.name]) for a in actions)
    status = "optimal" if res.status == 0 else f"limit({res.status}): {res.message}"
    return Plan(
        status=status,
        objective=float(res.fun) + const_obj,
        period=dt,
        goal_times=goal_times,
        builds=builds,
        running=running,
        research_done=research_done,
        research_start=research_start,
        orders=orders,
        walk_seconds=walk,
        labour_seconds=labour,
    )


def _octile(site: Site, pos: tuple[float, float]) -> float:
    dx, dy = abs(site.x - pos[0]), abs(site.y - pos[1])
    return max(dx, dy) + (math.sqrt(2) - 1) * min(dx, dy)


def order_builds(
    problem: Problem,
    builds: dict[str, list[int]],
    research_start: dict[str, int],
    research_done: dict[str, int],
) -> tuple[list[Order], float]:
    """Turn per-period build counts into one ordered list, and its walking.

    Within a period: research queued first (it costs no walking and the labs
    should not wait), then one tour over the sites that period builds at -
    nearest neighbour from wherever the previous period ended, everything at
    a site done in one visit (craft and stock first, then one trip) - except
    that a producer always comes before what it feeds (drills before their
    furnaces), which can cost a second visit. Ties break on names, so the
    order is deterministic.
    """
    pos = problem.base
    walk = 0.0
    orders: list[Order] = []
    by_action = {a.name: a for a in problem.actions}
    techs = sorted(
        research_start, key=lambda k: (research_start[k], research_done.get(k, 10**9), k)
    )
    queued: set[str] = set()
    for t in range(1, problem.periods + 1):
        for k in techs:
            if research_start[k] == t and k not in queued:
                orders.append(Order(period=t, kind="research", name=k))
                queued.add(k)
        todo = {name: builds[name][t - 1] for name in sorted(builds) if builds[name][t - 1] > 0}
        while todo:
            # Producers before consumers inside a period (drills before the
            # furnaces they feed): only actions none of whose inputs another
            # pending action makes are ready. Among those, the nearest site,
            # and everything ready there in one visit.
            ready = [a for a in todo if not _waits_on(by_action[a], todo, by_action)]
            if not ready:  # a cycle (two actions feeding each other): fall back
                ready = list(todo)
            here = pos
            nxt = min(
                {by_action[a].site for a in ready},
                key=lambda s: (_octile(problem.site(s), here), s),
            )
            walk += _octile(problem.site(nxt), here) / WALK_TILES_PER_SECOND
            s = problem.site(nxt)
            pos = (s.x, s.y)
            for name in [a for a in ready if by_action[a].site == nxt]:
                orders.append(
                    Order(period=t, kind="build", name=name, units=todo.pop(name), site=nxt)
                )
    return orders, walk


def _waits_on(action: Action, pending: dict, by_action: dict) -> bool:
    """Does another pending action make something `action` consumes?"""
    inputs = {i for i, r in action.rates.items() if r < 0} | set(action.cost)
    for other in pending:
        if other == action.name:
            continue
        made = {i for i, r in by_action[other].rates.items() if r > 0}
        if made & inputs:
            return True
    return False
