"""Candidate label families, derived offline from raw traces (docs/AZ-TRACES.md).

A family is a pure function ``trace -> LabelSet``. It never touches the files again and never
imports torch. Nothing here decides what is worth learning: az/traces/signal.py tests every
(family, extractor) pair on held-out seeds and only a pair with a measurable signal trains.

Row alignment: ``rows[r]`` is the index of the snapshot the label is conditioned on (the state
before step ``step_index[r]``). ``progress[r]`` is ``step_index / n_steps`` (n_steps from the
plan, else the number of recorded steps) and ``tags[r]`` the step's milestone tag, the "how far
along the mission" information the signal test's step-index null uses.

Context: columns that are legitimately known when the decision is taken, appended to the
extractor features by the signal test: for L3/L4/L5 the primitive kind about to run (one-hot,
last slot "other") and three parameters. L1 has none (the action IS the label). The kind
one-hot is also what the step-index null may use (``null_features``).

Truncated traces (no final.json) and missing snapshots are tolerated: rows that cannot be
labelled are skipped, and a family that cannot be computed at all returns an empty, degenerate
LabelSet with a reason.
"""

from __future__ import annotations

import math
from collections.abc import Callable
from dataclasses import dataclass, field

import numpy as np

from az.traces.features import ENTITY_VOCAB, power_summary

#: live/mission.py STEP_KINDS: the primitives a step can be.
PRIMITIVES = (
    "walk",
    "craft",
    "place",
    "rotate",
    "mine",
    "mine_resource",
    "insert",
    "take",
    "set_recipe",
    "research",
    "stamp",
    "launch",
    "wait",
    "checkpoint",
)
#: Milestone tags; anything else lands in the extra "other" slot of the one-hot.
TAGS = ("", "M1", "M2", "M3")
#: Items whose change over a step L3_next_inventory predicts.
KEY_ITEMS = (
    "iron-plate",
    "copper-plate",
    "coal",
    "stone",
    "wood",
    "iron-ore",
    "copper-ore",
    "stone-furnace",
    "burner-mining-drill",
    "offshore-pump",
    "boiler",
    "steam-engine",
    "small-electric-pole",
    "lab",
    "automation-science-pack",
    "pipe",
    "iron-gear-wheel",
    "copper-cable",
    "electronic-circuit",
)
N_MACRO_ACTIONS = 108
SUCCESS_OUTCOMES = ("ok", "success", "completed", "done", "complete")

CONTEXT_NAMES = (
    *(f"kind:{k}" for k in PRIMITIVES),
    "kind:other",
    "param:log1p_count",
    "param:has_xy",
    "param:log1p_dist",
)
N_NULL_CONTEXT = len(PRIMITIVES) + 1  # the kind one-hot: the part a null may see
#: progress, progress^2, progress^3, sqrt(progress), step_index/100, log1p(step_index)
N_PROGRESS_TERMS = 6


@dataclass
class LabelSet:
    """The labelled rows of one trace for one family (see the module docstring)."""

    family: str
    version: int
    kind: str  # "class" | "regress"
    rows: np.ndarray  # int64 [n]: snapshot index the row is conditioned on
    y: np.ndarray  # class: int64 [n]; regress: float64 [n, d]
    mask: np.ndarray  # bool, same shape as y: which targets are observed
    step_index: np.ndarray  # int64 [n]
    progress: np.ndarray  # float64 [n]
    tags: tuple[str, ...]
    trace_id: str
    seed: int
    classes: tuple[str, ...] = ()
    target_names: tuple[str, ...] = ()
    context: np.ndarray = field(default_factory=lambda: np.zeros((0, 0)))
    context_names: tuple[str, ...] = ()
    n_null_context: int = 0
    target_note: str = ""
    degenerate: bool = False
    reason: str = ""
    balance: dict = field(default_factory=dict)

    def null_features(self) -> np.ndarray:
        """Inputs of the step-index-only null: progress terms, milestone tag one-hot (plus an
        "other" slot), and the primitive-kind one-hot when the family has one in its context."""
        n = len(self.rows)
        p = self.progress
        i = self.step_index.astype(np.float64)
        terms = np.stack([p, p**2, p**3, np.sqrt(np.clip(p, 0, None)), i / 100.0, np.log1p(i)], 1)
        tag = np.zeros((n, len(TAGS) + 1))
        for r, t in enumerate(self.tags):
            tag[r, TAGS.index(t) if t in TAGS else len(TAGS)] = 1.0
        return np.concatenate([terms, tag, self.context[:, : self.n_null_context]], axis=1)


@dataclass(frozen=True)
class Family:
    name: str
    version: int
    description: str
    kind: str
    context_names: tuple[str, ...]
    fn: Callable


# --------------------------------------------------------------------------------------------
# building blocks


def _n_steps(trace) -> int:
    n = (trace.header.get("plan") or {}).get("n_steps")
    return int(n) if n else max(1, len(trace.steps))


def _num(x):
    """A finite float, or None."""
    try:
        v = float(x)
    except (TypeError, ValueError):
        return None
    return v if math.isfinite(v) else None


def _context(step: dict, snap: dict) -> list[float]:
    kind = step.get("kind")
    row = [0.0] * (len(CONTEXT_NAMES))
    row[PRIMITIVES.index(kind) if kind in PRIMITIVES else len(PRIMITIVES)] = 1.0
    params = step.get("params") or {}
    count = _num(params.get("count"))
    c = len(PRIMITIVES) + 1
    row[c] = math.log1p(max(0.0, count)) if count is not None else 0.0
    x, y = _num(params.get("x")), _num(params.get("y"))
    pos = snap.get("pos")
    if x is not None and y is not None:
        row[c + 1] = 1.0
        if pos:
            row[c + 2] = math.log1p(math.hypot(x - float(pos[0]), y - float(pos[1])))
    return row


class _Builder:
    """Accumulates the rows of one LabelSet."""

    def __init__(self, trace, fam: Family):
        self.trace = trace
        self.fam = fam
        self.n_steps = _n_steps(trace)
        self.rows: list[int] = []
        self.step_index: list[int] = []
        self.tags: list[str] = []
        self.y: list = []
        self.ctx: list[list[float]] = []

    def add(self, i: int, step: dict, k: int, y, snap: dict) -> None:
        self.rows.append(k)
        self.step_index.append(i)
        self.tags.append(str(step.get("milestone") or ""))
        self.y.append(y)
        self.ctx.append(_context(step, snap) if self.fam.context_names else [])

    def finish(
        self,
        classes: tuple[str, ...] = (),
        target_names: tuple[str, ...] = (),
        note: str = "",
        why_empty: str = "no labelled rows",
    ) -> LabelSet:
        fam, n = self.fam, len(self.rows)
        if fam.kind == "class":
            y = np.array(self.y, dtype=np.int64).reshape(n)
        else:
            y = np.array(self.y, dtype=np.float64).reshape(n, len(target_names))
        ctx = np.array(self.ctx, dtype=np.float64).reshape(n, len(fam.context_names))
        ls = LabelSet(
            family=fam.name,
            version=fam.version,
            kind=fam.kind,
            rows=np.array(self.rows, dtype=np.int64),
            y=y,
            mask=np.ones(y.shape, dtype=bool),
            step_index=np.array(self.step_index, dtype=np.int64),
            progress=np.array(self.step_index, dtype=np.float64) / self.n_steps,
            tags=tuple(self.tags),
            trace_id=self.trace.id,
            seed=int(self.trace.seed),
            classes=classes,
            target_names=target_names,
            context=ctx,
            context_names=fam.context_names,
            n_null_context=N_NULL_CONTEXT if fam.context_names else 0,
            target_note=note,
        )
        deg, why = corpus_check([ls])
        ls.degenerate, ls.reason = deg, (why_empty if n == 0 else why)
        if ls.kind == "class":
            ls.balance = {c: int((ls.y == j).sum()) for j, c in enumerate(classes)}
        return ls


def _steps(trace):
    """(i, step, snapshot index before it, that snapshot) for steps whose state was recorded."""
    snaps = trace.snapshots
    for pos, st in enumerate(trace.steps):
        k = st.get("snap_before")
        if k is None or not 0 <= k < len(snaps):
            continue
        yield int(st.get("i", pos)), st, int(k), snaps[k]


def _tick(snap: dict):
    t = _num(snap.get("tick"))
    return t


def corpus_check(label_sets: list[LabelSet]) -> tuple[bool, str]:
    """Whether the pooled labels can be learned at all: (degenerate, reason). A class family
    with fewer than two classes present, or a regression whose targets never vary, is
    degenerate: the signal test skips it rather than invent a result."""
    sets = [ls for ls in label_sets if len(ls.rows)]
    if not sets:
        return True, "no labelled rows"
    if sets[0].kind == "class":
        counts = np.zeros(len(sets[0].classes), dtype=np.int64)
        for ls in sets:
            counts += np.bincount(ls.y, minlength=len(counts))[: len(counts)]
        present = np.flatnonzero(counts)
        if len(present) < 2:
            only = sets[0].classes[present[0]]
            if len(counts) == 2:
                what = "positives" if present[0] == 0 else "negatives"
                return True, f"one class only ({only}): no {what}"
            return True, f"one class only ({only})"
        return False, ""
    y = np.concatenate([ls.y for ls in sets])
    m = np.concatenate([ls.mask for ls in sets])
    if not any(np.ptp(y[m[:, c], c]) > 0 for c in range(y.shape[1]) if m[:, c].any()):
        return True, "constant targets"
    return False, ""


# --------------------------------------------------------------------------------------------
# families


def _l1_action(trace, fam: Family) -> LabelSet:
    b = _Builder(trace, fam)
    classes = (*PRIMITIVES, "other")
    for i, st, k, snap in _steps(trace):
        kind = st.get("kind")
        b.add(i, st, k, PRIMITIVES.index(kind) if kind in PRIMITIVES else len(PRIMITIVES), snap)
    return b.finish(classes=classes)


def _l1_macro(trace, fam: Family) -> LabelSet:
    b = _Builder(trace, fam)
    classes = tuple(f"macro-{j}" for j in range(N_MACRO_ACTIONS))
    if trace.macro is None:
        return b.finish(classes=classes, why_empty="no macro stream in this trace")
    seen: set[int] = set()
    for i, st, k, snap in _steps(trace):
        m = st.get("macro")
        if not m:
            continue
        idx, action = m.get("index"), m.get("action")
        if idx in seen or action is None or not 0 <= int(action) < N_MACRO_ACTIONS:
            continue
        seen.add(idx)
        b.add(i, st, k, int(action), snap)
    return b.finish(classes=classes, why_empty="no macro steps")


def _l2_to_next_milestone(trace, fam: Family) -> LabelSet:
    b = _Builder(trace, fam)
    steps = list(_steps(trace))
    ticks = [_tick(s[3]) for s in steps]
    tags = [str(s[1].get("milestone") or "") for s in steps]
    ms = trace.milestones
    for n, (i, st, k, snap) in enumerate(steps):
        if ticks[n] is None:
            continue
        end = next(
            (
                ticks[j]
                for j in range(n + 1, len(steps))
                if tags[j] != tags[n] and ticks[j] is not None
            ),
            None,
        )
        if end is None and tags[n] in ms:
            end = float(ms[tags[n]])
        if end is None or end < ticks[n]:
            continue
        b.add(i, st, k, [math.log1p((end - ticks[n]) / 60.0)], snap)
    return b.finish(
        target_names=("log1p(seconds to next milestone)",),
        note="log1p of game seconds to the next milestone-tag change (the last tag: to the "
        "supervisor's milestone tick)",
        why_empty="no step has a known next milestone",
    )


def _l2_to_end(trace, fam: Family) -> LabelSet:
    b = _Builder(trace, fam)
    note = "log1p of game seconds from the state to the last step's tick1"
    names = ("log1p(seconds to end)",)
    if not trace.closed or not trace.steps:
        return b.finish(
            target_names=names, note=note, why_empty="no final.json: the end is unknown"
        )
    end = _num(trace.steps[-1].get("tick1"))
    for i, st, k, snap in _steps(trace):
        t = _tick(snap)
        if t is None or end is None or end < t:
            continue
        b.add(i, st, k, [math.log1p((end - t) / 60.0)], snap)
    return b.finish(target_names=names, note=note)


def _success(trace) -> bool:
    through = (trace.header.get("plan") or {}).get("through")
    if through:
        return through in trace.milestones
    return str((trace.final or {}).get("outcome")) in SUCCESS_OUTCOMES


#: Public name for the success rule (the trainer's value target uses it).
is_success = _success


def _l2_success(trace, fam: Family) -> LabelSet:
    b = _Builder(trace, fam)
    classes = ("incomplete", "complete")
    if not trace.closed:
        return b.finish(classes=classes, why_empty="no final.json: success is unknown")
    ok = int(_success(trace))
    for i, st, k, snap in _steps(trace):
        b.add(i, st, k, ok, snap)
    return b.finish(classes=classes)


def _inventory_delta(st: dict, before: dict, after: dict | None):
    """Per KEY_ITEM change over the step, or None when it was not observed."""
    if after is not None:
        a, c = before.get("inventory"), after.get("inventory")
        if not isinstance(a, dict) or not isinstance(c, dict):
            return None
        return [float(c.get(i, 0) - a.get(i, 0)) for i in KEY_ITEMS]
    inv = (st.get("delta") or {}).get("inventory")
    if not isinstance(inv, dict):
        return None
    return [float(inv.get(i, 0)) for i in KEY_ITEMS]


def _after(trace, st: dict):
    """(has an after snapshot index, the snapshot or None when it is absent)."""
    k = st.get("snap_after")
    snaps = trace.snapshots
    if k is None or not 0 <= k < len(snaps):
        return False, None
    return True, snaps[k]


def _l3(trace, fam: Family, targets: tuple[str, ...], measure) -> LabelSet:
    b = _Builder(trace, fam)
    for i, st, k, snap in _steps(trace):
        has_after, after = _after(trace, st)
        y = measure(st, snap, after if has_after else None)
        if y is not None:
            b.add(i, st, k, y, snap)
    return b.finish(target_names=targets, note="state after the step minus the state before")


def _l3_next_inventory(trace, fam: Family) -> LabelSet:
    return _l3(trace, fam, tuple(f"d:{i}" for i in KEY_ITEMS), _inventory_delta)


def _entity_counts(snap: dict):
    ents = snap.get("entities")
    if not isinstance(ents, list):
        return None
    counts = [0.0] * len(ENTITY_VOCAB)
    for e in ents:
        if e.get("name") in ENTITY_VOCAB:
            counts[ENTITY_VOCAB.index(e["name"])] += 1.0
    return counts


def _entity_delta(st: dict, before: dict, after: dict | None):
    if after is None:
        return None
    a, c = _entity_counts(before), _entity_counts(after)
    if a is None or c is None:
        return None
    return [x - w for x, w in zip(c, a, strict=True)]


def _l3_next_entities(trace, fam: Family) -> LabelSet:
    return _l3(trace, fam, tuple(f"d:{n}" for n in ENTITY_VOCAB), _entity_delta)


POWER_TARGETS = ("powered_groups", "powered_consumers", "groups")


def _power_delta(st: dict, before: dict, after: dict | None):
    if after is None:
        return None
    ea, eb = before.get("entities"), after.get("entities")
    if not isinstance(ea, list) or not isinstance(eb, list):
        return None
    a, c = power_summary(ea), power_summary(eb)
    return [c[t] - a[t] for t in POWER_TARGETS]


def _l3_next_power(trace, fam: Family) -> LabelSet:
    return _l3(trace, fam, tuple(f"d:{t}" for t in POWER_TARGETS), _power_delta)


def _l4_step_recovered(trace, fam: Family) -> LabelSet:
    b = _Builder(trace, fam)
    for i, st, k, snap in _steps(trace):
        if st.get("outcome") is not None:
            b.add(i, st, k, int(st["outcome"] != "accepted"), snap)
    return b.finish(classes=("accepted", "needs-recovery"))


def _durations(st: dict):
    t0, t1 = _num(st.get("tick0")), _num(st.get("tick1"))
    if t0 is None or t1 is None or t1 < t0:
        return None
    return t1 - t0


def _l5_wall_ratio(trace, fam: Family) -> LabelSet:
    b = _Builder(trace, fam)
    for i, st, k, snap in _steps(trace):
        ticks, wall = _durations(st), _num(st.get("wall_s"))
        if ticks and wall is not None and wall > 0:
            b.add(i, st, k, [math.log(wall / (ticks / 60.0))], snap)
    return b.finish(
        target_names=("log(wall_s/game_s)",),
        note="log of wall seconds per game second of the step (bot latency and host load)",
    )


def _l5_step_ticks(trace, fam: Family) -> LabelSet:
    b = _Builder(trace, fam)
    for i, st, k, snap in _steps(trace):
        ticks = _durations(st)
        if ticks is not None:
            b.add(i, st, k, [math.log1p(ticks)], snap)
    return b.finish(target_names=("log1p(ticks)",), note="log1p of the game ticks the step takes")


def _fam(name, kind, description, fn, context=False, version=1) -> tuple[str, Family]:
    return name, Family(name, version, description, kind, CONTEXT_NAMES if context else (), fn)


FAMILIES: dict[str, Family] = dict(
    [
        _fam("L1_action", "class", "the primitive kind of the step about to run", _l1_action),
        _fam("L1_macro", "class", "the macro action id (108) of a macro trace", _l1_macro),
        _fam(
            "L2_to_next_milestone",
            "regress",
            "log1p game seconds to the next milestone-tag change",
            _l2_to_next_milestone,
        ),
        _fam("L2_to_end", "regress", "log1p game seconds to the end of the episode", _l2_to_end),
        _fam(
            "L2_success", "class", "whether the episode reached its target milestone", _l2_success
        ),
        _fam(
            "L3_next_inventory",
            "regress",
            "change of the key items in the inventory over the step",
            _l3_next_inventory,
            context=True,
        ),
        _fam(
            "L3_next_entities",
            "regress",
            "change of the built-entity count per name over the step",
            _l3_next_entities,
            context=True,
        ),
        _fam(
            "L3_next_power",
            "regress",
            "change of powered pole groups, powered consumers and groups over the step",
            _l3_next_power,
            context=True,
        ),
        _fam(
            "L4_step_recovered",
            "class",
            "whether the step needs recovery or fails (outcome != accepted)",
            _l4_step_recovered,
            context=True,
        ),
        _fam(
            "L5_wall_ratio",
            "regress",
            "log wall seconds per game second of the step",
            _l5_wall_ratio,
            context=True,
        ),
        _fam(
            "L5_step_ticks",
            "regress",
            "log1p game ticks the step takes",
            _l5_step_ticks,
            context=True,
        ),
    ]
)


def compute(family: str | Family, trace) -> LabelSet:
    """The LabelSet of `trace` for a family (by name or object); KeyError for an unknown name."""
    fam = FAMILIES[family] if isinstance(family, str) else family
    return fam.fn(trace, fam)


def compute_all(trace) -> dict[str, LabelSet]:
    """Every registered family for one trace."""
    return {name: compute(fam, trace) for name, fam in FAMILIES.items()}
