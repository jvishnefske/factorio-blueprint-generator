"""The surrogate's correction from real transitions (numpy at run time, Adam in az/real/learn.py).

``macro.MacroGame`` predicts how long an action takes; the real game takes a different time.
:class:`Residual` is what the real transitions teach: per action kind,
``extra = alpha * model_dt + beta`` game seconds on top of the surrogate's own prediction
(walking detours, tool latency, crafting-queue overhead that SimWorld never had). The
parameters live in a small JSON; ``CorrectedGame`` applies them inside ``step`` so search
plans against the corrected clock and the machines (fuel, ore, plates) run for the corrected
time as well.
"""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path

from az import macro

KINDS = (
    "mine",
    "craft",
    "build_pair",
    "build_smelter",
    "build_power",
    "build_lab",
    "fuel_pairs",
    "fuel_boiler",
    "load",
    "take",
    "insert_packs",
    "queue",
    "wait",
)
KIND_INDEX = {k: i for i, k in enumerate(KINDS)}
#: The correction never makes an action shorter than this fraction of the model's time.
MIN_FRACTION = 0.2


@dataclass
class Residual:
    alpha: list[float] = field(default_factory=lambda: [0.0] * len(KINDS))
    beta: list[float] = field(default_factory=lambda: [0.0] * len(KINDS))
    n_samples: int = 0

    def extra(self, kind: str, model_dt: float) -> float:
        """Seconds to add to `model_dt` for an action of `kind` (can be negative)."""
        if kind == "wait":  # a wait is exactly as long as asked
            return 0.0
        i = KIND_INDEX[kind]
        raw = self.alpha[i] * model_dt + self.beta[i]
        return max(raw, -(1.0 - MIN_FRACTION) * model_dt)

    def as_dict(self) -> dict:
        return {"alpha": self.alpha, "beta": self.beta, "n_samples": self.n_samples, "kinds": KINDS}

    def save(self, path: Path) -> None:
        tmp = Path(str(path) + ".tmp")
        tmp.write_text(json.dumps(self.as_dict(), indent=1))
        tmp.replace(path)

    @classmethod
    def load(cls, path: Path | str) -> Residual:
        d = json.loads(Path(path).read_text())
        if tuple(d["kinds"]) != KINDS:
            raise ValueError("the residual was fitted for a different action-kind list")
        return cls(list(d["alpha"]), list(d["beta"]), int(d.get("n_samples", 0)))


#: A burner machine's or boiler's fuel slot holds one stack: 50 coal. The macro-world never
#: modelled that; the real server refused `fuel_pairs(copper, 20)` on a drill already holding 36
#: ("moved 14/20"), so the corrected game masks fuelling that would overflow a slot.
FUEL_SLOT_MAX = 50


class CorrectedGame(macro.MacroGame):
    """MacroGame whose action durations follow a :class:`Residual`, and whose legality knows
    what the real server taught: a fuel slot takes at most 50 coal."""

    def __init__(self, plan, residual: Residual | None = None, overhead: dict | None = None):
        super().__init__(plan, overhead)
        self.residual = residual or Residual()

    def legal_mask(self, s: macro.MacroState):
        mask = super().legal_mask(s)
        c = macro.consts()
        for i, a in enumerate(macro.ACTIONS):
            if not mask[i]:
                continue
            if a.kind == "fuel_pairs":
                for p in s.pairs:
                    if p[0] == a.a and (
                        p[2] / c.drill_s_per_coal + a.b > FUEL_SLOT_MAX
                        or p[3] / c.furnace_s_per_coal + a.b > FUEL_SLOT_MAX
                    ):
                        mask[i] = False
            elif a.kind == "fuel_boiler" and s.boiler_j / c.coal_j + a.b > FUEL_SLOT_MAX:
                mask[i] = False
        return mask

    def step(self, s: macro.MacroState, action: int):
        n = s.clone()
        t0 = n.t
        a = macro.ACTIONS[action]
        getattr(self, f"_do_{a.kind}")(n, a)
        n.moves += 1
        base_extra = self.overhead.get(a.kind, 0.0)
        if base_extra:
            macro.advance(n, base_extra)
        extra = self.residual.extra(a.kind, (n.done_t if n.done else n.t) - t0)
        if extra > 0:
            macro.advance(n, extra)
        elif extra < 0 and not n.done:
            n.t = max(t0, n.t + extra)  # real is faster; the machines are not rewound
        dt = (n.done_t if n.done else n.t) - t0
        if n.done:
            n.t = n.done_t
            return n, -dt / macro.T_SCALE, True
        if n.t >= macro.MAX_TIME or n.moves >= macro.MAX_MOVES:
            return n, -dt / macro.T_SCALE - macro.TRUNCATION_PENALTY, True
        return n, -dt / macro.T_SCALE, False


def design(kind: str, model_dt: float) -> list[float]:
    """The regression row of one transition: [one-hot(kind) * model_dt, one-hot(kind)]."""
    i = KIND_INDEX[kind]
    row = [0.0] * (2 * len(KINDS))
    row[i] = model_dt
    row[len(KINDS) + i] = 1.0
    return row


def samples_from_trace(trace: list[dict]) -> list[tuple[str, float, float]]:
    """(kind, model_dt, real_dt) per successful, non-wait step of an episode trace."""
    out = []
    for t in trace:
        if not t.get("ok") or t.get("goal"):  # the goal step's dt is cut at the finish
            continue
        kind = t["label"].split("(")[0]
        if kind == "wait" or t.get("model_dt") is None:
            continue
        out.append((kind, float(t["model_dt"]), float(t["dt_real"])))
    return out
