"""Pure helpers of the real learning loop: episode jobs, outcomes, pairing, promotion, curve.

Nothing here touches the game or torch: the loop (az/real/loop.py) builds jobs with these,
the pool (az/real/pool.py) runs them, and the decisions are made from the ledger's records.
"""

from __future__ import annotations

import sys
from dataclasses import dataclass
from pathlib import Path

from az import macro
from az.real import pool, stats

#: What a failed or cut-off episode counts as in a comparison: the worst the env allows.
FAILED_TIME_S = macro.MAX_TIME


@dataclass(frozen=True)
class Spec:
    """One episode to play for real."""

    id: str
    agent: str  # "reference" | "search"
    net: str | None = None
    residual: str | None = None
    sims: int = 64
    noise: bool = False
    guide_bonus: float = 0.0
    temp_moves: int = 15
    temp_high: float = 1.0
    dirichlet_frac: float = 0.25
    seed: int = 0
    speed: float | None = None  # game.speed through RCON: non-pristine
    shard: bool = False
    time_scale: float = 1.0  # fast-mode seconds -> pristine seconds in the shard's values
    plan_file: str | None = None  # agent "plan": a json {"actions": [...]} played closed-loop
    backend: str = "lan"  # the game the episode plays on (live/backend.KINDS)
    tags: tuple[tuple[str, str], ...] = ()  # recorded in the ledger (iteration, role, pair ...)

    def meta(self) -> dict:
        return {
            "agent": self.agent,
            "net": self.net,
            "residual": self.residual,
            "sims": self.sims,
            "noise": self.noise,
            "guide_bonus": self.guide_bonus,
            "temp_high": self.temp_high,
            "temp_moves": self.temp_moves,
            "seed": self.seed,
            "speed": self.speed,
            "time_scale": self.time_scale,
            "plan_file": self.plan_file,
            "pristine": self.backend != "headless" and self.speed in (None, 1, 1.0),
            "backend": self.backend,
            **dict(self.tags),
        }


def episode_job(spec: Spec, root: Path, lan_root: Path, python: str | None = None) -> pool.Job:
    """The pool job that plays `spec` in its own directory under `root`/episodes/<id>."""
    workdir = Path(root) / "episodes" / spec.id
    argv = [
        python or sys.executable,
        "-m",
        "az.real.episode",
        "--workdir",
        str(workdir),
        "--root",
        str(lan_root),
        "--port",
        "{port}",
        "--oracle-port",
        "{oracle_port}",
        "--rcon-port",
        "{rcon_port}",
        "--name",
        spec.id,
        "--seed-agent",
        str(spec.seed),
    ]
    if spec.backend != "lan":
        argv += ["--backend", spec.backend]
    if spec.speed is not None:
        argv += ["--speed", str(spec.speed)]
    if spec.agent == "reference":
        argv += ["--reference"]
    elif spec.agent == "plan":
        if not spec.plan_file:
            raise ValueError("a plan episode needs a plan file")
        argv += ["--plan-file", spec.plan_file]
    elif spec.agent == "search":
        if not spec.net:
            raise ValueError("a search episode needs a net")
        argv += ["--net", spec.net, "--sims", str(spec.sims)]
        if spec.residual:
            argv += ["--residual", spec.residual]
        if spec.noise:
            argv += ["--noise"]
        if spec.guide_bonus:
            argv += ["--guide-bonus", str(spec.guide_bonus)]
        if spec.noise:
            argv += [
                "--temp-moves",
                str(spec.temp_moves),
                "--temp-high",
                str(spec.temp_high),
                "--dirichlet-frac",
                str(spec.dirichlet_frac),
            ]
    else:
        raise ValueError(f"unknown agent {spec.agent!r}")
    if spec.shard:
        argv += ["--shard-dir", str(Path(root) / "replay")]
    if abs(spec.time_scale - 1.0) > 1e-9:
        argv += ["--time-scale", str(spec.time_scale)]
    return pool.Job(spec.id, argv, workdir, spec.meta())


def outcome_s(record: dict) -> float:
    """Game seconds to the goal of a ledger record; FAILED_TIME_S if it did not get there."""
    res = record.get("result") or {}
    if record.get("status") == "ok" and res.get("ok") and res.get("goal_time_s") is not None:
        return float(res["goal_time_s"])
    return FAILED_TIME_S


def final_records(records: list[dict]) -> dict[str, dict]:
    """The last final (ok/failed) ledger record of every job id (retracted ones excluded)."""
    out: dict[str, dict] = {}
    for r in records:
        if "id" not in r:
            continue
        if r.get("status") in ("ok", "failed"):
            out[r["id"]] = r
        elif r.get("status") == "retracted":
            out.pop(r["id"], None)
    return out


def pair_ids(iteration: int, n: int) -> list[tuple[str, str]]:
    """(candidate id, incumbent id) of each evaluation pair of an iteration."""
    return [
        (f"it{iteration:03d}-eval{i:02d}-cand", f"it{iteration:03d}-eval{i:02d}-inc")
        for i in range(n)
    ]


def paired_outcomes(
    finals: dict[str, dict], pairs: list[tuple[str, str]]
) -> tuple[list[float], list[float]] | None:
    """(candidate times, incumbent times) when every pair has both records, else None."""
    cand, inc = [], []
    for c, i in pairs:
        if c not in finals or i not in finals:
            return None
        cand.append(outcome_s(finals[c]))
        inc.append(outcome_s(finals[i]))
    return cand, inc


def interleave(pairs: list[tuple[str, str]]) -> list[str]:
    """Job order that runs both members of a pair side by side: c0, i0, c1, i1, ..."""
    return [x for pair in pairs for x in pair]


def promotion(cand: list[float], inc: list[float], *, alpha: float, min_gain_s: float) -> dict:
    """The real paired decision: promote only on a significant win of at least `min_gain_s`."""
    res = stats.paired_decision(cand, inc, alpha=alpha, min_gain=min_gain_s)
    return {"promote": res.significant, **res.as_dict()}


def reach_rate(times: list[float]) -> float:
    return sum(1 for t in times if t < FAILED_TIME_S) / len(times) if times else 0.0


CURVE_FIELDS = [
    "iteration",
    "real_episodes",
    "real_game_hours",
    "pristine_only",
    "inc_mean_s",
    "cand_mean_s",
    "gain_s",
    "ci_low",
    "ci_high",
    "p_value",
    "dz",
    "n_pairs",
    "promoted",
    "inc_net",
    "best_real_s",
    "reached",
]
