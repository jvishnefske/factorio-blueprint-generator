"""Agents that play real episodes: search in the corrected surrogate, act for real.

``SearchAgent`` is the MuZero/Dyna-style actor of docs/AZ-REAL.md: at every real decision it
runs PUCT (az/mcts.py) inside :class:`az.real.surrogate.CorrectedGame`, starting from the
surrogate state corrected by the server's readings (env.macro), picks an action from the
visit counts, and the env executes it on the real server. Every decision is recorded as a
training sample: features, visit-count policy and, once the episode ends, the REAL
return to go (minus the real game seconds still to come, normalised) as the value target.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

from az import macro, mcts
from az.real.surrogate import CorrectedGame, Residual


@dataclass
class SearchSettings:
    sims: int = 64
    noise: bool = True  # Dirichlet noise at the root (collection yes, evaluation no)
    temp_moves: int = 15
    temp_high: float = 1.0
    c_puct: float = 1.5
    dirichlet_frac: float = 0.25
    #: weight of the reference plan's next action in the root prior (az/selfplay.ReferenceGuide
    #: found by nearest on-plan state): keeps exploration near a plan that is known to finish
    guide_bonus: float = 0.0

    def mcts(self) -> mcts.MCTSConfig:
        return mcts.MCTSConfig(
            n_sims=self.sims,
            c_puct=self.c_puct,
            temp_moves=self.temp_moves,
            temp_high=self.temp_high,
            temp_low=0.0,
            dirichlet_frac=self.dirichlet_frac,
            guide_bonus=self.guide_bonus,
        )


@dataclass
class Sample:
    features: np.ndarray
    pi: np.ndarray
    action: int
    root_value: float


@dataclass
class SearchAgent:
    plan: object
    evaluator: object
    residual: Residual = field(default_factory=Residual)
    settings: SearchSettings = field(default_factory=SearchSettings)
    seed: int = 0
    guide: object = None

    def __post_init__(self) -> None:
        self.game = CorrectedGame(self.plan, self.residual)
        if self.guide is None and self.settings.guide_bonus > 0:
            from az.selfplay import ReferenceGuide

            self.guide = ReferenceGuide(self.game)
        self.rng = np.random.default_rng(self.seed)
        self.samples: list[Sample] = []
        self.refused_choices = 0

    def act(self, out, env) -> int | None:
        if not out.mask.any():
            return None
        cfg = self.settings.mcts()
        res = mcts.search(
            self.game, env.macro, self.evaluator, cfg, self.rng, self.guide, self.settings.noise
        )
        visits = res.visits.astype(np.float64)
        pi = (visits / visits.sum()).astype(np.float32) if visits.sum() > 0 else None
        allowed = np.where(out.mask, visits, 0.0)
        if allowed.sum() <= 0:  # search only liked actions the real mask refuses
            self.refused_choices += 1
            allowed = out.mask.astype(np.float64)
        if pi is None:
            pi = (out.mask / out.mask.sum()).astype(np.float32)
        move = len(self.samples)
        action = mcts.select_action(allowed, mcts.temperature(move, cfg), self.rng)
        self.samples.append(Sample(out.features.copy(), pi, action, float(res.value)))
        return action


def real_returns(trace: list[dict], reached: bool, time_scale: float = 1.0) -> np.ndarray:
    """Return to go of every real move: minus the real game seconds still to come over
    T_SCALE (times `time_scale`: the calibration of a flagged fast-mode episode to pristine
    seconds), minus the truncation penalty when the goal was not reached; clipped to [-1, 0]."""
    rewards = [-t["dt_real"] * time_scale / macro.T_SCALE for t in trace]
    if rewards and not reached:
        rewards[-1] -= macro.TRUNCATION_PENALTY
    return np.clip(mcts.returns_to_go(rewards), -1.0, 0.0)


def samples_arrays(samples: list[Sample], values: np.ndarray):
    """(features, pi, value) stacks for a replay shard; trims to the shorter of the two."""
    n = min(len(samples), len(values))
    feats = np.stack([s.features for s in samples[:n]]).astype(np.float32)
    pi = np.stack([s.pi for s in samples[:n]]).astype(np.float32)
    return feats, pi, np.asarray(values[:n], dtype=np.float32)
