"""Self-play in the macro-world: MCTS episodes with the numpy net, written as replay shards.

Workers import numpy only (never torch): the policy/value net they search with is
the npz a trainer exported, read by ``live.azinfer``. Iteration 0 has no net yet; it
uses the uniform evaluator and leans on the guide (the scripted reference plan) as
a PUCT prior bonus, which the loop decays with the iteration.
"""

from __future__ import annotations

import math
import time
from dataclasses import asdict, dataclass
from pathlib import Path

import numpy as np

from az import guide as guide_mod
from az import macro, replay, sites, world
from az.mcts import MCTSConfig, play_episode, returns_to_go, uniform_evaluator
from live.azinfer import Net

N_FEATURES = macro.N_FEATURES


@dataclass(frozen=True)
class SelfPlayConfig:
    """Everything a worker needs besides the net; plain data so it crosses processes."""

    n_sims: int = 64
    batch_size: int = 8
    c_puct: float = 1.5
    dirichlet_alpha: float = 0.3
    dirichlet_frac: float = 0.25
    temp_moves: int = 20
    guide_bonus: float = 0.0
    max_moves: int = macro.MAX_MOVES

    def mcts(self) -> MCTSConfig:
        return MCTSConfig(
            n_sims=self.n_sims,
            batch_size=self.batch_size,
            c_puct=self.c_puct,
            dirichlet_alpha=self.dirichlet_alpha,
            dirichlet_frac=self.dirichlet_frac,
            temp_moves=self.temp_moves,
            guide_bonus=self.guide_bonus,
        )


class ReferenceGuide:
    """``guide(state)``: the reference plan's next action, found by nearest on-plan state.

    The reference states S_0..S_n are replayed once; for any state the guide returns the
    action the plan took from the on-plan state whose (time-free) features are closest.
    """

    def __init__(self, game: macro.MacroGame, actions: list[int] | None = None):
        self.actions = list(actions if actions is not None else guide_mod.reference_actions())
        s = macro.initial_state()
        rows = []
        zeros = np.zeros(macro.N_ACTIONS, dtype=np.float32)
        for a in self.actions:
            rows.append(macro.features(s, zeros)[1 : macro.N_STATE_FEATURES])
            s, _r, done = game.step(s, a)
            if done:
                break
        self.n = len(rows)
        self.ref = np.stack(rows)
        self._zeros = zeros

    def __call__(self, state: macro.MacroState) -> int | None:
        if state.done:
            return None
        f = macro.features(state, self._zeros)[1 : macro.N_STATE_FEATURES]
        d = ((self.ref - f) ** 2).sum(axis=1)
        return self.actions[int(np.argmin(d))]


@dataclass
class Sample:
    feats: np.ndarray
    pi: np.ndarray
    value: float


@dataclass
class EpisodeRecord:
    samples: list[Sample]
    time: float  # game seconds to the goal; MAX_TIME if the goal was not reached
    reached: bool
    actions: list[int]


def episode_time(final: macro.MacroState) -> tuple[float, bool]:
    if final.done_t is not None:
        return float(final.done_t), True
    return float(macro.MAX_TIME), False


def play_record(
    game: macro.MacroGame,
    evaluator,
    cfg: SelfPlayConfig,
    rng: np.random.Generator,
    guide=None,
    add_noise: bool = True,
) -> EpisodeRecord:
    ep = play_episode(
        game,
        macro.initial_state(),
        evaluator,
        cfg.mcts(),
        rng,
        guide=guide,
        max_moves=cfg.max_moves,
        add_noise=add_noise,
    )
    ret = np.clip(returns_to_go([m.reward for m in ep.moves]), -1.0, 0.0)
    samples = [
        Sample(m.features, m.pi.astype(np.float32), float(v))
        for m, v in zip(ep.moves, ret, strict=True)
    ]
    t, reached = episode_time(ep.final_state)
    return EpisodeRecord(samples, t, reached, [m.action for m in ep.moves])


def make_game(overhead: dict | None = None) -> macro.MacroGame:
    return macro.MacroGame(sites.plan_sites(world.real_map(True)), overhead)


def make_evaluator(net_path: str | None):
    if net_path is None:
        return uniform_evaluator(macro.N_ACTIONS)
    return Net.from_npz(net_path).evaluator


def stack(samples: list[Sample]) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    return (
        np.stack([s.feats for s in samples]).astype(np.float32),
        np.stack([s.pi for s in samples]).astype(np.float32),
        np.array([s.value for s in samples], dtype=np.float32),
    )


def run_worker(task: dict) -> dict:
    """One worker's episodes (process-pool entry point; `task` is plain data)."""
    cfg = SelfPlayConfig(**task["cfg"])
    game = make_game(task.get("overhead"))
    evaluator = make_evaluator(task.get("net"))
    guide = ReferenceGuide(game) if cfg.guide_bonus > 0 else None
    rng = np.random.default_rng(task["seed"])
    t0 = time.time()
    records = [
        play_record(game, evaluator, cfg, rng, guide, task.get("noise", True))
        for _ in range(task["episodes"])
    ]
    # Elite selection (the cross-entropy-method fix for single-agent returns): only the best
    # `keep_best` fraction of this worker's episodes becomes training data, so the net is
    # pulled towards the plans that beat the average rather than towards the average.
    keep = task.get("keep_best", 1.0)
    chosen = sorted(records, key=lambda r: r.time)[: max(1, math.ceil(len(records) * keep))]
    samples = [s for r in chosen for s in r.samples]
    shard = None
    if samples and task.get("replay"):
        f, p, v = stack(samples)
        shard = replay.write_shard(
            Path(task["replay"]), f"it{task['iteration']:04d}-w{task['worker']:02d}", f, p, v
        )
    best = min(records, key=lambda r: r.time)
    return {
        "times": [r.time for r in records],
        "reached": [r.reached for r in records],
        "best_time": best.time,
        "best_actions": best.actions,
        "samples": len(samples),
        "episodes_kept": len(chosen),
        "shard": str(shard) if shard else None,
        "seconds": time.time() - t0,
        "cfg": asdict(cfg),
    }


# -- behaviour-cloning data from the guide ---------------------------------------------


def guided_rollout_time(
    game: macro.MacroGame, guide: ReferenceGuide, state: macro.MacroState
) -> float:
    """Normalised return-to-go of following the guide greedily from `state`."""
    total = 0.0
    s = state
    while not s.done:
        a = guide(s)
        mask = game.legal_mask(s)
        if a is None or not mask[a]:
            legal = np.flatnonzero(mask)
            if not len(legal):
                break
            a = int(legal[-1])  # the longest wait is always legal: let time pass
        s, r, d = game.step(s, a)
        total += r
        if d:
            break
    return float(np.clip(total, -1.0, 0.0))


def bc_worker(task: dict) -> dict:
    """Behaviour-cloning shard: eps-perturbed guide play, labelled with the guide's action
    (smoothed over the legal actions)."""
    game = make_game(task.get("overhead"))
    guide = ReferenceGuide(game)
    rng = np.random.default_rng(task["seed"])
    eps = task.get("eps", 0.15)
    smooth = task.get("smooth", 0.15)
    samples: list[Sample] = []
    for _ in range(task["episodes"]):
        s = macro.initial_state()
        for _move in range(macro.MAX_MOVES):
            mask = game.legal_mask(s)
            g = guide(s)
            if g is not None and mask[g]:
                # label smoothing: a one-hot target makes the prior so sharp that search
                # never visits an alternative (measured: 1024 simulations changed nothing)
                pi = (smooth / mask.sum() * mask).astype(np.float32)
                pi[g] += 1.0 - smooth
                samples.append(
                    Sample(
                        macro.features(s, mask),
                        pi,
                        guided_rollout_time(game, guide, s),
                    )
                )
            legal = np.flatnonzero(mask)
            a = int(rng.choice(legal)) if (g is None or not mask[g] or rng.random() < eps) else g
            s, _r, d = game.step(s, a)
            if d:
                break
    shard = None
    if samples:
        f, p, v = stack(samples)
        shard = replay.write_shard(
            Path(task["replay"]), f"it{task['iteration']:04d}-bc{task['worker']:02d}", f, p, v
        )
    return {"samples": len(samples), "shard": str(shard) if shard else None}
