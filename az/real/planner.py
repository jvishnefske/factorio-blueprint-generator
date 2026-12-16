"""Plans found by search in the corrected surrogate, to be verified on the real server.

The surrogate is cheap (tens of microseconds a step), a real episode is half an hour, so the
planning half of Dyna runs here: self-play (az/selfplay.play_record, PUCT + the net) inside
:class:`az.real.surrogate.CorrectedGame`, whose durations were fitted on real transitions.
What comes out are *proposals*, ranked by the surrogate's predicted game seconds; whether one
is really faster is decided only by playing it on the real server (az/real/loop.py).
"""

from __future__ import annotations

import hashlib
import json
import math
import multiprocessing as mp
from concurrent.futures import ProcessPoolExecutor
from dataclasses import asdict, dataclass

import numpy as np

from az import macro, selfplay, sites
from az import world as world_mod
from az.real.surrogate import CorrectedGame, Residual


@dataclass(frozen=True)
class PlanSearch:
    episodes: int = 64  # self-play episodes per worker task
    workers: int = 8
    sims: int = 64
    guide_bonus: float = 0.3
    temp_moves: int = 20
    dirichlet_frac: float = 0.25
    seed: int = 0
    #: the plan the guide prior points at (default: the scripted reference)
    guide_actions: tuple[int, ...] = ()
    #: edits tried by each local-search worker around `guide_actions` (0: none)
    local_iters: int = 0


def plan_hash(actions: list[int]) -> str:
    return hashlib.sha1(json.dumps([int(a) for a in actions]).encode()).hexdigest()[:12]


def predict(game: macro.MacroGame, actions: list[int]) -> float | None:
    """The surrogate's game seconds to the goal for a fixed action list, None if an action is
    illegal on the way or the goal is not reached."""
    s = macro.initial_state()
    for a in actions:
        if s.done:
            break
        if not game.legal_mask(s)[a]:
            return None
        s = game.step(s, a)[0]
    return float(s.done_t) if s.done_t is not None else None


def _worker(task: dict) -> list[tuple[float, list[int]]]:
    game = CorrectedGame(sites.plan_sites(world_mod.real_map(True)), Residual(**task["residual"]))
    evaluator = selfplay.make_evaluator(task["net"])
    guide = None
    if task["cfg"]["guide_bonus"] > 0:
        acts = task["cfg"].get("guide_actions") or None
        guide = selfplay.ReferenceGuide(game, list(acts) if acts else None)
    cfg = selfplay.SelfPlayConfig(
        n_sims=task["cfg"]["sims"],
        guide_bonus=task["cfg"]["guide_bonus"],
        temp_moves=task["cfg"]["temp_moves"],
        dirichlet_frac=task["cfg"]["dirichlet_frac"],
    )
    rng = np.random.default_rng(task["seed"])
    out = []
    for _ in range(task["episodes"]):
        rec = selfplay.play_record(game, evaluator, cfg, rng, guide, add_noise=True)
        if rec.reached:
            out.append((float(rec.time), [int(a) for a in rec.actions]))
    return out


def search_plans(
    residual: Residual, net: str | None, cfg: PlanSearch
) -> list[tuple[float, list[int]]]:
    """Self-play in the corrected surrogate; every distinct plan that reached the goal with
    the surrogate's predicted time, best first. Workers are spawned processes (numpy only)."""
    tasks = [
        {
            "residual": {
                "alpha": residual.alpha,
                "beta": residual.beta,
                "n_samples": residual.n_samples,
            },
            "net": net,
            "cfg": {
                "sims": cfg.sims,
                "guide_bonus": cfg.guide_bonus,
                "temp_moves": cfg.temp_moves,
                "dirichlet_frac": cfg.dirichlet_frac,
                "guide_actions": list(cfg.guide_actions),
            },
            "episodes": cfg.episodes,
            "seed": cfg.seed * 1000 + w,
        }
        for w in range(cfg.workers)
    ]
    local = []
    if cfg.local_iters and cfg.guide_actions:
        local = [
            {
                "residual": tasks[0]["residual"],
                "base": list(cfg.guide_actions),
                "iters": cfg.local_iters,
                "temp_s": 2.0 + 2.0 * (w % 3),
                "seed": cfg.seed * 1000 + 500 + w,
            }
            for w in range(cfg.workers)
        ]
    with ProcessPoolExecutor(cfg.workers, mp_context=mp.get_context("spawn")) as ex:
        found = [p for batch in ex.map(_worker, tasks) for p in batch]
        found += [p for batch in ex.map(_local_worker, local) for p in batch]
    return rank_plans(found)


_BY_KIND: dict[str, list[int]] = {}
for _i, _a in enumerate(macro.ACTIONS):
    _BY_KIND.setdefault(_a.kind, []).append(_i)


def mutate(actions: list[int], rng: np.random.Generator) -> list[int]:
    """One random edit of a plan: delete, insert, swap two neighbours, or replace an action by
    another of its kind (a different amount). The result may be illegal; ``predict`` says."""
    out = list(actions)
    op = int(rng.integers(4))
    n = len(out)
    if op == 0 and n > 1:
        del out[int(rng.integers(n))]
    elif op == 1:
        out.insert(int(rng.integers(n + 1)), int(rng.integers(macro.N_ACTIONS)))
    elif op == 2 and n > 1:
        i = int(rng.integers(n - 1))
        out[i], out[i + 1] = out[i + 1], out[i]
    else:
        i = int(rng.integers(n))
        pool = _BY_KIND[macro.ACTIONS[out[i]].kind]
        out[i] = int(pool[int(rng.integers(len(pool)))])
    return out


def local_search(
    game: macro.MacroGame,
    base: list[int],
    iters: int,
    rng: np.random.Generator,
    temp_s: float = 2.0,
    keep: int = 8,
) -> list[tuple[float, list[int]]]:
    """Simulated annealing over edits of `base`, scored by the surrogate's predicted time (a
    worse plan is accepted with probability exp(-delta / T), T falling from `temp_s` to 0).
    Returns the `keep` best distinct plans seen (best first), `base` excluded."""
    cur = list(base)
    cur_t = predict(game, cur)
    if cur_t is None:
        return []
    seen: dict[str, tuple[float, list[int]]] = {}
    for k in range(iters):
        cand = mutate(cur, rng)
        t = predict(game, cand)
        if t is None:
            continue
        temp = temp_s * (1.0 - k / max(1, iters))
        if t <= cur_t or (temp > 1e-9 and rng.random() < math.exp(-(t - cur_t) / temp)):
            cur, cur_t = cand, t
            h = plan_hash(cand)
            if h != plan_hash(base):
                seen[h] = (t, cand)
    return sorted(seen.values(), key=lambda p: (p[0], len(p[1])))[:keep]


def _local_worker(task: dict) -> list[tuple[float, list[int]]]:
    game = CorrectedGame(sites.plan_sites(world_mod.real_map(True)), Residual(**task["residual"]))
    rng = np.random.default_rng(task["seed"])
    return local_search(game, task["base"], task["iters"], rng, task["temp_s"])


def rank_plans(found: list[tuple[float, list[int]]]) -> list[tuple[float, list[int]]]:
    """Distinct plans, best predicted time first (ties: shorter plan first)."""
    best: dict[str, tuple[float, list[int]]] = {}
    for t, actions in found:
        h = plan_hash(actions)
        if h not in best or t < best[h][0]:
            best[h] = (t, actions)
    return sorted(best.values(), key=lambda p: (p[0], len(p[1])))


def pick_candidates(
    ranked: list[tuple[float, list[int]]],
    reference_s: float,
    tried: set[str],
    k: int,
    min_gain_s: float = 0.0,
    min_distance: int = 3,
) -> list[tuple[float, list[int]]]:
    """Up to `k` plans predicted at least `min_gain_s` faster than `reference_s`, not tried
    before, each differing from the ones already picked in at least `min_distance` actions."""
    chosen: list[tuple[float, list[int]]] = []
    for t, actions in ranked:
        if len(chosen) == k:
            break
        if t > reference_s - min_gain_s or plan_hash(actions) in tried:
            continue
        if all(edit_distance(actions, c[1]) >= min_distance for c in chosen):
            chosen.append((t, actions))
    return chosen


def edit_distance(a: list[int], b: list[int]) -> int:
    """Levenshtein distance between two action lists."""
    prev = list(range(len(b) + 1))
    for i, x in enumerate(a, 1):
        cur = [i]
        for j, y in enumerate(b, 1):
            cur.append(min(prev[j] + 1, cur[j - 1] + 1, prev[j - 1] + (x != y)))
        prev = cur
    return prev[-1]


def search_config_dict(cfg: PlanSearch) -> dict:
    return {
        k: (v if not isinstance(v, float) or math.isfinite(v) else None)
        for k, v in asdict(cfg).items()
    }
