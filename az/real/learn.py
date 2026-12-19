"""Offline learning on real data (torch, Adam): the surrogate's correction and the net.

Never imported by a runtime module (tests/test_az_runtime_imports.py). Two jobs:

* :func:`fit_residual`: what the real transitions say the surrogate's action durations
  should be (az/real/surrogate.py), fitted by Adam with an L2 pull toward "no correction";
* :func:`train_net`: warm-start the policy/value net from the incumbent and train it on the
  replay shards whose value targets are REAL returns (az/train.py's loss and schedule).

Behaviour-cloning data for iteration 0 comes from :func:`bc_samples`: the scripted reference
plan played in the *corrected* surrogate, with the REAL reference episodes added on top by
the loop.
"""

from __future__ import annotations

import time
from pathlib import Path

import numpy as np
import torch

from az import macro, replay, selfplay, train
from az.model import AZNet, from_npz
from az.real import surrogate as su
from live.azinfer import NetConfig

SCALE = 100.0  # seconds: model_dt is divided by this inside the fit (conditioning for Adam)


def fit_residual(
    samples: list[tuple[str, float, float]],
    *,
    steps: int = 600,
    lr: float = 0.05,
    l2: float = 1e-2,
    min_per_kind: int = 2,
    seed: int = 0,
) -> su.Residual:
    """Fit ``real - model = alpha_k * model + beta_k`` per action kind by Adam.

    Kinds with fewer than `min_per_kind` samples keep zero correction. `l2` is the weight of
    the pull toward zero (in units of the squared seconds-over-SCALE loss): with few samples
    the correction stays small instead of chasing noise."""
    torch.manual_seed(seed)
    counts: dict[str, int] = {}
    for kind, _m, _r in samples:
        counts[kind] = counts.get(kind, 0) + 1
    use = [s for s in samples if counts[s[0]] >= min_per_kind]
    out = su.Residual(n_samples=len(samples))
    if not use:
        return out
    x = torch.tensor([su.design(k, m / SCALE) for k, m, _r in use], dtype=torch.float32)
    y = torch.tensor([(r - m) / SCALE for _k, m, r in use], dtype=torch.float32)
    w = torch.zeros(x.shape[1], requires_grad=True)
    opt = torch.optim.Adam([w], lr=lr)
    for _ in range(steps):
        loss = ((x @ w - y) ** 2).mean() + l2 * (w**2).sum() / len(use)
        opt.zero_grad()
        loss.backward()
        opt.step()
    k = len(su.KINDS)
    wv = w.detach().numpy()
    out.alpha = [float(a) for a in wv[:k]]  # dimensionless: unchanged by the scaling
    out.beta = [float(b) * SCALE for b in wv[k:]]
    for kind, n in counts.items():
        if n < min_per_kind:
            out.alpha[su.KIND_INDEX[kind]] = out.beta[su.KIND_INDEX[kind]] = 0.0
    return out


def residual_error(residual: su.Residual, samples: list[tuple[str, float, float]]) -> dict:
    """RMS error (s) of the surrogate's action durations against the real ones, before and
    after the correction: the number that says whether the surrogate learned the real game."""
    if not samples:
        return {"n": 0, "rms_before_s": 0.0, "rms_after_s": 0.0}
    before = np.array([r - m for _k, m, r in samples])
    after = np.array([r - (m + residual.extra(k, m)) for k, m, r in samples])
    return {
        "n": len(samples),
        "rms_before_s": float(np.sqrt((before**2).mean())),
        "rms_after_s": float(np.sqrt((after**2).mean())),
    }


def bc_samples(
    residual: su.Residual, episodes: int, seed: int, eps: float = 0.15, smooth: float = 0.15
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Guide play in the corrected surrogate: features, smoothed one-hot policy, value."""
    from az import sites
    from az import world as world_mod

    game = su.CorrectedGame(sites.plan_sites(world_mod.real_map(True)), residual)
    guide = selfplay.ReferenceGuide(game)
    rng = np.random.default_rng(seed)
    samples: list[selfplay.Sample] = []
    for _ in range(episodes):
        s = macro.initial_state()
        for _move in range(macro.MAX_MOVES):
            mask = game.legal_mask(s)
            g = guide(s)
            if g is not None and mask[g]:
                pi = (smooth / mask.sum() * mask).astype(np.float32)
                pi[g] += 1.0 - smooth
                value = selfplay.guided_rollout_time(game, guide, s)
                samples.append(selfplay.Sample(macro.features(s, mask), pi, value))
            legal = np.flatnonzero(mask)
            a = int(rng.choice(legal)) if (g is None or not mask[g] or rng.random() < eps) else g
            s, _r, d = game.step(s, a)
            if d:
                break
    return selfplay.stack(samples)


def new_net(width: int = 256, blocks: int = 3, seed: int = 0) -> AZNet:
    torch.manual_seed(seed)
    return AZNet(
        NetConfig(n_in=macro.N_FEATURES, n_actions=macro.N_ACTIONS, width=width, n_blocks=blocks)
    )


def train_net(
    feats: np.ndarray,
    pi: np.ndarray,
    value: np.ndarray,
    out_dir: Path,
    name: str,
    *,
    start: Path | None = None,
    cfg: train.TrainConfig | None = None,
    device: str = "auto",
    width: int = 256,
    blocks: int = 3,
) -> tuple[Path, dict]:
    """Train (warm-started from the npz `start` when given) and save ``<name>.npz`` + ``.pt``."""
    cfg = cfg or train.TrainConfig()
    dev = train.pick_device(device)
    model = from_npz(start) if start else new_net(width, blocks, cfg.seed)
    log = replay.CsvLog(Path(out_dir) / "train.csv", train.TRAIN_FIELDS)
    t0 = time.time()
    metrics = train.train(model, feats, pi, value, cfg, dev, log, name)
    path = train.save(model.to("cpu"), Path(out_dir), name, {"trained_on": int(len(feats))})
    metrics["wall_s"] = time.time() - t0
    metrics["device"] = str(dev)
    return path, metrics
