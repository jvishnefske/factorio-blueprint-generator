"""Train the policy/value net on replay shards (torch; ROCm on the Vega if usable, else CPU).

Loss = cross-entropy(policy, MCTS visit-count distribution) + MSE(value, normalised
time-to-go), optimised with Adam (``weight_decay`` is its L2 term) under a warmup +
cosine learning-rate schedule and global gradient clipping. Offline tool: never
imported by the bot's runtime path (that is live/azinfer.py, numpy only).
"""

from __future__ import annotations

import time
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import torch
from torch.nn import functional as F

from az import replay
from az.model import AZNet, export_npz, save_checkpoint


@dataclass(frozen=True)
class TrainConfig:
    steps: int = 600
    batch: int = 256
    lr: float = 1e-3
    weight_decay: float = 1e-4
    clip: float = 1.0
    warmup: int = 30
    value_weight: float = 1.0
    val_frac: float = 0.05
    seed: int = 0


def pick_device(want: str = "auto") -> torch.device:
    """`auto`: the GPU if torch sees one (ROCm shows up as cuda), else the CPU."""
    if want == "cpu" or (want == "auto" and not torch.cuda.is_available()):
        return torch.device("cpu")
    return torch.device("cuda")


def split(n: int, frac: float, seed: int) -> tuple[np.ndarray, np.ndarray]:
    """Train/validation index split (validation empty when `frac` is 0 or n is tiny)."""
    idx = np.random.default_rng(seed).permutation(n)
    k = int(n * frac) if n >= 20 else 0
    return idx[k:], idx[:k]


def losses(
    model: AZNet, x: torch.Tensor, pi: torch.Tensor, v: torch.Tensor
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """(policy CE, value MSE, policy top-1 agreement) on one batch."""
    mask = x[:, -model.cfg.n_actions :] > 0.5
    logits, value = model(x, mask)
    ce = -(pi * F.log_softmax(logits, dim=-1)).sum(dim=-1).mean()
    mse = F.mse_loss(value, v)
    agree = (logits.argmax(-1) == pi.argmax(-1)).float().mean()
    return ce, mse, agree


def train(
    model: AZNet,
    feats: np.ndarray,
    pi: np.ndarray,
    value: np.ndarray,
    cfg: TrainConfig,
    device: torch.device,
    log: replay.CsvLog | None = None,
    tag: str = "",
) -> dict:
    """Run `cfg.steps` Adam steps; returns the final train/validation metrics."""
    torch.manual_seed(cfg.seed)
    model.to(device).train()
    tr, va = split(len(feats), cfg.val_frac, cfg.seed)
    x = torch.as_tensor(feats, device=device)
    p = torch.as_tensor(pi, device=device)
    v = torch.as_tensor(value, device=device)
    tr_idx = torch.as_tensor(tr, device=device)
    opt = torch.optim.Adam(model.parameters(), lr=cfg.lr, weight_decay=cfg.weight_decay)
    gen = torch.Generator(device="cpu").manual_seed(cfg.seed)
    t0 = time.time()
    last: dict = {}
    for step in range(cfg.steps):
        lr = replay.lr_at(step, cfg.steps, cfg.lr, cfg.warmup)
        for g in opt.param_groups:
            g["lr"] = lr
        sel = tr_idx[torch.randint(len(tr_idx), (cfg.batch,), generator=gen).to(device)]
        ce, mse, agree = losses(model, x[sel], p[sel], v[sel])
        loss = ce + cfg.value_weight * mse
        opt.zero_grad(set_to_none=True)
        loss.backward()
        gnorm = torch.nn.utils.clip_grad_norm_(model.parameters(), cfg.clip)
        opt.step()
        if step % 50 == 0 or step == cfg.steps - 1:
            last = {
                "step": step,
                "lr": lr,
                "policy_loss": float(ce.detach()),
                "value_loss": float(mse.detach()),
                "agree": float(agree.detach()),
                "grad_norm": float(gnorm.detach()),
            }
            if log is not None:
                log.row(tag=tag, seconds=round(time.time() - t0, 2), **last)
    out = {**last, "train_seconds": time.time() - t0, "n_train": len(tr), "n_val": len(va)}
    if len(va):
        model.eval()
        with torch.no_grad():
            vi = torch.as_tensor(va, device=device)
            ce, mse, agree = losses(model, x[vi], p[vi], v[vi])
        out.update(val_policy_loss=float(ce), val_value_loss=float(mse), val_agree=float(agree))
    return out


TRAIN_FIELDS = [
    "tag",
    "step",
    "seconds",
    "lr",
    "policy_loss",
    "value_loss",
    "agree",
    "grad_norm",
]


def save(model: AZNet, ckpt_dir: Path, name: str, extra: dict | None = None) -> Path:
    """Write `<name>.pt` (full checkpoint) and `<name>.npz` (what the numpy path loads)."""
    ckpt_dir.mkdir(parents=True, exist_ok=True)
    save_checkpoint(ckpt_dir / f"{name}.pt", model, extra=extra)
    export_npz(model, ckpt_dir / f"{name}.npz")
    return ckpt_dir / f"{name}.npz"
