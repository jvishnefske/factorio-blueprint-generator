"""Torch side of the AlphaZero network (offline training tools only).

`import torch` here is fine: the bot's runtime path is live/azinfer.py, which is numpy-only
and reads the npz written by export_npz. See live/azinfer.py for the architecture and the
npz format. Everything here is device-agnostic: pass `device=` or use model.to(...).
"""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import asdict
from pathlib import Path
from typing import Any

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from live.azinfer import NetConfig, flops, param_count, save_npz, weight_shapes

__all__ = [
    "AZNet",
    "NetConfig",
    "export_npz",
    "flops",
    "from_npz",
    "load_checkpoint",
    "load_npz_into",
    "param_count",
    "save_checkpoint",
]


class _Block(nn.Module):
    def __init__(self, width: int, act: str) -> None:
        super().__init__()
        self.act = F.relu if act == "relu" else F.silu
        self.l1 = nn.Linear(width, width)
        self.l2 = nn.Linear(width, width)
        # Zero second linear: every block starts as the identity.
        nn.init.zeros_(self.l2.weight)
        nn.init.zeros_(self.l2.bias)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return x + self.l2(self.act(self.l1(self.act(x))))


class AZNet(nn.Module):
    """Stateless policy/value net: f(x) -> (policy logits (.., A), value (..,))."""

    def __init__(self, cfg: NetConfig | None = None) -> None:
        super().__init__()
        self.cfg = cfg or NetConfig()
        c = self.cfg
        self.inp = nn.Linear(c.n_in, c.width)
        self.blocks = nn.ModuleList(_Block(c.width, c.act) for _ in range(c.n_blocks))
        self.pol = nn.Linear(c.width, c.n_actions)
        self.val = nn.Linear(c.width, 1)

    def forward(
        self, x: torch.Tensor, mask: torch.Tensor | None = None
    ) -> tuple[torch.Tensor, torch.Tensor]:
        h = self.inp(x)
        for block in self.blocks:
            h = block(h)
        logits = self.pol(h)
        if mask is not None:
            logits = logits.masked_fill(~mask, -1e9)
        return logits, torch.tanh(self.val(h)).squeeze(-1)

    def numpy_weights(self) -> dict[str, np.ndarray]:
        """Weights under the npz names, (in, out) float32 on the CPU."""

        def mat(layer: nn.Linear) -> np.ndarray:
            return layer.weight.detach().cpu().float().numpy().T.copy()

        def vec(layer: nn.Linear) -> np.ndarray:
            return layer.bias.detach().cpu().float().numpy().copy()

        out = {"in.w": mat(self.inp), "in.b": vec(self.inp)}
        for i, block in enumerate(self.blocks):
            out[f"b{i}.w1"], out[f"b{i}.b1"] = mat(block.l1), vec(block.l1)
            out[f"b{i}.w2"], out[f"b{i}.b2"] = mat(block.l2), vec(block.l2)
        out["pol.w"], out["pol.b"] = mat(self.pol), vec(self.pol)
        out["val.w"], out["val.b"] = mat(self.val), vec(self.val)
        return out

    def load_numpy_weights(self, weights: Mapping[str, np.ndarray]) -> None:
        """Inverse of numpy_weights (shapes are validated against the config)."""
        for name, shape in weight_shapes(self.cfg).items():
            if tuple(np.shape(weights[name])) != shape:
                raise ValueError(f"weight {name!r} has shape {np.shape(weights[name])}")

        def put(layer: nn.Linear, w: str, b: str) -> None:
            with torch.no_grad():
                layer.weight.copy_(torch.from_numpy(np.ascontiguousarray(weights[w].T)))
                layer.bias.copy_(torch.from_numpy(np.ascontiguousarray(weights[b])))

        put(self.inp, "in.w", "in.b")
        for i, block in enumerate(self.blocks):
            put(block.l1, f"b{i}.w1", f"b{i}.b1")
            put(block.l2, f"b{i}.w2", f"b{i}.b2")
        put(self.pol, "pol.w", "pol.b")
        put(self.val, "val.w", "val.b")


def export_npz(model: AZNet, path: str | Path) -> None:
    """Write the numpy-only inference format read by live.azinfer.Net.from_npz."""
    save_npz(path, model.cfg, model.numpy_weights())


def load_npz_into(model: AZNet, path: str | Path) -> None:
    """Load an exported npz into an existing model (config must match)."""
    with np.load(path, allow_pickle=False) as z:
        cfg = NetConfig.from_json(str(z["config"]))
        if cfg != model.cfg:
            raise ValueError(f"npz config {cfg} != model config {model.cfg}")
        model.load_numpy_weights({name: z[name] for name in weight_shapes(cfg)})


def from_npz(path: str | Path, device: str | torch.device | None = None) -> AZNet:
    """Build a model from an exported npz (for parity tests and warm starts)."""
    with np.load(path, allow_pickle=False) as z:
        cfg = NetConfig.from_json(str(z["config"]))
    model = AZNet(cfg)
    load_npz_into(model, path)
    return model.to(device) if device is not None else model


def save_checkpoint(
    path: str | Path,
    model: AZNet,
    optimizer: torch.optim.Optimizer | None = None,
    extra: Mapping[str, Any] | None = None,
) -> None:
    """Training checkpoint: config, weights, optional optimizer state and plain `extra`."""
    payload: dict[str, Any] = {
        "config": asdict(model.cfg),
        "model": model.state_dict(),
        "optimizer": optimizer.state_dict() if optimizer is not None else None,
        "extra": dict(extra) if extra is not None else {},
    }
    torch.save(payload, path)


def load_checkpoint(
    path: str | Path,
    model: AZNet | None = None,
    optimizer: torch.optim.Optimizer | None = None,
    device: str | torch.device | None = None,
) -> tuple[AZNet, dict[str, Any]]:
    """Load a checkpoint; returns (model, extra).

    With `model` the weights go into it (config must match); otherwise a model is built
    from the stored config on `device` (default CPU). With `optimizer` (already tracking
    the model's parameters) its saved state is restored too.
    """
    payload = torch.load(path, map_location=device or "cpu", weights_only=True)
    cfg = NetConfig(**payload["config"])
    if model is None:
        model = AZNet(cfg).to(device or "cpu")
    elif model.cfg != cfg:
        raise ValueError(f"checkpoint config {cfg} != model config {model.cfg}")
    model.load_state_dict(payload["model"])
    if optimizer is not None and payload["optimizer"] is not None:
        optimizer.load_state_dict(payload["optimizer"])
    return model, payload["extra"]
