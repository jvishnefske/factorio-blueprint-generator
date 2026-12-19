"""Numpy-only inference for the AlphaZero-style policy/value network.

STANDING RULE: this module imports only the stdlib and numpy and must never import
torch. The bot's default runtime path stays numpy-only; torch/ROCm is for the offline
training tools (az/model.py) that export a checkpoint to the npz read here.
tests/test_azinfer.py enforces it (fresh-interpreter sys.modules check plus an AST scan).

The network is a stateless feed-forward f(x) -> (policy logits over A actions, value):

    h = x @ in.w + in.b
    for each block i:  h = h + act(act(h) @ b{i}.w1 + b{i}.b1) @ b{i}.w2 + b{i}.b2
    logits = h @ pol.w + pol.b            value = tanh(h @ val.w + val.b)

with act in {relu, silu}, no normalisation layers, so the whole forward is matmuls, bias
adds and one elementwise activation. The mask is applied outside the weights:
masked logits = where(mask, logits, -1e9).

npz format (np.load works with allow_pickle=False): float32 arrays `in.w in.b b{i}.w1
b{i}.b1 b{i}.w2 b{i}.b2 pol.w pol.b val.w val.b`, weights stored (in, out) so the forward
is `x @ w + b`, plus `config`, a 0-d str array holding the NetConfig as JSON.

Net is NOT thread-safe: it reuses preallocated work buffers between calls.

Variants measured (az/bench_infer.py --variants; OMP/OPENBLAS threads=1, default
128-256x3-192 net with random weights, logit std 5.45; indicative numbers from a busy
machine, the verdicts are not close):
  * float16 weight storage, float32 compute (upcast every call; numpy has no fp16
    BLAS): REJECTED. fp32 33 us single / 0.53 ms batch 64; fp16 410 us / 0.91 ms (12x
    slower single, the upcast of ~0.5M weights dwarfs the matmuls). Accuracy would be
    fine (max |dlogit| 1.3e-2, |dvalue| 4.4e-3, top-1 agreement 100%), but upcasting once
    at load gives exactly the fp32 speed, so fp16 can only be an at-rest file format (half
    the size of a 2 MB file), which buys the bot nothing.
  * int8 per-output-channel weights, float32 matmul on the cast weights, scale applied to
    the output columns: REJECTED. 66 us single / 0.58 ms batch 64 (2x / 1.1x slower than
    fp32) and visibly less accurate (max |dlogit| 0.44, |dvalue| 0.28, top-1 agreement
    96.9%). The weights fit in L2 cache, so a smaller format cannot make it faster.
The measurement code stays in az/bench_infer.py so the verdicts can be re-run.
"""

from __future__ import annotations

import json
import math
from collections.abc import Mapping
from dataclasses import asdict, dataclass
from pathlib import Path

import numpy as np

MASK_FILL = np.float32(-1e9)
ACTIVATIONS = ("relu", "silu")


@dataclass(frozen=True)
class NetConfig:
    n_in: int = 128
    n_actions: int = 192
    width: int = 256
    n_blocks: int = 3
    act: str = "relu"

    def __post_init__(self) -> None:
        for name in ("n_in", "n_actions", "width"):
            if getattr(self, name) < 1:
                raise ValueError(f"{name} must be >= 1")
        if self.n_blocks < 0:
            raise ValueError("n_blocks must be >= 0")
        if self.act not in ACTIVATIONS:
            raise ValueError(f"act must be one of {ACTIVATIONS}, got {self.act!r}")

    def to_json(self) -> str:
        return json.dumps(asdict(self), sort_keys=True)

    @classmethod
    def from_json(cls, text: str) -> NetConfig:
        return cls(**json.loads(text))


def weight_shapes(cfg: NetConfig) -> dict[str, tuple[int, ...]]:
    """Name -> shape of every array in the npz (weights are (in, out))."""
    shapes: dict[str, tuple[int, ...]] = {
        "in.w": (cfg.n_in, cfg.width),
        "in.b": (cfg.width,),
    }
    for i in range(cfg.n_blocks):
        shapes[f"b{i}.w1"] = (cfg.width, cfg.width)
        shapes[f"b{i}.b1"] = (cfg.width,)
        shapes[f"b{i}.w2"] = (cfg.width, cfg.width)
        shapes[f"b{i}.b2"] = (cfg.width,)
    shapes["pol.w"] = (cfg.width, cfg.n_actions)
    shapes["pol.b"] = (cfg.n_actions,)
    shapes["val.w"] = (cfg.width, 1)
    shapes["val.b"] = (1,)
    return shapes


def _is_matrix(name: str) -> bool:
    return name.rsplit(".", 1)[1].startswith("w")


def param_count(cfg: NetConfig) -> int:
    return sum(math.prod(s) for s in weight_shapes(cfg).values())


def flops(cfg: NetConfig) -> int:
    """Multiply-adds x 2 of the matmuls for ONE state (bias/activation excluded)."""
    return 2 * sum(math.prod(s) for name, s in weight_shapes(cfg).items() if _is_matrix(name))


def random_weights(cfg: NetConfig, seed: int = 0) -> dict[str, np.ndarray]:
    """He-style random weights with every layer non-zero (for tests and benchmarks)."""
    rng = np.random.default_rng(seed)
    out: dict[str, np.ndarray] = {}
    for name, shape in weight_shapes(cfg).items():
        if _is_matrix(name):
            out[name] = (rng.standard_normal(shape) * math.sqrt(2.0 / shape[0])).astype(np.float32)
        else:
            out[name] = (rng.standard_normal(shape) * 0.1).astype(np.float32)
    return out


def save_npz(path: str | Path, cfg: NetConfig, weights: Mapping[str, np.ndarray]) -> None:
    """Write the npz format described in the module docstring (float32, no pickle)."""
    arrays = {
        name: np.ascontiguousarray(weights[name], dtype=np.float32) for name in weight_shapes(cfg)
    }
    with open(path, "wb") as fh:
        np.savez(fh, config=np.array(cfg.to_json()), **arrays)


def masked_softmax(logits: np.ndarray, mask: np.ndarray | None = None) -> np.ndarray:
    """Softmax over the last axis; illegal actions get probability 0.

    A row with no legal action returns all zeros rather than NaN.
    """
    z = np.asarray(logits, dtype=np.float32)
    if mask is not None:
        z = np.where(mask, z, MASK_FILL)
    z = z - z.max(axis=-1, keepdims=True)
    e = np.exp(z)
    if mask is not None:
        e = np.where(mask, e, np.float32(0.0))
    total = e.sum(axis=-1, keepdims=True)
    return e / np.where(total > 0, total, np.float32(1.0))


class Net:
    """Float32 forward pass over a weight dict; see the module docstring."""

    def __init__(self, cfg: NetConfig, weights: Mapping[str, np.ndarray]) -> None:
        self.cfg = cfg
        self._w: dict[str, np.ndarray] = {}
        for name, shape in weight_shapes(cfg).items():
            if name not in weights:
                raise ValueError(f"missing weight {name!r}")
            arr = np.ascontiguousarray(weights[name], dtype=np.float32)
            if arr.shape != shape:
                raise ValueError(f"weight {name!r} has shape {arr.shape}, expected {shape}")
            self._w[name] = arr
        self._bufs: dict[int | None, tuple[np.ndarray, ...]] = {}

    @classmethod
    def from_arrays(cls, cfg: NetConfig, weights: Mapping[str, np.ndarray]) -> Net:
        return cls(cfg, weights)

    @classmethod
    def from_npz(cls, path: str | Path) -> Net:
        with np.load(path, allow_pickle=False) as z:
            cfg = NetConfig.from_json(str(z["config"]))
            weights = {name: z[name] for name in weight_shapes(cfg)}
        return cls(cfg, weights)

    def _buffers(self, batch: int | None) -> tuple[np.ndarray, ...]:
        """Work buffers for single (None) or batch-B inputs; one cached entry per size."""
        bufs = self._bufs.get(batch)
        if bufs is None:
            lead = () if batch is None else (batch,)
            c = self.cfg
            bufs = (
                np.empty(lead + (c.width,), np.float32),  # h: residual stream
                np.empty(lead + (c.width,), np.float32),  # t: activation scratch
                np.empty(lead + (c.width,), np.float32),  # u: hidden of the block
                np.empty(lead + (c.n_actions,), np.float32),
                np.empty(lead + (1,), np.float32),
            )
            if len(self._bufs) >= 8:  # bound the cache when callers vary B a lot
                self._bufs.clear()
            self._bufs[batch] = bufs
        return bufs

    def _lin(self, x: np.ndarray, w: str, b: str, out: np.ndarray) -> np.ndarray:
        """out = x @ W[w] + W[b]; the quantised variants override this one hook."""
        np.dot(x, self._w[w], out=out)
        out += self._w[b]
        return out

    def _act(self, src: np.ndarray, dst: np.ndarray) -> None:
        if self.cfg.act == "relu":
            np.maximum(src, 0, out=dst)
        else:  # silu(x) = x * sigmoid(x) = 0.5 * x * (1 + tanh(x / 2)); tanh cannot overflow
            np.multiply(src, 0.5, out=dst)
            np.tanh(dst, out=dst)
            dst += 1
            dst *= src
            dst *= 0.5

    def _run(self, x: np.ndarray, batch: int | None) -> tuple[np.ndarray, np.ndarray]:
        """Trunk and heads into the work buffers; returns views (logits, value)."""
        h, t, u, logits, val = self._buffers(batch)
        self._lin(x, "in.w", "in.b", h)
        for i in range(self.cfg.n_blocks):
            self._act(h, t)
            self._lin(t, f"b{i}.w1", f"b{i}.b1", u)
            self._act(u, t)
            self._lin(t, f"b{i}.w2", f"b{i}.b2", u)
            h += u
        self._lin(h, "pol.w", "pol.b", logits)
        self._lin(h, "val.w", "val.b", val)
        np.tanh(val, out=val)
        return logits, val

    def _check(self, x: np.ndarray) -> np.ndarray:
        x = np.asarray(x, dtype=np.float32)
        if x.ndim not in (1, 2) or x.shape[-1] != self.cfg.n_in:
            raise ValueError(f"expected x of shape (F,) or (B,F) with F={self.cfg.n_in}")
        return np.ascontiguousarray(x)

    def forward(
        self, x: np.ndarray, mask: np.ndarray | None = None
    ) -> tuple[np.ndarray, float | np.ndarray]:
        """x (F,) -> (logits (A,), value float); x (B,F) -> (logits (B,A), value (B,)).

        With a bool mask (shape of the logits) illegal logits become -1e9. The returned
        arrays are fresh copies; the work buffers are never exposed.
        """
        x = self._check(x)
        single = x.ndim == 1
        logits, val = self._run(x, None if single else x.shape[0])
        if mask is None:
            logits = logits.copy()
        else:
            mask = np.asarray(mask, dtype=bool)
            if mask.shape != logits.shape:
                raise ValueError(f"mask shape {mask.shape} != logits shape {logits.shape}")
            logits = np.where(mask, logits, MASK_FILL)
        return logits, (float(val[0]) if single else val[:, 0].copy())

    def policy(
        self, x: np.ndarray, mask: np.ndarray | None = None
    ) -> tuple[np.ndarray, float | np.ndarray]:
        """Like forward but returns the (masked) softmax probabilities instead of logits."""
        logits, value = self.forward(x, mask)
        return masked_softmax(logits, mask), value

    def evaluator(self, feats: np.ndarray, masks: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """MCTS evaluator protocol: feats float32[B,F], masks bool[B,A] ->
        (masked logits float32[B,A], values float32[B])."""
        feats = np.asarray(feats, dtype=np.float32)
        if feats.ndim != 2:
            raise ValueError("evaluator expects feats of shape (B,F)")
        logits, values = self.forward(feats, masks)
        return logits, values
