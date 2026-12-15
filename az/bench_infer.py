"""Inference latency benchmark for the AlphaZero network.

    python -m az.bench_infer [--width 256 --blocks 3 --n-in 128 --n-actions 192]
        [--calls 2000 --warmup 200] [--json out.json] [--variants]

Reports p50/p90/p99/mean latency (ms, time.perf_counter_ns) for the numpy path
(live.azinfer, single state and batch 64) and, when torch is importable, torch on the
CPU (single, batch 64) and on the default GPU `cuda` (single, batch 256, including the
host->device and device->host copies plus synchronize). A missing torch or GPU is
skipped with a printed reason. Single-state numpy latency depends heavily on BLAS
threading: compare with OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 (set before launch,
numpy reads them at import). `--variants` also times and scores the rejected float16 and
int8 weight formats (see the live/azinfer.py docstring).
"""

from __future__ import annotations

import argparse
import importlib
import json
import sys
import time
from collections.abc import Callable, Mapping, Sequence
from dataclasses import asdict
from pathlib import Path
from types import ModuleType
from typing import Any

import numpy as np

from live.azinfer import Net, NetConfig, flops, param_count, random_weights

MIN_CALLS = 2000
MIN_WARMUP = 200


def percentile(sorted_values: Sequence[float], q: float) -> float:
    """q in [0,100], linear interpolation between order statistics (input sorted)."""
    if not sorted_values:
        raise ValueError("percentile of an empty sample")
    pos = (len(sorted_values) - 1) * q / 100.0
    lo = int(pos)
    hi = min(lo + 1, len(sorted_values) - 1)
    return sorted_values[lo] + (sorted_values[hi] - sorted_values[lo]) * (pos - lo)


def time_calls(fn: Callable[[], object], calls: int, warmup: int) -> list[int]:
    """Nanoseconds per call of fn() for `calls` timed calls after `warmup` untimed ones."""
    for _ in range(warmup):
        fn()
    out: list[int] = []
    clock = time.perf_counter_ns
    for _ in range(calls):
        t0 = clock()
        fn()
        out.append(clock() - t0)
    return out


def summarize(samples_ns: Sequence[int], batch: int) -> dict[str, float]:
    ms = sorted(s / 1e6 for s in samples_ns)
    mean = sum(ms) / len(ms)
    return {
        "n": len(ms),
        "p50_ms": percentile(ms, 50),
        "p90_ms": percentile(ms, 90),
        "p99_ms": percentile(ms, 99),
        "mean_ms": mean,
        "us_per_state": mean * 1000.0 / batch,
    }


def format_table(rows: Sequence[Mapping[str, Any]]) -> str:
    cols = ("p50 ms", "p90 ms", "p99 ms", "mean ms", "us/state")
    head = f"{'path':<28}{'B':>5}" + "".join(f"{c:>10}" for c in cols)
    lines = [head, "-" * len(head)]
    for r in rows:
        lines.append(
            f"{r['name']:<28}{r['batch']:>5}{r['p50_ms']:>10.4f}{r['p90_ms']:>10.4f}"
            f"{r['p99_ms']:>10.4f}{r['mean_ms']:>10.4f}{r['us_per_state']:>10.1f}"
        )
    return "\n".join(lines)


def _row(name: str, batch: int, samples_ns: Sequence[int]) -> dict[str, Any]:
    return {"name": name, "batch": batch, **summarize(samples_ns, batch)}


def _inputs(cfg: NetConfig, batch: int, seed: int = 1) -> tuple[np.ndarray, np.ndarray]:
    rng = np.random.default_rng(seed)
    x = rng.standard_normal((batch, cfg.n_in)).astype(np.float32)
    mask = rng.random((batch, cfg.n_actions)) < 0.7
    mask[:, 0] = True
    return x, mask


def bench_numpy(
    net: Net, batch: int, calls: int, warmup: int, name: str = "numpy"
) -> dict[str, Any]:
    x, mask = _inputs(net.cfg, batch)
    if batch == 1:
        x, mask = x[0], mask[0]
    return _row(name, batch, time_calls(lambda: net.forward(x, mask), calls, warmup))


# --- the rejected weight formats (see the live/azinfer.py docstring) ----------------


class FP16Net(Net):
    """float16 weight storage, float32 compute: weights are upcast on every call."""

    def __init__(self, cfg: NetConfig, weights: Mapping[str, np.ndarray]) -> None:
        super().__init__(cfg, weights)
        self._h = {k: v.astype(np.float16) for k, v in self._w.items()}

    def _lin(self, x: np.ndarray, w: str, b: str, out: np.ndarray) -> np.ndarray:
        np.dot(x, self._h[w].astype(np.float32), out=out)
        out += self._w[b]
        return out


class Int8Net(Net):
    """int8 weights with one float32 scale per output channel (column of W)."""

    def __init__(self, cfg: NetConfig, weights: Mapping[str, np.ndarray]) -> None:
        super().__init__(cfg, weights)
        self._q: dict[str, np.ndarray] = {}
        self._s: dict[str, np.ndarray] = {}
        for k, v in self._w.items():
            if v.ndim == 2:
                scale = np.maximum(np.abs(v).max(axis=0), 1e-12) / 127.0
                self._q[k] = np.round(v / scale).astype(np.int8)
                self._s[k] = scale.astype(np.float32)

    def _lin(self, x: np.ndarray, w: str, b: str, out: np.ndarray) -> np.ndarray:
        np.dot(x, self._q[w].astype(np.float32), out=out)
        out *= self._s[w]
        out += self._w[b]
        return out


def accuracy(ref: Net, other: Net, n: int = 256, seed: int = 7) -> dict[str, float]:
    """Max |dlogit|, max |dvalue| and top-1 (masked) agreement of `other` vs `ref`."""
    x, mask = _inputs(ref.cfg, n, seed)
    lr, vr = ref.forward(x, mask)
    lo, vo = other.forward(x, mask)
    legal = mask
    return {
        "max_dlogit": float(np.abs(np.where(legal, lr - lo, 0.0)).max()),
        "logit_std": float(lr[legal].std()),
        "max_dvalue": float(np.abs(vr - vo).max()),
        "top1_agree": float((lr.argmax(1) == lo.argmax(1)).mean()),
    }


def bench_variants(
    cfg: NetConfig, weights: Mapping[str, np.ndarray], calls: int, warmup: int
) -> list[dict[str, Any]]:
    ref = Net(cfg, weights)
    rows: list[dict[str, Any]] = []
    for label, cls in (("fp16-weights", FP16Net), ("int8-weights", Int8Net)):
        net = cls(cfg, weights)
        acc = accuracy(ref, net)
        for batch in (1, 64):
            rows.append({**bench_numpy(net, batch, calls, warmup, label), **acc})
    return rows


# --- torch -----------------------------------------------------------------------


def import_torch() -> ModuleType | None:
    try:
        return importlib.import_module("torch")
    except ImportError:
        return None


def bench_torch(
    torch: ModuleType,
    cfg: NetConfig,
    weights: Mapping[str, np.ndarray],
    device: str,
    batch: int,
    calls: int,
    warmup: int,
    transfer: bool | None = None,
) -> dict[str, Any]:
    """torch forward on `device`. With `transfer` (default: any non-cpu device) the timing
    includes the host->device and device->host copies and torch.cuda.synchronize."""
    from az.model import AZNet

    model = AZNet(cfg)
    model.load_numpy_weights(weights)
    model = model.to(device).eval()
    x, mask = _inputs(cfg, batch)
    if batch == 1:
        x, mask = x[0], mask[0]
    xt, mt = torch.from_numpy(x), torch.from_numpy(mask)
    if transfer is None:
        transfer = device != "cpu"
    if not transfer:

        def fn() -> object:
            return model(xt, mt)

    else:

        def fn() -> object:
            logits, value = model(xt.to(device), mt.to(device))
            out = logits.cpu().numpy(), value.cpu().numpy()
            torch.cuda.synchronize()
            return out

    with torch.inference_mode():
        return _row(f"torch-{device}", batch, time_calls(fn, calls, warmup))


def torch_rows(
    cfg: NetConfig, weights: Mapping[str, np.ndarray], calls: int, warmup: int
) -> tuple[list[dict[str, Any]], list[str]]:
    """(rows, skip reasons) for the torch CPU and GPU benchmarks."""
    torch = import_torch()
    if torch is None:
        return [], ["torch not importable: torch CPU and GPU benchmarks skipped"]
    rows = [bench_torch(torch, cfg, weights, "cpu", b, calls, warmup) for b in (1, 64)]
    if not torch.cuda.is_available():
        return rows, ["torch.cuda not available: GPU benchmark skipped"]
    rows += [bench_torch(torch, cfg, weights, "cuda", b, calls, warmup) for b in (1, 256)]
    return rows, []


def run(args: argparse.Namespace) -> dict[str, Any]:
    cfg = NetConfig(
        n_in=args.n_in, n_actions=args.n_actions, width=args.width, n_blocks=args.blocks
    )
    weights = random_weights(cfg)
    net = Net(cfg, weights)
    rows = [bench_numpy(net, b, args.calls, args.warmup) for b in (1, 64)]
    rows += bench_variants(cfg, weights, args.calls, args.warmup) if args.variants else []
    t_rows, skipped = torch_rows(cfg, weights, args.calls, args.warmup)
    return {
        "config": asdict(cfg),
        "params": param_count(cfg),
        "flops_per_state": flops(cfg),
        "calls": args.calls,
        "warmup": args.warmup,
        "rows": rows + t_rows,
        "skipped": skipped,
    }


def parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    d = NetConfig()
    p = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    p.add_argument("--width", type=int, default=d.width)
    p.add_argument("--blocks", type=int, default=d.n_blocks)
    p.add_argument("--n-in", type=int, default=d.n_in)
    p.add_argument("--n-actions", type=int, default=d.n_actions)
    p.add_argument("--calls", type=int, default=MIN_CALLS)
    p.add_argument("--warmup", type=int, default=MIN_WARMUP)
    p.add_argument("--json", type=Path, default=None, help="also write the result as JSON")
    p.add_argument("--variants", action="store_true", help="also time fp16/int8 weights")
    args = p.parse_args(argv)
    if args.calls < MIN_CALLS or args.warmup < MIN_WARMUP:
        p.error(f"need --calls >= {MIN_CALLS} and --warmup >= {MIN_WARMUP}")
    return args


def main(argv: Sequence[str] | None = None) -> int:
    args = parse_args(argv)
    result = run(args)
    c = result["config"]
    print(
        f"net: F={c['n_in']} A={c['n_actions']} width={c['width']} blocks={c['n_blocks']} "
        f"act={c['act']}  params={result['params']:,}  flops/state={result['flops_per_state']:,}"
    )
    print(format_table(result["rows"]))
    for r in result["rows"]:
        if "max_dlogit" in r:
            print(
                f"  {r['name']} B={r['batch']}: max|dlogit|={r['max_dlogit']:.2e} "
                f"(logit std {r['logit_std']:.2f}) max|dvalue|={r['max_dvalue']:.2e} "
                f"top1={r['top1_agree']:.3f}"
            )
    for reason in result["skipped"]:
        print(f"skipped: {reason}")
    if args.json is not None:
        args.json.write_text(json.dumps(result, indent=2) + "\n")
    return 0


if __name__ == "__main__":
    sys.exit(main())
