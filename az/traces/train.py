"""Train the AlphaZero network on trace datasets (torch; ROCm on the Vega if usable, else CPU).

OFFLINE ONLY: the bot's runtime path (live/azinfer.py) never imports this. The trunk, the
policy head and the value head are az/model.AZNet's, so the exported npz stays loadable by
``live.azinfer.Net.from_npz``; the heads of the other label families that passed the signal
test are auxiliary (``aux.<name>.w/b`` in the npz, ignored by the runtime net).

    python -m az.traces.train --dataset ds.npz --out DIR --name epoch-03 [--init prev.npz]

Each head trains on its own rows (a policy row comes from a macro-plan trace, a value row from
any trace). Adam with weight decay, global gradient clipping, warm-up + cosine schedule, warm
start from the previous epoch's weights, every hyperparameter written to the metrics file.
"""

from __future__ import annotations

import argparse
import copy
import json
import math
import time
from dataclasses import asdict, dataclass
from pathlib import Path

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from az import macro
from az.model import AZNet, NetConfig, load_npz_into
from az.traces import dataset as ds_mod
from az.traces import format as fmt
from factorio_bot.safepath import SCRATCH_ROOT, confined


@dataclass(frozen=True)
class Settings:
    steps: int = 400
    batch: int = 256
    lr: float = 3e-4
    weight_decay: float = 1e-4
    clip: float = 1.0
    warmup: int = 20
    aux_weight: float = 0.5
    value_preserve_weight: float = 5.0
    seed: int = 0
    width: int = 256
    blocks: int = 3


def lr_at(step: int, steps: int, lr: float, warmup: int) -> float:
    if step < warmup:
        return lr * (step + 1) / warmup
    t = (step - warmup) / max(1, steps - warmup)
    return lr * (0.1 + 0.9 * 0.5 * (1 + math.cos(math.pi * t)))


def pick_device(want: str = "auto") -> torch.device:
    if want == "cpu" or (want == "auto" and not torch.cuda.is_available()):
        return torch.device("cpu")
    return torch.device("cuda")


class TraceNet(AZNet):
    """AZNet plus one auxiliary head per extra label family."""

    def __init__(self, cfg: NetConfig, aux: dict[str, int]):
        super().__init__(cfg)
        self.aux = nn.ModuleDict({_key(n): nn.Linear(cfg.width, d) for n, d in aux.items()})
        self.aux_names = dict(aux)

    def trunk(self, x: torch.Tensor) -> torch.Tensor:
        h = self.inp(x)
        for block in self.blocks:
            h = block(h)
        return h

    def aux_out(self, name: str, h: torch.Tensor) -> torch.Tensor:
        return self.aux[_key(name)](h)


def _key(name: str) -> str:
    return name.replace(":", "__").replace(".", "_")


def aux_dims(meta: dict) -> dict[str, int]:
    out = {}
    for name, spec in meta["heads"].items():
        if name in ("value", "policy"):
            continue
        out[name] = len(spec["classes"]) if spec["kind"] == "class" else int(spec["dim"])
    return out


# -- losses ---------------------------------------------------------------------------------


class HeadData:
    """One head's rows as tensors, with its standardiser for regression targets."""

    def __init__(self, ds: dict, name: str, spec: dict, split: str, device, stats=None):
        a = ds["arrays"]
        self.name, self.spec = name, spec
        self.x = torch.as_tensor(a[f"{split}.{name}.x"], device=device)
        y = a[f"{split}.{name}.y"]
        m = a[f"{split}.{name}.mask"]
        self.kind = spec["kind"]
        self.stats = stats
        if self.kind == "regress":
            if self.stats is None:
                self.stats = ds_mod.standardiser(y.astype(np.float64), m)
            mu, sd = self.stats
            y = (y - mu) / sd
        self.y = torch.as_tensor(y, device=device)
        self.mask = torch.as_tensor(m, device=device)
        self.n = len(self.x)


def head_loss(
    model: TraceNet, hd: HeadData, idx: torch.Tensor
) -> tuple[torch.Tensor, float | None]:
    """(loss, accuracy-or-None) of one head on the rows `idx`."""
    x = hd.x[idx]
    h = model.trunk(x)
    if hd.name == "value":
        v = torch.tanh(model.val(h)).squeeze(-1)
        return F.mse_loss(v, hd.y[idx]), None
    if hd.name == "policy":
        mask = x[:, -model.cfg.n_actions :] > 0.5
        logits = model.pol(h).masked_fill(~mask, -1e9)
        y = hd.y[idx]
        return F.cross_entropy(logits, y), float((logits.argmax(-1) == y).float().mean())
    out = model.aux_out(hd.name, h)
    if hd.kind == "class":
        y = hd.y[idx]
        return F.cross_entropy(out, y), float((out.argmax(-1) == y).float().mean())
    m = hd.mask[idx].float()
    err = ((out - hd.y[idx]) ** 2) * m
    return err.sum() / m.sum().clamp(min=1.0), None


@torch.no_grad()
def evaluate(model: TraceNet, heads: list[HeadData]) -> dict:
    model.eval()
    out = {}
    for hd in heads:
        if hd.n == 0:
            continue
        idx = torch.arange(hd.n, device=hd.x.device)
        loss, acc = head_loss(model, hd, idx)
        out[hd.name] = {"loss": float(loss), "acc": acc, "n": hd.n}
    return out


@torch.no_grad()
def null_losses(train: HeadData, test: HeadData) -> float:
    """Loss of the constant predictor (train mean / train class prior) on the test rows."""
    if test.n == 0 or train.n == 0:
        return math.nan
    if train.name == "value":
        return float(((test.y - train.y.mean()) ** 2).mean())
    if train.kind == "class" or train.name == "policy":
        k = int(max(train.y.max(), test.y.max())) + 1
        counts = torch.bincount(train.y, minlength=k).float() + 1.0
        logp = torch.log(counts / counts.sum())
        return float(-logp[test.y].mean())
    mean = (train.y * train.mask).sum(0) / train.mask.sum(0).clamp(min=1.0)
    m = test.mask.float()
    return float((((test.y - mean) ** 2) * m).sum() / m.sum().clamp(min=1.0))


# -- the epoch ------------------------------------------------------------------------------------


def build_model(ds: dict, settings: Settings, init: Path | None, device) -> TraceNet:
    cfg = NetConfig(
        n_in=macro.N_FEATURES,
        n_actions=macro.N_ACTIONS,
        width=settings.width,
        n_blocks=settings.blocks,
    )
    torch.manual_seed(settings.seed)
    model = TraceNet(cfg, aux_dims(ds["meta"]))
    if init is not None and Path(init).exists():
        load_npz_into(model, init)
        with np.load(init, allow_pickle=False) as z:
            for name in model.aux_names:
                w, b = f"aux.{_key(name)}.w", f"aux.{_key(name)}.b"
                if w in z.files and z[w].shape == (cfg.width, model.aux_names[name]):
                    layer = model.aux[_key(name)]
                    with torch.no_grad():
                        layer.weight.copy_(torch.from_numpy(z[w].T.copy()))
                        layer.bias.copy_(torch.from_numpy(z[b].copy()))
    return model.to(device)


def _init_has_value(init: Path | None) -> bool:
    """True when `init` carries a value head trained (or preserved) in an earlier epoch."""
    if init is None or not Path(init).exists():
        return False
    with np.load(init, allow_pickle=False) as z:
        if "trace_meta" not in z.files:
            return False
        meta = json.loads(str(z["trace_meta"]))
    return "value" in meta.get("heads", {}) or "value" in meta.get("preserved_heads", [])


def _value_preserve_loss(
    model: TraceNet, teacher: TraceNet, x_batches: list[torch.Tensor]
) -> torch.Tensor:
    """Distil the warm-start value predictions on the active heads' states so shared-trunk
    updates do not erode a previously trained value head when L2_to_end drops out."""
    xb = torch.cat(x_batches, dim=0)
    with torch.no_grad():
        v_ref = torch.tanh(teacher.val(teacher.trunk(xb))).squeeze(-1)
    v_cur = torch.tanh(model.val(model.trunk(xb))).squeeze(-1)
    return F.mse_loss(v_cur, v_ref)


def _load_heads(ds: dict, dev) -> tuple[list[HeadData], list[HeadData]]:
    train_heads, test_heads = [], []
    for name, spec in ds["meta"]["heads"].items():
        if not ds_mod.n_rows(ds, "train", name):
            continue
        tr = HeadData(ds, name, spec, "train", dev)
        train_heads.append(tr)
        if ds_mod.n_rows(ds, "heldout", name):
            test_heads.append(HeadData(ds, name, spec, "heldout", dev, tr.stats))
    return train_heads, test_heads


def _train_step(
    model: TraceNet,
    train_heads: list[HeadData],
    settings: Settings,
    dev,
    gen,
    opt,
    step: int,
    last: dict[str, float],
    teacher: TraceNet | None = None,
) -> float:
    lr = lr_at(step, settings.steps, settings.lr, settings.warmup)
    for g in opt.param_groups:
        g["lr"] = lr
    loss = torch.zeros((), device=dev)
    x_batches: list[torch.Tensor] = []
    for hd in train_heads:
        idx = torch.randint(hd.n, (min(settings.batch, hd.n),), generator=gen).to(dev)
        hl, _ = head_loss(model, hd, idx)
        weight = 1.0 if hd.name in ("value", "policy") else settings.aux_weight
        loss = loss + weight * hl
        last[hd.name] = float(hl.detach())
        if teacher is not None:
            x_batches.append(hd.x[idx])
    if teacher is not None:
        pv = _value_preserve_loss(model, teacher, x_batches)
        loss = loss + settings.value_preserve_weight * pv
        last["value_preserve"] = float(pv.detach())
    opt.zero_grad(set_to_none=True)
    loss.backward()
    torch.nn.utils.clip_grad_norm_(model.parameters(), settings.clip)
    opt.step()
    return lr


def _summarize_heads(
    train_heads: list[HeadData],
    test_heads: list[HeadData],
    train_eval: dict,
    before: dict,
    after: dict,
) -> dict:
    tests = {h.name: h for h in test_heads}
    out = {}
    for tr in train_heads:
        name = tr.name
        entry = {
            "n_train": tr.n,
            "train_loss": train_eval[name]["loss"],
            "n_heldout": 0,
            "family": tr.spec["family"],
            "kind": tr.kind,
        }
        if name in tests:
            entry.update(
                n_heldout=tests[name].n,
                heldout_loss=after[name]["loss"],
                heldout_acc=after[name]["acc"],
                prev_heldout_loss=before[name]["loss"],
                prev_heldout_acc=before[name]["acc"],
                const_heldout_loss=null_losses(tr, tests[name]),
            )
            entry["improved_vs_prev"] = entry["heldout_loss"] < entry["prev_heldout_loss"]
            entry["beats_const"] = entry["heldout_loss"] < entry["const_heldout_loss"]
        out[name] = entry
    return out


def train_epoch(
    ds: dict, settings: Settings, init: Path | None = None, device: str = "auto", log=print
) -> tuple[TraceNet, dict]:
    """Train on the dataset's train rows; returns the model and the metrics (held-out
    evaluation of the new net, of the warm-start net, and of the constant predictor)."""
    dev = pick_device(device)
    model = build_model(ds, settings, init, dev)
    train_heads, test_heads = _load_heads(ds, dev)
    preserve_value = (
        not any(h.name == "value" for h in train_heads)
        and settings.value_preserve_weight > 0.0
        and _init_has_value(init)
    )
    metrics: dict = {
        "settings": asdict(settings),
        "device": str(dev),
        "heads": {},
        "warm_start": bool(init),
        "value_preserved": preserve_value,
    }
    if not train_heads:
        raise ValueError("the dataset has no trainable head")
    teacher = copy.deepcopy(model).eval() if preserve_value else None
    before = evaluate(model, test_heads)  # the warm-start (or fresh) net on held-out rows
    gen = torch.Generator(device="cpu").manual_seed(settings.seed)
    opt = torch.optim.Adam(model.parameters(), lr=settings.lr, weight_decay=settings.weight_decay)
    model.train()
    t0 = time.time()
    last: dict[str, float] = {}
    for step in range(settings.steps):
        lr = _train_step(model, train_heads, settings, dev, gen, opt, step, last, teacher)
        if step % 100 == 0 or step == settings.steps - 1:
            log(
                f"[train] step {step} lr {lr:.2e} "
                + " ".join(f"{k} {v:.4f}" for k, v in last.items())
            )
    metrics["train_seconds"] = round(time.time() - t0, 2)
    if teacher is not None:
        model.eval()
        with torch.no_grad():
            metrics["value_preserve_mse"] = float(
                _value_preserve_loss(model, teacher, [h.x for h in train_heads])
            )
    after = evaluate(model, test_heads)
    train_eval = evaluate(model, train_heads)
    metrics["heads"] = _summarize_heads(train_heads, test_heads, train_eval, before, after)
    metrics["stats"] = {
        h.name: [h.stats[0].tolist(), h.stats[1].tolist()] for h in train_heads if h.stats
    }
    return model, metrics


def export(model: TraceNet, path: Path, meta: dict, stats: dict) -> None:
    """The runtime npz (loadable by live.azinfer.Net.from_npz) plus the auxiliary heads, each
    head's standardiser and a JSON ``trace_meta`` describing the epoch."""
    arrays = {
        k: np.ascontiguousarray(v, dtype=np.float32) for k, v in model.numpy_weights().items()
    }
    for name in model.aux_names:
        layer = model.aux[_key(name)]
        arrays[f"aux.{_key(name)}.w"] = layer.weight.detach().cpu().numpy().T.copy()
        arrays[f"aux.{_key(name)}.b"] = layer.bias.detach().cpu().numpy().copy()
        if name in stats:
            arrays[f"aux.{_key(name)}.mu"] = np.asarray(stats[name][0], dtype=np.float32)
            arrays[f"aux.{_key(name)}.sd"] = np.asarray(stats[name][1], dtype=np.float32)
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    with open(path, "wb") as fh:
        np.savez(
            fh,
            config=np.array(model.cfg.to_json()),
            trace_meta=np.array(json.dumps(meta, sort_keys=True)),
            **arrays,
        )


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=(__doc__ or "").splitlines()[0])
    ap.add_argument("--dataset", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--name", required=True)
    ap.add_argument("--init", type=Path)
    ap.add_argument("--device", default="auto", choices=("auto", "cpu", "cuda"))
    ap.add_argument("--steps", type=int, default=Settings.steps)
    ap.add_argument("--lr", type=float, default=Settings.lr)
    ap.add_argument("--value-preserve-weight", type=float, default=Settings.value_preserve_weight)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--epoch", type=int)
    ap.add_argument("--data-seed", type=int, help="the epoch's map seed, recorded in the metadata")
    args = ap.parse_args(argv)
    ds = ds_mod.load(confined(args.dataset, SCRATCH_ROOT))
    out = confined(args.out, SCRATCH_ROOT)
    name = fmt.plain_name(args.name)
    out.mkdir(parents=True, exist_ok=True)
    settings = Settings(
        steps=args.steps,
        lr=args.lr,
        value_preserve_weight=args.value_preserve_weight,
        seed=args.seed,
    )
    init = confined(args.init, SCRATCH_ROOT) if args.init else None
    model, metrics = train_epoch(ds, settings, init, args.device)
    preserved_heads = ["value"] if metrics.get("value_preserved") else []
    meta = {
        "epoch": args.epoch,
        "seed": args.data_seed,
        "families": sorted(h["family"] for h in ds["meta"]["heads"].values()),
        "heads": ds["meta"]["heads"],
        "preserved_heads": preserved_heads,
        "train_seeds": ds["meta"]["train_seeds"],
        "heldout_seeds": ds["meta"]["heldout_seeds"],
        "corpus_ids": ds["meta"]["train_traces"],
        "heldout_ids": ds["meta"]["heldout_traces"],
        "metrics": metrics["heads"],
        "settings": metrics["settings"],
    }
    stats = metrics.pop("stats")
    export(model, out / f"{name}.npz", meta, dict(stats))
    torch.save({"model": model.state_dict(), "meta": meta}, out / f"{name}.pt")
    (out / f"{name}.metrics.json").write_text(
        json.dumps(
            {
                **metrics,
                "meta": {k: meta[k] for k in ("epoch", "seed", "families", "preserved_heads")},
            },
            indent=1,
        )
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
