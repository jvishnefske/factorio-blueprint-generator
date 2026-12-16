"""T5: check a trained net against what the live bot really did on HELD-OUT traces.

Nothing here claims the net plays better. Two questions, answered from recorded games:

1. Agreement. For every macro action of a held-out macro-plan trace, rank the legal actions by
   the policy head's probability and see where the action the bot really took lands (top-1,
   top-3, mean rank, mean log-probability) against two baselines: uniform over the legal
   actions and the action frequencies of the training traces. For compiler traces the
   candidates are the primitive kinds, scored with the auxiliary ``L1_action`` head when the net
   has one (it only has one if that family passed the signal test).
2. Outcome-to-go. The value head's reading (``-v * T_SCALE`` game seconds, clipped to
   [0, T_SCALE]) against the true remaining game time at every snapshot: rank correlation per
   trace, mean absolute error in game seconds, against the constant mean and against a
   step-index-only line.

Numpy only: the trunk is re-implemented from the npz (live/azinfer.py's formula) so the
auxiliary heads can be read too; a test pins it to ``live.azinfer.Net``.
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from az import macro
from az.traces import features as F
from az.traces import labels as L


@dataclass
class Weights:
    cfg: dict
    arrays: dict[str, np.ndarray]
    meta: dict

    @classmethod
    def load(cls, path: Path | str) -> Weights:
        with np.load(path, allow_pickle=False) as z:
            cfg = json.loads(str(z["config"]))
            arrays = {k: z[k] for k in z.files if k not in ("config", "trace_meta")}
            meta = json.loads(str(z["trace_meta"])) if "trace_meta" in z.files else {}
        return cls(cfg, arrays, meta)

    def trunk(self, x: np.ndarray) -> np.ndarray:
        a = self.arrays
        act = (
            (lambda v: np.maximum(v, 0))
            if self.cfg["act"] == "relu"
            else (lambda v: v / (1 + np.exp(-v)))
        )
        h = x @ a["in.w"] + a["in.b"]
        for i in range(self.cfg["n_blocks"]):
            h = h + act(act(h) @ a[f"b{i}.w1"] + a[f"b{i}.b1"]) @ a[f"b{i}.w2"] + a[f"b{i}.b2"]
        return h

    def policy_logits(self, x: np.ndarray, mask: np.ndarray) -> np.ndarray:
        z = self.trunk(x) @ self.arrays["pol.w"] + self.arrays["pol.b"]
        return np.where(mask, z, -1e9)

    def value(self, x: np.ndarray) -> np.ndarray:
        return np.tanh(self.trunk(x) @ self.arrays["val.w"] + self.arrays["val.b"])[..., 0]

    def aux(self, name: str, x: np.ndarray) -> np.ndarray | None:
        key = name.replace(":", "__").replace(".", "_")
        w = self.arrays.get(f"aux.{key}.w")
        if w is None:
            return None
        return self.trunk(x) @ w + self.arrays[f"aux.{key}.b"]


def spearman(a: np.ndarray, b: np.ndarray) -> float:
    """Rank correlation (average ranks for ties); nan when either side is constant."""
    if len(a) < 3:
        return float("nan")

    def ranks(v):
        order = np.argsort(v, kind="stable")
        r = np.empty(len(v))
        r[order] = np.arange(len(v), dtype=float)
        for u in np.unique(v):  # average the ranks of ties
            sel = v == u
            if sel.sum() > 1:
                r[sel] = r[sel].mean()
        return r

    ra, rb = ranks(np.asarray(a, float)), ranks(np.asarray(b, float))
    if ra.std() == 0 or rb.std() == 0:
        return float("nan")
    return float(np.corrcoef(ra, rb)[0, 1])


def action_prior(train_traces) -> np.ndarray:
    """Smoothed frequency of every macro action in the training macro traces."""
    counts = np.ones(macro.N_ACTIONS)
    for t in train_traces:
        if t.macro is not None:
            for a in t.macro["action"]:
                counts[int(a)] += 1
    return counts / counts.sum()


def agreement(w: Weights, held_traces, prior: np.ndarray) -> dict:
    """Rank of the bot's real macro action under the policy head, per held-out macro trace."""
    ranks, logp, logp_uni, logp_prior, n_legal = [], [], [], [], []
    for t in held_traces:
        m = t.macro
        if m is None:
            continue
        x = m["features"].astype(np.float32)
        mask = m["mask"]
        logits = w.policy_logits(x, mask)
        for j in range(len(x)):
            if not mask[j, m["action"][j]]:
                continue  # the bot played something the recorded mask called illegal
            z = logits[j] - logits[j].max()
            p = np.where(mask[j], np.exp(z), 0.0)
            p = p / p.sum()
            a = int(m["action"][j])
            ranks.append(1 + int((p > p[a]).sum()))
            logp.append(float(np.log(max(p[a], 1e-12))))
            n_legal.append(int(mask[j].sum()))
            logp_uni.append(float(-np.log(mask[j].sum())))
            q = np.where(mask[j], prior, 0.0)
            logp_prior.append(float(np.log(q[a] / q.sum())))
    if not ranks:
        return {"n": 0}
    r = np.array(ranks)
    return {
        "n": len(r),
        "top1": float((r == 1).mean()),
        "top3": float((r <= 3).mean()),
        "mean_rank": float(r.mean()),
        "mean_legal": float(np.mean(n_legal)),
        "mean_logp_net": float(np.mean(logp)),
        "mean_logp_uniform": float(np.mean(logp_uni)),
        "mean_logp_train_prior": float(np.mean(logp_prior)),
    }


def primitive_agreement(w: Weights, held_traces, extractor: F.Extractor) -> dict:
    """Rank of the primitive kind the compiler plan really ran, by the L1_action head."""
    ranks = []
    for t in held_traces:
        if t.plan_kind != "compiler":
            continue
        ls = L.compute("L1_action", t)
        if not len(ls.rows):
            continue
        x = extractor.extract(t)[ls.rows][:, : macro.N_FEATURES]
        out = w.aux("aux:L1_action", x)
        if out is None:
            return {"available": False, "why": "the net has no L1_action head (it did not pass)"}
        for row, y in zip(out, ls.y, strict=True):
            ranks.append(1 + int((row > row[int(y)]).sum()))
    if not ranks:
        return {"available": False, "why": "no compiler trace with labelled rows"}
    r = np.array(ranks)
    return {
        "available": True,
        "n": len(r),
        "top1": float((r == 1).mean()),
        "top3": float((r <= 3).mean()),
        "mean_rank": float(r.mean()),
    }


def outcome_to_go(w: Weights, held_traces, extractor: F.Extractor) -> dict:
    """The value head as a time-to-go estimate against the true remaining game seconds."""
    per_trace, err_net, err_const, err_step = [], [], [], []
    train_mean = None
    rows = []
    for t in held_traces:
        ls = L.compute("L2_to_end", t)
        if not len(ls.rows):
            continue
        x = extractor.extract(t)[ls.rows][:, : macro.N_FEATURES]
        true_s = np.expm1(ls.y[:, 0])
        est_s = np.clip(-w.value(x), 0.0, 1.0) * macro.T_SCALE
        rows.append((t, true_s, est_s, ls.progress))
    if not rows:
        return {"n_traces": 0}
    all_true = np.concatenate([r[1] for r in rows])
    all_prog = np.concatenate([r[3] for r in rows])
    train_mean = float(all_true.mean())
    slope, icpt = np.polyfit(all_prog, all_true, 1)  # step-index-only line (fit on the held-out
    for t, true_s, est_s, prog in rows:  # rows themselves: a baseline favoured, not hurt)
        per_trace.append(
            {
                "trace": t.id,
                "seed": t.seed,
                "kind": t.plan_kind,
                "n": len(true_s),
                "spearman": spearman(est_s, -true_s) * -1,
                "mae_s": float(np.abs(est_s - true_s).mean()),
            }
        )
        err_net.append(np.abs(est_s - true_s))
        err_const.append(np.abs(train_mean - true_s))
        err_step.append(np.abs(icpt + slope * prog - true_s))
    corr = [p["spearman"] for p in per_trace if np.isfinite(p["spearman"])]
    return {
        "n_traces": len(rows),
        "n_rows": int(len(all_true)),
        "mae_net_s": float(np.concatenate(err_net).mean()),
        "mae_constant_s": float(np.concatenate(err_const).mean()),
        "mae_step_index_s": float(np.concatenate(err_step).mean()),
        "mean_spearman": float(np.mean(corr)) if corr else float("nan"),
        "per_trace": per_trace,
    }


def check(npz: Path | str, train_traces, held_traces) -> dict:
    w = Weights.load(npz)
    ext = F.EXTRACTORS["az172-v1"]
    return {
        "net": Path(npz).name,
        "epoch": w.meta.get("epoch"),
        "map_seed_of_epoch": w.meta.get("seed"),
        "heldout_seeds": sorted({t.seed for t in held_traces}),
        "families_trained": w.meta.get("families"),
        "macro_agreement": agreement(w, held_traces, action_prior(train_traces)),
        "primitive_agreement": primitive_agreement(w, held_traces, ext),
        "outcome_to_go": outcome_to_go(w, held_traces, ext),
    }
