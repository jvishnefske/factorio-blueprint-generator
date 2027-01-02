"""Training arrays from traces, for the heads whose label family passed the signal test.

Numpy only (the torch side, az/traces/train.py, reads the file this writes). The net's input is
the 172-float macro vector (extractor ``az172-v1``), so only (family, az172) pairs that passed
can feed a head; a family that passed on the wide extractor only is reported, not trained.

Heads (names are the npz's ``aux.<name>`` and the metrics' keys):

* ``value``   <- L2_to_end:   v = -min(seconds to the end / T_SCALE, 1), minus nothing else;
                 an episode that did not complete gets the macro-world's truncation penalty.
* ``policy``  <- L1_macro:    the macro action id, with the legality mask the macro vector carries.
* ``aux:<family>`` for every other passing family: a class or regression head on the trunk.
"""

from __future__ import annotations

import json
import math
from pathlib import Path

import numpy as np

from az import macro
from az.traces import features as F
from az.traces import labels as L

EXTRACTOR = "az172-v1"
VALUE_FAMILY = "L2_to_end"
POLICY_FAMILY = "L1_macro"


def value_target(log1p_seconds: np.ndarray, complete: bool, time_scale: float = 1.0) -> np.ndarray:
    """The value-head target from the L2_to_end label (log1p seconds). `time_scale` converts
    the seconds of a trace whose clock is not the pristine LAN bot's (a GUI run: header
    ``value_time_scale``, az/traces/pretrain.py) before they are normalised."""
    seconds = np.expm1(np.asarray(log1p_seconds, dtype=np.float64)) * time_scale
    v = -np.minimum(seconds / macro.T_SCALE, 1.0)
    if not complete:
        v = v - macro.TRUNCATION_PENALTY
    return np.clip(v, -1.0, 0.0).astype(np.float32)


def head_spec(ls: L.LabelSet) -> dict:
    return {
        "kind": ls.kind,
        "family": ls.family,
        "version": ls.version,
        "classes": list(ls.classes),
        "dim": 1 if ls.kind == "class" else int(ls.y.shape[1]),
        "targets": list(ls.target_names),
    }


def _rows(traces, family: str, extractor: F.Extractor):
    """(x, y, mask, label sets, traces used) over `traces` for one family; empty ones skipped."""
    xs, ys, ms, sets, used = [], [], [], [], []
    for t in traces:
        ls = L.compute(family, t)
        if not len(ls.rows):
            continue
        feats = extractor.extract(t)
        xs.append(feats[ls.rows][:, : macro.N_FEATURES])  # the net reads the 172, not the flags
        ys.append(ls.y)
        ms.append(ls.mask)
        sets.append(ls)
        used.append(t)
    return xs, ys, ms, sets, used


def _build_split(
    traces, family: str, name: str, ext, spec: dict | None
) -> tuple[dict | None, dict[str, np.ndarray]]:
    xs, ys, ms, sets, used = _rows(traces, family, ext)
    if not xs:
        return spec, {}
    spec = spec or head_spec(sets[0])
    x = np.concatenate(xs).astype(np.float32)
    y = np.concatenate(ys)
    m = np.concatenate(ms)
    if name == "value":
        parts = [
            value_target(
                ls.y[:, 0], L.is_success(t), float(t.header.get("value_time_scale") or 1.0)
            )
            for ls, t in zip(sets, used, strict=True)
        ]
        y = np.concatenate(parts)
        m = np.ones(len(y), dtype=bool)
    elif name != "policy" and spec["kind"] == "regress":
        y = y.astype(np.float32)
    seed_arr = np.concatenate([np.full(len(ls.rows), ls.seed, dtype=np.int64) for ls in sets])
    return spec, {"x": x, "y": y, "mask": m, "seed": seed_arr}


def _finalize_head_spec(name: str, spec: dict) -> dict:
    if name == "value":
        return {**spec, "kind": "value", "dim": 1}
    if name == "policy":
        return {**spec, "kind": "policy", "dim": macro.N_ACTIONS}
    return spec


def build(train_traces, heldout_traces, passing: list[tuple[str, str]], extractors=None) -> dict:
    """The dataset for one epoch: {'meta': {...}, arrays...} (see ``save``). `passing` is the
    signal test's list of (family, extractor); only az172 pairs make heads."""
    ext = (extractors or F.EXTRACTORS)[EXTRACTOR]
    families = sorted({fam for fam, name in passing if name == EXTRACTOR})
    arrays: dict[str, np.ndarray] = {}
    heads: dict[str, dict] = {}
    splits = (("train", train_traces), ("heldout", heldout_traces))
    for family in families:
        name = {VALUE_FAMILY: "value", POLICY_FAMILY: "policy"}.get(family, f"aux:{family}")
        spec = None
        for split, traces in splits:
            spec, split_arrays = _build_split(traces, family, name, ext, spec)
            for suffix, arr in split_arrays.items():
                arrays[f"{split}.{name}.{suffix}"] = arr
        if spec is not None:
            heads[name] = _finalize_head_spec(name, spec)
    meta = {
        "extractor": EXTRACTOR,
        "n_in": macro.N_FEATURES,
        "n_actions": macro.N_ACTIONS,
        "heads": heads,
        "train_seeds": sorted({int(t.seed) for t in train_traces}),
        "heldout_seeds": sorted({int(t.seed) for t in heldout_traces}),
        "train_traces": sorted(t.id for t in train_traces),
        "heldout_traces": sorted(t.id for t in heldout_traces),
    }
    return {"meta": meta, "arrays": arrays}


def save(ds: dict, path: Path | str) -> Path:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(path, meta=np.array(json.dumps(ds["meta"], sort_keys=True)), **ds["arrays"])
    return path


def load(path: Path | str) -> dict:
    with np.load(path, allow_pickle=False) as z:
        meta = json.loads(str(z["meta"]))
        arrays = {k: z[k] for k in z.files if k != "meta"}
    return {"meta": meta, "arrays": arrays}


def n_rows(ds: dict, split: str, head: str) -> int:
    a = ds["arrays"].get(f"{split}.{head}.x")
    return 0 if a is None else len(a)


def standardiser(y: np.ndarray, mask: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Per-target mean and std over the observed entries (std floored)."""
    mu = np.zeros(y.shape[1])
    sd = np.ones(y.shape[1])
    for j in range(y.shape[1]):
        col = y[mask[:, j], j]
        if len(col):
            mu[j] = col.mean()
            sd[j] = max(float(col.std()), 1e-3)
    return mu.astype(np.float32), sd.astype(np.float32)


def finite(x: float) -> float | None:
    return float(x) if math.isfinite(x) else None
