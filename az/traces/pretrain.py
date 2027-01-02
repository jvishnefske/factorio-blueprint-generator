"""Pretraining data from live GUI traces: the M1-M3 part of each, as the net can read it.

The AZ net's world ends at the macro goal (``automation`` and ``electric-mining-drill``
researched: milestone M3), its clock is the pristine LAN bot's, and its policy head speaks macro
actions. A live GUI trace (az/traces/gui.py, az/traces/backfill.py) is a compiler mission that
may run on to M5, at a game speed of its own, in primitive steps. This module makes the three
adjustments, each recorded in the dataset's ``meta.pretrain``:

* :func:`through_view` cuts a trace at the last step of a milestone (M3), so "time to the end"
  is time to the goal the value head knows, and a trace that never got there is an incomplete
  episode (the macro-world's truncation penalty, as for a failed LAN episode);
* :func:`time_scales` converts a GUI trace's game seconds to the LAN bot's: the median M1-M3
  duration of the complete LAN compiler traces divided by the GUI trace's own. A calibration,
  not a measurement: it makes a whole GUI episode as long as a LAN one and says nothing about
  where inside the episode the GUI bot loses its time;
* the policy head is cloned from :mod:`az.traces.macromap` labels (the primitive steps that are
  a macro action on their own), with the mapping's own action set as the mask.

Nothing trains without the signal test (az/traces/signal.py): :func:`build` takes the pairs that
passed, exactly as the epoch loop does.

    python -m az.traces.pretrain signal  --gui DIR... --lan CORPUS... --out S.json
    python -m az.traces.pretrain dataset --gui DIR... --lan CORPUS... --signal S.json --out DS.npz

``--gui-only`` trains on the GUI views alone (the LAN corpus then only gives the held-out
traces and the clock reference): the pretraining stage proper.
"""

from __future__ import annotations

import argparse
import json
import statistics
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

from az import macro
from az.traces import dataset as ds_mod
from az.traces import features as F
from az.traces import format as fmt
from az.traces import labels as L
from az.traces import macromap, signal
from factorio_bot.safepath import SCRATCH_ROOT, confined

#: The project's cache tree (runs and traces live under it by default).
CACHE_ROOT = Path.home() / ".cache" / "factorio-bot"

GOAL_MILESTONE = "M3"


@dataclass
class TraceView:
    """A trace cut at a milestone: what labels.py, features.py and signal.py read of a Trace."""

    dir: Path
    header: dict
    steps: list[dict]
    snapshots: list[dict]
    final: dict
    closed: bool
    macro: None = None
    _cache: dict = field(default_factory=dict, repr=False)

    @property
    def id(self) -> str:
        return str(self.header["trace_id"])

    @property
    def seed(self) -> int:
        return int(self.header["seed"])

    @property
    def plan_kind(self) -> str:
        return str(self.header["plan"].get("kind"))

    @property
    def milestones(self) -> dict[str, int]:
        return {k: int(v) for k, v in (self.final.get("milestone_ticks") or {}).items()}


def is_gui(trace) -> bool:
    return trace.header.get("backend") == "gui"


def through_view(trace, milestone: str = GOAL_MILESTONE) -> TraceView | None:
    """`trace` up to the last step tagged `milestone` or an earlier one (None: no such step).

    Milestone tags are ``M1``, ``M2``, ...; a step with no tag belongs to the part before it.
    The view is complete when the run's report reached `milestone`."""
    limit = int(milestone[1:])

    def inside(st: dict) -> bool:
        tag = str(st.get("milestone") or "")
        return not tag or (tag[0] == "M" and tag[1:].isdigit() and int(tag[1:]) <= limit)

    n = 0
    for pos, st in enumerate(trace.steps):
        if not inside(st):
            break
        n = pos + 1
    if n == 0:
        return None
    steps = trace.steps[:n]
    ticks = {
        k: v
        for k, v in trace.milestones.items()
        if k[0] == "M" and k[1:].isdigit() and int(k[1:]) <= limit
    }
    reached = milestone in ticks
    header = {
        **trace.header,
        "plan": {**trace.header["plan"], "through": milestone, "n_steps": n},
        "view": {"through": milestone, "of": trace.id, "steps": n},
    }
    final = {
        "complete": reached,
        "outcome": "complete" if reached else "incomplete",
        "milestone_ticks": ticks,
    }
    return TraceView(
        Path(trace.dir) / f"@{milestone}", header, steps, trace.snapshots, final, trace.closed
    )


def duration_s(trace) -> float | None:
    """Game seconds from the first recorded step to the last (None without both ticks)."""
    steps = trace.steps
    if not steps:
        return None
    t0, t1 = L._num(steps[0].get("tick0")), L._num(steps[-1].get("tick1"))
    return None if t0 is None or t1 is None or t1 <= t0 else (t1 - t0) / 60.0


def reference_seconds(traces) -> float | None:
    """Median M1-M3 duration of the complete LAN compiler traces (None: there is none)."""
    times = [
        d
        for t in traces
        if not is_gui(t) and t.plan_kind == "compiler" and L.is_success(t)
        for d in [duration_s(t)]
        if d is not None
    ]
    return statistics.median(times) if times else None


def time_scales(views: list[TraceView], reference_s: float | None) -> dict[str, float]:
    """trace id -> value time scale, written into each view's header. A view that did not
    reach the goal, or with no reference to compare with, keeps 1.0."""
    out = {}
    for v in views:
        d = duration_s(v)
        scale = 1.0
        if reference_s is not None and d is not None and L.is_success(v):
            scale = round(reference_s / d, 4)
        v.header["value_time_scale"] = scale
        out[v.id] = scale
    return out


def gui_views(traces, milestone: str = GOAL_MILESTONE) -> tuple[list[TraceView], list[dict]]:
    """The views of the GUI traces that have an M1-M3 part, and why the others have none."""
    views, skipped = [], []
    for t in traces:
        v = through_view(t, milestone)
        if v is None:
            skipped.append({"trace": t.id, "why": f"no step before or in {milestone}"})
        else:
            views.append(v)
    return views, skipped


# -- the signal test and the dataset ------------------------------------------------------------


def families() -> list:
    """Every registered family plus the mapped-macro one."""
    return [*L.FAMILIES, macromap.FAMILY]


def signal_table(train, heldout, seed: int = 0, **kw) -> list[signal.Result]:
    """The repo's signal test over the registered families and ``L1_macro_mapped``."""
    return signal.signal_table(train, heldout, families(), seed=seed, **kw)


def _mapped_rows(traces, ext: F.Extractor) -> dict[str, np.ndarray]:
    xs, ys, seeds = [], [], []
    for t in traces:
        ls = L.compute(macromap.FAMILY, t)
        if not len(ls.rows):
            continue
        x = ext.extract(t)[ls.rows][:, : macro.N_FEATURES].copy()
        x[:, macro.N_STATE_FEATURES :] = macromap.MAPPABLE
        xs.append(x)
        ys.append(ls.y)
        seeds.append(np.full(len(ls.rows), ls.seed, dtype=np.int64))
    if not xs:
        return {}
    y = np.concatenate(ys)
    return {
        "x": np.concatenate(xs).astype(np.float32),
        "y": y,
        "mask": np.ones(y.shape, dtype=bool),
        "seed": np.concatenate(seeds),
    }


def _merge(arrays: dict, key: str, extra: dict[str, np.ndarray]) -> int:
    """Append `extra` rows to the head arrays under `key` (created when absent)."""
    if not extra:
        return 0
    for suffix, arr in extra.items():
        name = f"{key}.{suffix}"
        arrays[name] = np.concatenate([arrays[name], arr]) if name in arrays else arr
    return len(extra["y"])


def build(train, heldout, passing: list[tuple[str, str]], extractors=None) -> dict:
    """dataset.build, plus the mapped-macro rows on the policy head when that pair passed."""
    pairs = [tuple(p) for p in passing]
    registered = [p for p in pairs if p[0] != macromap.FAMILY_NAME]
    ds = ds_mod.build(train, heldout, registered, extractors)
    ext = (extractors or F.EXTRACTORS)[ds_mod.EXTRACTOR]
    mapped = {"train": 0, "heldout": 0}
    if (macromap.FAMILY_NAME, ds_mod.EXTRACTOR) in pairs:
        for split, traces in (("train", train), ("heldout", heldout)):
            mapped[split] = _merge(ds["arrays"], f"{split}.policy", _mapped_rows(traces, ext))
        if mapped["train"]:
            spec = ds_mod.head_spec(L.compute(macromap.FAMILY, train[0]))
            ds["meta"]["heads"].setdefault(
                "policy", {**spec, "kind": "policy", "dim": macro.N_ACTIONS}
            )
    ds["meta"]["pretrain"] = {
        "mapped_policy_rows": mapped,
        "value_time_scale": {
            t.id: t.header["value_time_scale"]
            for t in [*train, *heldout]
            if "value_time_scale" in t.header
        },
        "views": [t.header["view"] for t in [*train, *heldout] if "view" in t.header],
        "gui_traces": sorted(t.id for t in train if is_gui(t)),
        "macro_coverage": {t.id: macromap.coverage(t) for t in train if is_gui(t)},
    }
    return ds


# -- command line -------------------------------------------------------------------------------


def load(dirs: list[Path]) -> list[fmt.Trace]:
    """Every closed, valid trace directly under each of `dirs`."""
    out = []
    for root in dirs:
        for d in sorted(Path(root).iterdir()) if Path(root).is_dir() else []:
            if (d / fmt.FINAL).exists() and not fmt.validate(d):
                out.append(fmt.Trace.open(d))
    return out


def corpus(gui_dirs, lan_dirs, gui_only: bool = False) -> tuple[list, list, dict]:
    """(train traces, held-out traces, what was done to the GUI traces). Train = the LAN
    corpus' train traces (left out with `gui_only`) plus the GUI views; held-out = the LAN
    corpus' held-out traces. A GUI trace on a held-out seed is left out."""
    lan = load(lan_dirs)
    held = [t for t in lan if t.header.get("role") == "heldout"]
    lan_train = [t for t in lan if t.header.get("role") == "train"]
    held_seeds = {t.seed for t in held}
    views, skipped = gui_views(load(gui_dirs))
    kept = [v for v in views if v.seed not in held_seeds]
    skipped += [
        {"trace": v.id, "why": f"seed {v.seed} is held out"} for v in views if v.seed in held_seeds
    ]
    ref = reference_seconds(lan_train)
    scales = time_scales(kept, ref)
    info = {
        "reference_m3_seconds": ref,
        "gui_only": gui_only,
        "gui_views": [
            {"trace": v.id, "seed": v.seed, "steps": len(v.steps), "complete": L.is_success(v)}
            for v in kept
        ],
        "time_scales": scales,
        "skipped": skipped,
    }
    return ([] if gui_only else lan_train) + kept, held, info


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=(__doc__ or "").splitlines()[0])
    ap.add_argument("command", choices=("signal", "dataset"))
    ap.add_argument("--gui", type=Path, nargs="*", default=[], help="directories of GUI traces")
    ap.add_argument("--lan", type=Path, nargs="+", required=True, help="LAN corpus directories")
    ap.add_argument("--gui-only", action="store_true", help="train on the GUI views alone")
    ap.add_argument("--signal", type=Path, help="dataset: the signal table (json) to train by")
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args(argv)
    roots = (SCRATCH_ROOT, CACHE_ROOT)
    gui_dirs = [confined(p, *roots) for p in args.gui]
    lan_dirs = [confined(p, *roots) for p in args.lan]
    out = confined(args.out, *roots)
    sig_path = confined(args.signal, *roots) if args.signal is not None else None
    train, held, info = corpus(gui_dirs, lan_dirs, args.gui_only)
    print(json.dumps(info, indent=1))
    out.parent.mkdir(parents=True, exist_ok=True)
    if args.command == "signal":
        table = signal_table(train, held, seed=args.seed)
        print(signal.format_table(table))
        out.write_text(json.dumps([r.as_dict() for r in table], indent=1))
        return 0 if signal.passing(table) else 1
    if sig_path is None:
        ap.error("dataset needs --signal")
    table = json.loads(sig_path.read_text())
    passing = [(r["family"], r["extractor"]) for r in table if r["verdict"] == "SIGNAL"]
    ds = build(train, held, passing)
    ds["meta"]["pretrain"].update(info)
    ds_mod.save(ds, out)
    heads = {k: ds_mod.n_rows(ds, "train", k) for k in ds["meta"]["heads"]}
    print(json.dumps({"heads_train_rows": heads, **ds["meta"]["pretrain"]["mapped_policy_rows"]}))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
