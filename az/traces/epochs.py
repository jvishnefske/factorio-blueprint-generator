"""The epoch loop: a new map seed, traces from the live bot, a signal test, then maybe training.

Epoch k:
  1. CHOOSE the seed by the recorded rule (az/traces/seeds.py) and write it to the ledger BEFORE
     anything starts; a restart reuses the recorded choice;
  2. COLLECT traces on that seed through the pool (compiler plan twice, the scripted macro plan,
     three perturbed variants), at most 6 instances, RAM-guarded, restartable;
  3. TEST for signal: every (label family x extractor) probed on the training seeds so far and
     scored on the held-out seeds against the constant, step-index-only and shuffled nulls;
  4. TRAIN only if at least one pair passed: heads for the passing families, warm start from the
     previous epoch's weights, Adam on the GPU in a torch subprocess; else record NO-SIGNAL with
     the numbers and change no weight;
  5. EVALUATE on the held-out traces (loss/accuracy per head against the previous net and the
     constant predictor) and write checkpoint + npz carrying {epoch, seed, corpus ids, families,
     metrics}.

Every line of the epoch ledger carries the seed. Each step's collaborators are injected so the
loop is tested without a game, a GPU or a long wait.
"""

from __future__ import annotations

import json
import math
import subprocess
import time
from collections.abc import Callable
from dataclasses import dataclass, field
from pathlib import Path

from az.real.ledger import Ledger
from az.traces import dataset as ds_mod
from az.traces import format as fmt
from az.traces import jobs, seeds, signal

ROCM = "python3.withPackages(p:[p.torchWithRocm p.numpy])"
#: the trainer's shell for --device cpu. Not the ROCm build: importing that one opens the GPU,
#: and while another process holds the GPU the import blocks in the kernel's DRM driver
#: (uninterruptible: measured 2027-01-01, the trainer sat there until killed).
CPU = "python3.withPackages(p:[p.torch p.numpy])"
EVENTS = ("seed-chosen", "collect-done", "signal", "train", "no-signal", "epoch-done")


class EpochLedger:
    """The epoch ledger (jsonl, fsync'd, torn-line safe: az.real.ledger) where EVERY record
    names the map seed of its epoch."""

    def __init__(self, path: Path | str):
        self.ledger = Ledger(path)

    def append(self, event: str, epoch: int, seed: int, **fields) -> dict:
        if not isinstance(seed, int):
            raise ValueError("every epoch ledger line carries the seed")
        if event not in EVENTS:
            raise ValueError(f"unknown ledger event {event!r}")
        return self.ledger.append(
            {"event": event, "epoch": int(epoch), "seed": int(seed), **fields}
        )

    def records(self) -> list[dict]:
        return self.ledger.records()

    def find(self, epoch: int, event: str) -> dict | None:
        hits = [r for r in self.records() if r.get("epoch") == epoch and r.get("event") == event]
        return hits[-1] if hits else None

    def used_seeds(self) -> set[int]:
        return {int(r["seed"]) for r in self.records() if r.get("event") == "seed-chosen"}

    def done_epochs(self) -> list[int]:
        return sorted(r["epoch"] for r in self.records() if r.get("event") == "epoch-done")


@dataclass
class EpochConfig:
    root: Path  # corpus/, jobs/, signal/, datasets/, ckpt/, epochs.jsonl
    lan_root: Path
    code_dir: Path  # the tree the workers and the trainer import from
    workers: int = 6
    port_base: int = 38120
    margin: float = signal.DEFAULT_MARGIN
    train_steps: int = 400
    #: the trainer's device: auto (the GPU when torch sees one), cpu or cuda
    device: str = "auto"
    python: str | None = None
    log: Callable[[str], None] = print
    heldout: tuple[int, ...] = field(default_factory=lambda: seeds.HELD_OUT)
    #: extra keyword arguments of signal.signal_table (tests use a cheaper setting)
    signal_kw: dict = field(default_factory=dict)

    def path(self, *parts: str) -> Path:
        return Path(self.root, *parts)


# -- collaborators (the defaults touch the game, the disk and the GPU) ------


def default_screen(cfg: EpochConfig) -> seeds.Screen:
    """The offline playability screen with the real map extraction."""
    from az.traces import feasibility

    def screen(seed: int) -> tuple[bool, str]:
        rec = feasibility.probe_seed(cfg.lan_root, seed, jobs.MAP_ORACLE_PORT)
        feasibility.write_probe(cfg.path("probes", f"seed-{seed}.json"), rec)
        ok = bool(rec.get("playable_by_screen"))
        why = (
            "ok" if ok else f"screen: {rec.get('screen') or rec.get('why') or rec.get('shortfall')}"
        )
        return ok, why

    return screen


def default_collect(cfg: EpochConfig) -> Callable[[list[jobs.TraceSpec]], list[dict]]:
    def collect(specs: list[jobs.TraceSpec]) -> list[dict]:
        pool_cfg = jobs.TracePoolConfig(max_workers=cfg.workers, port_base=cfg.port_base)
        jobs.run_pool(specs, cfg.root, cfg.lan_root, pool_cfg, cwd=cfg.code_dir, python=cfg.python)
        return jobs.rebuild_index(cfg.path("corpus"), cfg.path("corpus-index.jsonl"))

    return collect


def load_corpus(cfg: EpochConfig) -> tuple[list[fmt.Trace], list[fmt.Trace]]:
    """(train traces, held-out traces) of every closed valid trace in the corpus index."""
    train, held = [], []
    for e in jobs.load_index(cfg.path("corpus-index.jsonl")):
        if not e.get("valid"):
            continue
        t = fmt.Trace.open(cfg.path("corpus") / fmt.plain_name(e["dir"]))
        if t.header.get("role") == "heldout" or t.seed in cfg.heldout:
            held.append(t)
        elif t.header.get("role") == "train":
            train.append(t)
    return train, held


def rocm_train(
    cfg: EpochConfig, dataset: Path, out: Path, name: str, init: Path | None, epoch: int, seed: int
) -> dict:
    """Run az.traces.train in a torch shell (ROCm, or plain CPU torch for --device cpu);
    returns its metrics file."""
    cmd = (
        f"cd {cfg.code_dir} && PYTHONPATH={cfg.code_dir} python -m az.traces.train "
        f"--dataset {dataset} --out {out} --name {name} --epoch {epoch} --data-seed {seed} "
        f"--steps {cfg.train_steps} --device {cfg.device}" + (f" --init {init}" if init else "")
    )
    shell = CPU if cfg.device == "cpu" else ROCM
    subprocess.run(["nix-shell", "--impure", "-p", shell, "--run", cmd], check=True, timeout=3600)
    return json.loads((out / f"{name}.metrics.json").read_text())


# -- one epoch --------------------------------------------------------------


def _ensure_seed(cfg: EpochConfig, k: int, ledger: EpochLedger, screen: seeds.Screen | None) -> int:
    chosen = ledger.find(k, "seed-chosen")
    if chosen is None:
        seed, draws = seeds.choose(
            ledger.used_seeds(), screen or default_screen(cfg), held_out=cfg.heldout
        )
        chosen = ledger.append(
            "seed-chosen",
            k,
            seed,
            draws=draws,
            rule=seeds.MASTER,
            held_out=list(cfg.heldout),
        )
        cfg.log(f"[epoch {k}] seed {seed} (draw {draws[-1]['draw']}, {len(draws) - 1} skipped)")
    seed = int(chosen["seed"])
    if seed in cfg.heldout:
        raise RuntimeError(f"epoch {k} would train on held-out seed {seed}")
    return seed


def _ensure_collected(
    cfg: EpochConfig,
    k: int,
    seed: int,
    ledger: EpochLedger,
    collect: Callable[[list[jobs.TraceSpec]], list[dict]] | None,
    clock: Callable[[], float],
    t0: float,
) -> None:
    if ledger.find(k, "collect-done") is not None:
        return
    specs = jobs.epoch_specs(seed, k)
    entries = (collect or default_collect(cfg))(specs)
    mine = [e for e in entries if e.get("seed") == seed and e.get("epoch") == k]
    ledger.append(
        "collect-done",
        k,
        seed,
        traces=[
            {
                "id": e["trace_id"],
                "kind": e["kind"],
                "complete": e["complete"],
                "steps": e["steps"],
                "bytes": e["bytes"],
                "valid": e["valid"],
            }
            for e in mine
        ],
        added=len(mine),
        complete=sum(1 for e in mine if e["complete"]),
        wall_s=round(clock() - t0, 1),
    )
    cfg.log(f"[epoch {k}] collected {len(mine)} traces on seed {seed}")


def _ensure_signal(
    cfg: EpochConfig,
    k: int,
    seed: int,
    ledger: EpochLedger,
    corpus: Callable[[], tuple[list, list]] | None,
) -> dict:
    sig = ledger.find(k, "signal")
    if sig is not None:
        return sig
    train_traces, held_traces = (corpus or (lambda: load_corpus(cfg)))()
    train_traces = [t for t in train_traces if (t.header.get("epoch") or 0) <= k]
    table = signal.signal_table(
        train_traces, held_traces, seed=k, margin=cfg.margin, **cfg.signal_kw
    )
    cfg.path("signal").mkdir(parents=True, exist_ok=True)
    cfg.path("signal", f"epoch-{k:02d}.json").write_text(
        json.dumps([r.as_dict() for r in table], indent=1)
    )
    text = signal.format_table(table)
    cfg.path("signal", f"epoch-{k:02d}.txt").write_text(text + "\n")
    cfg.log(text)
    passing = signal.passing(table)
    return ledger.append(
        "signal",
        k,
        seed,
        n_train_traces=len(train_traces),
        n_heldout_traces=len(held_traces),
        n_train_seeds=len({t.seed for t in train_traces}),
        n_heldout_seeds=len({t.seed for t in held_traces}),
        verdicts={f"{r.family}|{r.extractor}": r.verdict for r in table},
        skill_vs_best_null={
            f"{r.family}|{r.extractor}": None
            if math.isnan(r.skill_best_null)
            else round(r.skill_best_null, 4)
            for r in table
        },
        passing=[list(p) for p in passing],
    )


def _maybe_train(
    cfg: EpochConfig,
    k: int,
    seed: int,
    ledger: EpochLedger,
    sig: dict,
    corpus: Callable[[], tuple[list, list]] | None,
    train: Callable[..., dict] | None,
) -> dict:
    if ledger.find(k, "train") is not None or ledger.find(k, "no-signal") is not None:
        return {}
    passing = [tuple(p) for p in sig["passing"]]
    trainable = [p for p in passing if p[1] == ds_mod.EXTRACTOR]
    if not trainable:
        why = (
            "no (family, extractor) pair passed the signal test"
            if not passing
            else f"signal only in extractors the net cannot read: {passing}"
        )
        ledger.append(
            "no-signal",
            k,
            seed,
            reason=why,
            verdicts=sig["verdicts"],
            skill_vs_best_null=sig["skill_vs_best_null"],
        )
        cfg.log(f"[epoch {k}] NO-SIGNAL: {why}; no weight update")
        return {}
    return _train_epoch(cfg, k, seed, ledger, trainable, corpus, train)


def run_epoch(
    cfg: EpochConfig,
    k: int,
    ledger: EpochLedger,
    *,
    screen: seeds.Screen | None = None,
    collect: Callable[[list[jobs.TraceSpec]], list[dict]] | None = None,
    corpus: Callable[[], tuple[list, list]] | None = None,
    train: Callable[..., dict] | None = None,
    clock: Callable[[], float] = time.time,
) -> dict:
    """Run (or finish) epoch `k`; returns its summary (also the ``epoch-done`` record)."""
    t0 = clock()
    seed = _ensure_seed(cfg, k, ledger, screen)
    _ensure_collected(cfg, k, seed, ledger, collect, clock, t0)
    sig = _ensure_signal(cfg, k, seed, ledger, corpus)
    summary = {"epoch": k, "seed": seed, "passing": sig["passing"], "trained": False}
    summary.update(_maybe_train(cfg, k, seed, ledger, sig, corpus, train))
    done = ledger.find(k, "train")
    summary["trained"] = done is not None
    if done is not None:
        summary["metrics"] = done["metrics"]
    summary["wall_s"] = round(clock() - t0, 1)
    ledger.append(
        "epoch-done", k, seed, **{k_: v for k_, v in summary.items() if k_ not in ("epoch", "seed")}
    )
    return summary


def _train_epoch(cfg, k, seed, ledger, trainable, corpus, train) -> dict:
    train_traces, held_traces = (corpus or (lambda: load_corpus(cfg)))()
    train_traces = [t for t in train_traces if (t.header.get("epoch") or 0) <= k]
    ds = ds_mod.build(train_traces, held_traces, trainable)
    path = ds_mod.save(ds, cfg.path("datasets", f"epoch-{k:02d}.npz"))
    prev = _last_checkpoint(cfg, k)
    runner = train or rocm_train
    metrics = runner(cfg, path, cfg.path("ckpt"), f"epoch-{k:02d}", prev, k, seed)
    ledger.append(
        "train",
        k,
        seed,
        families=sorted({h["family"] for h in ds["meta"]["heads"].values()}),
        heads=sorted(ds["meta"]["heads"]),
        corpus_ids=ds["meta"]["train_traces"],
        heldout_ids=ds["meta"]["heldout_traces"],
        warm_start=str(prev.name) if prev else None,
        checkpoint=f"ckpt/epoch-{k:02d}.npz",
        settings=metrics.get("settings"),
        train_seconds=metrics.get("train_seconds"),
        device=metrics.get("device"),
        metrics=metrics.get("heads"),
    )
    return {}


def _last_checkpoint(cfg: EpochConfig, k: int) -> Path | None:
    for j in range(k - 1, 0, -1):
        p = cfg.path("ckpt", f"epoch-{j:02d}.npz")
        if p.exists():
            return p
    return None


def run_epochs(cfg: EpochConfig, n: int, **kw) -> list[dict]:
    """Epochs 1..n in order (finished ones are returned from the ledger, not redone)."""
    ledger = EpochLedger(cfg.path("epochs.jsonl"))
    out = []
    for k in range(1, n + 1):
        if k in ledger.done_epochs():
            rec = ledger.find(k, "epoch-done")
            out.append(rec)
            continue
        out.append(run_epoch(cfg, k, ledger, **kw))
    return out
