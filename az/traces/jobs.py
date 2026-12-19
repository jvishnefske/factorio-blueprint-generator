"""Collection jobs for the pool, the corpus index, and the pool's configuration.

A job is one ``python -m az.traces.collect`` process (one headless server + bot + recorder). The
pool is az/real/pool.py's (RAM guard, ledger, stop file, only-our-PIDs signalling); only the
port range differs: this package owns 38000-38999.
"""

from __future__ import annotations

import json
import sys
from dataclasses import dataclass
from pathlib import Path

from az.real import pool
from az.real.ledger import Ledger
from az.traces import format as fmt

PORT_RANGE = (38100, 38389)  # inside the 38000-38999 this work owns
MAP_ORACLE_PORT = 38390  # the oracle's headless run that reads a new seed's map


@dataclass(frozen=True)
class TracePoolConfig(pool.PoolConfig):
    """az.real.pool.PoolConfig with this package's port range (and a cap of 6 workers)."""

    max_workers: int = 6
    port_base: int = 38120

    def __post_init__(self) -> None:
        if self.close_floor_kb > self.start_floor_kb:
            raise ValueError("close_floor_kb must not exceed start_floor_kb")
        if not 1 <= self.max_workers <= 6:
            raise ValueError("max_workers must be 1..6 (this work's cap)")
        top = self.port_base + 200 + self.max_workers
        if self.port_base < PORT_RANGE[0] or top > PORT_RANGE[1]:
            raise ValueError(f"ports {self.port_base}..{top} leave {PORT_RANGE}")


@dataclass(frozen=True)
class TraceSpec:
    """One trace to record."""

    seed: int
    kind: str  # compiler | scripted | perturbed
    n: int = 0  # repeat index (compiler twice, perturbed 0..2)
    role: str = "train"
    epoch: int | None = None
    through: str = "M3"

    @property
    def id(self) -> str:
        tag = f"e{self.epoch:02d}" if self.epoch is not None else "h"
        return f"{tag}-s{self.seed}-{self.kind}{self.n}"

    def meta(self) -> dict:
        return {
            "seed": self.seed,
            "kind": self.kind,
            "n": self.n,
            "role": self.role,
            "epoch": self.epoch,
            "through": self.through,
        }


def trace_job(spec: TraceSpec, root: Path, lan_root: Path, python: str | None = None) -> pool.Job:
    """The pool job for `spec`: the job directory is <root>/jobs/<id>, the trace
    <root>/corpus/<id>."""
    root = Path(root)
    workdir = root / "jobs" / spec.id
    argv = [
        python or sys.executable,
        "-m",
        "az.traces.collect",
        "--kind",
        spec.kind,
        "--seed",
        str(spec.seed),
        "--root",
        str(lan_root),
        "--workdir",
        str(workdir),
        "--trace-dir",
        str(root / "corpus" / spec.id),
        "--trace-id",
        spec.id,
        "--port",
        "{port}",
        "--oracle-port",
        "{oracle_port}",
        "--role",
        spec.role,
        "--through",
        spec.through,
        "--perturb-seed",
        str(spec.seed * 10 + spec.n),
    ]
    if spec.epoch is not None:
        argv += ["--epoch", str(spec.epoch)]
    return pool.Job(spec.id, argv, workdir, spec.meta())


def epoch_specs(seed: int, epoch: int) -> list[TraceSpec]:
    """What one training epoch records on its seed: the compiler's plan twice (the same plan
    again shows the run-to-run noise), the scripted macro plan, three perturbed variants."""
    return [
        TraceSpec(seed, "compiler", 0, "train", epoch),
        TraceSpec(seed, "compiler", 1, "train", epoch),
        TraceSpec(seed, "scripted", 0, "train", epoch),
        TraceSpec(seed, "perturbed", 0, "train", epoch),
        TraceSpec(seed, "perturbed", 1, "train", epoch),
        TraceSpec(seed, "perturbed", 2, "train", epoch),
    ]


def heldout_specs(seeds: tuple[int, ...]) -> list[TraceSpec]:
    """The held-out corpus: the compiler's plan and the scripted plan on every held-out seed."""
    out = []
    for s in seeds:
        out.append(TraceSpec(s, "compiler", 0, "heldout", None))
        out.append(TraceSpec(s, "scripted", 0, "heldout", None))
    return out


# -- the corpus index -------------------------------------------------------------------------


def index_entry(trace_dir: Path) -> dict:
    """One line of the corpus index for a closed trace directory."""
    t = fmt.Trace.open(trace_dir)
    fin = t.final
    return {
        "trace_id": t.id,
        "dir": Path(trace_dir).name,
        "seed": t.seed,
        "role": t.header.get("role"),
        "epoch": t.header.get("epoch"),
        "plan": t.header["plan"].get("id"),
        "kind": t.plan_kind,
        "outcome": fin.get("outcome"),
        "complete": bool(fin.get("complete")),
        "milestones": sorted(t.milestones),
        "milestone_ticks": t.milestones,
        "goal_time_s": fin.get("goal_time_s"),
        "steps": len(t.steps),
        "snapshots": len(t.snapshots),
        "bytes": t.size_bytes(),
        "pristine": t.header.get("pristine"),
        "valid": not fmt.validate(trace_dir),
    }


def rebuild_index(corpus: Path, index: Path) -> list[dict]:
    """Rewrite the corpus index (jsonl) from every closed trace directory under `corpus`."""
    entries = []
    for d in sorted(Path(corpus).iterdir()) if Path(corpus).exists() else []:
        if (d / fmt.FINAL).exists():
            entries.append(index_entry(d))
    Path(index).parent.mkdir(parents=True, exist_ok=True)
    Path(index).write_text("".join(json.dumps(e, sort_keys=True) + "\n" for e in entries))
    return entries


def load_index(index: Path) -> list[dict]:
    p = Path(index)
    if not p.exists():
        return []
    return [json.loads(line) for line in p.read_text().splitlines() if line.strip()]


def run_pool(specs: list[TraceSpec], root: Path, lan_root: Path, cfg: TracePoolConfig, **kw):
    """Run `specs` through the shared pool; the jobs ledger (<root>/jobs.jsonl) makes it
    restartable: a finished job is never replayed."""
    root = Path(root)
    python = kw.pop("python", None)
    jobs = [trace_job(s, root, lan_root, python) for s in specs]
    ledger = Ledger(root / "jobs.jsonl")
    p = pool.Pool(jobs, ledger, cfg, root / "STOP", cwd=kw.pop("cwd", None), **kw)
    p.run()
    return ledger


def main(argv: list[str] | None = None) -> int:
    """``python -m az.traces.jobs heldout`` / ``epoch --seed S --epoch K``: run a batch."""
    import argparse

    from az.traces import seeds
    from factorio_bot.safepath import SCRATCH_ROOT, confined

    ap = argparse.ArgumentParser(description="record a batch of traces through the pool")
    ap.add_argument("batch", choices=("heldout", "epoch"))
    ap.add_argument("--root", type=Path, required=True)
    ap.add_argument("--lan-root", type=Path, required=True)
    ap.add_argument("--workers", type=int, default=6)
    ap.add_argument("--port-base", type=int, default=38120)
    ap.add_argument("--kinds", default="", help="comma list to keep (compiler,scripted,...)")
    ap.add_argument("--seed", type=int)
    ap.add_argument("--epoch", type=int)
    args = ap.parse_args(argv)
    root = confined(args.root, SCRATCH_ROOT)
    lan_root = confined(args.lan_root, SCRATCH_ROOT)
    if args.batch == "heldout":
        specs = heldout_specs(seeds.HELD_OUT)
    else:
        if args.seed is None or args.epoch is None:
            ap.error("epoch needs --seed and --epoch")
        specs = epoch_specs(args.seed, args.epoch)
    if args.kinds:
        keep = set(args.kinds.split(","))
        specs = [s for s in specs if s.kind in keep]
    cfg = TracePoolConfig(max_workers=args.workers, port_base=args.port_base)
    run_pool(specs, root, lan_root, cfg, cwd=Path.cwd())
    rebuild_index(root / "corpus", root / "corpus-index.jsonl")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
