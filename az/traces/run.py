"""``python -m az.traces.run``: the epoch loop and its reports.

    run epochs    --root R --lan-root L --code CODE --epochs 8   collect, test, train
    run report    --root R                                       per-epoch table (ledger)
    run next-seed --root R --lan-root L --code CODE              the next epoch's seed
    run check     --root R --npz NET                             T5: net vs the held-out traces

Held-out traces are recorded first with ``python -m az.traces.jobs heldout``.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from az.traces import epochs, seeds
from factorio_bot.safepath import SCRATCH_ROOT, confined


def report_rows(records: list[dict]) -> list[dict]:
    """One row per epoch from the ledger: seed, traces, verdicts, losses, held-out result."""
    by_epoch: dict[int, dict] = {}
    for r in records:
        row = by_epoch.setdefault(r["epoch"], {"epoch": r["epoch"], "seed": r["seed"]})
        ev = r["event"]
        if ev == "collect-done":
            row.update(added=r["added"], complete=r["complete"])
        elif ev == "signal":
            row["n_train_seeds"] = r["n_train_seeds"]
            row["signal"] = sorted(f"{a}|{b}" for a, b in r["passing"])
            row["n_pairs"] = len(r["verdicts"])
        elif ev == "no-signal":
            row["trained"] = False
            row["note"] = r["reason"]
        elif ev == "train":
            row["trained"] = True
            row["heads"] = {
                h: {
                    k: m.get(k)
                    for k in (
                        "heldout_loss",
                        "prev_heldout_loss",
                        "const_heldout_loss",
                        "improved_vs_prev",
                        "beats_const",
                    )
                }
                for h, m in (r.get("metrics") or {}).items()
            }
        elif ev == "epoch-done":
            row["wall_s"] = r.get("wall_s")
    return [by_epoch[k] for k in sorted(by_epoch)]


def format_report(rows: list[dict]) -> str:
    lines = ["epoch  seed      traces  signal pairs                      trained  held-out"]
    for r in rows:
        heads = r.get("heads") or {}
        held = ", ".join(
            f"{h}:{m['heldout_loss']:.3f}{'+' if m.get('beats_const') else '-'}"
            for h, m in heads.items()
            if m.get("heldout_loss") is not None
        )
        lines.append(
            f"{r['epoch']:>5}  {r['seed']:<9} {r.get('added', '-'):>6}  "
            f"{','.join(r.get('signal') or []) or 'NO-SIGNAL':<32} "
            f"{'yes' if r.get('trained') else 'no':<8} {held}"
        )
    return "\n".join(lines)


def _report(ledger: epochs.EpochLedger) -> int:
    rows = report_rows(ledger.records())
    print(format_report(rows))
    print(json.dumps(rows, indent=1))
    return 0


def _check(root: Path, npz: Path) -> int:
    from az.traces import check

    cfg = epochs.EpochConfig(root=root, lan_root=root, code_dir=root)
    train, held = epochs.load_corpus(cfg)
    print(json.dumps(check.check(confined(npz, SCRATCH_ROOT), train, held), indent=1))
    return 0


def _next_seed(cfg: epochs.EpochConfig, ledger: epochs.EpochLedger) -> int:
    seed, draws = seeds.choose(ledger.used_seeds(), epochs.default_screen(cfg))
    print(json.dumps({"seed": seed, "draws": draws}, indent=1))
    return 0


def _epochs(cfg: epochs.EpochConfig, ledger: epochs.EpochLedger, n: int) -> int:
    epochs.run_epochs(cfg, n)
    print(format_report(report_rows(ledger.records())))
    return 0


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=(__doc__ or "").splitlines()[0])
    ap.add_argument("command", choices=("epochs", "report", "next-seed", "check"))
    ap.add_argument("--root", type=Path, required=True)
    ap.add_argument("--lan-root", type=Path)
    ap.add_argument("--code", type=Path, help="the code tree workers and trainer import from")
    ap.add_argument("--epochs", type=int, default=8)
    ap.add_argument("--workers", type=int, default=6)
    ap.add_argument("--port-base", type=int, default=38120)
    ap.add_argument("--npz", type=Path, help="the net to check (check)")
    ap.add_argument("--train-steps", type=int, default=400)
    ap.add_argument(
        "--device",
        default="auto",
        choices=("auto", "cpu", "cuda"),
        help="the trainer's device (cpu: never touch the GPU, e.g. while another job holds it)",
    )
    args = ap.parse_args(argv)
    root = confined(args.root, SCRATCH_ROOT)
    ledger = epochs.EpochLedger(root / "epochs.jsonl")
    if args.command == "report":
        return _report(ledger)
    if args.command == "check":
        if args.npz is None:
            ap.error("check needs --npz")
        return _check(root, args.npz)
    if args.lan_root is None or args.code is None:
        ap.error("this command needs --lan-root and --code")
    cfg = epochs.EpochConfig(
        root=root,
        lan_root=confined(args.lan_root, SCRATCH_ROOT),
        code_dir=confined(args.code, SCRATCH_ROOT),
        workers=args.workers,
        port_base=args.port_base,
        train_steps=args.train_steps,
        device=args.device,
    )
    if args.command == "next-seed":
        return _next_seed(cfg, ledger)
    return _epochs(cfg, ledger, args.epochs)


if __name__ == "__main__":
    raise SystemExit(main())
