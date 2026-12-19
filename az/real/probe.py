"""R1: what real branching costs. ``python -m az.real.probe ROOT --save SAVE.zip``.

Boots a headless server from a milestone save, joins the protocol bot, and measures, each as
wall seconds or a rate, to a CSV:

* ``boot``: save -> server InGame -> bot joined -> state attached -> ready (a restart from a
  checkpoint), and the save's size on disk;
* ``reconnect``: drop the bot's connection, join again and read the character (state re-sync);
* ``ups``: ticks per wall second at game speed 1 (pristine) and at each flagged non-pristine
  ``game.speed`` through RCON, with the bot's rejoins during the window (did the client keep up?);
* ``save``: wall seconds for a ``/server-save`` and the zip's size (RCON, flagged).

Game-touching: run for real, results into docs/AZ-REAL.md.
"""

from __future__ import annotations

import argparse
import csv
import json
import sys
import time
from pathlib import Path

from az.real.measure import (
    extrapolate_finish,
    first_control_tick,
    first_researched,
    load_journal,
)
from az.real.rig import GameRig, RigConfig
from factorio_bot.safepath import SCRATCH_ROOT, confined

WINDOW_S = 20.0


def rate(tick0: int, wall0: float, tick1: int, wall1: float) -> float:
    """Ticks per wall second between two looks."""
    return (tick1 - tick0) / max(1e-9, wall1 - wall0)


def ups_window(rig: GameRig, seconds: float) -> dict:
    s = rig.session
    t0, w0, j0 = s.tick, time.monotonic(), len(s.rejoins)
    cpu0 = time.process_time()
    time.sleep(seconds)
    t1, w1 = s.tick, time.monotonic()
    return {
        "ups": rate(t0, w0, t1, w1),
        "bot_cpu_frac": (time.process_time() - cpu0) / (w1 - w0),
        "rejoins": len(s.rejoins) - j0,
    }


def reconnect(rig: GameRig) -> dict:
    t0 = time.monotonic()
    rig.session.close()
    t1 = time.monotonic()
    rig.session.connect()
    t2 = time.monotonic()
    time.sleep(0.5)
    pos = rig.state.character_position()
    t3 = time.monotonic()
    return {
        "close_s": t1 - t0,
        "join_s": t2 - t1,
        "resync_s": t3 - t2 - 0.5,
        "pos_ok": pos is not None,
    }


def newest_save(rig: GameRig) -> Path | None:
    saves = sorted((rig.server.dir / "saves").glob("*.zip"), key=lambda p: p.stat().st_mtime)
    return saves[-1] if saves else None


def server_save(rig: GameRig, timeout: float = 120.0) -> dict:
    """``/server-save`` through RCON (needs a non-pristine rig): latency and size."""
    before = {p: p.stat().st_mtime for p in (rig.server.dir / "saves").glob("*.zip")}
    t0 = time.monotonic()
    rig.rcon.command("/server-save")
    while time.monotonic() - t0 < timeout:
        for p in (rig.server.dir / "saves").glob("*.zip"):
            if ".tmp" not in p.name and p.stat().st_mtime > before.get(p, 0) + 0.001:
                time.sleep(0.5)
                return {"save_s": time.monotonic() - t0, "bytes": p.stat().st_size}
        time.sleep(0.1)
    raise TimeoutError("no save appeared")


def probe(
    root: Path, work: Path, save: Path, ports: tuple[int, int, int], speeds: list[float]
) -> list[dict]:
    rows: list[dict] = []

    def add(probe_name: str, **kv) -> None:
        row = {"probe": probe_name, **kv}
        rows.append(row)
        print(json.dumps(row), flush=True)

    port, oracle_port, rcon_port = ports
    cfg = RigConfig(
        workdir=work / "pristine", port=port, oracle_port=oracle_port, root=root, save=save
    )
    with GameRig(cfg) as rig:
        add("boot", speed=1, bytes=save.stat().st_size, **rig.timings)
        add("ups", speed=1, pristine=True, **ups_window(rig, WINDOW_S))
        add("reconnect", speed=1, **reconnect(rig))
        add("ups", speed=1, pristine=True, after_reconnect=True, **ups_window(rig, 5.0))
    for i, speed in enumerate(speeds):
        cfg = RigConfig(
            workdir=work / f"fast{i}",
            port=port,
            oracle_port=oracle_port,
            root=root,
            save=save,
            speed=speed,
            rcon_port=rcon_port,
        )
        with GameRig(cfg) as rig:
            add("boot", speed=speed, **rig.timings)
            time.sleep(2.0)
            add("ups", speed=speed, pristine=False, **ups_window(rig, WINDOW_S))
            if i == 0:
                add("save", speed=speed, **server_save(rig))
    return rows


def brackets_cli(args) -> int:
    """Oracle-dump the archived autosaves of every run (a headless Factorio per dump)."""
    from factorio_bot.safepath import SCRATCH_ROOT, confined
    from live import oracle

    root = confined(args.root, SCRATCH_ROOT)
    work = confined(args.workdir, SCRATCH_ROOT)
    work.mkdir(parents=True, exist_ok=True)
    oracle.PORT = args.oracle_port
    out = {}
    for run in sorted(p for p in root.glob("run[0-9]*") if p.is_dir()):
        saves = sorted((run / "autosaves").glob("*.zip"))
        got = first_researched(
            saves,
            {"automation", "electric-mining-drill"},
            lambda p: oracle.dump_progress(p, work),
        )
        jr = load_journal(run / "journal.jsonl")
        fin = None
        if got is not None:
            fin = extrapolate_finish(got.get("prev2"), got.get("prev"), (got["lo"] or 0, got["hi"]))
        bracket = None
        if got is not None:
            bracket = {k: got[k] for k in ("lo", "hi")}
            bracket["prev_progress"] = (got["prev"] or {}).get("progress")
            bracket["prev_current"] = (got["prev"] or {}).get("current")
            bracket["finish_tick_estimate"] = fin
        out[run.name] = {
            "control_tick": first_control_tick(jr),
            "saves": len(saves),
            "bracket": bracket,
        }
        print(run.name, json.dumps(out[run.name]), flush=True)
    (root / "r0-brackets.json").write_text(json.dumps(out, indent=1))
    return 0


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=(__doc__ or "").splitlines()[0])
    ap.add_argument("--brackets", action="store_true", help="R0: bracket archived autosaves")
    ap.add_argument("--oracle-port", type=int, default=36300)
    ap.add_argument("--workdir", type=Path)
    ap.add_argument("root", type=Path, help="the LAN root (base/, map/, state-offsets.json)")
    ap.add_argument("--save", type=Path)
    ap.add_argument("--work", type=Path)
    ap.add_argument("--ports", default="36090,36190,36290")
    ap.add_argument("--speeds", default="4,8,16")
    ap.add_argument("--out", type=Path)
    args = ap.parse_args(argv)
    if args.brackets:
        return brackets_cli(args)
    if not (args.save and args.work and args.out):
        ap.error("--save, --work and --out are required")
    p0, p1, p2 = (int(p) for p in args.ports.split(","))
    rows = probe(
        confined(args.root, SCRATCH_ROOT),
        confined(args.work, SCRATCH_ROOT),
        confined(args.save, SCRATCH_ROOT),
        (p0, p1, p2),
        [float(s) for s in args.speeds.split(",") if s],
    )
    out = confined(args.out, SCRATCH_ROOT)
    keys = sorted({k for r in rows for k in r})
    with out.open("w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=keys)
        w.writeheader()
        w.writerows(rows)
    return 0


if __name__ == "__main__":
    sys.exit(main())
