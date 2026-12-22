"""Throughput of the orchestrator's headless games: 1, 8, 16, ... in parallel.

Plays a mission once as an orchestrator job (default: a compiled M1..M3, which
leaves a built-up M3 factory: boilers, steam engine, labs, drills, furnaces),
takes that job's final checkpoint, then for each parallelism N runs N
``live.orch.rollouts:idle`` jobs started from it in N slots and reports the
game ticks per second per game and in aggregate. ``--empty`` adds the same on
the freshly generated map for comparison.

    python tools/orch_bench.py --root /tmp/bench --mission m3.json --parallel 1,8,16

Per-game rate: ticks stepped / wall seconds spent stepping (boot excluded).
Aggregate: all games' ticks / the wall time from the first game's start of
stepping to the last game's end (approximated by the job runs' wall spans).
"""

from __future__ import annotations

import argparse
import json
import statistics
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from live.orch import ckpt, db  # noqa: E402
from live.orch import spec as S  # noqa: E402
from live.orch.daemon import Daemon  # noqa: E402
from live.orch.runner import ProcessRunner  # noqa: E402


def run_jobs(root: Path, slots: int, specs: list[dict], log=print) -> list[db.Job]:
    """Submit `specs`, run an in-process daemon with `slots` until all are terminal."""
    state = db.open_db(root)
    cfg = S.Config(
        slots=slots,
        checkpoint_every_ticks=0,
        min_run_seconds=0.0,
        aging_seconds=0.0,
        poll_seconds=0.2,
    )
    daemon = Daemon(root, cfg, ProcessRunner(), log=lambda *_: None)
    daemon.recover()
    ids = []
    for i, sp in enumerate(specs):
        sp = S.validate(sp)
        name = sp.get("name") or f"bench-{i}"
        ids.append(
            state.submit(name, sp["kind"], sp, sp["priority"], sp["max_preemptions"], root / "jobs")
        )
    t0 = time.monotonic()
    try:
        while not all(state.job(i).state in db.TERMINAL for i in ids):
            daemon.step()
            time.sleep(0.2)
    finally:
        daemon.request_drain()
        while daemon.active_count():
            daemon.step()
            time.sleep(0.2)
    log(f"  {len(ids)} jobs in {time.monotonic() - t0:.0f}s wall")
    jobs = [state.job(i) for i in ids]
    state.close()
    daemon.db.close()
    return jobs


def measure(root: Path, n: int, ticks: int, start_from: str | None, label: str) -> dict:
    specs = [
        {
            "kind": "rollout",
            "name": f"{label}-{n}x-{i}",
            "entry": "live.orch.rollouts:idle",
            "args": {"ticks": ticks, "chunk": 600},
            **({"start_from": start_from} if start_from else {}),
        }
        for i in range(n)
    ]
    jobs = run_jobs(root, n, specs)
    bad = [j for j in jobs if j.state != db.DONE]
    if bad:
        raise SystemExit(f"jobs failed: {[(j.id, j.state, j.error) for j in bad]}")
    rates = [j.result["rollout"]["ticks_per_s"] for j in jobs]
    stepping = [j.result["rollout"]["stepping_s"] for j in jobs]
    total = sum(j.result["rollout"]["ticks"] for j in jobs)
    return {
        "map": label,
        "parallel": n,
        "ticks_per_game": ticks,
        "per_game_median": round(statistics.median(rates), 1),
        "per_game_min": round(min(rates), 1),
        "per_game_max": round(max(rates), 1),
        "aggregate": round(total / max(stepping), 1),
    }


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--root", required=True, help="a fresh orchestrator root for the bench")
    ap.add_argument("--mission", help="the mission to build the factory with (compiled json)")
    ap.add_argument("--from-checkpoint", help="skip the mission: start from this checkpoint")
    ap.add_argument("--parallel", default="1,8,16")
    ap.add_argument("--ticks", type=int, default=36000, help="ticks each game runs")
    ap.add_argument("--empty", action="store_true", help="also measure the fresh map")
    ap.add_argument("--out", help="write the results JSON here")
    args = ap.parse_args(argv)
    root = Path(args.root).resolve()
    start = args.from_checkpoint
    factory = {}
    if not start:
        if not args.mission:
            ap.error("--mission or --from-checkpoint")
        print("building the factory: one mission job")
        (job,) = run_jobs(
            root,
            1,
            [{"kind": "mission", "name": "factory", "mission": str(Path(args.mission).resolve())}],
        )
        if job.state != db.DONE:
            raise SystemExit(f"the factory job ended {job.state}: {job.error}")
        start = ckpt.scan(Path(job.job_dir))[-1]["path"]
        final = json.loads(Path(job.result["final"]).read_text())
        factory = {
            "checkpoint": start,
            "steps": job.result["steps"],
            "milestones": job.result["milestones"],
            "tick": job.result["tick"],
            "entities": len([e for e in final["entities"] if e.get("status") != "natural"]),
            "wall_seconds": job.result["wall_seconds"],
        }
        print(f"factory: {factory}")
    rows = []
    for n in [int(x) for x in args.parallel.split(",")]:
        print(f"M3 factory, {n} in parallel")
        rows.append(measure(root, n, args.ticks, start, "m3-factory"))
        print(f"  {rows[-1]}")
        if args.empty:
            print(f"empty map, {n} in parallel")
            rows.append(measure(root, n, args.ticks, None, "empty"))
            print(f"  {rows[-1]}")
    print(f"\n{'map':12} {'N':>3} {'per game (median, min-max)':>30} {'aggregate':>10}")
    for r in rows:
        span = f"{r['per_game_median']:.0f} ({r['per_game_min']:.0f}-{r['per_game_max']:.0f})"
        print(f"{r['map']:12} {r['parallel']:>3} {span:>30} {r['aggregate']:>10.0f}")
    if args.out:
        import tempfile

        from factorio_bot.safepath import SCRATCH_ROOT, confined

        out_path = confined(args.out, SCRATCH_ROOT, tempfile.gettempdir())
        out_path.write_text(json.dumps({"factory": factory, "rows": rows}, indent=1))
    return 0


if __name__ == "__main__":
    sys.exit(main())
