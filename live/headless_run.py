"""Run one compiled mission on the headless backend or on SimWorld, and save the outcome.

The same mission JSON, the same unmodified Engine, two backends: this is how
SimWorld's idealisations are measured against the real game (tools/compare_backends.py
diffs two of these outputs). Examples::

    # compile M1..M3 against a real map dump, then run it on both backends
    python live/speedrun.py compile --through M3 --oracle map.json --out m3.json
    python live/headless_run.py --mission m3.json --milestones M1,M2,M3 \\
        --backend headless --out headless.json
    python live/headless_run.py --mission m3.json --milestones M1,M2,M3 \\
        --backend sim --map map.json --out sim.json

``--backend headless`` boots a real headless Factorio under the backend's own
root (see live/HEADLESSBACKEND.md); achievements are off for it by construction.
``--backend gui --workdir DIR`` runs the same mission on the real GUI client (a private
display, XTEST input, memory reads) through the common interface of live/backend.py.
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from factorio_bot import gamedata  # noqa: E402
from live.engine import Engine  # noqa: E402
from live.mission import Mission  # noqa: E402


def sliced(mission: Mission, milestones: list[str] | None) -> Mission:
    if not milestones:
        return mission
    steps = [s for s in mission.steps if s.milestone in milestones]
    return Mission(name=f"{mission.name}:{'+'.join(milestones)}", steps=steps, meta=mission.meta)


def run_sim(mission: Mission, map_path: str | None, say) -> dict:
    from live.simworld import SimMap, SimWorld

    terrain = SimMap.from_oracle(json.loads(Path(map_path).read_text())) if map_path else None
    world = SimWorld(gd=gamedata.load(), sim_map=terrain, log=lambda *_: None)
    engine = Engine(world, log=say, clock=lambda: world.time, sleep=world.advance)
    report = engine.run(mission)
    return {"report": report, "final": world.observe(), "game_seconds": world.time}


def run_headless(mission: Mission, root: str | None, say) -> dict:
    from live.headless_backend import HeadlessBackend

    with HeadlessBackend.open(root=Path(root) if root else None, log=say) as backend:
        say(f"run directory: {backend.checkpoint_dir.parent}")
        report = backend.engine(log=say).run(mission)
        return {
            "report": report,
            "final": backend.observe(),
            "game_seconds": backend.time,
            "approaches": backend.approaches,
            "run_dir": str(backend.checkpoint_dir.parent),
        }


def run_game(kind: str, mission: Mission, workdir: str, say, opener=None) -> dict:
    """Run on any real game behind live/backend.GameBackend (here: the GUI client)."""
    from live.backend import BackendConfig, open_backend

    game = (opener or open_backend)(kind, BackendConfig(workdir=Path(workdir), log=say))
    try:
        say(f"backend: {game.info.as_dict()}")
        report = game.engine(log=say).run(mission)
        return {
            "report": report,
            "final": game.observe(),
            "game_seconds": game.game_seconds(),
            "backend": game.info.as_dict(),
            "audit": game.audit(),
            "run_dir": str(workdir),
        }
    finally:
        game.close()


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--mission", required=True, help="a compiled mission JSON")
    ap.add_argument("--milestones", help="comma-separated milestone tags to run (default: all)")
    ap.add_argument("--backend", choices=("headless", "sim", "gui"), default="headless")
    ap.add_argument("--workdir", help="gui only: the run directory of the game (a new one)")
    ap.add_argument("--map", help="sim only: an oracle map dump to build the terrain from")
    ap.add_argument("--root", help="headless only: the backend's root (default: its own tree)")
    ap.add_argument("--out", required=True, help="where to write the outcome JSON")
    ap.add_argument("--quiet", action="store_true", help="no per-step engine log")
    args = ap.parse_args(argv)

    def say(msg: str) -> None:
        if not args.quiet:
            print(msg, flush=True)

    import tempfile

    from factorio_bot.safepath import SCRATCH_ROOT, confined

    mission_path = confined(args.mission, SCRATCH_ROOT, tempfile.gettempdir())
    map_path = str(confined(args.map, SCRATCH_ROOT, tempfile.gettempdir())) if args.map else None
    root_path = str(confined(args.root, SCRATCH_ROOT, tempfile.gettempdir())) if args.root else None
    out_path = confined(args.out, SCRATCH_ROOT, tempfile.gettempdir())
    mission = sliced(
        Mission.load(mission_path), args.milestones.split(",") if args.milestones else None
    )
    mission.validate()
    print(f"{mission.name}: {len(mission)} steps on the {args.backend} backend", flush=True)
    started = time.time()
    if args.backend == "sim":
        outcome = run_sim(mission, map_path, say)
    elif args.backend == "gui":
        if not args.workdir:
            ap.error("--backend gui needs --workdir")
        outcome = run_game(
            "gui", mission, str(confined(args.workdir, SCRATCH_ROOT, tempfile.gettempdir())), say
        )
    else:
        outcome = run_headless(mission, root_path, say)
    report = outcome.pop("report")
    final = outcome.pop("final")
    out_path.write_text(
        json.dumps(
            {"report": report.as_dict(), "final": final.as_dict(), **outcome}, indent=1, default=str
        )
    )
    print(
        f"{report.summary()} | game {outcome['game_seconds']:.0f}s, "
        f"wall {time.time() - started:.0f}s -> {args.out}"
    )
    return 0 if report.ok else 1


if __name__ == "__main__":
    sys.exit(main())
