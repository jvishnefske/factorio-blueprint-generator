"""The speedrun driver: compile a mission, run it in the simulator or live.

    # what the compiler would do, without touching a game
    python live/speedrun.py compile --through M10 --out /tmp/rocket.json
    python live/speedrun.py describe --mission /tmp/rocket.json

    # execute it against the offline model (minutes, not hours)
    python live/speedrun.py sim --through M3 --report live/runs/sim-m3.json

    # execute it against a real achievements-enabled game
    python live/speedrun.py live --through M1 --workdir /tmp/fbot-run
    python live/speedrun.py live --mission /tmp/rocket.json --workdir /tmp/fbot-run --resume

A live run writes a journal next to the run directory, so `--resume` picks up
after a crash or a restart and skips every step a previous process already
verified (live/engine.py). Both modes end with the same report shape, so a
simulator run and a live run can be compared step by step.
"""

from __future__ import annotations

import argparse
import json
import shutil
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from factorio_bot import gamedata  # noqa: E402
from live import compiler as co  # noqa: E402
from live.engine import Engine  # noqa: E402
from live.mission import Mission  # noqa: E402
from live.simworld import SimMap, SimWorld  # noqa: E402


def log(msg: str) -> None:
    print(f"[speedrun] {msg}", flush=True)


def load_terrain(args) -> SimMap:
    """The map to compile against: an oracle dump if given, else the model map."""
    if args.oracle:
        db = json.loads(Path(args.oracle).read_text())
        log(f"map from {args.oracle}: {len(db.get('resources', []))} resource tiles")
        return SimMap.from_oracle(db)
    return SimMap.nauvis_like(seed=args.seed)


def build_mission(args) -> Mission:
    if args.mission:
        mission = Mission.load(args.mission)
        log(f"loaded {mission.name}: {len(mission)} steps")
        return mission
    config = co.Config(labs=args.labs)
    mission = co.Compiler(terrain=load_terrain(args), config=config).compile(through=args.through)
    log(f"compiled {mission.name}: {len(mission)} steps")
    for note in mission.meta["notes"]:
        log(f"  {note}")
    if mission.meta["layout_gaps"]:
        log(f"  layout gaps (logistics not routed): {', '.join(mission.meta['layout_gaps'])}")
    return mission


def write_report(path: Path | str, mission: Mission, report, extra: dict | None = None) -> Path:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        json.dumps(
            {
                "mission": mission.name,
                "meta": mission.meta,
                "report": report.as_dict(),
                **(extra or {}),
            },
            indent=1,
        )
    )
    log(f"report written to {path}")
    return path


# -- commands ------------------------------------------------------------------


def cmd_compile(args) -> int:
    mission = build_mission(args)
    if args.out:
        mission.save(args.out)
        log(f"mission written to {args.out}")
    else:
        print(mission.to_json())
    return 0


def cmd_describe(args) -> int:
    mission = build_mission(args)
    print(mission.describe())
    kinds: dict[str, int] = {}
    for step in mission.steps:
        kinds[step.kind] = kinds.get(step.kind, 0) + 1
    print("\nsteps by kind: " + ", ".join(f"{k}={n}" for k, n in sorted(kinds.items())))
    print("milestones: " + ", ".join(mission.milestones()))
    return 0


def cmd_sim(args) -> int:
    """Execute the mission against the offline model."""
    mission = build_mission(args)
    world = SimWorld(gd=gamedata.load(), sim_map=load_terrain(args), log=log)
    engine = Engine(
        world,
        journal=args.journal,
        log=log if args.verbose else (lambda *_: None),
        clock=lambda: world.time,
        sleep=world.advance,
    )
    started = time.time()
    report = engine.run(mission, resume=args.resume)
    log(report.summary())
    log(f"game time {world.time / 3600:.2f} h, wall {time.time() - started:.0f} s")
    log(f"researched {len(world.researched)} technologies, {world.rockets_launched} rockets")
    for event in world.events[-10:]:
        log(f"  {event}")
    if args.report:
        write_report(
            args.report,
            mission,
            report,
            {
                "game_hours": round(world.time / 3600, 3),
                "researched": sorted(world.researched),
                "rockets_launched": world.rockets_launched,
                "events": world.events,
                "bus": {k: round(v, 2) for k, v in sorted(world.bus.items())},
            },
        )
    return 0 if report.ok else 1


def cmd_live(args) -> int:
    """Execute the mission against a real game on a private X display."""
    from live.actions import AutosaveResearch, LiveBackend
    from live.driver import GameSession
    from live.fastinput import XInput
    from live.lab import create_save
    from live.oracle import assert_pristine
    from live.poselock import find as pose_find
    from live.state import State
    from live.ticksensor import TickSensor

    workdir = Path(args.workdir)
    if workdir.exists() and args.fresh:
        shutil.rmtree(workdir)
    workdir.mkdir(parents=True, exist_ok=True)
    save = Path(args.save) if args.save else create_save(workdir)
    live_save = workdir / "game-save.zip"
    if not live_save.exists():
        shutil.copyfile(save, live_save)

    mission = build_mission(args)
    session = GameSession(
        workdir=workdir / "game", save=live_save, display=args.display, fbdir=workdir / "fb"
    )
    log("booting the game")
    session.start()
    session.wait_loaded()
    session.ensure_ingame()
    xi = state = None
    try:
        xi = XInput(session.display)
        time.sleep(8)  # post-boot chunk generation breaks the tick-rate band
        tick = TickSensor.find(session)
        pose = pose_find(session, xi, tick)
        state = State.attach(
            session,
            pose=pose,
            tick=tick,
            xi=xi,
            offsets_cache=workdir / "state-offsets.json",
            log=log,
        )
        mover = None
        if args.mover:
            from live.tickmover import TickMover

            mover = TickMover(session, xi, pose, tick, log=log)
        research = AutosaveResearch(session.workdir, log=log) if args.research else None
        backend = LiveBackend(session, state, mover=mover, research=research, log=log)
        engine = Engine(backend, journal=workdir / "journal.jsonl", log=log)
        started = time.time()
        report = engine.run(mission, resume=args.resume)
        log(report.summary())
        log(f"wall {time.time() - started:.0f} s")
        if args.report:
            write_report(args.report, mission, report, {"wall_seconds": time.time() - started})
        return 0 if report.ok else 1
    finally:
        session.screenshot(workdir / "final.png")
        if state is not None:
            state.close()
        if xi is not None:
            xi.close()
        session.stop()
        try:
            assert_pristine(session.workdir)
            log("pristine: no console commands, vanilla + DLC only")
        except Exception as exc:  # the audit result belongs in the log either way
            log(f"PRISTINE CHECK FAILED: {exc}")


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("command", choices=("compile", "describe", "sim", "live"))
    ap.add_argument("--through", default="M10", help="last milestone to compile (M1..M10)")
    ap.add_argument("--mission", help="run a saved mission json instead of compiling")
    ap.add_argument("--out", help="write the compiled mission here")
    ap.add_argument("--report", help="write a run report json here")
    ap.add_argument("--journal", help="journal path (sim mode; live mode uses the workdir)")
    ap.add_argument("--oracle", help="oracle dump json to compile against a real map")
    ap.add_argument("--seed", type=int, default=424242, help="model-map seed")
    ap.add_argument("--labs", type=int, default=12, help="lab fleet size to plan for")
    ap.add_argument("--resume", action="store_true", help="skip steps a journal already verified")
    ap.add_argument("--verbose", action="store_true")
    # live-only
    ap.add_argument("--workdir", default="/tmp/fbot-speedrun")
    ap.add_argument("--save", help="save file to play (default: a fresh deterministic map)")
    ap.add_argument("--display", default=":95")
    ap.add_argument("--fresh", action="store_true", help="wipe the workdir first")
    ap.add_argument("--mover", action="store_true", help="use the tick-exact mover for walking")
    ap.add_argument("--research", action="store_true", help="read research from autosaves")
    args = ap.parse_args(argv)
    return {
        "compile": cmd_compile,
        "describe": cmd_describe,
        "sim": cmd_sim,
        "live": cmd_live,
    }[args.command](args)


if __name__ == "__main__":
    sys.exit(main())
