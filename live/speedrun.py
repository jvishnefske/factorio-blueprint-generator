"""The speedrun driver: compile a mission, run it in the simulator or live.

    # THE RUN: no arguments. Creates a fresh map, boots a real game on a
    # private display, and plays towards a rocket launch under supervision,
    # with a progress log and a run report in the run directory.
    python live/speedrun.py

    # FAST MODE (flagged, off by default): the same run at game.speed = N.
    # Types one console command, so achievements are disabled for that game
    # and the report says fast: N, pristine: false (live/fastmode.py).
    python live/speedrun.py --through M3 --fast 8

    # The run is recorded (on by default, --no-video to turn off) to
    # ~/Videos/factorio-speedrun/<run-id>/: run.mp4, run.srt
    # and a copy of report.json (live/video.py); runs are kept until the disk
    # is >90% used, then the oldest go.
    # It is also streamed live (HLS, view-only, http://192.168.1.148:8097/ -
    # live/stream.py, served to a phone through the cluster's ingress);
    # --no-stream turns that off, --no-video turns both off.

    # what the compiler would do, without touching a game
    python live/speedrun.py compile --through M10 --out live/runs/rocket.json
    python live/speedrun.py describe --mission live/runs/rocket.json

    # execute it against the offline model (minutes, not hours)
    python live/speedrun.py sim --through M3 --report live/runs/sim-m3.json

    # execute it against a real achievements-enabled game
    python live/speedrun.py live --through M1 --workdir live/runs/r1
    python live/speedrun.py live --mission live/runs/rocket.json --workdir live/runs/r1 --resume

    # start at a milestone checkpoint a run saved (live/checkpoint.py)
    python live/speedrun.py --from-checkpoint ~/.cache/factorio-bot/checkpoints/M3-run-<stamp>

A live run writes a journal next to the run directory, so `--resume` picks up
after a crash or a restart and skips every step a previous process already
verified (live/engine.py). Both modes end with the same report shape, so a
simulator run and a live run can be compared step by step.
"""

from __future__ import annotations

import argparse
import json
import os
import shutil
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from factorio_bot import gamedata  # noqa: E402
from live import compiler as co  # noqa: E402
from live.awaiting import WAIT_LOG, timed_sleep  # noqa: E402
from live.engine import Engine  # noqa: E402
from live.goals import goal_order  # noqa: E402
from live.mission import Mission  # noqa: E402
from live.perf import provenance  # noqa: E402
from live.runstats import RunStats  # noqa: E402
from live.simworld import CALIBRATION_FILE, SimMap, SimWorld, load_calibration  # noqa: E402
from live.stream import STREAM_PORT  # noqa: E402


def log(msg: str) -> None:
    print(f"[speedrun] {msg}", flush=True)


def load_terrain(args) -> SimMap:
    """The map to compile against: an oracle dump if given, else the model map."""
    if args.oracle:
        db = json.loads(Path(args.oracle).read_text())
        log(f"map from {args.oracle}: {len(db.get('resources', []))} resource tiles")
        return SimMap.from_oracle(db)
    return SimMap.nauvis_like(seed=args.seed, ore=parse_ore(getattr(args, "ore", None)))


def parse_ore(spec: str | None) -> dict[str, int] | None:
    """`iron-ore=600,copper-ore=600` -> per-tile base amounts (finite ore)."""
    if not spec:
        return None
    out: dict[str, int] = {}
    for part in spec.split(","):
        name, _, amount = part.partition("=")
        out[name.strip()] = int(amount)
    return out


def build_mission(args) -> Mission:
    if args.mission:
        mission = Mission.load(args.mission)
        log(f"loaded {mission.name}: {len(mission)} steps")
        return mission
    config = co.Config(labs=args.labs, hand_craft_limit=args.hand_craft_limit)
    if getattr(args, "planner", "default") == "lp":
        from live.buildorder import PlannedCompiler

        compiler = PlannedCompiler(terrain=load_terrain(args), config=config)
    else:
        compiler = co.Compiler(terrain=load_terrain(args), config=config)
    mission = compiler.compile(through=args.through)
    log(f"compiled {mission.name}: {len(mission)} steps")
    for note in mission.meta["notes"]:
        log(f"  {note}")
    if mission.meta["layout_gaps"]:
        log(f"  layout gaps (logistics not routed): {', '.join(mission.meta['layout_gaps'])}")
    return mission


def write_report(path: Path | str, mission: Mission, report, extra: dict | None = None) -> Path:
    from live.routemetric import route_metrics

    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        json.dumps(
            {
                "mission": mission.name,
                "meta": mission.meta,
                "route_metrics": route_metrics(mission),
                "report": report.as_dict(),
                "waits": WAIT_LOG.summary(),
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
    calibration = None
    if getattr(args, "calibrated", None):
        path = None if args.calibrated == "default" else args.calibrated
        calibration = load_calibration(path)
        log(f"calibrated timings ({path or CALIBRATION_FILE}), game speed {args.speed}")
    world = SimWorld(
        gd=gamedata.load(),
        sim_map=load_terrain(args),
        log=log,
        calibration=calibration,
        speed=getattr(args, "speed", 1.0),
    )
    engine = Engine(
        world,
        journal=args.journal,
        log=log if args.verbose else (lambda *_: None),
        clock=lambda: world.time,
        sleep=world.advance,
    )
    started = time.time()
    stats = RunStats(clock=lambda: world.time)
    report = engine.run(mission, resume=args.resume, on_step=stats.on_step)
    summary = stats.as_dict(hand_craft_seconds=world.hand_craft_seconds)
    log(report.summary())
    log(f"milestones (game s): {summary['milestone_end_s']}")
    log(
        f"walking {summary['walk_s']:.0f} s, hand crafting {summary['hand_craft_s']:.0f} s, "
        f"waiting {summary['wait_s']:.0f} s"
    )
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
                "stats": summary,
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

    workdir = run_dir(args.workdir)
    if workdir.exists() and args.fresh:
        shutil.rmtree(workdir)
    workdir.mkdir(parents=True, exist_ok=True)
    save = save_file(args.save) if args.save else create_save(workdir)
    live_save = workdir / "game-save.zip"
    if not live_save.exists():
        shutil.copyfile(save, live_save)

    mission = build_mission(args)
    session = GameSession(
        workdir=workdir / "game",
        save=live_save,
        display=args.display or ":95",
        fbdir=workdir / "fb",
    )
    log("booting the game")
    session.start()
    session.wait_loaded()
    session.ensure_ingame()
    xi = state = None
    try:
        xi = XInput(session.display)
        timed_sleep("speedrun.live.settle", 8, sleep=time.sleep)  # post-boot chunk gen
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

            mover = TickMover(xi, tick, pose, log=log)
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


#: Derived from the game's requirement graph (live/goals.py), as the compiler's.
MILESTONE_ORDER = tuple(goal_order())


def default_workdir(now: float | None = None) -> Path:
    """A fresh run directory under the user's cache (never ~/.factorio)."""
    stamp = time.strftime("%Y%m%d-%H%M%S", time.localtime(now))
    base = Path(os.environ.get("FBOT_RUNS") or Path.home() / ".cache" / "factorio-bot" / "runs")
    return base / f"run-{stamp}"


#: The user's cache tree for this project (run dirs, checkpoints).
CACHE_ROOT = Path.home() / ".cache" / "factorio-bot"


def run_dir(workdir: str | None) -> Path:
    """The run directory: --workdir resolved and kept to the checkout, the cwd or
    the cache tree (it is wiped with --fresh), else a fresh `default_workdir`."""
    if not workdir:
        return default_workdir()
    from factorio_bot.safepath import confined

    return confined(workdir, CACHE_ROOT)


def save_file(save: str) -> Path:
    """--save resolved and kept to the checkout, the cwd or the cache tree."""
    from factorio_bot.safepath import confined

    return confined(save, CACHE_ROOT)


class Tee:
    """A log function that prints and appends to a file, with a wall-clock stamp."""

    def __init__(self, path: Path, echo=print, clock=time.time):
        self.path = Path(path)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self.echo = echo
        self.clock = clock

    def __call__(self, msg: str) -> None:
        line = f"{time.strftime('%H:%M:%S', time.localtime(self.clock()))} {msg}"
        self.echo(line)
        with self.path.open("a") as fh:
            fh.write(line + "\n")


def compile_furthest(
    terrain: SimMap, config: co.Config, through: str, say=log
) -> tuple[Mission, str, str | None]:
    """Compile through `through`, or as far as this map lets the compiler go.

    Returns (mission, the milestone it reaches, why it stops short or None).
    A map the compiler cannot plan all the way to the rocket on is reported,
    loudly and in the run report - the run then plays what *is* planned
    instead of refusing to start.
    """
    order = list(MILESTONE_ORDER)
    if through not in order:
        raise co.CompileError(f"unknown milestone {through!r}; known: {order}")
    wanted = order[: order.index(through) + 1]
    shortfall = None
    while wanted:
        target = wanted[-1]
        try:
            mission = co.Compiler(terrain=terrain, config=config).compile(through=target)
        except (co.CompileError, KeyError, ValueError, IndexError) as exc:
            shortfall = shortfall or f"{target}: {type(exc).__name__}: {exc}"
            say(f"cannot compile through {target} on this map: {type(exc).__name__}: {exc}")
            wanted.pop()
            continue
        return mission, target, shortfall
    raise co.CompileError(f"nothing compiles on this map ({shortfall})")


def make_craftable(gd, researched=frozenset()):
    """`craftable(item, inventory)`: can the character hand craft it right now?"""
    from factorio_bot import techstate

    def craftable(item: str, inventory: dict[str, int]) -> bool:
        tech = techstate.TechState(gd=gd, researched=frozenset(researched))
        try:
            boot = co.handcraft(gd, tech, {item: 1}, stock=dict(inventory))
        except co.CompileError:
            return False
        return bool(boot.crafts) and not (boot.smelt or boot.mine or boot.missing)

    return craftable


def start_recorder(args, workdir: Path, say):
    """The run's video recorder, started - or None (``--no-video``, or it failed).

    Recording is on by default and can never stop a run: the capture is a
    separate process, and whatever goes wrong with it is a line in the log.
    """
    if getattr(args, "no_video", False):
        say("[speedrun] --no-video: this run is not recorded")
        return None
    try:
        from live.video import RunRecorder, video_root

        root = Path(args.video_dir) if getattr(args, "video_dir", None) else video_root()
        live = not getattr(args, "no_stream", False)
        if not live:
            say("[speedrun] --no-stream: no live view of this run")
        recorder = RunRecorder(
            workdir / "fb" / "Xvfb_screen0",
            workdir.name,
            root=root,
            log=say,
            # scratch beside the run's own files - not in the video archive
            stream_dir=workdir / "stream" if live else None,
            stream_bind=getattr(args, "stream_bind", None),
            stream_port=getattr(args, "stream_port", None) or STREAM_PORT,
            stream_allow=getattr(args, "stream_allow", None),
        )
        return recorder if recorder.start() else None
    except Exception as exc:  # no video is better than no run
        say(f"[speedrun] no video for this run: {exc!r}")
        return None


def trace_seed(args) -> int | None:
    """The map seed a trace header records: ``--trace-seed``, else the fresh map's own seed;
    None (unknown) for a run on a caller's ``--save`` that did not say."""
    from live.lab import SEED

    given = getattr(args, "trace_seed", None)
    if given is not None:
        return int(given)
    return None if getattr(args, "save", None) else SEED


def start_trace(args, workdir: Path, mission, fast, recorder, radius, resumed_from, say):
    """The run's training-trace recorder (az/traces/gui.py), or None (``--no-trace``, or it
    could not start).

    On by default, and it can never stop or steer a run: it is an engine observer that is
    shown the views the engine reads anyway and writes them on its own thread.
    """
    if getattr(args, "no_trace", False):
        say("[speedrun] --no-trace: this run is not recorded as a training trace")
        return None
    from az.traces import gui
    from factorio_bot.safepath import SCRATCH_ROOT, confined

    raw_dir = getattr(args, "trace_dir", None)
    root = confined(raw_dir, CACHE_ROOT, SCRATCH_ROOT) if raw_dir else gui.traces_root()
    try:
        trace_dir = gui.next_part(root, workdir.name)
        tracer = gui.open_trace(
            trace_dir,
            run_id=trace_dir.name,
            seed=trace_seed(args),
            speed=float(fast.speed) if fast is not None else 1.0,
            pristine=fast is None and (resumed_from is None or bool(resumed_from.get("pristine"))),
            mission=mission,
            through=args.through,
            radius=radius,
            video=(lambda: gui.video_link(recorder)) if recorder is not None else None,
            resumed_from=resumed_from,
        )
        say(f"[speedrun] training trace: {trace_dir}")
        return tracer
    except Exception as exc:  # no trace is better than no run
        say(f"[speedrun] no training trace for this run: {exc!r}")
        return None


def finish_trace(tracer, report_path: Path, say) -> None:
    """Close the trace with the run's report as its final record; never raises."""
    if tracer is None:
        return
    try:
        from az.traces import gui

        report = json.loads(report_path.read_text()) if report_path.exists() else {}
        tracer.close(gui.final_from_report(report))
        say(
            f"[speedrun] training trace closed: {tracer.writer.n_steps} steps, "
            f"{tracer.writer.n_snapshots} snapshots, recorder cost on the bot's thread "
            f"{tracer.overhead()['bot_thread_s']} s"
        )
    except Exception as exc:
        say(f"[speedrun] the training trace did not close cleanly: {exc!r}")


def vision_wanted(args) -> bool:
    """`--vision-check`, or ``FBOT_VISION_CHECK=1`` in the environment."""
    return bool(getattr(args, "vision_check", False)) or os.environ.get("FBOT_VISION_CHECK") == "1"


def vision_checker(args, grab, out_dir: Path, say):
    """The OpenCV ground-truth checker, or its do-nothing stand-in.

    Off by default: the run decides and verifies from memory. When asked for
    it cross-checks memory against the screen and counts what it finds in
    the run report; when asked for *and OpenCV is not importable* it says so
    and the run goes on without it - vision is a witness, not a sensor.
    """
    from live.visioncheck import make_checker

    wanted = vision_wanted(args)
    checker = make_checker(wanted, grab, out_dir, log=say)
    summary = checker.summary()
    if wanted and not summary.get("enabled"):
        say(f"[speedrun] vision check asked for but not running: {summary.get('reason')}")
    elif wanted:
        say(f"[speedrun] vision check on: disagreements are saved under {out_dir}")
    return checker


def recorder_observer(recorder):
    """Supervisor events -> the status line burned into the video."""
    if recorder is None:
        return None
    reached: list[str] = []

    def observe(event: str, step, result=None) -> None:
        if event == "milestone":
            reached.append(step.milestone)
        label = step.milestone or "-"
        if reached:
            label += f" (reached {reached[-1]})"
        recorder.status(step=step.describe()[:90], milestone=label)

    return observe


def fast_mode(args):
    """`--fast N` -> a FastMode record, or None: the default, pristine run."""
    from live.fastmode import FastMode, validate_speed

    speed = validate_speed(getattr(args, "fast", None))
    return None if speed is None else FastMode(speed)


def run_fields(fast, pristine: bool | None) -> dict:
    """The report's fast-mode fields: ``fast``, ``pristine`` (and the details)."""
    if fast is not None:
        return fast.report()  # pristine is False: a console command was typed
    return {"fast": None, "pristine": pristine}


def audit_verdict(fast, audit_error: str | None) -> tuple[bool, str]:
    """(pristine, log line) from the log audit and the run's mode.

    The audit greps the game's logs, and a GUI game does not log a console
    command (seen on run-20261212-202530: 80 commands typed, audit clean). So
    a fast run is never pristine whatever the audit says; the default run
    types none (tested) and the audit is the check on everything else.
    """
    if fast is not None:
        seen = (
            f"the log audit found: {audit_error}"
            if audit_error
            else ("the log audit cannot see commands typed into a GUI game")
        )
        return False, (
            f"fast mode: not pristine - {fast.commands} console commands typed "
            f"(game.speed={fast.speed}); {seen}"
        )
    if audit_error:
        return False, f"PRISTINE CHECK FAILED: {audit_error}"
    return True, "pristine: no console commands in the logs, vanilla + DLC only"


def stamp_report(path: Path, fields: dict, say=log) -> None:
    """Merge `fields` into a report already on disk (the audit runs after it)."""
    path = Path(path)
    try:
        report = json.loads(path.read_text())
    except (OSError, ValueError) as exc:
        say(f"[speedrun] could not add {sorted(fields)} to {path}: {exc}")
        return
    report.update(fields)
    path.write_text(json.dumps(report, indent=1))


#: Game seconds the end of a run waits for the autosave its last checkpoint
#: needs: the autosave interval (2 game minutes) and some slack.
CHECKPOINT_WAIT_GAME_S = 150.0


def compile_config(config: co.Config) -> dict:
    """The parts of a Config a run sets, as json (mission.meta["config"])."""
    return {
        "labs": config.labs,
        "start_inventory": dict(config.start_inventory),
        "hand_craft_limit": config.hand_craft_limit,
    }


def chain_observers(*observers):
    """One supervisor observer calling each of `observers` (None ones skipped)."""
    live = [o for o in observers if o is not None]

    def observe(event: str, step, result=None) -> None:
        for o in live:
            o(event, step, result)

    return observe


def seed_from_checkpoint(args, workdir: Path, fast, say) -> dict:
    """`--from-checkpoint DIR`: recompile with today's compiler, seed `workdir`.

    Returns the checkpoint's metadata (its ``dir`` and ``pristine`` go into the
    report). Raises when the checkpoint is incomplete, from a fast run while
    this one is not (the save keeps game.speed), or when the milestones it
    reached are compiled differently now (live/checkpoint.prepare_resume).
    """
    from live import checkpoint as ck

    src = Path(args.from_checkpoint)
    meta = ck.load_checkpoint(src)
    if meta.get("fast") and fast is None:
        raise ck.CheckpointError(
            f"it was saved by a fast run (game.speed={meta['fast']}, kept in the save); "
            f"pass --fast {meta['fast']}"
        )
    cfg = meta.get("config")
    if not cfg:
        raise ck.CheckpointError("it records no compile config (made before checkpoints had one)")
    config = co.Config(
        labs=cfg["labs"],
        start_inventory=dict(cfg["start_inventory"]),
        hand_craft_limit=cfg["hand_craft_limit"],
    )
    terrain = SimMap.from_oracle(json.loads((src / ck.MAP).read_text()))
    say(f"[speedrun] recompiling through {args.through} for checkpoint {src.name}")
    mission, reached, shortfall = compile_furthest(terrain, config, args.through, say)
    mission.meta["plan"] = {
        "asked_through": args.through,
        "planned_through": reached,
        "plan_shortfall": shortfall,
        "hand_craft_limit_s": config.hand_craft_limit,
    }
    mission.meta["config"] = compile_config(config)
    plan = ck.prepare_resume(src, mission)
    ck.seed_workdir(src, workdir, plan)
    say(
        f"[speedrun] starting at checkpoint {src.name}: {meta['milestone']} of run "
        f"{meta['run_id']}; {len(plan.keep)} steps already verified "
        f"(milestones {', '.join(plan.reached)}), {len(mission) - len(plan.keep)} to play"
    )
    if plan.dropped:
        say(
            f"[speedrun] {len(plan.dropped)} verified steps after the checkpoint are "
            f"compiled differently now and will be played again: {plan.dropped[:5]}"
        )
    return {
        "dir": str(src),
        "milestone": meta["milestone"],
        "run_id": meta["run_id"],
        "fast": meta.get("fast"),
        "pristine": bool(meta.get("pristine")),
        "skipped_steps": len(plan.keep),
    }


def cmd_run(args) -> int:
    """The default command: a supervised run from a fresh map towards a launch."""
    from live.lab import create_save
    from live.oracle import assert_pristine, dump_map
    from live.rig import LiveRig
    from live.supervisor import Supervisor

    workdir = run_dir(args.workdir)
    if workdir.exists() and args.fresh:
        shutil.rmtree(workdir)
    workdir.mkdir(parents=True, exist_ok=True)
    say = Tee(workdir / "run.log")
    report_path = Path(args.report) if args.report else workdir / "report.json"
    say(f"[speedrun] run directory {workdir}")
    say(f"[speedrun] progress log {workdir / 'run.log'}, report {report_path}")
    fast = fast_mode(args)
    if fast is not None:
        say(
            f"[speedrun] FAST MODE: game.speed={fast.speed} through the console; achievements "
            "are disabled for this game and the report will say pristine: false"
        )
    free_gb = shutil.disk_usage(workdir).free / 1e9
    if free_gb < 2.0:
        say(f"[speedrun] only {free_gb:.1f} GB free under {workdir}; refusing to start")
        return 2

    resumed_from = None
    if getattr(args, "from_checkpoint", None):
        try:
            resumed_from = seed_from_checkpoint(args, workdir, fast, say)
        except Exception as exc:  # refuse before booting anything
            say(f"[speedrun] cannot start from checkpoint {args.from_checkpoint}: {exc}")
            return 2
    if resumed_from:
        save = workdir / "game-save.zip"
    elif args.save:
        save = save_file(args.save)
    else:
        save = create_save(workdir)
    live_save = workdir / "game-save.zip"
    if not live_save.exists():
        shutil.copyfile(save, live_save)

    mission_path = workdir / "mission.json"
    map_path = workdir / "map.json"
    if map_path.exists():
        map_db = json.loads(map_path.read_text())
    else:
        say("[speedrun] reading the map through the oracle (on a copy of the save)")
        map_db = dump_map(
            save,
            workdir / "oracle",
            radius=args.radius,
            trees_cap=20000,
            rocks_cap=2000,
            water_cap=20000,
        )
        map_path.write_text(json.dumps(map_db))
    terrain = SimMap.from_oracle(map_db)

    recorder = start_recorder(args, workdir, say)
    rig = LiveRig(
        workdir, display=args.display, log=say, fast=fast, alt_mode=getattr(args, "alt_mode", False)
    )
    checker = vision_checker(args, rig.grab, workdir / "vision", say)
    rig.vision = checker if checker.summary().get("enabled") else None
    outcome = None
    tracer = None
    plan = {"asked_through": args.through}
    try:
        # A resumed run continues the game it was playing, not the fresh map.
        from live.rig import newest_autosave

        resume_save = newest_autosave(workdir / "game") if mission_path.exists() else None
        if resume_save is not None:
            from live.supervisor import rollback_journal

            copy = workdir / "resume-start.zip"
            shutil.copyfile(resume_save, copy)
            rolled = rollback_journal(workdir / "journal.jsonl", resume_save.stat().st_mtime)
            say(f"[speedrun] resuming from {resume_save.name}; {rolled} steps rolled back")
            rig.boot(copy)
        else:
            rig.boot(live_save)
        if recorder is not None:
            recorder.follow_tick(lambda: rig.suite.tick.read() if rig.suite else None)
            if fast is not None:
                recorder.status(speed=fast.speed)

        if mission_path.exists():
            mission = Mission.load(mission_path)
            say(f"[speedrun] resuming {mission.name}: {len(mission)} steps")
            plan.update(mission.meta.get("plan", {}))
        else:
            inventory = rig.state.read_inventory()
            say(f"[speedrun] starting inventory, from memory: {inventory}")
            config = co.Config(
                labs=args.labs,
                start_inventory=dict(inventory),
                hand_craft_limit=args.hand_craft_limit,
            )
            say(f"[speedrun] compiling the run through {args.through} (minutes for M10)")
            mission, reached, shortfall = compile_furthest(terrain, config, args.through, say)
            plan.update(
                planned_through=reached,
                plan_shortfall=shortfall,
                hand_craft_limit_s=config.hand_craft_limit,
            )
            mission.meta["plan"] = dict(plan)
            mission.meta["config"] = compile_config(config)
            mission.save(mission_path)
            say(f"[speedrun] compiled {mission.name}: {len(mission)} steps through {reached}")
            if mission.meta.get("layout_gaps"):
                say(
                    "[speedrun] layout gaps (logistics not routed, will not flow live): "
                    + ", ".join(mission.meta["layout_gaps"])
                )

        rig.backend.cheap_inserts = args.cheap_inserts == "on"
        rig.backend.half_transfer = args.half_transfer == "on"
        tracer = start_trace(
            args, workdir, mission, fast, recorder, rig.backend.radius, resumed_from, say
        )
        # Waits, their polls and their timeouts are game time (live/gameclock.py).
        engine = Engine(
            rig.backend,
            journal=workdir / "journal.jsonl",
            log=say,
            clock=rig.clock.game,
            sleep=rig.clock.sleep_game,
            observer=tracer,
        )

        def extra() -> dict:
            progress = getattr(rig.research, "progress", None) or {}
            return {
                **provenance(args),
                "plan": plan,
                "workdir": str(workdir),
                "game_state": {
                    "source": "newest autosave, read through the oracle on a copy",
                    "ticks": progress.get("ticks"),
                    "researched": progress.get("researched"),
                    "researching": progress.get("current"),
                    "rockets_launched": progress.get("rockets_launched"),
                    "finished": progress.get("finished"),
                },
                "game_boots": rig.boots,
                "gui_state_source": getattr(rig.gui, "source", None),
                "vision_check": checker.summary(),
                "clock": rig.clock.describe(),
                "waits": WAIT_LOG.summary(),
                # shared list: rows are appended as steps run, read at write time
                "insert_steps": rig.backend.insert_stats,
                "cheap_inserts": args.cheap_inserts == "on",
                **run_fields(fast, None),
                "from_checkpoint": resumed_from,
            }

        from live.checkpoint import Checkpointer, checkpoint_root

        checkpointer = Checkpointer(
            workdir,
            Path(args.checkpoints) if getattr(args, "checkpoints", None) else checkpoint_root(),
            info={
                "fast": fast.speed if fast is not None else None,
                # the audit runs at the end; a fast run (or one resumed from
                # a non-pristine checkpoint) is non-pristine whatever it says
                "pristine": fast is None
                and (resumed_from is None or bool(resumed_from.get("pristine"))),
                "from_checkpoint": (resumed_from or {}).get("dir"),
            },
            log=say,
        )

        supervisor = Supervisor(
            engine,
            mission,
            suite=rig.suite,
            rig=rig,
            craftable=make_craftable(gamedata.load()),
            report_path=report_path,
            extra=extra,
            observer=chain_observers(
                recorder_observer(recorder),
                checkpointer.observe,
                tracer.on_supervisor if tracer is not None else None,
            ),
            log=say,
        )
        outcome = supervisor.run(resume=True)
        # The run stops right after its last milestone; its checkpoint needs
        # the game's next autosave (every 2 game minutes).
        checkpointer.flush(timeout=CHECKPOINT_WAIT_GAME_S, sleep=rig.clock.sleep_game)
        say(f"[speedrun] {outcome.summary()}")
    except KeyboardInterrupt:
        say(f"[speedrun] interrupted; the report so far is in {report_path}")
        return 130
    finally:
        rig.close()
        audit_error = None
        try:
            assert_pristine(workdir / "game")
        except Exception as exc:  # the audit result belongs in the log either way
            audit_error = str(exc)
        pristine, line = audit_verdict(fast, audit_error)
        if resumed_from is not None and not resumed_from.get("pristine"):
            pristine = False
            line += f"; resumed from a non-pristine checkpoint ({resumed_from.get('dir')})"
        say(f"[speedrun] {line}")
        if report_path.exists():
            stamp_report(report_path, run_fields(fast, pristine), say)
        if recorder is not None:
            recorder.stop()
            recorder.finish(report_path)
        finish_trace(tracer, report_path, say)
    say(f"[speedrun] report written to {report_path}")
    return 0 if outcome is not None and outcome.launched else 1


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument(
        "command",
        nargs="?",
        default="run",
        choices=("run", "compile", "describe", "sim", "live"),
        help="default: run (fresh map, real game, supervised, towards a rocket launch)",
    )
    ap.add_argument("--through", default="M10", help="last milestone to compile (M1..M10)")
    ap.add_argument("--mission", help="run a saved mission json instead of compiling")
    ap.add_argument("--out", help="write the compiled mission here")
    ap.add_argument("--report", help="write a run report json here")
    ap.add_argument("--journal", help="journal path (sim mode; live mode uses the workdir)")
    ap.add_argument("--oracle", help="oracle dump json to compile against a real map")
    ap.add_argument("--seed", type=int, default=424242, help="model-map seed")
    ap.add_argument(
        "--ore",
        help="finite ore on the model map: per-tile base amounts, e.g. iron-ore=600,coal=900 "
        "(default: unbounded)",
    )
    ap.add_argument("--labs", type=int, default=12, help="lab fleet size to plan for")
    ap.add_argument(
        "--hand-craft-limit",
        type=float,
        default=co.Config.hand_craft_limit,
        metavar="S",
        help="after automation, hand-craft a shopping item only if it takes <= S seconds; "
        "longer ones are made in an assembler cell (default %(default)s)",
    )
    ap.add_argument(
        "--no-hand-craft-limit",
        dest="hand_craft_limit",
        action="store_const",
        const=None,
        help="hand-craft everything, as before the policy",
    )
    ap.add_argument(
        "--planner",
        choices=("default", "lp"),
        default="default",
        help="build order after M3: the fixed milestone order (default) or the MILP "
        "build-order planner (live/buildorder.py)",
    )
    ap.add_argument(
        "--calibrated",
        nargs="?",
        const="default",
        metavar="PATH",
        help="sim: time every action as the live bot was measured to "
        "(live/data/sim-calibration.json, or PATH; live/CALIBRATION.md)",
    )
    ap.add_argument(
        "--speed",
        type=float,
        default=1.0,
        help="sim with --calibrated: the game.speed of the run modelled (--fast N live)",
    )
    ap.add_argument(
        "--cheap-inserts",
        choices=("on", "off"),
        default="off",
        help="live: land inserts inside a tolerance with stack transfers and one read-back (C12)",
    )
    ap.add_argument(
        "--half-transfer",
        choices=("on", "off"),
        default="off",
        help="with --cheap-inserts: also use ctrl+right (half stack); unproven live",
    )
    ap.add_argument("--resume", action="store_true", help="skip steps a journal already verified")
    ap.add_argument("--verbose", action="store_true")
    # live-only
    ap.add_argument("--workdir", help="run directory (default: a new one under the user cache)")
    ap.add_argument("--radius", type=int, default=300, help="tiles of map the oracle reads")
    ap.add_argument("--save", help="save file to play (default: a fresh deterministic map)")
    ap.add_argument("--display", help="X display for the private Xvfb (default: a free one)")
    ap.add_argument("--fresh", action="store_true", help="wipe the workdir first")
    ap.add_argument(
        "--alt-mode",
        action="store_true",
        help="turn alt mode (entity-info icons over machines) on after every boot, "
        "so the recording shows what each machine is doing; one key press, "
        "checked against the HUD's ALT button",
    )
    ap.add_argument(
        "--from-checkpoint",
        metavar="DIR",
        help="start at a milestone checkpoint (live/checkpoint.py) in a new run directory, "
        "playing today's compiled mission from there",
    )
    ap.add_argument(
        "--checkpoints",
        metavar="DIR",
        help="where milestone checkpoints are written (default $FBOT_CHECKPOINTS or "
        "~/.cache/factorio-bot/checkpoints)",
    )
    ap.add_argument("--mover", action="store_true", help="use the tick-exact mover for walking")
    ap.add_argument("--research", action="store_true", help="read research from autosaves")
    ap.add_argument(
        "--no-video",
        action="store_true",
        help="do not record the run (and so no live view either: it taps the recording)",
    )
    ap.add_argument(
        "--no-stream",
        action="store_true",
        help="record the run but do not serve a live view of it",
    )
    ap.add_argument(
        "--stream-bind",
        help="address the live view listens on (default $FBOT_STREAM_BIND or 192.168.1.148)",
    )
    ap.add_argument("--stream-port", type=int, default=STREAM_PORT, help="live view port")
    ap.add_argument(
        "--stream-allow",
        action="append",
        metavar="CIDR",
        help="only serve the live view to clients in this network (repeatable)",
    )
    ap.add_argument(
        "--vision-check",
        action="store_true",
        help="cross-check memory against the screen with OpenCV (also FBOT_VISION_CHECK=1)",
    )
    ap.add_argument("--video-dir", help="where run videos go (default ~/Videos/factorio-speedrun)")
    ap.add_argument(
        "--no-trace",
        action="store_true",
        help="do not record the run as a training trace (az/traces/gui.py; on by default)",
    )
    ap.add_argument(
        "--trace-dir",
        help="where training traces go (default $FBOT_TRACES or ~/.cache/factorio-bot/traces)",
    )
    ap.add_argument(
        "--trace-seed",
        type=int,
        help="map seed for the trace header (default: the fresh map's; give it with --save)",
    )
    ap.add_argument(
        "--fast",
        type=int,
        default=None,
        metavar="N",
        help="FAST MODE (run only): game.speed=N via the console; disables achievements, "
        "the report says pristine: false. Default: off, no console command",
    )
    args = ap.parse_args(argv)
    if args.from_checkpoint and args.command != "run":
        ap.error("--from-checkpoint is only for the run command")
    if args.fast is not None and args.command != "run":
        ap.error("--fast is only for the run command")
    if args.fast is not None:
        try:
            fast_mode(args)
        except ValueError as exc:
            ap.error(str(exc))
    return {
        "run": cmd_run,
        "compile": cmd_compile,
        "describe": cmd_describe,
        "sim": cmd_sim,
        "live": cmd_live,
    }[args.command](args)


if __name__ == "__main__":
    sys.exit(main())
