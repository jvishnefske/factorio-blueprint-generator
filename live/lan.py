"""Play the speedrun mission over the LAN: no game window, no input injection.

    python -m live.lan run --through M3 --bind lan --port 34297

Boots a pristine headless server on this host (stdin closed, bound to the LAN address, its
own private write directory), joins it as a protocol-only client (live/netclient.py), reads
the world back from the server's memory (live/netstate.py), and runs the compiled mission
through the same engine and supervisor as the GUI bot (live/engine.py, live/supervisor.py)
with the network backend (live/netexec.py). Everything it needs is under one run
directory; the report is written beside it in the format of the GUI runs.

live/LAN.md has the commands and what each part was seen to do.
"""

from __future__ import annotations

import argparse
import json
import os
import shutil
import signal
import subprocess
import sys
import time
from pathlib import Path
from typing import Any, Protocol, runtime_checkable

from factorio_bot.safepath import SCRATCH_ROOT, confined
from live.livenav import LiveNav
from live.netpower import building_size

ROOT_ENV = "FBOT_LAN_ROOT"
#: Resource tiles the oracle reads (radius in tiles around the spawn).
MAP_RADIUS = 300
#: Milestone checkpoints of the LAN bot share this much disk (the owner's cap).
CHECKPOINT_CAP_BYTES = 2 * 1024**3


def lan_root() -> Path:
    env = os.environ.get(ROOT_ENV)
    if env:
        return Path(env).expanduser().resolve()
    return (Path.home() / ".hermes" / "cache" / "scratch" / "fbot-lan").resolve()


def git_head(repo: Path) -> str | None:
    try:
        out = subprocess.run(
            ["git", "-C", str(repo), "rev-parse", "HEAD"],
            capture_output=True,
            text=True,
            timeout=10,
        )
    except (OSError, subprocess.SubprocessError):
        return None
    return out.stdout.strip() or None if out.returncode == 0 else None


def _interrupt(signum, frame):
    raise KeyboardInterrupt


@runtime_checkable
class Observer(Protocol):
    """Passive hook for observing a LAN bot run (steps, per-tick CRCs, session lifecycle).

    Pass an instance to :func:`run` or :func:`main` so external tools (such as the trace
    recorder) can observe steps, ticks, and session events without monkey-patching
    ``Engine`` or ``NetSession``. Exceptions raised by observer callbacks are caught and
    logged so observation never perturbs the run.
    """

    def on_step_start(self, step: Any) -> None:
        """Called before the engine runs `step`."""

    def on_step_end(self, step: Any, result: Any) -> None:
        """Called after `step` with what it returned."""

    def on_tick(self, tick: int, crc: int) -> None:
        """Called for each game tick with the CRC the server sent for it."""

    def on_session_event(self, event: str, payload: dict[str, Any]) -> None:
        """Called on a session lifecycle event (connect, join, drop, ...) with its details."""


def notify_observer(observer: object | None, method: str, *args: Any, log=None) -> None:
    """Invoke an optional observer callback, catching and logging any error."""
    if observer is None:
        return
    fn = getattr(observer, method, None)
    if fn is None:
        return
    try:
        fn(*args)
    except Exception as exc:
        if log is not None:
            log(f"[observer] {method} raised {type(exc).__name__}: {exc}")


def compose_crc_sink(crc_log, observer: object | None, log=None):
    """Return `crc_log` unchanged when unobserved, else also notify `observer.on_tick`."""
    if observer is None or getattr(observer, "on_tick", None) is None:
        return crc_log

    def sink(tick: int, crc: int) -> None:
        crc_log(tick, crc)
        notify_observer(observer, "on_tick", tick, crc, log=log)

    return sink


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


class NetTick:
    """``tick.read()`` for the supervisor's notes: the server tick the client last saw."""

    def __init__(self, session):
        self.session = session

    def read(self) -> int:
        tick = self.session.tick
        if tick is None:
            raise RuntimeError("no tick yet")
        return tick


class NetSuite:
    """The slice of the GUI bot's sensor suite the supervisor uses: a tick and a health check."""

    def __init__(self, session, verbs):
        self.session = session
        self.verbs = verbs
        self.tick = NetTick(session)

    def ensure(self) -> bool:
        self.session.ensure()
        return True

    def release_keys(self) -> None:
        self.verbs.stop_walking()

    def precheck(self) -> bool:
        return self.session.ensure() or True


def oracle_map(root: Path, seed: int, say) -> dict:
    """The map the mission is compiled against: the oracle's read of a copy of the seed's
    fresh save (the very map the server serves), cached under the LAN root."""
    from live import netserver, oracle

    root = confined(root, SCRATCH_ROOT)
    seed = int(seed)
    cache = root / "map" / f"map-{seed}-r{MAP_RADIUS}.json"
    if cache.exists():
        return json.loads(cache.read_text())
    template = netserver.ensure_template(netserver.default_root(), seed)
    say(f"[lan] reading the map through the oracle ({template.name}, radius {MAP_RADIUS})")
    db = oracle.dump_map(
        template,
        root / "map" / f"oracle-{seed}",
        radius=MAP_RADIUS,
        trees_cap=20000,
        rocks_cap=2000,
        water_cap=20000,
    )
    cache.parent.mkdir(parents=True, exist_ok=True)
    cache.write_text(json.dumps(db))
    return db


def await_control(session, verbs, state, say, timeout: float = 60.0) -> float:
    """The freeplay character ignores input for the first seconds after joining (PROTOCOL.md
    section 7): nudge it until the position in memory moves; returns the seconds waited."""
    t0 = time.monotonic()
    start = state.character_position()
    while time.monotonic() - t0 < timeout:
        session.ensure()
        c = session.client
        c.schedule(c.next_closure_tick + 2, 67, (0.9999, 0.0))
        c.schedule(c.next_closure_tick + 6, 1)
        session.flush()
        time.sleep(0.2)
        now = state.character_position()
        if now is not None and start is not None and abs(now[0] - start[0]) > 0.3:
            waited = time.monotonic() - t0
            say(f"[lan] the character answers after {waited:.1f} s")
            return waited
    raise RuntimeError("the character never answered input")


def run(args, observer: Observer | None = None) -> int:
    from factorio_bot import gamedata
    from live import checkpoint, netserver
    from live import compiler as co
    from live.checkpoint import Checkpointer
    from live.engine import Engine
    from live.mission import Mission
    from live.netclient import CrcLog
    from live.netexec import NetBackend
    from live.netmove import NetMover
    from live.netsession import NetSession
    from live.netstate import ServerState
    from live.netverbs import SYM_TECH_INDEX, Verbs
    from live.oracle import assert_pristine
    from live.servermem import SYM_ITEM_INDEX, SYM_RECIPE_INDEX, prototype_ids
    from live.simworld import SimMap
    from live.speedrun import compile_config, compile_furthest, make_craftable
    from live.supervisor import Supervisor

    checkpoint.CHECKPOINT_CAP_BYTES = CHECKPOINT_CAP_BYTES
    # `kill` (SIGTERM) and a backgrounded run's ignored Ctrl-C must still stop the server.
    signal.signal(signal.SIGTERM, _interrupt)
    signal.signal(signal.SIGINT, _interrupt)
    root = lan_root()
    stamp = time.strftime("%Y%m%d-%H%M%S")
    workdir = (
        confined(args.workdir, SCRATCH_ROOT, root)
        if args.workdir
        else root / "runs" / f"run-{stamp}"
    )
    if workdir.exists() and args.fresh:
        shutil.rmtree(workdir)
    workdir.mkdir(parents=True, exist_ok=True)
    say = Tee(workdir / "run.log")
    report_path = workdir / "report.json"
    free_gb = shutil.disk_usage(workdir).free / 1e9
    if free_gb < 8.0:
        say(f"[lan] only {free_gb:.1f} GB free; refusing to start below 8 GB")
        return 2
    bind = netserver.lan_address() if args.bind == "lan" else args.bind
    say(f"[lan] run directory {workdir}; server on {bind}:{args.port}")

    resumed_from = None
    if args.from_checkpoint:
        try:
            resumed_from = seed_from_checkpoint(args, workdir, say)
        except Exception as exc:  # refuse before booting anything
            say(f"[lan] cannot start from checkpoint {args.from_checkpoint}: {exc}")
            return 2
        args.save = str(workdir / "game-save.zip")
    if args.resume_from:
        try:
            resumed_from = seed_from_run(args, workdir, say)
        except Exception as exc:  # refuse before booting anything
            say(f"[lan] cannot resume run {args.resume_from}: {exc}")
            return 2
        args.save = str(workdir / "game-save.zip")
    map_db = oracle_map(root, args.seed, say)
    (workdir / "map.json").write_text(json.dumps(map_db))  # checkpoints carry the compiler's map
    terrain = SimMap.from_oracle(map_db)
    water = {(w["x"], w["y"]) for w in map_db.get("water", [])}

    settings = netserver.server_settings(f"fbot-lan-{stamp}")
    settings["autosave_interval"] = args.autosave_minutes
    settings["autosave_slots"] = 3
    whitelist = (
        None
        if getattr(args, "no_whitelist", False)
        else ["netbot", *getattr(args, "allow_player", ())]
    )
    server = netserver.PristineServer(
        root=root,
        name=workdir.name,
        port=args.port,
        seed=args.seed,
        settings=settings,
        bind=bind,
        run_dir=workdir / "game",
        save=confined(args.save, SCRATCH_ROOT, root) if args.save else None,
        whitelist=whitelist,
    )
    crc_log = CrcLog(workdir / "crc.bin")  # (tick, server state hash) for every tick of the run
    on_session_event = (
        None
        if observer is None
        else (
            lambda ev, payload: notify_observer(observer, "on_session_event", ev, payload, log=say)
        )
    )
    session = NetSession(
        (bind, args.port),
        "netbot",
        log=say,
        crc_sink=compose_crc_sink(crc_log, observer, log=say),
        on_event=on_session_event,
    )
    state = None
    outcome = None
    plan: dict = {"asked_through": args.through}
    try:
        say("[lan] starting the server")
        server.start()
        say(f"[lan] server pid {server.pid}")
        notify_observer(
            observer,
            "on_session_event",
            "server_started",
            {
                "pid": server.pid,
                "bind": bind,
                "port": args.port,
                "seed": args.seed,
                "workdir": str(workdir),
            },
            log=say,
        )
        session.connect()
        say(f"[lan] joined as peer {session.client.peer_id} at tick {session.tick}")
        time.sleep(1.0)
        state = ServerState.attach(
            server.pid,
            tick=lambda: session.tick,  # the session's client changes when it rejoins
            offsets_cache=root / "state-offsets.json",
            log=say,
        )
        items = prototype_ids(state.mem, SYM_ITEM_INDEX)
        recipes = prototype_ids(state.mem, SYM_RECIPE_INDEX)
        techs = prototype_ids(state.mem, SYM_TECH_INDEX)
        verbs = Verbs(session, items, recipes, techs)
        waited = await_control(session, verbs, state, say)

        mission_path = workdir / "mission.json"
        if mission_path.exists():
            mission = Mission.load(mission_path)
            say(f"[lan] resuming {mission.name}: {len(mission)} steps")
            plan.update(mission.meta.get("plan", {}))
        else:
            inventory = state.read_inventory()
            say(f"[lan] starting inventory, from memory: {inventory}")
            config = co.Config(
                labs=args.labs,
                start_inventory=dict(inventory),
                hand_craft_limit=args.hand_craft_limit,
            )
            say(f"[lan] compiling the run through {args.through}")
            mission, reached, shortfall = compile_furthest(terrain, config, args.through, say)
            plan.update(planned_through=reached, plan_shortfall=shortfall)
            mission.meta["plan"] = dict(plan)
            mission.meta["config"] = compile_config(config)
            mission.save(mission_path)
            say(f"[lan] compiled {mission.name}: {len(mission)} steps through {reached}")

        from live.netresearch import NetResearch

        research = (
            NetResearch(server.dir, port=args.oracle_port, log=say) if args.research else None
        )
        size_of = building_size(gamedata.load())
        mover = NetMover(session, state.character_position, log=say)
        nav = _Nav(mover, state, water, size_of, say)
        backend = NetBackend(
            session, verbs, state, nav, research=research, log=say, water=frozenset(water)
        )
        engine = Engine(backend, journal=workdir / "journal.jsonl", log=say, observer=observer)
        checkpointer = Checkpointer(
            workdir,
            confined(args.checkpoints, SCRATCH_ROOT, root)
            if args.checkpoints
            else root / "checkpoints",
            info={"fast": None, "pristine": True, "client": "protocol-only", "lan": True},
            log=say,
        )

        def extra() -> dict:
            from live.routemetric import route_metrics

            progress = getattr(research, "progress", None) or {}
            return {
                "lan": {
                    "bind": bind,
                    "port": args.port,
                    "client": "protocol-only (no game window, no input injection)",
                    "state_source": "server process memory, read-only",
                    "first_control_after_s": round(waited, 1),
                    "joins": session.joins,
                    "rejoins": session.rejoins,
                },
                "commit": git_head(Path(__file__).resolve().parent.parent),
                "plan": plan,
                "route_metrics": route_metrics(mission),
                "workdir": str(workdir),
                "game_state": {
                    "source": "newest autosave, read through the oracle on a copy",
                    "researched": progress.get("researched"),
                    "researching": progress.get("current"),
                    "rockets_launched": progress.get("rockets_launched"),
                },
                "fast": None,
                "deviations": backend.deviations,
                "resumed_from": resumed_from,
            }

        def watch(event, step, result=None):
            checkpointer.observe(event, step, result)

        supervisor = Supervisor(
            engine,
            mission,
            suite=NetSuite(session, verbs),
            craftable=make_craftable(gamedata.load()),
            report_path=report_path,
            extra=extra,
            observer=watch,
            log=say,
            progress_note=backend.deviation_note,
        )
        notify_observer(
            observer,
            "on_session_event",
            "ready",
            {
                "session": session,
                "state": state,
                "backend": backend,
                "mission": mission,
                "workdir": str(workdir),
                "seed": args.seed,
            },
            log=say,
        )
        outcome = supervisor.run(resume=True)
        checkpointer.flush(timeout=args.checkpoint_wait, sleep=time.sleep)
        say(f"[lan] {outcome.summary()}")
    except KeyboardInterrupt:
        say(f"[lan] interrupted; the report so far is in {report_path}")
        return 130
    finally:
        notify_observer(
            observer,
            "on_session_event",
            "finished",
            {"outcome": outcome, "report_path": str(report_path)},
            log=say,
        )
        if state is not None:
            state.close()
        session.close()
        crc_log.close()
        time.sleep(1.0)
        server.stop()
        audit_error = None
        try:
            assert_pristine(server.dir)
        except Exception as exc:  # the audit result belongs in the log either way
            audit_error = str(exc)
        say(
            "[lan] pristine: no console commands, vanilla + DLC only"
            if audit_error is None
            else f"[lan] PRISTINE CHECK FAILED: {audit_error}"
        )
        stamp_report(report_path, {"pristine": audit_error is None, "pristine_error": audit_error})
    say(f"[lan] report written to {report_path}")
    return 0 if outcome is not None and outcome.complete else 1


class _Nav(LiveNav):
    """LiveNav with the grid built from the oracle's water and the server's entities.

    The server has no GUI client's tile reader to hand (live/walkmem.WalkMap); water does
    not move, so the oracle's list stands in for it, and entity boxes come from memory."""

    #: Entity classes the character walks through.
    PASSABLE = frozenset({"ResourceEntity", "Character", "Fish"})

    def __init__(self, mover, state, water, size_of, log):
        super().__init__(mover, state, size_of=size_of, log=log)
        self.water = water

    def grid(self, start, goal):
        from live.livenav import blocked_from_entities, walk_window

        x0, y0, w, h = walk_window(start, goal, self.pad)
        blocked = {(x, y) for (x, y) in self.water if x0 <= x < x0 + w and y0 <= y < y0 + h}
        cx, cy = x0 + w / 2.0, y0 + h / 2.0
        radius = (w * w + h * h) ** 0.5 / 2.0
        blocked |= blocked_from_entities(
            self.state.entities_near(cx, cy, radius),
            lambda e: e.cls not in self.PASSABLE,
            self.size_of,
        )
        return blocked


def seed_from_checkpoint(args, workdir: Path, say) -> dict:
    """`--from-checkpoint DIR`: recompile through `--through` with the checkpoint's config
    and seed `workdir` so the run starts at the milestone (live/checkpoint.py)."""
    from live import checkpoint as ck
    from live import compiler as co
    from live.simworld import SimMap
    from live.speedrun import compile_config, compile_furthest

    src = confined(args.from_checkpoint, SCRATCH_ROOT, lan_root())
    meta = ck.load_checkpoint(src)
    cfg = meta.get("config")
    if not cfg:
        raise ck.CheckpointError("it records no compile config")
    config = co.Config(
        labs=cfg["labs"],
        start_inventory=dict(cfg["start_inventory"]),
        hand_craft_limit=cfg["hand_craft_limit"],
    )
    terrain = SimMap.from_oracle(json.loads((src / ck.MAP).read_text()))
    say(f"[lan] recompiling through {args.through} for checkpoint {src.name}")
    mission, reached, shortfall = compile_furthest(terrain, config, args.through, say)
    mission.meta["plan"] = {
        "asked_through": args.through,
        "planned_through": reached,
        "plan_shortfall": shortfall,
    }
    mission.meta["config"] = compile_config(config)
    plan = ck.prepare_resume(src, mission)
    ck.seed_workdir(src, workdir, plan)
    say(
        f"[lan] starting at checkpoint {src.name}: {meta['milestone']} of run {meta['run_id']}; "
        f"{len(plan.keep)} steps already verified (milestones {', '.join(plan.reached)}), "
        f"{len(mission) - len(plan.keep)} to play"
    )
    return {
        "dir": str(src),
        "milestone": meta["milestone"],
        "run_id": meta["run_id"],
        "pristine": bool(meta.get("pristine")),
        "skipped_steps": len(plan.keep),
    }


def seed_from_run(args, workdir: Path, say) -> dict:
    """`--resume-from RUN`: continue an earlier run (crashed, or stopped for a fix) from its
    newest autosave. The new `workdir` gets the run's mission and map, its journal with every
    entry newer than the save un-verified (live/supervisor.rollback_journal), and the save."""
    from live.supervisor import rollback_journal

    src = confined(args.resume_from, SCRATCH_ROOT, lan_root())
    saves = sorted(
        (src / "game" / "saves").glob("_autosave[0-9]*.zip"), key=lambda p: p.stat().st_mtime
    )
    if not saves or not (src / "mission.json").exists():
        raise RuntimeError("it has no mission or no autosave")
    save = saves[-1]
    workdir.mkdir(parents=True, exist_ok=True)
    for name in ("mission.json", "map.json", "journal.jsonl"):
        if (src / name).exists():
            shutil.copy2(src / name, workdir / name)
    shutil.copy2(save, workdir / "game-save.zip")  # keeps the save's mtime: the journal's cut
    rolled = rollback_journal(workdir / "journal.jsonl", save.stat().st_mtime)
    say(f"[lan] resuming {src.name} from {save.name}; {rolled} steps after it rolled back")
    return {"run": str(src), "autosave": save.name, "rolled_back": rolled}


def stamp_report(path: Path, fields: dict) -> None:
    if not path.exists():
        return
    data = json.loads(path.read_text())
    data.update(fields)
    path.write_text(json.dumps(data, indent=1))


def main(argv: list[str] | None = None, observer: Observer | None = None) -> int:
    ap = argparse.ArgumentParser(description=(__doc__ or "").splitlines()[0])
    ap.add_argument("command", nargs="?", default="run", choices=("run",))
    ap.add_argument("--through", default="M3", help="last milestone to compile (M1..M10)")
    ap.add_argument("--workdir", help="run directory (default: a new one under the LAN root)")
    ap.add_argument("--fresh", action="store_true", help="wipe the workdir first")
    ap.add_argument("--bind", default="lan", help="server address, or 'lan' for this host's")
    ap.add_argument("--port", type=int, default=34297)
    ap.add_argument("--seed", type=int, default=netserver_seed())
    ap.add_argument("--from-checkpoint", metavar="DIR", help="start at a milestone checkpoint")
    ap.add_argument(
        "--resume-from", metavar="RUN", help="continue an earlier run's newest autosave"
    )
    ap.add_argument("--save", help="boot this save instead of a fresh map (resume a checkpoint)")
    ap.add_argument("--labs", type=int, default=12)
    ap.add_argument("--hand-craft-limit", type=float, default=None)
    ap.add_argument("--autosave-minutes", type=float, default=2.0)
    ap.add_argument("--research", action=argparse.BooleanOptionalAction, default=True)
    ap.add_argument(
        "--oracle-port",
        type=int,
        default=None,
        help="UDP port of the research oracle's own headless run (default: the oracle's fixed "
        "one; concurrent bots on one host each need their own)",
    )
    ap.add_argument("--checkpoints", help="where milestone checkpoints go")
    ap.add_argument("--checkpoint-wait", type=float, default=300.0)
    ap.add_argument(
        "--allow-player",
        action="append",
        default=[],
        help="additional player username allowed by the server whitelist (repeatable)",
    )
    ap.add_argument(
        "--no-whitelist",
        action="store_true",
        help="disable the default server username whitelist (allows any LAN client to join)",
    )
    args = ap.parse_args(argv)
    if args.hand_craft_limit is None:
        from live import compiler as co

        args.hand_craft_limit = co.Config.hand_craft_limit
    return run(args, observer=observer)


def netserver_seed() -> int:
    from live import netserver

    return netserver.SEED


if __name__ == "__main__":
    sys.exit(main())
