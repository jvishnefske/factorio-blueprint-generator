"""One real game: a pristine headless server, the LAN protocol bot and its readers.

This is ``live.lan.run``'s start-up sequence as an object, so an episode can own a server
for its lifetime and several episodes can run side by side on distinct ports. It touches the
game, so it is exercised by the ``-m game`` tests and the real runs, not the fast suite.

Pristine by default (no console command ever reaches the server). ``speed`` > 1 opens an
RCON connection and sets ``game.speed``: the rig is then ``pristine = False`` and every
record made with it must say so.
"""

from __future__ import annotations

import json
import secrets
import shutil
import time
from dataclasses import dataclass, field
from pathlib import Path

from factorio_bot.safepath import SCRATCH_ROOT, confined

#: Autosave cadence of an episode's server, in whole game minutes (0.5 is read as 0: the server
#: wrote no autosave at all, measured): the LAN bot's 2 halved, so a technology's finish is
#: bracketed to about a minute and then interpolated (az/real/world.py).
AUTOSAVE_MINUTES = 1.0


@dataclass
class RigConfig:
    workdir: Path
    port: int
    oracle_port: int
    root: Path  # holds base/ (the seed's template save), map/ and state-offsets.json
    seed: int = 424242
    save: Path | None = None  # boot this save instead of a fresh map
    speed: float | None = None  # game.speed through RCON: non-pristine
    rcon_port: int | None = None
    autosave_minutes: float = AUTOSAVE_MINUTES
    research_interval_s: float = 20.0
    bind: str = "127.0.0.1"
    log: object = print
    timings: dict = field(default_factory=dict)


class GameRig:
    """Start and stop one server + bot; ``close`` is safe to call twice."""

    def __init__(self, cfg: RigConfig):
        self.cfg = cfg
        self.say = cfg.log
        self.server = None
        self.session = None
        self.state = None
        self.verbs = None
        self.backend = None
        self.research = None
        self.rcon = None
        self.nav = None
        self.tick0 = 0
        self.rcon_password = None
        self.timings: dict[str, float] = {}

    @property
    def pristine(self) -> bool:
        return self.cfg.speed in (None, 1, 1.0)

    # -- start ---------------------------------------------------------------------------

    def start(self) -> GameRig:
        from factorio_bot import gamedata
        from live import netserver
        from live.lan import _Nav, await_control, oracle_map
        from live.netexec import NetBackend
        from live.netmove import NetMover
        from live.netresearch import NetResearch
        from live.netsession import NetSession
        from live.netstate import ServerState
        from live.netverbs import SYM_TECH_INDEX, Verbs
        from live.servermem import SYM_ITEM_INDEX, SYM_RECIPE_INDEX, prototype_ids

        cfg = self.cfg
        t = {"t0": time.monotonic()}
        root = confined(cfg.root, SCRATCH_ROOT)
        workdir = confined(cfg.workdir, SCRATCH_ROOT)
        workdir.mkdir(parents=True, exist_ok=True)
        if shutil.disk_usage(workdir).free < 8e9:
            raise RuntimeError("less than 8 GB free: refusing to start a server")
        map_db = oracle_map(root, cfg.seed, self.say)
        settings = netserver.server_settings(f"fbot-az-{workdir.name}")
        settings["autosave_interval"] = cfg.autosave_minutes
        settings["autosave_slots"] = 3
        extra: list[str] = []
        if not self.pristine:
            if cfg.rcon_port is None:
                raise ValueError("a non-pristine speed needs rcon_port")
            self.rcon_password = secrets.token_hex(8)
            extra = ["--rcon-port", str(cfg.rcon_port), "--rcon-password", self.rcon_password]
        self.server = netserver.PristineServer(
            root=root,
            name=workdir.name,
            port=cfg.port,
            seed=cfg.seed,
            settings=settings,
            bind=cfg.bind,
            run_dir=workdir / "game",
            save=confined(cfg.save, SCRATCH_ROOT) if cfg.save else None,
            extra_args=extra,
        )
        self.server.start()
        t["server_up"] = time.monotonic()
        self.session = NetSession((cfg.bind, cfg.port), "netbot", log=self.say)
        self.session.connect()
        t["joined"] = time.monotonic()
        time.sleep(1.0)
        session = self.session
        self.state = ServerState.attach(
            self.server.pid,
            tick=lambda: session.tick,
            offsets_cache=root / "state-offsets.json",
            log=self.say,
        )
        t["attached"] = time.monotonic()
        mem = self.state.mem
        items = prototype_ids(mem, SYM_ITEM_INDEX)
        recipes = prototype_ids(mem, SYM_RECIPE_INDEX)
        techs = prototype_ids(mem, SYM_TECH_INDEX)
        self.verbs = Verbs(session, items, recipes, techs)
        if cfg.save is None:  # a fresh map: the freeplay character ignores input at first
            await_control(session, self.verbs, self.state, self.say)
        t["control"] = time.monotonic()
        self.tick0 = session.tick
        if not self.pristine:
            self._open_rcon()
        self.research = NetResearch(
            self.server.dir,
            port=cfg.oracle_port,
            min_interval=cfg.research_interval_s,
            log=self.say,
        )
        from live.simworld import SimMap

        water = {(w["x"], w["y"]) for w in map_db.get("water", [])}
        mover = NetMover(session, self.state.character_position, log=self.say)
        self.nav = _Nav(mover, self.state, water, gamedata.load().entity_size, self.say)
        self.backend = NetBackend(
            session,
            self.verbs,
            self.state,
            self.nav,
            research=self.research,
            log=self.say,
            save_now=None if self.pristine else self._save_for_research,
        )
        self.terrain = SimMap.from_oracle(map_db)
        t["ready"] = time.monotonic()
        self.timings = {
            "server_start_s": t["server_up"] - t["t0"],
            "join_s": t["joined"] - t["server_up"],
            "attach_s": t["attached"] - t["joined"],
            "control_s": t["control"] - t["attached"],
            "total_s": t["ready"] - t["t0"],
        }
        return self

    def _save_for_research(self) -> None:
        """Write a save the research reader accepts (``_autosave*.zip``) right now."""
        self.rcon.command("/server-save _autosave-confirm")

    def _open_rcon(self) -> None:
        from az.real.rcon import Rcon

        deadline = time.monotonic() + 30
        last: Exception | None = None
        while time.monotonic() < deadline:
            try:
                self.rcon = Rcon(self.cfg.bind, self.cfg.rcon_port, self.rcon_password)
                break
            except OSError as exc:  # the server opens the RCON port a moment after InGame
                last = exc
                time.sleep(0.5)
        if self.rcon is None:
            raise RuntimeError(f"RCON never opened: {last}")
        self.rcon.set_speed(float(self.cfg.speed))

    # -- stop ----------------------------------------------------------------------------------

    def close(self) -> None:
        if self.rcon is not None:
            self.rcon.close()
            self.rcon = None
        if self.state is not None:
            self.state.close()
            self.state = None
        if self.session is not None:
            self.session.close()
            self.session = None
        if self.server is not None:
            time.sleep(0.5)
            self.server.stop()
            self.server = None

    def __enter__(self) -> GameRig:
        return self.start()

    def __exit__(self, *exc) -> None:
        self.close()

    # -- audit ---------------------------------------------------------------------------------

    def audit(self) -> dict:
        """Did a console command ever reach the server? (always true under RCON)."""
        from live.oracle import assert_pristine

        if self.server is None and not (Path(self.cfg.workdir) / "game").exists():
            return {"pristine": None}
        try:
            assert_pristine(Path(self.cfg.workdir) / "game")
            return {"pristine": self.pristine, "error": None}
        except Exception as exc:  # the audit's verdict is data, not a crash
            return {"pristine": False, "error": str(exc)}


def write_json(path: Path, data) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(data, indent=1, sort_keys=True, default=str))
    tmp.replace(path)
