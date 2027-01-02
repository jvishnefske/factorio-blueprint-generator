"""Open a real game behind :class:`live.backend.GameBackend`.

Game-only code (a Factorio process, X11, ``/proc/<pid>/mem``): exercised by the ``-m game``
tests (tests/test_backend_conformance.py, tests/test_backend_game.py) and by real runs, not
by the fast suite. The adapters these functions return are tested without a game in
tests/test_backend.py.

Each opener owns what it starts and stops it again if the boot fails half way; it never
touches a game it did not start.
"""

from __future__ import annotations

import shutil
import time
from pathlib import Path

from live.backend import BackendConfig, GuiGame, HeadlessGame, LanGame

#: Make the headless character's main inventory exactly a given kit. The headless start
#: hands out ``freeplay.get_created_items`` (with 8 iron plates); a player joining a server
#: or loading the map in the GUI starts with less. Self-play that compares backends must
#: start them from the same hands, and this backend is console-driven anyway.
START_KIT_LUA = """
local inv = storage.char.get_main_inventory()
inv.clear()
for name, count in pairs(__KIT__) do
  inv.insert{name = name, count = count}
end
R.ok = true
"""


def open_headless(cfg: BackendConfig) -> HeadlessGame:
    """A fresh (or resumed) console-driven game under the headless backend's own root."""
    from live import headless_server as hs
    from live.headless_backend import HeadlessBackend, lua_literal

    t0 = time.monotonic()
    root = Path(cfg.root) if cfg.root else hs.default_root()
    if cfg.save is None:
        backend = HeadlessBackend.open(root=root, seed=cfg.seed, log=cfg.log)
    else:
        backend = HeadlessBackend.boot(
            hs.new_run_dir(root), Path(cfg.save), root, log=cfg.log, state=cfg.state
        )
    try:
        if cfg.start_kit is not None and cfg.state is None:
            backend.console.query(
                START_KIT_LUA.replace("__KIT__", lua_literal(dict(cfg.start_kit)))
            )
        game = HeadlessGame(backend, log=cfg.log)
    except BaseException:
        backend.close()
        raise
    game.timings = {"total_s": time.monotonic() - t0}
    return game


def open_gui(cfg: BackendConfig) -> GuiGame:
    """The GUI client on a private Xvfb, every sensor attached (live/rig.py)."""
    from live import fastmode
    from live.lab import SEED, create_save
    from live.rig import LiveRig

    workdir = Path(cfg.workdir)
    workdir.mkdir(parents=True, exist_ok=True)
    if cfg.save is not None:
        save = Path(cfg.save)
    elif cfg.seed != SEED:
        raise ValueError(f"the GUI backend creates seed {SEED} maps only; pass a save")
    else:
        save = create_save(workdir)
    live_save = workdir / "game-save.zip"
    if not live_save.exists():
        shutil.copyfile(save, live_save)
    speed = fastmode.validate_speed(cfg.speed)
    rig = LiveRig(
        workdir,
        display=cfg.display,
        research=cfg.research,
        log=cfg.log,
        fast=fastmode.FastMode(speed) if speed is not None else None,
    )
    try:
        rig.boot(live_save)
        return GuiGame(rig, log=cfg.log)
    except BaseException:
        rig.close()
        raise


def open_lan(cfg: BackendConfig) -> LanGame:
    """A pristine server and the protocol bot (az/real/rig.py)."""
    from az.real.rig import GameRig, RigConfig

    if cfg.root is None or cfg.port is None or cfg.oracle_port is None:
        raise ValueError("the LAN backend needs root, port and oracle_port")
    rig = GameRig(
        RigConfig(
            workdir=Path(cfg.workdir),
            port=cfg.port,
            oracle_port=cfg.oracle_port,
            root=Path(cfg.root),
            seed=cfg.seed,
            save=cfg.save,
            speed=cfg.speed,
            rcon_port=cfg.rcon_port,
            log=cfg.log,
        )
    )
    try:
        rig.start()
        return LanGame(rig, log=cfg.log)
    except BaseException:
        rig.close()
        raise


OPENERS = {"headless": open_headless, "gui": open_gui, "lan": open_lan}
