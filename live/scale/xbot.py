"""One X11 instance for the scale tests: a GUI Factorio on a private Xvfb display.

    python -m live.scale.xbot --display :290 --root DIR --name N --save ZIP
                              [--seconds S] [--size 960x540] [--autosave-minutes 1] [--ksm]

Boots the game through live.driver.GameSession (Xvfb, the game as our child, xdotool
for input), then loops: hold ``d`` 3 s, hold ``a`` 3 s, hold the left button at the
screen centre-right 2 s, idle 2 s. stdout carries the same JSON lines as
live.scale.bot (``ready``, a ``tick`` every 5 s, ``exit``); the tick event's
``autosaves`` counts the autosave lines of ``<root>/<name>/factorio-current.log``:
with ``--autosave-minutes 1`` the game saves every 3600 ticks of game time, so the
log's seconds prefix between two autosaves gives the real UPS.

SIGTERM/SIGINT stop the game and Xvfb (GameSession.stop) and exit 0, also while the
game is still booting. The decisions live in live/scale/botlogic.py.
"""

from __future__ import annotations

import os
import sys
import threading

from live.driver import GameSession
from live.scale import botlogic as L
from live.scale.ksmwrap import ksm_prefix

BOOT_JOIN_S = 15.0
TICKS_PER_MINUTE = 3600


def boot(game: GameSession, ksm: bool, outcome: dict, probes) -> None:
    """GameSession.start, wait_loaded, ensure_ingame; the failure is left in `outcome`."""
    try:
        game.start(launcher_prefix=ksm_prefix() if ksm else None)
        game.wait_loaded()
        game.ensure_ingame(probes=probes)
        outcome["ok"] = True
    except Exception as e:
        outcome["error"] = f"boot failed: {type(e).__name__}: {e}"


def wait_boot(game: GameSession, thread: threading.Thread, outcome: dict, shutdown: L.Shutdown):
    """Block until the boot thread ends; a shutdown during the boot stops the game."""
    while thread.is_alive():
        if shutdown.wait(0.2):
            game.stop()
            thread.join(BOOT_JOIN_S)
            game.stop()  # the thread may have started the game between the two checks
            return L.Stop(shutdown.reason, True)
        thread.join(0.0)
    return None if outcome.get("ok") else L.Stop(outcome.get("error", "boot failed"), False)


def run_xbot(args, shutdown: L.Shutdown) -> int:
    workdir = args.root / args.name
    game = GameSession(
        workdir,
        save=args.save,
        display=args.display,
        size=args.size,
        autosave_minutes=args.autosave_minutes,
    )
    outcome: dict = {}
    thread = threading.Thread(
        target=boot,
        args=(game, args.ksm, outcome, L.ingame_probes(args.size)),
        name="boot",
        daemon=True,
    )
    thread.start()
    stop = wait_boot(game, thread, outcome, shutdown)
    if stop is None:
        log = workdir / "factorio-current.log"
        ticks = L.TickEmitter(
            lambda: {
                "tick": None,
                "wood": None,
                **L.autosave_snapshot(log),
                "ticks_per_autosave": TICKS_PER_MINUTE * args.autosave_minutes,
            }
        )

        def alive() -> str | None:
            if game.game is None or game.game.poll() is not None:
                return "game exited"
            if game.xvfb is None or game.xvfb.poll() is not None:
                return "Xvfb exited"
            return None

        session = L.Session(shutdown, ticks, alive, args.seconds)
        pids = {"xvfb": game.xvfb.pid, "game": game.game.pid, "bot": os.getpid()}
        L.emit(L.ready_event(pids, None, display=args.display, timings=game.boot_timings))
        mine_at = L.mine_target(args.size)
        try:
            while stop is None:
                stop = L.run_cycle(game, session.pause, mine_at)
        except Exception as e:
            stop = L.Stop(f"{type(e).__name__}: {e}", shutdown.requested)
    errors = L.close_all([("stop game", game.stop)])
    L.emit(L.exit_event(stop.reason, errors=errors))
    return stop.code


def main(argv: list[str] | None = None) -> int:
    args = L.parse_xbot_args(argv)
    shutdown = L.Shutdown()
    shutdown.install()
    print(f"[xbot] {args.name} on {args.display}", file=sys.stderr, flush=True)
    return run_xbot(args, shutdown)


if __name__ == "__main__":
    raise SystemExit(main())
