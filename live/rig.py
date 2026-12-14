"""The live rig: one real game session with every sensor and actuator attached.

Game-only code (X11, /proc/<pid>/mem, a Factorio child process); the pieces it
wires together are each unit-tested on their own, and this module is exercised
by the ``-m game`` tests and by real runs.

Boot order matters and is the opposite of what the first live runs did:

1. start the game, dismiss the intro;
2. attach the M0 state reader (two one-shot hardware breakpoints);
3. take the pose from the character entity the reader now knows - no scan;
4. lock the tick counter (retried, checked);
5. build the mover on top, with the obstacle grid read from memory;
6. fast mode only (``--fast N``): raise ``game.speed`` through the console
   (live/fastmode.py) - the default run sends no command at all.

Every wait the bot makes is timed on the tick counter (live/gameclock.py):
the rig owns one :class:`GameClock` for its whole life, reading whichever
tick sensor the current boot has, so the engine and the backend keep their
clock across a restart.

The old order (tick scan, pose scan, state) made the two flakiest steps the
foundation of everything else (roadmap R11).
"""

from __future__ import annotations

import shutil
import time
from pathlib import Path

from live import fastmode
from live.gameclock import GameClock
from live.sensors import CharacterPose, SensorSuite, acquire_tick


def free_display(start: int = 95, end: int = 140) -> str:
    """The first X display number nobody is using (no socket, no lock file)."""
    for n in range(start, end):
        if not Path(f"/tmp/.X11-unix/X{n}").exists() and not Path(f"/tmp/.X{n}-lock").exists():
            return f":{n}"
    raise RuntimeError(f"no free X display between :{start} and :{end}")


def newest_autosave(game_workdir: Path) -> Path | None:
    saves = sorted((game_workdir / "saves").glob("_autosave*.zip"), key=lambda p: p.stat().st_mtime)
    return saves[-1] if saves else None


class LiveRig:
    """Owns the game process and everything attached to it."""

    def __init__(
        self,
        workdir: Path,
        display: str | None = None,
        research: bool = True,
        vision=None,
        log=print,
        fast: fastmode.FastMode | None = None,
        alt_mode: bool = False,
    ):
        self.workdir = Path(workdir)
        #: Alt mode (the entity-info overlay: recipe and content icons over
        #: machines) on after every boot, so a recording shows what each
        #: machine is doing. One key press, read back from the HUD's ALT button.
        self.alt_mode = alt_mode
        #: Fast mode (``--fast N``), or None: the default run, which never
        #: types a console command.
        self.fast = fast
        self.speed = fast.speed if fast is not None else 1
        self.display = display or free_display()
        self.want_research = research
        # Optional OpenCV cross-checker (live/visioncheck.py); it reads the
        # screen through `grab()`, which follows the X server across restarts.
        self.vision = vision
        self.frames = None
        self.log = log
        self.session = None
        self.xi = None
        self.state = None
        self.tick = None
        self.pose = None
        self.mover = None
        self.nav = None
        self.backend = None
        self.suite = None
        self.research = None
        self.gui = None
        self.boots = 0
        self.clock = GameClock(self._read_tick, speed=self.speed)

    def _read_tick(self) -> int:
        if self.tick is None:
            raise OSError("no tick sensor yet")
        return self.tick.read()

    def on_speed(self, speed: int, ups: float) -> None:
        """The game now runs at `speed` (fast mode slowing down and back)."""
        self.clock.set_speed(speed)
        if self.tick is not None and ups > 0:
            self.tick.ups = ups
        for part in (self.suite, self.mover):
            if part is not None:
                part.speed = speed

    def precise(self):
        """Context for inputs whose count matters: speed 1 in fast mode.

        The default run gets a do-nothing context and sends no command.
        """
        return fastmode.slowed(self.fast, self.session, self.tick, self.on_speed, log=self.log)

    def apply_speed(self) -> float | None:
        """Fast mode: put the game at the run's speed. Default run: nothing.

        Called after every boot (a restart loads an autosave, which keeps
        the speed - then this only measures it and sends no command).
        """
        return fastmode.apply(self.fast, self.session, self.tick, log=self.log)

    # -- lifecycle ---------------------------------------------------------

    def boot(self, save: Path) -> None:
        """Start the game on `save` and attach everything."""
        from factorio_bot import gamedata
        from live.actions import AutosaveResearch, LiveBackend
        from live.driver import GameSession
        from live.fastinput import XInput
        from live.livenav import LiveNav
        from live.state import State
        from live.tickmover import TickMover

        game_dir = self.workdir / "game"
        self.session = GameSession(
            workdir=game_dir, save=save, display=self.display, fbdir=self.workdir / "fb"
        )
        self.log(f"[rig] booting the game on {self.display} from {save.name}")
        self.session.start()
        self.session.wait_loaded()
        self.session.ensure_ingame()
        self.boots += 1
        self.xi = XInput(self.session.display)
        time.sleep(8)  # post-boot chunk generation makes the first seconds bursty
        self.session.close_guis()
        self.state = State.attach(
            self.session,
            xi=self.xi,
            offsets_cache=self.workdir / "state-offsets.json",
            log=self.log,
        )
        # The controller harvest opens the inventory to force a call and can
        # leave it open; every later step assumes the world view.
        self.session.close_guis()
        self.pose = CharacterPose.from_state(self.state)
        self.state.pose = self.pose
        self.log(f"[rig] pose from the character entity: {self.pose.read()}")
        # A restart of a fast run loads a save that already runs fast.
        self.tick = acquire_tick(
            self.session, prepare=self.session.close_guis, log=self.log, speed=self.speed
        )
        self.state.tick = self.tick
        self.suite = SensorSuite(
            self.session, self.tick, self.pose, self.state, log=self.log, speed=self.speed
        )
        # The scan reads the first of ~140 mirrors, and that one may be a
        # short-lived copy: settle on the group that is still counting.
        time.sleep(2.0)
        self.suite.promote_mirror()
        self.apply_speed()
        if self.alt_mode:
            # The toggle is not saved with the game: a restart loses it.
            self.session.close_guis()
            self.session.ensure_alt_mode(True, log=self.log)
        self.gui = self._gui_sensor()
        self.mover = TickMover(self.xi, self.tick, self.pose, log=self.log, speed=self.speed)
        self.nav = LiveNav(
            self.mover,
            self.state,
            size_of=gamedata.load().entity_size,
            log=self.log,
            precheck=self.suite.precheck,
        )
        if self.want_research and self.research is None:
            # Rate limit well under the autosave interval: a dump only happens
            # when a *new* autosave exists, so this just bounds the latency.
            # Autosaves come every 2 minutes of *game* time (measured: every
            # ~15 s of wall time at speed 8) and a dump takes ~3 s, so in fast
            # mode the limit shrinks with the speed or research confirmation
            # (400 game seconds) would wait out several autosaves.
            self.research = AutosaveResearch(game_dir, min_interval=20.0 / self.speed, log=self.log)
        self.backend = LiveBackend(
            self.session,
            self.state,
            mover=self.nav,
            research=self.research,
            log=self.log,
            health=self.suite.ensure,
            gui=self.gui,
            vision=self.vision,
            sleep=self.clock.sleep,
            clock=self.clock.realtime,
            game_clock=self.clock.game,
            game_sleep=self.clock.sleep_game,
            precise=self.precise,
        )

    def _gui_sensor(self):
        """GUI state from memory if the reader proves itself here, else pixels.

        The proof is a round trip on the real game (live/gui.selftest): no
        GUI, the character screen after E, no GUI after E again. A build
        whose layout moved fails it, says so, and runs on the pixel
        classifier the bot used before.
        """
        from live.gui import MemoryGui, PixelGui, selftest

        gui = MemoryGui(
            self.session,
            self.state,
            self.suite.tick_alive,
            sleep=self.clock.sleep,
            clock=self.clock.realtime,
            log=self.log,
        )
        if selftest(gui, self.session, log=self.log):
            return gui
        self.log("[rig] GUI state falls back to the pixel classifier for this session")
        self.session.close_guis()
        return PixelGui(self.session)

    def grab(self):
        """The current screen as a BGRX array, from Xvfb's screen file."""
        from live.fastinput import FrameBuffer

        path = self.workdir / "fb" / "Xvfb_screen0"
        ino = path.stat().st_ino
        if self.frames is None or self.frames[0] != ino:
            if self.frames is not None:
                self.frames[1].close()
            self.frames = (ino, FrameBuffer(path))
        return self.frames[1].frame_bgrx()

    def alive(self) -> bool:
        game = getattr(self.session, "game", None)
        return game is not None and game.poll() is None

    def close(self) -> None:
        if self.session is not None:
            try:
                self.session.screenshot(self.workdir / "final.png")
            except Exception as exc:
                self.log(f"[rig] no final screenshot: {exc}")
        for res in (self.state, self.xi):
            if res is not None:
                try:
                    res.close()
                except Exception as exc:
                    self.log(f"[rig] close: {exc!r}")
        if self.session is not None:
            self.session.stop()
        self.state = self.xi = None

    def restart_from_autosave(self) -> float | None:
        """Kill what is left of the game and boot the newest autosave.

        Returns the autosave's wall-clock time (the journal must be rolled
        back to it), or None when there is no autosave to return to.
        """
        save = newest_autosave(self.workdir / "game")
        if save is None:
            return None
        stamp = save.stat().st_mtime
        resume = self.workdir / f"resume-{self.boots}.zip"
        shutil.copyfile(save, resume)
        self.close()
        time.sleep(3)
        self.boot(resume)
        return stamp
