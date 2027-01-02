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
import struct
import time
from pathlib import Path

from live import fastmode
from live.awaiting import WAIT_LOG, timed_sleep, wait_until
from live.gameclock import GameClock
from live.sensors import CharacterPose, SensorSuite, acquire_tick, rate_band, tick_rate
from live.xdisplay import displays_in_use

POST_BOOT_SETTLE_S = 8.0
STEADY_SAMPLE_S = 0.5
STEADY_NOMINAL_UPS = 60.0
STEADY_MIN_FACTOR = 0.8


def wait_tick_steady(
    tick,
    *,
    speed: float = 1.0,
    nominal_ups: float = STEADY_NOMINAL_UPS,
    sample_s: float = STEADY_SAMPLE_S,
    fallback_s: float = POST_BOOT_SETTLE_S,
    alive=None,
    clock=time.monotonic,
    sleep=time.sleep,
    record=WAIT_LOG,
    log=None,
) -> float | None:
    """Wait until ``tick`` advances at >= 0.8x nominal UPS over ``sample_s`` wall seconds.

    Replaces the fixed 8 s post-boot chunk-generation sleep while keeping
    ``fallback_s`` as the exact worst-case upper bound. Raises ``RuntimeError``
    immediately if ``alive`` reports that the game process has exited.
    """
    min_ups = STEADY_MIN_FACTOR * nominal_ups
    _, hi_ups = rate_band(speed)
    deadline = clock() + fallback_s

    def steady() -> float | str | bool:
        if alive is not None and not alive():
            return "dead"
        if tick is None:
            return False
        if deadline - clock() < sample_s:
            return False
        try:
            rate = tick_rate(tick, sample_s=sample_s, sleep=sleep, clock=clock)
        except struct.error as exc:
            raise ValueError(f"tick read failed: {exc}") from exc
        if min_ups <= rate <= hi_ups:
            return rate
        return False

    res = wait_until(
        steady,
        fallback_s,
        what="rig.boot.settle",
        clock=clock,
        sleep=sleep,
        poll=0.05,
        fallback_s=fallback_s,
        record=record,
        log=log,
    )
    if res == "dead" or (alive is not None and not alive()):
        raise RuntimeError("factorio exited during post-boot tick settle")
    return res


def free_display(start: int = 95, end: int = 140, in_use: set[int] | None = None) -> str:
    """The first X display number no X server listens on.

    Read from the kernel's socket table (live/xdisplay.displays_in_use), not
    from files in the shared /tmp: a listening server is what makes a number
    taken, and a socket file a dead server left behind is not one.
    """
    taken = displays_in_use() if in_use is None else in_use
    for n in range(start, end):
        if n not in taken:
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
        self.boot_timings: dict[str, float] = {}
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
        from live.netpower import building_size
        from live.state import State
        from live.tickmover import TickMover

        t_boot = time.monotonic()
        self.boot_timings = {}

        def _phase(name: str, dt: float) -> None:
            self.boot_timings[name] = round(dt, 3)
            self.log(f"[boot] {name}: {dt:.2f}s")

        game_dir = self.workdir / "game"
        self.session = GameSession(
            workdir=game_dir, save=save, display=self.display, fbdir=self.workdir / "fb"
        )
        self.log(f"[rig] booting the game on {self.display} from {save.name}")
        t0 = time.monotonic()
        self.session.start()
        t_start = time.monotonic() - t0
        sess_timings = getattr(self.session, "boot_timings", {}) or {}
        if "xvfb" in sess_timings:
            _phase("xvfb", sess_timings["xvfb"])
        if "window" in sess_timings:
            _phase("window", sess_timings["window"])
        if "xvfb" not in sess_timings and "window" not in sess_timings:
            _phase("start", t_start)

        t0 = time.monotonic()
        self.session.wait_loaded()
        _phase("loaded", time.monotonic() - t0)

        t0 = time.monotonic()
        self.session.ensure_ingame()
        _phase("ingame", time.monotonic() - t0)

        self.boots += 1
        self.xi = XInput(self.session.display)

        # Post-boot chunk generation makes the first seconds bursty, and the tick
        # scan below breaks its rate band if it runs inside them. Waiting for the
        # tick to be steady AFTER the scan (an earlier version of this change)
        # let the scan lock a wrong counter in 1 of 3 live boots (tick=86, 6 UPS,
        # then "game speed 10 not reached"), so the settle stays before it, fixed.
        # Making it reactive needs a signal that exists before the tick is found.
        t0 = time.monotonic()
        timed_sleep("rig.boot.settle", POST_BOOT_SETTLE_S, sleep=time.sleep)
        _phase("settle", time.monotonic() - t0)

        t0 = time.monotonic()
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
        _phase("state attach", time.monotonic() - t0)

        self.pose = CharacterPose.from_state(self.state)
        self.state.pose = self.pose
        self.log(f"[rig] pose from the character entity: {self.pose.read()}")

        # A restart of a fast run loads a save that already runs fast.
        t0 = time.monotonic()
        self.tick = acquire_tick(
            self.session, prepare=self.session.close_guis, log=self.log, speed=self.speed
        )
        _phase("tick acquire", time.monotonic() - t0)

        self.state.tick = self.tick
        self.suite = SensorSuite(
            self.session, self.tick, self.pose, self.state, log=self.log, speed=self.speed
        )
        # The scan reads the first of ~140 mirrors, and that one may be a
        # short-lived copy: wait for short-lived copies to die, then promote.
        # Kept instrumented-only: mirror lifetime cannot be observed without a live run.
        t0 = time.monotonic()
        timed_sleep("rig.boot.mirror_settle", 2.0, sleep=time.sleep)
        self.suite.promote_mirror()
        _phase("mirror settle", time.monotonic() - t0)

        t0 = time.monotonic()
        self.apply_speed()
        _phase("apply_speed", time.monotonic() - t0)

        t0 = time.monotonic()
        if self.alt_mode:
            # The toggle is not saved with the game: a restart loses it.
            self.session.close_guis()
            self.session.ensure_alt_mode(True, log=self.log)
        self.gui = self._gui_sensor()
        _phase("gui self-test", time.monotonic() - t0)

        _phase("total", time.monotonic() - t_boot)
        self.mover = TickMover(self.xi, self.tick, self.pose, log=self.log, speed=self.speed)
        self.nav = LiveNav(
            self.mover,
            self.state,
            # Footprints for buildings only. The raw game data answers (1, 1)
            # for a tree, so each one blocked every tile its box touched (live
            # m5-0895: three trees closed all eight cells round the stand
            # point, and the nearest free one was 1.7-1.9 tiles off, past the
            # step's 1.0).
            size_of=building_size(gamedata.load()),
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
        gui.leave_remote_view()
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
        timed_sleep("rig.restart.cooldown", 3, sleep=time.sleep)
        self.boot(resume)
        return stamp
