"""Achievement-safe driver for a real Factorio GUI instance.

Launches vanilla Factorio as our child process on a private Xvfb display and
interacts with it exactly like a player would: synthetic X11 keyboard/mouse
events (XTEST via xdotool) and screenshots. No mods, no console commands, no
RCON — nothing that would disable achievements. Being the parent process also
entitles us to debug it (/proc/<pid>/mem reading) under Yama ptrace scope 1.
"""

from __future__ import annotations

import subprocess
import time
from pathlib import Path

FACTORIO = Path(
    "/nix/store/abpw0vjyakaln493j027lqhjp5r3scwq-factorio-space-age-2.0.77/bin/factorio"
)
FACTORIO_DATA = FACTORIO.parent.parent / "share" / "factorio" / "data"

# External tools (xdotool, imagemagick, Xvfb, ...) come from the flake's dev
# shell: see devshell.py. driver is imported both as `live.driver` and, from
# scripts in live/, as `driver`.
try:
    from live.devshell import tool
except ImportError:
    from devshell import tool

try:
    from live.awaiting import WAIT_LOG, timed_sleep, wait_until
except ImportError:
    from awaiting import WAIT_LOG, timed_sleep, wait_until

try:
    from live.xdisplay import display_number, displays_in_use
except ImportError:
    from xdisplay import display_number, displays_in_use

#: Post-``Loading script.dat`` markers emitted when script loading finishes.
#: Empirical audit of 47 real GUI ``game.log`` files: ``Checksum for script``
#: appears in 46/46 loaded runs (1–7 ms after ``Loading script.dat``), whereas
#: ``to(InGame)`` appears in 0/47 GUI logs (48/48 headless oracle logs). Both
#: are accepted; ``wait_loaded`` falls back to its ``extra`` (8 s) upper bound
#: if neither appears.
LOADED_MARKERS = (b"to(InGame)", b"Checksum for script")
#: Least wall seconds kept after the script-load line even when a marker is seen.
LOADED_MARGIN_FLOOR_S = 4.0

#: Upper-bound fallback for Xvfb readiness (replaces the old fixed 1.5 s sleep).
XVFB_READY_TIMEOUT_S = 1.5


def _x_listening(display: str) -> bool:
    """True while some X server listens on `display`'s socket (kernel socket table)."""
    number = display_number(display)
    return number is not None and number in displays_in_use()


__all__ = ["FACTORIO", "FACTORIO_DATA", "GameSession", "tool"]


# -- GUI state from pixels ------------------------------------------------------
#
# Measured on the 1280x720 window (live/runs/m3/gui-probes.json). The old probe
# read ONE pixel in the middle of the "Resume" button and asked for green > 110;
# that pixel sits on the button's caption, and with the caption's antialiasing
# it read (62, 109, 65) on a live run - one unit short. The menu was then taken
# for the world view, "close every GUI" returned with the game still paused
# behind its menu, and the tick scan that followed could never lock. That is
# the tick-lock flake of roadmap R11. Every state is now decided by several
# probes placed on flat color, away from any text.

MENU_GREEN = ((530, 273), (750, 273))  # the Resume button, either side of its caption
MENU_EXIT = (560, 475)  # the red Exit button
MENU_TITLE = (640, 236)  # the menu's title bar (frame grey)
TECH_FRAME = ((800, 47), (640, 675), (36, 360), (1242, 360), (1000, 670))
# The character screen's title bar. Three probes and a majority, because one
# of them can be covered: with the pointer resting on the research panel, the
# panel's tooltip hid (760, 177), the open screen read as "world", and two
# live runs died retrying E (live/runs/m2/gui-probes-tooltip.json).
WINDOW_TITLE = ((637, 177), (760, 177), (560, 177))
WINDOW_QUORUM = 2
GUI_PROBES = (*MENU_GREEN, MENU_EXIT, MENU_TITLE, *TECH_FRAME, *WINDOW_TITLE)

FRAME_GREY = 49  # the GUI frame color is (49, 48, 49)


# A recipe-picker result slot: a 5x5 grid of samples 8 px either side of its
# centre, inside the slot. An empty slot is flat (36, 35, 36); an icon spreads
# the brightness by 130+ (measured on run-20261214-022904 and
# run-20261213-223312 screenshots). slot_filled's colour/brightness test misses
# dark grey icons such as the burner mining drill, whose four probe points
# all read below 95 with little colour: m5-0444-recipe saw "no result".
ICON_GRID = tuple((dx, dy) for dy in range(-8, 9, 4) for dx in range(-8, 9, 4))
ICON_SPREAD = 80


def icon_present(samples: list[tuple[int, int, int]], spread: float = ICON_SPREAD) -> bool:
    """True if `samples` (ICON_GRID around a slot centre) show an icon, not a flat slot."""
    lum = [sum(px) / 3 for px in samples]
    return bool(lum) and max(lum) - min(lum) > spread


def _is_frame_grey(px: tuple[int, int, int], tol: int = 6) -> bool:
    r, g, b = px
    return abs(r - g) <= 4 and abs(r - b) <= 4 and abs(r - FRAME_GREY) <= tol


def _is_green(px: tuple[int, int, int]) -> bool:
    r, g, b = px
    return g >= 90 and g >= r + 30 and g >= b + 30


def _is_red(px: tuple[int, int, int]) -> bool:
    r, g, b = px
    return r >= 180 and r >= g + 60 and r >= b + 60


def hud_panel(px) -> bool:
    """Is this pixel the research panel's flat dark grey (top right of the HUD)?

    Measured between (46, 43, 42) and (67, 62, 62) across saves and states;
    a resumed save read (49, 48, 49), one short of the old 50..80 band, and
    the boot waited four minutes for a game that was already up.
    """
    return min(px) >= 40 and max(px) <= 85 and max(px) - min(px) <= 10


#: The ALT button at the bottom right of the HUD (1280x720 window). It is flat grey
#: (140, 140, 140) with alt mode off and amber (241, 190, 100) with it on; pressing the
#: Alt key toggles it (measured on a live game, 2.0.77).
ALT_BUTTON = (808, 630)


def alt_mode_on(px: tuple[int, int, int]) -> bool | None:
    """Is alt mode (the entity-info overlay) on, from the ALT button's pixel? None: unreadable."""
    r, g, b = px
    if r >= 200 and b <= 140 and r - b >= 80:
        return True
    if max(px) - min(px) <= 12 and 100 <= r <= 180:
        return False
    return None


#: The chat/console input line (the console key opens it) ends in a small
#: button whose icon is a white frame; nothing else draws there. Its frame is
#: exactly (226, 226, 226) on all six points while the line is open, over the
#: world view and over an open window alike, and its middle is dark (live
#: spike on run-20270101-103430's autosave, 1280x720).
CONSOLE_ICON = ((830, 595), (834, 595), (838, 595), (829, 600), (839, 600), (834, 605))
CONSOLE_ICON_MIDDLE = (834, 600)
CONSOLE_ICON_WHITE = 226
CONSOLE_ICON_QUORUM = 5


def console_line_open(pixels: list[tuple[int, int, int]]) -> bool:
    """Is the console's input line open? `pixels`: CONSOLE_ICON then its middle."""
    *frame, middle = pixels

    def white(px: tuple[int, int, int]) -> bool:
        return min(px) >= CONSOLE_ICON_WHITE - 14 and max(px) - min(px) <= 10

    return sum(white(px) for px in frame) >= CONSOLE_ICON_QUORUM and max(middle) < 150


#: The map ("Remote view", the M key) is a full-screen frame: its title bar,
#: both sides and the bottom edge are frame grey where the world view shows
#: terrain. Memory reads the world view with it up and the tick runs on, but
#: the walk keys pan the map instead of moving the character (live,
#: run-20270101-190121 from m5-0779 on).
REMOTE_VIEW_FRAME = ((300, 40), (640, 40), (900, 40), (36, 300), (1243, 300), (640, 683))
REMOTE_VIEW_QUORUM = 5


def remote_view_open(pixels: list[tuple[int, int, int]]) -> bool:
    """Is the map up? `pixels`: the REMOTE_VIEW_FRAME points."""
    return sum(_is_frame_grey(px) for px in pixels) >= REMOTE_VIEW_QUORUM


def ingame_without_dialog(hud, d1, d2) -> bool:
    """The world is rendering and the freeplay intro dialog is not over it."""

    def greyish(px):
        r, g, b = px
        return abs(r - g) <= 8 and abs(r - b) <= 8 and 35 <= r <= 75

    return hud_panel(hud) and not (greyish(d1) and greyish(d2))


def classify_gui(pixels: list[tuple[int, int, int]]) -> str:
    """ "menu" | "tech" | "window" | "world" from the GUI_PROBES pixels, in order."""
    by = dict(zip(GUI_PROBES, pixels, strict=True))
    green = sum(_is_green(by[p]) for p in MENU_GREEN)
    exit_red = _is_red(by[MENU_EXIT])
    if green == len(MENU_GREEN) or (exit_red and (green or _is_frame_grey(by[MENU_TITLE]))):
        return "menu"
    if sum(_is_frame_grey(by[p]) for p in TECH_FRAME) >= len(TECH_FRAME) - 1:
        return "tech"
    if sum(_is_frame_grey(by[p]) for p in WINDOW_TITLE) >= WINDOW_QUORUM:
        return "window"
    return "world"


class GameSession:
    """One real Factorio GUI instance on a private X display."""

    def __init__(
        self,
        workdir: Path,
        save: Path | None = None,
        display: str = ":99",
        size: tuple[int, int] = (1280, 720),
        fbdir: Path | None = None,
        autosave_minutes: int = 2,
    ):
        self.autosave_minutes = autosave_minutes
        self.workdir = Path(workdir)
        self.save = Path(save) if save else None
        self.display = display
        self.size = size
        # When set, Xvfb backs the screen with an mmap-able XWD file in this
        # dir (fast frame grabs via live/fastinput.FrameBuffer, no subprocess).
        self.fbdir = Path(fbdir) if fbdir else None
        self.xvfb: subprocess.Popen | None = None
        self.game: subprocess.Popen | None = None
        self.window: str | None = None
        self._pointer: tuple[int, int] | None = None  # where we last put the pointer
        self.boot_timings: dict[str, float] = {}

    # -- lifecycle ---------------------------------------------------------

    def write_config(self) -> Path:
        self.workdir.mkdir(parents=True, exist_ok=True)
        cfg = self.workdir / "config.ini"
        cfg.write_text(
            "[path]\n"
            f"read-data={FACTORIO_DATA}\n"
            f"write-data={self.workdir}\n"
            "[graphics]\n"
            "full-screen=false\n"
            f"window-width={self.size[0]}\n"
            f"window-height={self.size[1]}\n"
            "graphics-quality=very-low\n"
            "video-memory-usage=low\n"
            "[sound]\n"
            "master-volume=0.0\n"
            "[interface]\n"
            "show-tips-and-tricks-notifications=false\n"
            "[other]\n"
            f"autosave-interval={self.autosave_minutes}\n"
        )
        return cfg

    def _x_ready(self) -> bool:
        return _x_listening(self.display)

    def _game_exited(self) -> bool:
        return self.game is not None and self.game.poll() is not None

    def start(self, timeout: float = 120.0, launcher_prefix: list[str] | None = None) -> None:
        """Start Xvfb and the game; `launcher_prefix` words go in front of the game command."""
        cfg = self.write_config()
        xvfb_cmd = [tool("Xvfb"), self.display, "-screen", "0", f"{self.size[0]}x{self.size[1]}x24"]
        if self.fbdir:
            self.fbdir.mkdir(parents=True, exist_ok=True)
            xvfb_cmd += ["-fbdir", str(self.fbdir)]
        # A server already listening there is not ours: never mistake it for ready.
        preexisting_server = _x_listening(self.display)
        t_xvfb = time.monotonic()
        self.xvfb = subprocess.Popen(
            xvfb_cmd,
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
        )

        def xvfb_ready() -> str | bool:
            if self.xvfb.poll() is not None:
                return "exited"
            if preexisting_server:
                return False
            return self._x_ready()

        wait_until(
            xvfb_ready,
            XVFB_READY_TIMEOUT_S,
            what="driver.start.xvfb",
            clock=time.monotonic,
            sleep=time.sleep,
            poll=0.05,
            fallback_s=XVFB_READY_TIMEOUT_S,
            record=WAIT_LOG,
        )
        if self.xvfb.poll() is not None:
            raise RuntimeError(
                f"Xvfb could not bind {self.display} (stale X server from a "
                "previous run? kill it first) — refusing to join a dirty display"
            )
        self.boot_timings["xvfb"] = time.monotonic() - t_xvfb
        t_win = time.monotonic()
        cmd = [
            *(launcher_prefix or []),
            str(FACTORIO),
            "-c",
            str(cfg),
            "--disable-migration-window",
        ]
        if self.save:
            cmd += ["--load-game", str(self.save)]
        log = (self.workdir / "game.log").open("wb")
        self.game = subprocess.Popen(cmd, stdout=log, stderr=subprocess.STDOUT, env=self._env())
        deadline = time.monotonic() + timeout
        while time.monotonic() < deadline:
            if self._game_exited():
                raise RuntimeError(f"factorio exited early; see {self.workdir}/game.log")
            found = self._xdotool("search", "--name", "Factorio", check=False)
            if found.strip():
                self.window = found.strip().splitlines()[0]
                self._xdotool("windowfocus", "--sync", self.window, check=False)
                self.boot_timings["window"] = time.monotonic() - t_win
                return
            timed_sleep("driver.start.window_poll", 1.0, sleep=time.sleep)
        raise TimeoutError("no Factorio window appeared")

    def _wait_loaded_margin(self, log: Path, extra: float) -> None:
        """Wait for a post-script-load log marker, bounded by `extra` seconds."""
        if extra <= 0:
            return
        started = time.monotonic()

        def ready() -> str | bool:
            if self._game_exited():
                return "exited"
            if not log.exists():
                return False
            data = log.read_bytes()
            for marker in LOADED_MARKERS:
                if marker in data:
                    return marker.decode("ascii")
            return False

        res = wait_until(
            ready,
            extra,
            what="driver.wait_loaded.margin",
            clock=time.monotonic,
            sleep=time.sleep,
            poll=0.1,
            fallback_s=extra,
            record=WAIT_LOG,
        )
        if res == "exited" or self._game_exited():
            raise RuntimeError(f"factorio exited early; see {log}")
        # "Checksum for script" is logged 1-7 ms after "Loading script.dat"
        # (47 real logs), so the marker alone is no readiness signal: it would
        # cut the whole margin. Keep a floor until a live run shows a shorter
        # one is safe (live/REACTIVE.md, boot readiness).
        floor = min(extra, LOADED_MARGIN_FLOOR_S)
        remaining = floor - (time.monotonic() - started)
        if remaining > 0:
            timed_sleep("driver.wait_loaded.floor", remaining, sleep=time.sleep)

    def wait_loaded(self, extra: float = 8.0) -> None:
        """Wait until the map is loaded (log line), then a post-load marker or settle margin."""
        t0 = time.monotonic()
        log = self.workdir / "game.log"
        deadline = t0 + 180
        while time.monotonic() < deadline:
            if self._game_exited():
                raise RuntimeError(f"factorio exited early; see {log}")
            if log.exists() and b"Loading script.dat" in log.read_bytes():
                self._wait_loaded_margin(log, extra)
                self.boot_timings["loaded"] = time.monotonic() - t0
                return
            timed_sleep("driver.wait_loaded.poll", 1.0, sleep=time.sleep)
        raise TimeoutError("map never finished loading")

    def stop(self) -> None:
        for proc in (self.game, self.xvfb):
            if proc and proc.poll() is None:
                proc.terminate()
                try:
                    proc.wait(timeout=15)
                except subprocess.TimeoutExpired:
                    proc.kill()

    def __enter__(self):
        self.start()
        return self

    def __exit__(self, *exc):
        self.stop()

    # -- input -------------------------------------------------------------

    def _env(self) -> dict:
        import os

        env = dict(os.environ)
        env["DISPLAY"] = self.display
        return env

    def _xdotool(self, *args: str, check: bool = True) -> str:
        res = subprocess.run(
            [tool("xdotool"), *args], env=self._env(), capture_output=True, text=True
        )
        if check and res.returncode != 0:
            raise RuntimeError(f"xdotool {' '.join(args)}: {res.stderr.strip()}")
        return res.stdout

    def focus(self) -> None:
        self._xdotool("windowfocus", "--sync", self.window, check=False)

    def key(self, keysym: str) -> None:
        self._xdotool("key", "--clearmodifiers", keysym)

    def hold(self, keysym: str, seconds: float) -> None:
        self._xdotool("keydown", keysym)
        timed_sleep("driver.hold", seconds, sleep=time.sleep)
        self._xdotool("keyup", keysym)

    def key_down(self, keysym: str) -> None:
        """Press (and leave held) a key. Pair with key_up."""
        self._xdotool("keydown", keysym)

    def key_up(self, keysym: str) -> None:
        """Release a key previously pressed with key_down."""
        self._xdotool("keyup", keysym)

    def mouse_move(self, x: int, y: int) -> None:
        """Warp the pointer, waiting for the X server to report it moved.

        ``--sync`` waits until the pointer has *left* where it was - so a
        move to the spot it is already on waits out xdotool's whole patience,
        15 seconds (500 polls of 30 ms). Every placement, insert and take
        parks the pointer on its target and then clicks that same target:
        measured live, 19 s per placement of which 15 s were this. A move to
        the last commanded position is therefore sent without the wait.
        """
        if self._pointer == (x, y):
            self._xdotool("mousemove", str(x), str(y))
            return
        self._xdotool("mousemove", "--sync", str(x), str(y))
        self._pointer = (x, y)

    def click(self, x: int, y: int, button: int = 1, dwell: float = 0.15) -> None:
        # The game samples its own cursor per frame; under software rendering a
        # frame is 50-100ms, so clicking right after a warp registers at the
        # PREVIOUS cursor position. Dwell > 2 frame times before pressing.
        self.mouse_move(x, y)
        timed_sleep("driver.click.dwell", dwell, sleep=time.sleep)
        self._xdotool("click", str(button))

    def mouse_down(self, button: int, dwell: float = 0.15) -> None:
        timed_sleep("driver.mouse_down.dwell", dwell, sleep=time.sleep)  # same frame-lag rule
        self._xdotool("mousedown", str(button))

    def mouse_up(self, button: int) -> None:
        self._xdotool("mouseup", str(button))

    def type_text(self, text: str) -> None:
        self._xdotool("type", "--delay", "30", text)

    def geometry(self) -> tuple[int, int, int, int]:
        """Window (x, y, w, h) on the X display."""
        out = self._xdotool("getwindowgeometry", "--shell", self.window)
        vals = dict(line.split("=") for line in out.strip().splitlines())
        return int(vals["X"]), int(vals["Y"]), int(vals["WIDTH"]), int(vals["HEIGHT"])

    # -- sensing -----------------------------------------------------------

    def pixels(self, coords: list[tuple[int, int]], shot: Path | None = None) -> list[tuple]:
        """RGB tuples at screen coords, sampled from one fresh screenshot."""
        shot = shot or (self.workdir / ".probe.png")
        self.screenshot(shot)
        fmt = "\n".join(f"%[pixel:p{{{x},{y}}}]" for x, y in coords)
        res = subprocess.run(
            [tool("magick"), str(shot), "-format", fmt, "info:"],
            capture_output=True,
            text=True,
            check=True,
        )
        out = []
        for line in res.stdout.strip().splitlines():
            rgb = line[line.index("(") + 1 : line.index(")")].split(",")
            out.append(tuple(int(float(v.rstrip("%"))) for v in rgb[:3]))
        return out

    def ensure_alt_mode(self, want: bool = True, log=print, tries: int = 3) -> bool:
        """Put alt mode on (or off), read back from the ALT button. True when it is as asked.

        Alt mode shows the recipe and content icons over machines, which is what a
        recording needs to be readable. It is one key press, not a console command,
        so the pristine audit has nothing to flag. The toggle is a per-player
        setting that a reloaded save does not keep: call this after every boot.
        """
        for _ in range(tries):
            state = alt_mode_on(self.pixels([ALT_BUTTON])[0])
            if state is want:
                log(f"[gui] alt mode {'on' if want else 'off'}")
                return True
            if state is None:
                time.sleep(0.5)  # a frame mid-fade or a dialog over the HUD: look again
                continue
            self.key("alt")
            time.sleep(0.6)
        log(f"[gui] alt mode could not be set to {'on' if want else 'off'}")
        return False

    def gui_state(self) -> str:
        """GUI state from pixel probes: "menu" | "tech" | "window" | "world"."""
        return classify_gui(self.pixels(list(GUI_PROBES)))

    def wait_gui(self, state: str, timeout: float = 12.0) -> None:
        """Poll gui_state() until it reports `state` (verified GUI sequencing).

        "window" accepts the full-screen technology view too: both are "a GUI
        is up and taking input".
        """
        accept = {"window", "tech"} if state == "window" else {state}
        deadline = time.monotonic() + timeout
        while time.monotonic() < deadline:
            if self.gui_state() in accept:
                return
            timed_sleep("driver.wait_gui.poll", 0.6, sleep=time.sleep)
        raise RuntimeError(f"GUI never reached state {state!r} (now {self.gui_state()!r})")

    def console_open(self) -> bool:
        """True while the console's input line has the keyboard (pixels).

        The console is not a GUI to the game: memory reads the world view
        with it open (live/gui.py), so this is the one place it can be seen.
        """
        return console_line_open(self.screen_pixels([*CONSOLE_ICON, CONSOLE_ICON_MIDDLE]))

    def remote_view(self) -> bool | None:
        """True while the map ("Remote view") covers the world; None without a screen file.

        Asked on every GUI-state read, so it only ever looks at Xvfb's screen
        file: a session without one cannot tell at that price.
        """
        seen = self._screen_file_pixels(list(REMOTE_VIEW_FRAME))
        return None if seen is None else remote_view_open(seen)

    def screen_pixels(self, coords: list[tuple[int, int]]) -> list[tuple]:
        """RGB tuples at screen coords: Xvfb's screen file if there is one, else a screenshot.

        The file is the root window Xvfb keeps mapped (``-fbdir``): reading it
        costs about a millisecond, a screenshot two subprocesses - 0.5 s and
        more on a busy host, three times per console command.
        """
        seen = self._screen_file_pixels(coords)
        return self.pixels(coords) if seen is None else seen

    def _screen_file_pixels(self, coords: list[tuple[int, int]]) -> list[tuple] | None:
        if self.fbdir is None:
            return None
        try:
            frame = self._screen_file().frame_bgrx()
            return [tuple(int(v) for v in frame[y, x, 2::-1]) for x, y in coords]
        except (OSError, ValueError, IndexError):
            self._fb = None  # no file (yet), or Xvfb restarted
            return None

    def _screen_file(self):
        from live.fastinput import FrameBuffer

        path = self.fbdir / "Xvfb_screen0"
        ino = path.stat().st_ino
        held = getattr(self, "_fb", None)
        if held is None or held[0] != ino:
            if held is not None:
                held[1].close()
            self._fb = held = (ino, FrameBuffer(path))
        return held[1]

    def slot_filled(self, x: int, y: int) -> bool:
        """True if a GUI slot at screen (x,y) holds an item icon (non-uniform)."""
        samples = self.pixels([(x, y), (x + 6, y + 6), (x - 6, y - 6), (x + 6, y - 6)])
        return any(max(r, g, b) - min(r, g, b) > 25 or max(r, g, b) > 95 for r, g, b in samples)

    def icon_in_slot(self, x: int, y: int) -> bool:
        """True if the GUI slot centred at screen (x, y) shows an icon (any colour)."""
        return icon_present(self.pixels([(x + dx, y + dy) for dx, dy in ICON_GRID]))

    def close_guis(self, tries: int = 6) -> None:
        """Escape out of any open window or the game menu until the world shows."""
        for _ in range(tries):
            state = self.gui_state()
            if state == "world":
                return
            self.key("Escape")
            timed_sleep("driver.close_guis.settle", 1.2, sleep=time.sleep)
        raise RuntimeError("could not get back to the world view")

    def ensure_ingame(
        self,
        timeout: float = 240.0,
        probes: tuple[tuple[int, int], ...] = ((1150, 52), (787, 180), (700, 210)),
    ) -> None:
        """Wait until the world renders, then dismiss the freeplay intro dialog
        with verified retries (pixel probes; the dialog body is uniform grey).

        `probes` are the research-panel point and two points inside the intro dialog
        for the window size: the defaults are those of the 1280x720 window."""
        t0 = time.monotonic()
        deadline = time.monotonic() + timeout
        while time.monotonic() < deadline:
            hud, d1, d2 = self.pixels(list(probes))
            if ingame_without_dialog(hud, d1, d2):
                self.boot_timings["ingame"] = time.monotonic() - t0
                return
            # Press Tab from the very first poll: it skips the intro cutscene /
            # dialog as soon as the game will accept input (harmless earlier).
            self.focus()
            self.key("Tab")
            timed_sleep(
                "driver.ensure_ingame.poll",
                1.5 if hud_panel(hud) else 2.5,
                sleep=time.sleep,
            )
        raise TimeoutError("game never reached a dismissed-dialog in-game state")

    def screenshot(self, path: Path | str) -> Path:
        """Save the X root window to `path` as a PNG.

        ImageMagick writes to its stdout, so the path never reaches its command
        line, where `format:`, `|command` and leading-dash names mean something else."""
        path = Path(path)
        png = subprocess.run(
            [tool("import"), "-window", "root", "png:-"],
            env=self._env(),
            check=True,
            capture_output=True,
        ).stdout
        path.write_bytes(png)
        return path

    @property
    def pid(self) -> int:
        assert self.game
        return self.game.pid
