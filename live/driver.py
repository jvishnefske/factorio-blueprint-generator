"""Achievement-safe driver for a real Factorio GUI instance.

Launches vanilla Factorio as our child process on a private Xvfb display and
interacts with it exactly like a player would: synthetic X11 keyboard/mouse
events (XTEST via xdotool) and screenshots. No mods, no console commands, no
RCON — nothing that would disable achievements. Being the parent process also
entitles us to debug it (/proc/<pid>/mem reading) under Yama ptrace scope 1.
"""

from __future__ import annotations

import collections
import contextlib
import errno
import os
import secrets
import stat
import struct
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

#: Allowed screenshot output extensions (ImageMagick `import` writes `png:-` to stdout).
SCREENSHOT_EXTENSIONS = frozenset({".png"})
#: Characters with special meaning in ImageMagick filename specs (coders, pipes, scenes, escapes).
_IM_FORBIDDEN_NAME_CHARS = frozenset(":|@[]%")

#: Linux POSIX ACL xattr constants (<uapi/linux/posix_acl_xattr.h>) for fail-closed ACL checks.
_POSIX_ACL_XATTR_ACCESS = "system.posix_acl_access"
_POSIX_ACL_XATTR_DEFAULT = "system.posix_acl_default"
_UNSUPPORTED_ACL_XATTRS = ("system.nfs4_acl", "system.richacl")
_POSIX_ACL_VERSION = 0x0002
_ACL_USER_OBJ = 0x01
_ACL_USER = 0x02
_ACL_GROUP_OBJ = 0x04
_ACL_GROUP = 0x08
_ACL_MASK = 0x10
_ACL_OTHER = 0x20
_ACL_VALID_TAGS = frozenset(
    {_ACL_USER_OBJ, _ACL_USER, _ACL_GROUP_OBJ, _ACL_GROUP, _ACL_MASK, _ACL_OTHER}
)
_ACL_WRITE = 0x02
_ACL_ALL_PERMS = 0x07
_MAX_ANCESTOR_SYMLINKS = 40

#: Upper-bound fallback for Xvfb readiness (replaces the old fixed 1.5 s sleep).
XVFB_READY_TIMEOUT_S = 1.5


def _x_listening(display: str) -> bool:
    """True while some X server listens on `display`'s socket (kernel socket table)."""
    number = display_number(display)
    return number is not None and number in displays_in_use()


__all__ = ["FACTORIO", "FACTORIO_DATA", "GameSession", "ensure_private_dir", "tool"]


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
        ensure_private_dir(self.workdir)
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
            ensure_private_dir(self.fbdir)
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
        _, png_bytes = self._capture_screenshot(shot)
        validated_coords: list[tuple[int, int]] = []
        for x, y in coords:
            if (
                isinstance(x, bool)
                or isinstance(y, bool)
                or not isinstance(x, int)
                or not isinstance(y, int)
            ):
                raise ValueError(f"pixel coordinate must be an (int, int) pair: {(x, y)!r}")
            if x < 0 or y < 0:
                raise ValueError(f"pixel coordinate must be non-negative: {(x, y)!r}")
            validated_coords.append((x, y))
        if not validated_coords:
            return []
        fmt = "\n".join(f"%[pixel:p{{{x},{y}}}]" for x, y in validated_coords)
        res = subprocess.run(
            [tool("magick"), "png:-", "-format", fmt, "info:"],
            input=png_bytes,
            capture_output=True,
            check=True,
        )
        out = []
        for line in res.stdout.decode("utf-8").strip().splitlines():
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

    def _screenshot_root_pairs(self) -> tuple[tuple[Path, Path], ...]:
        """``(raw_root, resolved_root)`` directories this session may write screenshots into.

        Trust model and explicitly enforced boundary:
            To eliminate cross-UID rename-after-open and symlink-swap races without
            relying on racy path rechecks (e.g. ``/proc/self/fd`` readlink or
            path-vs-fd ``stat`` comparisons), every screenshot write enforces an
            inductive descriptor-based trust boundary walked top-down from ``/``
            using ``O_RDONLY | O_DIRECTORY | O_NOFOLLOW | O_CLOEXEC``:

            1. **Parent ancestors** (every directory strictly above the matched
               session root, from ``/`` down to ``matched_root.parent``):
               - Must be owned by ``root`` (UID 0) or our effective UID (``euid``).
               - Must not grant group or other write (``mode & 0o022 == 0``),
                 EXCEPT when the sticky bit (``S_ISVTX``, e.g. ``/tmp`` ``0o1777``)
                 is set on a ``root``/``euid``-owned ancestor AND the traversed
                 child is also verified to be owned by ``0`` or ``euid`` (POSIX
                 sticky semantics then block unprivileged other-UID rename/unlink).
               - Must have no write-granting POSIX access ACL (on non-sticky
                 ancestors), no non-POSIX ACL (``system.nfs4_acl``,
                 ``system.richacl``, or any unknown ``*acl*`` xattr), and
                 inspectable xattrs (fail closed on any xattr error or missing
                 OS primitives).
               - Trusted symlink ancestors strictly along ``raw_root`` (e.g.
                 ``/var/run -> /run``) are followed only when both the symlink's
                 parent directory and resolved target satisfy the ancestor trust
                 boundary and the symlink itself is owned by ``0`` or ``euid``.
                 Post-capture traversal walks the canonical root with strict
                 ``O_NOFOLLOW`` on every component (no symlinks permitted).
            2. **Session directories** (``matched_root`` and every intermediate
               subdirectory down to the target parent):
               - Traversed strictly with ``O_DIRECTORY | O_NOFOLLOW`` (zero
                 symlinks permitted).
               - Must be owned by ``euid`` (not even UID 0 when running non-root).
               - Must disable group and other write (``mode & 0o022 == 0``);
                 sticky bit does NOT exempt writable session directories because
                 other users could still plant entries or race new filenames.
               - Because group membership (``st_gid``) cannot be proved single-user
                 across NSS/LDAP/supplementary groups, non-sticky group-writable
                 directories (e.g. ``0o775`` under UPG ``umask 0002``) intentionally
                 fail closed.
               - Must have no write-granting POSIX access OR default ACL
                 (including latent entries masked by ``ACL_MASK``) and no
                 non-POSIX/unknown ACLs.
            3. **No stale dirfd across capture**:
               - Pre-capture opens and closes the trusted directory chain before
                 spawning ImageMagick; post-capture traverses fresh from ``/``
                 so a rename during capture cannot redirect writes via a stale fd.
            4. **Explicit assumptions and residual limitations**:
               - **Same-UID actors** (other processes/threads sharing ``euid``)
                 are inside the POSIX discretionary UID trust boundary and can
                 still rename ``euid``-owned directories in the window between
                 ``openat`` and ``os.replace`` (or tamper with files directly);
                 isolating untrusted same-UID code requires separate UIDs, mount
                 namespaces, or containers.
               - **Privileged actors** (UID 0 / ``CAP_DAC_OVERRIDE`` /
                 ``CAP_FOWNER`` / ``CAP_SYS_ADMIN``) are part of the OS TCB and
                 can bypass DAC/sticky checks or alter mounts.
               - **Filesystem semantics**: assumes the underlying filesystem
                 honors POSIX ownership, sticky-bit, and xattr ACL semantics
                 (filesystems where xattr/ACL inspection is unsupported or fails
                 are rejected fail-closed).

        Always permits ``self.workdir``. When ``self.fbdir`` sits beside
        ``self.workdir`` under the same run directory (e.g. ``<run>/game`` and
        ``<run>/fb``), also permits that shared run directory so callers can
        write ``<run>/final.png`` (subject to the same session-directory trust
        checks, so a shared sticky parent like ``/tmp`` is rejected for direct
        writes while still permitted as an ancestor of ``<run>/game``).
        """
        work_raw = Path(os.path.normpath(os.path.abspath(os.fspath(self.workdir))))
        work_root = Path(os.path.realpath(os.fspath(self.workdir)))
        pairs = [(work_raw, work_root)]
        if self.fbdir is not None:
            fb_raw = Path(os.path.normpath(os.path.abspath(os.fspath(self.fbdir))))
            fb_root = Path(os.path.realpath(os.fspath(self.fbdir)))
            shared = work_root.parent
            if shared == fb_root.parent and shared != shared.parent:
                shared_raw = work_raw.parent if work_raw.parent == fb_raw.parent else shared
                pairs.append((shared_raw, shared))
        return tuple(pairs)

    def _screenshot_roots(self) -> tuple[Path, ...]:
        """Resolved directories this session may write screenshots into."""
        return tuple(resolved for _, resolved in self._screenshot_root_pairs())

    def _validate_screenshot_path(
        self, path: Path | str
    ) -> tuple[Path, Path, tuple[str, ...], Path]:
        raw = os.fspath(path)
        if not isinstance(raw, str) or not raw or not raw.strip():
            raise ValueError("screenshot path must be a non-empty string or Path")
        if "\x00" in raw or "\n" in raw or "\r" in raw:
            raise ValueError(f"screenshot path contains control characters: {raw!r}")
        if raw.startswith("-"):
            raise ValueError(f"screenshot path must not start with '-': {raw!r}")
        resolved = Path(os.path.realpath(raw))
        root_pairs = self._screenshot_root_pairs()
        matched = next(
            (
                (raw_root, root)
                for raw_root, root in root_pairs
                if str(resolved).startswith(str(root) + os.sep)
            ),
            None,
        )
        if matched is None:
            allowed = ", ".join(str(r) for _, r in root_pairs)
            raise ValueError(f"screenshot path {raw!r} resolves to {resolved}, outside {allowed}")
        raw_root, matched_root = matched
        raw_abs = Path(os.path.normpath(os.path.abspath(raw)))
        if str(raw_abs).startswith(str(raw_root) + os.sep):
            open_root = raw_root
            rel_parts = raw_abs.relative_to(raw_root).parts
        elif str(raw_abs).startswith(str(matched_root) + os.sep):
            open_root = matched_root
            rel_parts = raw_abs.relative_to(matched_root).parts
        else:
            raise ValueError(f"screenshot path {raw!r} traverses a symlink outside {matched_root}")
        if any(part.startswith("-") for part in rel_parts):
            raise ValueError(f"screenshot path contains dash-prefixed component: {raw!r}")
        name = rel_parts[-1]
        if not name or any(ch in _IM_FORBIDDEN_NAME_CHARS for ch in name):
            raise ValueError(f"screenshot filename contains disallowed characters: {name!r}")
        if Path(name).suffix.lower() not in SCREENSHOT_EXTENSIONS:
            raise ValueError(
                f"unsupported screenshot extension {Path(name).suffix!r} (expected .png)"
            )
        return open_root, matched_root, rel_parts, matched_root.joinpath(*rel_parts)

    @staticmethod
    def _require_trust_primitives() -> int:
        """Return effective UID or fail closed if OS trust-boundary primitives are unavailable."""
        if not hasattr(os, "O_NOFOLLOW") or not hasattr(os, "O_DIRECTORY"):
            raise PermissionError(
                "cannot enforce screenshot trust boundary: O_NOFOLLOW/O_DIRECTORY unavailable"
            )
        if (
            not hasattr(os, "geteuid")
            or not hasattr(os, "listxattr")
            or not hasattr(os, "getxattr")
        ):
            raise PermissionError(
                "cannot enforce screenshot trust boundary: UID/xattr inspection unavailable"
            )
        return os.geteuid()

    @staticmethod
    def _verify_posix_acl_bytes(
        data: bytes,
        allowed_uids: frozenset[int],
        *,
        allow_sticky_write: bool,
        label: str,
        attr: str,
    ) -> None:
        """Parse Linux POSIX ACL xattr bytes and fail closed on any unsafe/unknown entry."""
        if len(data) < 4 or (len(data) - 4) % 8 != 0:
            raise PermissionError(f"malformed POSIX ACL {attr!r} on {label}")
        (version,) = struct.unpack_from("<I", data, 0)
        if version != _POSIX_ACL_VERSION:
            raise PermissionError(f"unsupported POSIX ACL version {version} in {attr!r} on {label}")
        entry_count = (len(data) - 4) // 8
        if entry_count < 3:
            raise PermissionError(f"incomplete POSIX ACL {attr!r} on {label}")

        tags_seen: set[int] = set()
        entries: list[tuple[int, int, int]] = []
        for offset in range(4, len(data), 8):
            tag, perm, entry_id = struct.unpack_from("<HHI", data, offset)
            if tag not in _ACL_VALID_TAGS or (perm & ~_ACL_ALL_PERMS):
                raise PermissionError(
                    f"unrecognized POSIX ACL entry (tag={tag:#x}, perm={perm:#x}) "
                    f"in {attr!r} on {label}"
                )
            tags_seen.add(tag)
            entries.append((tag, perm, entry_id))

        if not ({_ACL_USER_OBJ, _ACL_GROUP_OBJ, _ACL_OTHER} <= tags_seen):
            raise PermissionError(f"missing required POSIX ACL base entries in {attr!r} on {label}")
        if ({_ACL_USER, _ACL_GROUP} & tags_seen) and _ACL_MASK not in tags_seen:
            raise PermissionError(f"extended POSIX ACL missing mask entry in {attr!r} on {label}")

        if allow_sticky_write:
            # On a root/euid-owned sticky ancestor (e.g. /tmp), Linux check_sticky()
            # enforces owner-only rename/unlink regardless of POSIX ACL write bits;
            # well-formedness above ensures no unrecognized ACL extension is present.
            return

        for tag, perm, entry_id in entries:
            if tag in (_ACL_USER_OBJ, _ACL_MASK):
                continue
            if tag == _ACL_USER:
                if entry_id not in allowed_uids and (perm & _ACL_WRITE):
                    raise PermissionError(
                        f"untrusted POSIX ACL {attr!r} on {label}: grants write to uid {entry_id}"
                    )
            elif tag in (_ACL_GROUP_OBJ, _ACL_GROUP, _ACL_OTHER) and (perm & _ACL_WRITE):
                raise PermissionError(
                    f"untrusted POSIX ACL {attr!r} on {label}: grants group/other write"
                )

    @classmethod
    def _verify_dir_acls_fd(
        cls,
        fd: int,
        allowed_uids: frozenset[int],
        *,
        is_session_dir: bool,
        allow_sticky_write: bool,
        label: str,
    ) -> None:
        """Fail-closed ACL inspection on an open directory file descriptor."""
        try:
            xattrs = os.listxattr(fd)
        except OSError as exc:
            raise PermissionError(
                f"cannot inspect extended attributes/ACLs on {label}: {exc}"
            ) from exc

        known_posix = {_POSIX_ACL_XATTR_ACCESS, _POSIX_ACL_XATTR_DEFAULT}
        for attr in xattrs:
            if attr not in known_posix and "acl" in attr.lower():
                raise PermissionError(f"unsupported ACL extended attribute {attr!r} on {label}")

        no_attr_errnos = {errno.ENODATA}
        if hasattr(errno, "ENOATTR"):
            no_attr_errnos.add(errno.ENOATTR)
        unsupported_errnos = no_attr_errnos | {errno.EOPNOTSUPP}
        if hasattr(errno, "ENOTSUP"):
            unsupported_errnos.add(errno.ENOTSUP)

        # Explicitly probe non-POSIX ACL xattrs (e.g. NFSv4 may omit them from listxattr).
        for attr in _UNSUPPORTED_ACL_XATTRS:
            try:
                os.getxattr(fd, attr)
            except OSError as exc:
                if exc.errno in unsupported_errnos:
                    continue
                raise PermissionError(
                    f"cannot verify absence of {attr!r} on {label}: {exc}"
                ) from exc
            raise PermissionError(f"unsupported ACL attribute {attr!r} present on {label}")

        posix_attrs = (
            (_POSIX_ACL_XATTR_ACCESS, _POSIX_ACL_XATTR_DEFAULT)
            if is_session_dir
            else (_POSIX_ACL_XATTR_ACCESS,)
        )
        for attr in posix_attrs:
            try:
                acl_bytes = os.getxattr(fd, attr)
            except OSError as exc:
                if exc.errno in no_attr_errnos:
                    continue
                raise PermissionError(
                    f"cannot inspect POSIX ACL {attr!r} on {label}: {exc}"
                ) from exc
            cls._verify_posix_acl_bytes(
                acl_bytes,
                allowed_uids,
                allow_sticky_write=(allow_sticky_write and attr == _POSIX_ACL_XATTR_ACCESS),
                label=label,
                attr=attr,
            )

    @classmethod
    def _verify_trusted_dir_fd(
        cls,
        fd: int,
        euid: int,
        *,
        is_session_dir: bool,
        label: str,
    ) -> None:
        """Enforce ownership, mode/sticky-bit, and ACL trust boundary on an open directory fd."""
        st = os.fstat(fd)
        if not stat.S_ISDIR(st.st_mode):
            raise ValueError(f"screenshot path component is not a directory: {label}")

        allowed_uids = frozenset({euid}) if is_session_dir else frozenset({0, euid})
        if st.st_uid not in allowed_uids:
            expected = f"uid {euid}" if is_session_dir else f"uid 0 or {euid}"
            raise PermissionError(
                f"untrusted directory owner on {label}: uid={st.st_uid} (expected {expected})"
            )

        mode = stat.S_IMODE(st.st_mode)
        is_sticky = bool(mode & stat.S_ISVTX)
        has_group_or_other_write = bool(mode & (stat.S_IWGRP | stat.S_IWOTH))

        if is_session_dir:
            if has_group_or_other_write:
                raise PermissionError(
                    f"untrusted session directory mode {oct(mode)} on {label} "
                    f"(gid={st.st_gid}; group/other write must be disabled)"
                )
            allow_sticky_write = False
        else:
            if has_group_or_other_write and not is_sticky:
                raise PermissionError(
                    f"untrusted ancestor directory mode {oct(mode)} on {label} "
                    f"(gid={st.st_gid}; non-sticky group/other write permits rename-after-open)"
                )
            allow_sticky_write = is_sticky

        cls._verify_dir_acls_fd(
            fd,
            frozenset({0, euid}),
            is_session_dir=is_session_dir,
            allow_sticky_write=allow_sticky_write,
            label=label,
        )

    @classmethod
    def _open_trusted_root(
        cls,
        root_path: Path,
        *,
        allow_symlinks: bool,
        create: bool = False,
    ) -> tuple[int, Path]:
        """Walk ``root_path`` from ``/`` enforcing the ancestor and root trust boundary on fds.

        When ``create`` is True, missing components are created relative to the verified parent
        descriptor with mode ``0o700`` (immune to permissive umasks such as ``0002``). Preexisting
        directories are never ``chmod``ded and fail closed if unsafe; symlinks are never followed
        as the final target directory or after a creation race.
        """
        euid = cls._require_trust_primitives()
        if not root_path.is_absolute():
            raise ValueError(f"screenshot root must be absolute: {root_path}")
        if root_path == Path("/"):
            raise ValueError("screenshot root cannot be '/'")

        dir_flags = os.O_RDONLY | os.O_DIRECTORY | os.O_CLOEXEC | os.O_NOFOLLOW
        slash_fd = os.open("/", os.O_RDONLY | os.O_DIRECTORY | os.O_CLOEXEC)
        stack: list[tuple[str, int]] = [("/", slash_fd)]
        remaining = collections.deque(p for p in root_path.parts[1:] if p and p != ".")
        symlinks_followed = 0
        try:
            cls._verify_trusted_dir_fd(slash_fd, euid, is_session_dir=False, label="/")
            while remaining:
                part = remaining.popleft()
                if part == ".":
                    continue
                if part == "..":
                    if len(stack) > 1:
                        _, popped_fd = stack.pop()
                        os.close(popped_fd)
                    continue
                cur_fd = stack[-1][1]
                cur_label = "/" + "/".join(name for name, _ in stack[1:] + [(part, -1)])
                created_or_raced = False
                try:
                    next_fd = os.open(part, dir_flags, dir_fd=cur_fd)
                except OSError as exc:
                    if exc.errno == errno.ENOENT and create:
                        # Concurrent creator may race between open and mkdir:
                        # never chmod a raced entry; reopen with O_NOFOLLOW
                        # and enforce strict session-directory verification.
                        with contextlib.suppress(FileExistsError):
                            os.mkdir(part, 0o700, dir_fd=cur_fd)
                        try:
                            next_fd = os.open(part, dir_flags, dir_fd=cur_fd)
                        except OSError as open_exc:
                            if open_exc.errno in (errno.ELOOP, errno.ENOTDIR):
                                try:
                                    lst = os.lstat(part, dir_fd=cur_fd)
                                except OSError:
                                    raise ValueError(
                                        f"screenshot path component is not a directory: {part!r}"
                                    ) from None
                                if stat.S_ISLNK(lst.st_mode):
                                    raise ValueError(
                                        f"screenshot path traverses a symlink: {part!r}"
                                    ) from None
                                raise ValueError(
                                    f"screenshot path component is not a directory: {part!r}"
                                ) from None
                            raise
                        created_or_raced = True
                    elif exc.errno in (errno.ELOOP, errno.ENOTDIR):
                        try:
                            lst = os.lstat(part, dir_fd=cur_fd)
                        except OSError:
                            raise ValueError(
                                f"screenshot path component is not a directory: {part!r}"
                            ) from None
                        if stat.S_ISLNK(lst.st_mode):
                            if not allow_symlinks or (create and not remaining):
                                raise ValueError(
                                    f"screenshot path traverses a symlink: {part!r}"
                                ) from None
                            if lst.st_uid not in (0, euid):
                                raise PermissionError(
                                    f"untrusted symlink ancestor {cur_label}: "
                                    f"uid={lst.st_uid} (expected 0 or {euid})"
                                ) from None
                            symlinks_followed += 1
                            if symlinks_followed > _MAX_ANCESTOR_SYMLINKS:
                                raise ValueError(
                                    f"too many levels of symbolic links resolving {root_path}"
                                ) from None
                            link_target = os.readlink(part, dir_fd=cur_fd)
                            if link_target.startswith("/"):
                                while len(stack) > 1:
                                    _, popped_fd = stack.pop()
                                    os.close(popped_fd)
                            target_parts = [p for p in link_target.split("/") if p and p != "."]
                            remaining.extendleft(reversed(target_parts))
                            continue
                        raise ValueError(
                            f"screenshot path component is not a directory: {part!r}"
                        ) from None
                    elif exc.errno == errno.ENOENT:
                        raise FileNotFoundError(
                            f"screenshot directory does not exist: {part!r}"
                        ) from None
                    else:
                        raise

                stack.append((part, next_fd))
                if remaining:
                    cls._verify_trusted_dir_fd(
                        next_fd,
                        euid,
                        is_session_dir=created_or_raced,
                        label=cur_label,
                    )

            if len(stack) <= 1:
                raise ValueError(f"screenshot root cannot be '/': {root_path}")
            canonical = Path("/", *(name for name, _ in stack[1:]))
            cls._verify_trusted_dir_fd(
                stack[-1][1], euid, is_session_dir=True, label=str(canonical)
            )
            _, root_fd = stack.pop()
            return root_fd, canonical
        finally:
            while stack:
                _, fd_to_close = stack.pop()
                os.close(fd_to_close)

    @classmethod
    def _open_trusted_subdirs(
        cls, root_fd: int, dir_parts: tuple[str, ...], root_path: Path
    ) -> int:
        """Walk ``dir_parts`` beneath ``root_fd`` with ``O_NOFOLLOW``, verifying each dir fd."""
        euid = cls._require_trust_primitives()
        if not dir_parts:
            return os.dup(root_fd)
        flags = os.O_RDONLY | os.O_DIRECTORY | os.O_CLOEXEC | os.O_NOFOLLOW
        cur_fd = root_fd
        cur_path = root_path
        owned = False
        try:
            for part in dir_parts:
                cur_path = cur_path / part
                try:
                    next_fd = os.open(part, flags, dir_fd=cur_fd)
                except OSError as exc:
                    if exc.errno == errno.ELOOP:
                        raise ValueError(f"screenshot path traverses a symlink: {part!r}") from None
                    if exc.errno == errno.ENOTDIR:
                        # Linux returns ENOTDIR (rather than ELOOP) for O_DIRECTORY | O_NOFOLLOW
                        # on a symlink; inspect lstat to report symlinks clearly.
                        try:
                            if stat.S_ISLNK(os.lstat(part, dir_fd=cur_fd).st_mode):
                                raise ValueError(
                                    f"screenshot path traverses a symlink: {part!r}"
                                ) from None
                        except OSError:
                            pass
                        raise ValueError(
                            f"screenshot path component is not a directory: {part!r}"
                        ) from None
                    if exc.errno == errno.ENOENT:
                        raise FileNotFoundError(
                            f"screenshot directory does not exist: {part!r}"
                        ) from None
                    raise
                if owned:
                    os.close(cur_fd)
                cur_fd = next_fd
                owned = True
                cls._verify_trusted_dir_fd(cur_fd, euid, is_session_dir=True, label=str(cur_path))
            result = cur_fd
            owned = False
            return result
        finally:
            if owned:
                os.close(cur_fd)

    @classmethod
    def _check_target_entry(cls, parent_fd: int, name: str, target: Path) -> None:
        """Reject symlinks, directories, non-regular files, or foreign-owned targets."""
        euid = cls._require_trust_primitives()
        try:
            st = os.lstat(name, dir_fd=parent_fd)
        except FileNotFoundError:
            return
        if stat.S_ISLNK(st.st_mode):
            raise ValueError(f"screenshot path is a symlink: {target}")
        if stat.S_ISDIR(st.st_mode):
            raise ValueError(f"screenshot path is a directory: {target}")
        if not stat.S_ISREG(st.st_mode):
            raise ValueError(f"screenshot path is not a regular file: {target}")
        if st.st_uid != euid:
            raise PermissionError(
                f"screenshot target is not owned by uid {euid} (uid={st.st_uid}): {target}"
            )

    @classmethod
    def _write_atomic_dirfd(cls, parent_fd: int, name: str, data: bytes, target: Path) -> None:
        """Write ``data`` to a temp file in ``parent_fd`` and atomically replace ``name``."""
        cls._require_trust_primitives()
        cls._check_target_entry(parent_fd, name, target)
        tmp_flags = os.O_WRONLY | os.O_CREAT | os.O_EXCL | os.O_CLOEXEC | os.O_NOFOLLOW
        tmp_name = ""
        fd = -1
        for _ in range(8):
            candidate = f".{name}.{os.getpid()}.{secrets.token_hex(6)}.tmp"
            try:
                fd = os.open(candidate, tmp_flags, 0o600, dir_fd=parent_fd)
                tmp_name = candidate
                break
            except FileExistsError:
                continue
        if fd < 0:
            raise FileExistsError(f"could not create temporary screenshot file for {target}")
        replaced = False
        try:
            try:
                view = memoryview(data)
                written = 0
                while written < len(view):
                    written += os.write(fd, view[written:])
            finally:
                os.close(fd)
            cls._check_target_entry(parent_fd, name, target)
            os.replace(tmp_name, name, src_dir_fd=parent_fd, dst_dir_fd=parent_fd)
            replaced = True
        finally:
            if not replaced:
                with contextlib.suppress(FileNotFoundError):
                    os.unlink(tmp_name, dir_fd=parent_fd)

    def _capture_screenshot(self, path: Path | str) -> tuple[Path, bytes]:
        open_root, matched_root, rel_parts, target = self._validate_screenshot_path(path)
        dir_parts, name = rel_parts[:-1], rel_parts[-1]

        # Pre-capture: walk from '/' enforcing the full ancestor + session-dir
        # trust boundary on every open fd and fail fast before spawning ImageMagick.
        pre_root_fd, canonical_root = self._open_trusted_root(
            open_root, allow_symlinks=(open_root != matched_root)
        )
        try:
            if canonical_root != matched_root:
                raise ValueError(
                    f"screenshot root {open_root} resolved to {canonical_root}, "
                    f"expected {matched_root}"
                )
            pre_parent_fd = self._open_trusted_subdirs(pre_root_fd, dir_parts, canonical_root)
            try:
                self._check_target_entry(pre_parent_fd, name, target)
            finally:
                os.close(pre_parent_fd)
        finally:
            os.close(pre_root_fd)

        # Capture to stdout with `png:-` so no path ever enters ImageMagick's
        # argv (`import` does not support POSIX `--` end-of-options).
        res = subprocess.run(
            [tool("import"), "-window", "root", "png:-"],
            env=self._env(),
            check=True,
            capture_output=True,
        )

        # Post-capture: re-traverse fresh from '/' using strict O_NOFOLLOW on
        # every component of canonical_root and dir_parts, re-enforcing the full
        # trust boundary on every open fd. Not holding a pre-capture dirfd across
        # capture prevents a rename during capture from redirecting via stale fd.
        post_root_fd, post_canonical = self._open_trusted_root(canonical_root, allow_symlinks=False)
        try:
            post_parent_fd = self._open_trusted_subdirs(post_root_fd, dir_parts, post_canonical)
            try:
                self._write_atomic_dirfd(post_parent_fd, name, res.stdout, target)
            finally:
                os.close(post_parent_fd)
        finally:
            os.close(post_root_fd)
        return target, res.stdout

    def screenshot(self, path: Path | str) -> Path:
        target, _ = self._capture_screenshot(path)
        return target

    @property
    def pid(self) -> int:
        assert self.game
        return self.game.pid


def ensure_private_dir(path: Path | str) -> Path:
    """Create ``path`` (and missing parents) as ``0o700`` under the screenshot trust boundary.

    Uses top-down ``dir_fd`` traversal with ``O_NOFOLLOW`` and ``os.mkdir(..., 0o700, dir_fd=...)``
    so permissive process umasks (e.g. ``0002``) never produce group/world-writable directories.
    Preexisting directories are never ``chmod``ded and fail closed if unsafe.
    """
    raw = os.fspath(path)
    if not isinstance(raw, str) or not raw or not raw.strip():
        raise ValueError("directory path must be a non-empty string or Path")
    if "\x00" in raw:
        raise ValueError(f"directory path contains NUL byte: {raw!r}")
    abs_path = Path(os.path.normpath(os.path.abspath(raw)))
    dir_fd, canonical = GameSession._open_trusted_root(abs_path, allow_symlinks=True, create=True)
    os.close(dir_fd)
    return canonical
