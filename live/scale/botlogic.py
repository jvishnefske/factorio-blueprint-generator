"""The game-free logic of the scale-test bots (live/scale/bot.py, live/scale/xbot.py).

Everything a process-spawning main loop decides lives here as small functions and
classes with injected clocks and callbacks, so it is unit-tested without a game:
argument parsing (every path confined), the JSON event lines, the periodic tick
event, the shutdown flag the signal handlers set, the stop conditions of a run,
the walk patterns, the tree-mining retry policy, the graceful-close sequence and
the autosave counting of the GUI game log.
"""

from __future__ import annotations

import argparse
import ipaddress
import json
import os
import re
import shutil
import signal
import sys
import threading
import time
from collections.abc import Callable, Iterator
from dataclasses import dataclass
from pathlib import Path

from factorio_bot.safepath import SCRATCH_ROOT, UnsafePathError, confined, x_display

TICK_INTERVAL_S = 5.0
#: exit status of a run that ended because the game or the connection was lost
EXIT_LOST = 1
#: StartWalking vectors of the square walk, east first
SQUARE = (
    ("east", (1.0, 0.0)),
    ("south", (0.0, 1.0)),
    ("west", (-1.0, 0.0)),
    ("north", (0.0, -1.0)),
)
SQUARE_LEG_S = 4.0
#: how many failed trees a mining loop remembers before it forgets them
EXCLUDE_LIMIT = 50


# -- JSON event lines -------------------------------------------------------------


_IPV4_RE = re.compile(r"(\d{1,3})\.(\d{1,3})\.(\d{1,3})\.(\d{1,3})")


def local_address(text: str) -> str:
    """`text` as a loopback or private-network IPv4 address, else an argparse error.

    The bot is pointed at a game server on this machine or its LAN (IPv4, matching
    `NetClient`'s AF_INET socket), never at an arbitrary host. Rebuilt from its
    integer octets so no raw CLI string reaches ``socket.connect``.
    """
    m = _IPV4_RE.fullmatch(text)
    if m is None:
        raise argparse.ArgumentTypeError(f"not an IPv4 address: {text!r}")
    try:
        ip = ipaddress.IPv4Address(text)
    except ValueError:
        raise argparse.ArgumentTypeError(f"not an IPv4 address: {text!r}") from None
    is_local = ip.is_loopback or (ip.is_private and not ip.is_link_local and not ip.is_unspecified)
    if not is_local:
        raise argparse.ArgumentTypeError(f"{text!r} is not a loopback or private address")
    return f"{int(m.group(1))}.{int(m.group(2))}.{int(m.group(3))}.{int(m.group(4))}"


def emit(event: dict, out=None) -> None:
    """One JSON object per line, flushed (the orchestrator reads these from a pipe)."""
    print(json.dumps(event, separators=(",", ":")), file=out or sys.stdout, flush=True)


def ready_event(pids: dict[str, int | None], port: int | None, **extra) -> dict:
    return {"event": "ready", "pids": pids, "port": port, **extra}


def exit_event(reason: str, **extra) -> dict:
    return {"event": "exit", "reason": reason, **extra}


def final_exit_event(reason: str, state: dict, close_errors: list) -> dict:
    """The exit line of a headless run: the worker's non-empty counters, then how closing went.

    The worker's own counters may include an ``errors`` key; the close result is reported
    as ``close_errors`` so the two never collide (they once did: exit code 1 on every close).
    """
    return exit_event(reason, **{k: v for k, v in state.items() if v}, close_errors=close_errors)


class TickEmitter:
    """Emits ``{"event": "tick", "wall": ..., **snapshot()}`` at most every `interval` s."""

    def __init__(
        self,
        snapshot: Callable[[], dict],
        out: Callable[[dict], None] = emit,
        interval: float = TICK_INTERVAL_S,
        clock: Callable[[], float] = time.time,
    ):
        self.snapshot = snapshot
        self.out = out
        self.interval = interval
        self.clock = clock
        self._next: float | None = None
        self.count = 0

    def poll(self) -> bool:
        """Emit a tick event if one is due; True when it did."""
        now = self.clock()
        if self._next is not None and now < self._next:
            return False
        self._next = now + self.interval
        self.count += 1
        self.out({"event": "tick", "wall": now, **self.snapshot()})
        return True


# -- shutdown and stop conditions --------------------------------------------------


class Shutdown:
    """The flag SIGTERM/SIGINT set; waiting on it is the loops' interruptible sleep."""

    def __init__(self) -> None:
        self._event = threading.Event()
        self.signum: int | None = None

    def request(self, signum: int | None = None, _frame=None) -> None:
        if self.signum is None:
            self.signum = signum
        self._event.set()

    @property
    def requested(self) -> bool:
        return self._event.is_set()

    def wait(self, timeout: float) -> bool:
        return self._event.wait(timeout)

    def install(self, sig=signal) -> None:
        for s in (sig.SIGTERM, sig.SIGINT):
            sig.signal(s, self.request)

    @property
    def reason(self) -> str:
        if self.signum is None:
            return "stop requested"
        return f"signal {signal.Signals(self.signum).name}"


class Stopped(Exception):
    """Raised inside a worker thread to unwind it once a shutdown was requested."""


@dataclass(frozen=True)
class Stop:
    """Why a run ended; `clean` runs (signal, --seconds) exit 0, the others do not."""

    reason: str
    clean: bool

    @property
    def code(self) -> int:
        return 0 if self.clean else EXIT_LOST


class Session:
    """Stop conditions plus the periodic tick event, checked from every wait."""

    def __init__(
        self,
        shutdown: Shutdown,
        ticks: TickEmitter,
        alive: Callable[[], str | None] = lambda: None,
        seconds: float = 0.0,
        clock: Callable[[], float] = time.monotonic,
        slice_s: float = 0.25,
    ):
        self.shutdown = shutdown
        self.ticks = ticks
        self.alive = alive
        self.clock = clock
        self.slice_s = slice_s
        self.deadline = clock() + seconds if seconds > 0 else None

    def check(self) -> Stop | None:
        """The reason to stop, or None; emits the tick event when it is due."""
        if self.shutdown.requested:
            return Stop(self.shutdown.reason, True)
        if self.deadline is not None and self.clock() >= self.deadline:
            return Stop("seconds elapsed", True)
        lost = self.alive()
        if lost:
            return Stop(lost, False)
        self.ticks.poll()
        return None

    def pause(self, seconds: float) -> Stop | None:
        """Wait `seconds`, returning early with the Stop reason if the run must end."""
        end = self.clock() + seconds
        while True:
            stop = self.check()
            if stop is not None:
                return stop
            left = end - self.clock()
            if left <= 0:
                return None
            self.shutdown.wait(min(self.slice_s, left))


class GuardedClient:
    """A NetClient whose ``act`` raises `Stopped` once a shutdown was requested.

    The tree-mining function is a long blocking loop that only talks to the game
    through ``act``; this is how a SIGTERM unwinds it without touching that code."""

    def __init__(self, client, shutdown: Shutdown):
        self._client = client
        self._shutdown = shutdown

    def act(self, action_type: int, data: tuple = ()) -> None:
        if self._shutdown.requested:
            raise Stopped
        self._client.act(action_type, data)

    def __getattr__(self, name: str):
        return getattr(self._client, name)


def close_all(steps: list[tuple[str, Callable[[], object]]]) -> list[str]:
    """Run every close step in order; one that raises is recorded, never stops the rest."""
    errors = []
    for name, step in steps:
        try:
            step()
        except Exception as e:
            errors.append(f"{name}: {type(e).__name__}: {e}")
    return errors


# -- walking and mining policy -----------------------------------------------------


def square_legs() -> Iterator[tuple[str, tuple[float, float]]]:
    """East, south, west, north, forever: a square walk comes back where it started."""
    while True:
        yield from SQUARE


def walk_leg(
    act: Callable[[int, tuple], None],
    pause: Callable[[float], Stop | None],
    vector: tuple[float, float],
    seconds: float,
    start: int,
    stop: int,
) -> Stop | None:
    """StartWalking `vector`, wait `seconds`, StopWalking (also when the wait is cut short)."""
    act(start, vector)
    try:
        return pause(seconds)
    finally:
        act(stop, ())


def _run_attempt(
    attempt: Callable[[list[tuple[float, float]]], dict],
    exclude: list[tuple[float, float]],
    state: dict,
) -> dict | None:
    try:
        return attempt(exclude)
    except Stopped:
        return None
    except Exception as e:
        state["errors"] += 1
        state["last_error"] = f"{type(e).__name__}: {e}"
        return {"ok": False}


def _walk_fallback(
    leg: Callable[[tuple[float, float]], Stop | None],
    vector: tuple[float, float],
    pause: Callable[[float], Stop | None],
    state: dict,
    retry_s: float,
) -> bool:
    """Walk one fallback leg; return True when the loop should stop."""
    try:
        return leg(vector) is not None
    except Stopped:
        return True
    except Exception as e:
        state["errors"] += 1
        state["last_error"] = f"{type(e).__name__}: {e}"
        return pause(retry_s) is not None


def tree_loop(
    attempt: Callable[[list[tuple[float, float]]], dict],
    leg: Callable[[tuple[float, float]], Stop | None],
    pause: Callable[[float], Stop | None],
    state: dict,
    stopped: Callable[[], bool],
    retry_s: float = 1.0,
) -> None:
    """Mine tree after tree until `stopped`; no failure ends it.

    `attempt(exclude)` walks to the nearest tree not in `exclude` and mines it,
    returning the spike's result dict. A tree it failed on is excluded from the next
    attempts (the next-nearest is tried); when no tree is reachable at all the loop
    walks one leg of a square and forgets its exclusions. `state` collects counters
    and the wood count for the tick events."""
    exclude: list[tuple[float, float]] = []
    legs = square_legs()
    state.update(attempts=0, trees=0, errors=0, wood=state.get("wood"))
    while not stopped():
        res = _run_attempt(attempt, exclude, state)
        if res is None:
            return
        state["attempts"] += 1
        wood = res.get("wood")
        if wood:
            state["wood"] = int(wood[1])
        if res.get("ok"):
            state["trees"] += 1
            exclude.clear()
            continue
        tree = res.get("tree")
        if tree is not None:
            exclude.append((float(tree[0]), float(tree[1])))
            del exclude[:-EXCLUDE_LIMIT]
            if pause(0.2) is not None:
                return
            continue
        # no tree in reach (or no character yet): walk a square leg and look again
        exclude.clear()
        if _walk_fallback(leg, next(legs)[1], pause, state, retry_s):
            return


# -- the GUI bot's cycle -----------------------------------------------------------

#: (kind, argument, seconds) of one xbot cycle: walk east, walk west, mine, idle
XBOT_CYCLE = (
    ("hold", "d", 3.0),
    ("hold", "a", 3.0),
    ("mine", None, 2.0),
    ("idle", None, 2.0),
)


def run_cycle(
    game,
    pause: Callable[[float], Stop | None],
    mine_at: tuple[int, int],
    cycle=XBOT_CYCLE,
) -> Stop | None:
    """One pass over `cycle` with a GameSession-like `game`; the first Stop ends it."""
    for kind, arg, seconds in cycle:
        if kind == "hold":
            game.hold(arg, seconds)
            stop = pause(0.0)
        elif kind == "mine":
            game.mouse_move(*mine_at)
            game.mouse_down(1)
            try:
                stop = pause(seconds)
            finally:
                game.mouse_up(1)
        else:
            stop = pause(seconds)
        if stop is not None:
            return stop
    return None


def ingame_probes(size: tuple[int, int]) -> tuple[tuple[int, int], ...]:
    """`GameSession.ensure_ingame` probe points for a window of `size`.

    The research panel hugs the top right corner. The freeplay intro dialog sits above
    the hotbar, just left of the centre; the strip between its top edge and its first
    line of text is flat grey, and without the dialog that spot shows the world (a
    point lower down would land on the hotbar's grey slots, which look like the dialog).
    Measured on a 960x540 window: panel (850, 52), dialog (400, 316) and (560, 316)."""
    w, h = size
    return ((w - 110, 52), (w // 2 - 80, h // 2 + 46), (w // 2 + 80, h // 2 + 46))


def mine_target(size: tuple[int, int]) -> tuple[int, int]:
    """Screen point right of the centre, where the character's reach lands on a tree."""
    return size[0] // 2 + 60, size[1] // 2


# -- the GUI game log --------------------------------------------------------------

#: ``  190.350 Info AppManager.cpp:324: Saving to _autosave1 (blocking).``
AUTOSAVE_RE = re.compile(r"^\s*(\d+\.\d+) Info AppManager\.cpp:\d+: Saving to _autosave\d+\b")
LOG_TIME_RE = re.compile(r"^\s*(\d+\.\d+) ")


def autosave_times(log_text: str) -> list[float]:
    """The log's seconds prefix of every autosave line, oldest first."""
    return [float(m.group(1)) for line in log_text.splitlines() if (m := AUTOSAVE_RE.match(line))]


def last_log_time(log_text: str) -> float | None:
    """The seconds prefix of the newest timestamped line, or None."""
    for line in reversed(log_text.splitlines()):
        if m := LOG_TIME_RE.match(line):
            return float(m.group(1))
    return None


def read_text(path: Path) -> str:
    """A log's text, empty when it does not exist yet."""
    try:
        return path.read_text(errors="replace")
    except OSError:
        return ""


def autosave_snapshot(log_path: Path) -> dict:
    """The tick event's fields for the GUI bot: autosave count and the log clock."""
    text = read_text(log_path)
    times = autosave_times(text)
    return {"autosaves": len(times), "autosave_s": times[-3:], "log_s": last_log_time(text)}


def ksm_outcome(log_text: str) -> str | None:
    """The ``ksm_prctl`` outcome the wrapper wrote into a process log, if any."""
    for line in log_text.splitlines():
        if line.startswith("{") and '"ksm_prctl"' in line:
            try:
                return str(json.loads(line)["ksm_prctl"])
            except (ValueError, KeyError):
                return None
    return None


# -- arguments ---------------------------------------------------------------------


def scratch_path(value: str) -> Path:
    """A path argument, confined to the repo, the cwd and the scratch tree."""
    try:
        return confined(value, SCRATCH_ROOT)
    except UnsafePathError as e:
        raise argparse.ArgumentTypeError(str(e)) from None


def parse_size(value: str) -> tuple[int, int]:
    m = re.fullmatch(r"(\d{3,4})x(\d{3,4})", value.strip())
    if m is None:
        raise argparse.ArgumentTypeError(f"not a size like 960x540: {value!r}")
    return int(m.group(1)), int(m.group(2))


def _port(value: str) -> int:
    port = int(value)
    if not 1024 <= port <= 65535:
        raise argparse.ArgumentTypeError(f"port out of range: {port}")
    return port


def parse_bot_args(argv: list[str] | None = None) -> argparse.Namespace:
    ap = argparse.ArgumentParser(
        prog="python -m live.scale.bot", description="One protocol-bot instance."
    )
    ap.add_argument("--mode", choices=("headless", "client"), required=True)
    ap.add_argument("--root", type=scratch_path, help="scratch root of a headless instance")
    ap.add_argument("--name", default="scalebot")
    ap.add_argument("--port", type=_port, default=None)
    ap.add_argument(
        "--host",
        type=local_address,
        default="127.0.0.1",
        help="server IP address in client mode (loopback or private network only)",
    )
    ap.add_argument("--template", type=scratch_path, default=None, help="template zip to copy")
    ap.add_argument("--seconds", type=float, default=0.0, help="run this long (0 = forever)")
    ap.add_argument("--ksm", action="store_true", help="start the server through ksmwrap")
    args = ap.parse_args(argv)
    args.host = local_address(args.host)
    if args.mode == "client" and args.port is None:
        ap.error("--mode client needs --port")
    if args.mode == "headless" and args.root is None:
        ap.error("--mode headless needs --root")
    if args.seconds < 0:
        ap.error("--seconds must be >= 0")
    return args


def parse_xbot_args(argv: list[str] | None = None) -> argparse.Namespace:
    ap = argparse.ArgumentParser(
        prog="python -m live.scale.xbot", description="One X11 GUI Factorio instance."
    )
    ap.add_argument("--display", type=x_display, required=True)
    ap.add_argument("--root", type=scratch_path, required=True)
    ap.add_argument("--name", required=True)
    ap.add_argument("--save", type=scratch_path, required=True)
    ap.add_argument("--seconds", type=float, default=0.0, help="run this long (0 = forever)")
    ap.add_argument("--size", type=parse_size, default=(960, 540))
    ap.add_argument("--autosave-minutes", type=int, default=1)
    ap.add_argument("--ksm", action="store_true", help="start the game through ksmwrap")
    args = ap.parse_args(argv)
    if not re.fullmatch(r"[A-Za-z0-9._-]+", args.name):
        ap.error("--name may only contain letters, digits, '.', '_' and '-'")
    if args.seconds < 0:
        ap.error("--seconds must be >= 0")
    return args


def seed_template(root: Path, template: Path, seed: int) -> Path:
    """Put `template` where ``ensure_template`` looks for the seed's save.

    With the file in place ``ensure_template`` does not run ``--create``, so many
    instances starting at once do not each generate a map. Copy then rename: a
    concurrent reader never sees half a zip."""
    base = root / "base"
    base.mkdir(parents=True, exist_ok=True)
    dest = base / f"proto-{seed}.zip"
    if not dest.exists():
        tmp = dest.with_suffix(f".tmp{os.getpid()}")
        shutil.copyfile(template, tmp)
        tmp.replace(dest)
    return dest
