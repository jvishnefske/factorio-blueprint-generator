"""Find the bot's private X display, so the helper CLIs need no --display.

Every harness starts its own Xvfb on a display number of its choosing
(speedrun :95, tickmover selftest :96, lab :97, ...), so no fixed default
is right. Instead the running processes are read: the candidates are the
Xvfb servers this user owns, and a server with a Factorio client on it
(a factorio process whose DISPLAY names it) is preferred over an idle one;
among equals the most recently started wins. The user's desktop X server
is not an Xvfb and is never a candidate.

`pick_display` is pure and unit tested; only `scan_proc` reads /proc.

Which display numbers are taken at all (by anyone's X server, ours or not)
comes from the kernel's table of UNIX sockets: `listening_displays` parses it,
`displays_in_use` reads it. A display is taken while some process listens on
its X socket (``.X11-unix/X<n>``, as a file or in the abstract namespace); a
socket file a dead server left behind does not count, the X server replaces it.
"""

from __future__ import annotations

import os
import re
from dataclasses import dataclass
from pathlib import Path

#: The kernel's table of UNIX sockets in this network namespace.
PROC_NET_UNIX = Path("/proc/net/unix")
#: Flags bit of a listening socket in that table (__SO_ACCEPTCON).
_SO_ACCEPTCON = 0x10000
_X_SOCKET_RE = re.compile(r"/\.X11-unix/X(\d+)$")


@dataclass(frozen=True)
class Proc:
    """The few facts about one process that display discovery needs."""

    pid: int
    argv: tuple[str, ...]
    start: int  # start time in clock ticks since boot (/proc/<pid>/stat field 22)
    display: str | None = None  # DISPLAY from its environment, if readable


@dataclass(frozen=True)
class Choice:
    display: str
    candidates: tuple[str, ...]  # every bot display found, the chosen one included
    has_game: bool  # a Factorio client is attached to the chosen display


def xvfb_display(argv: tuple[str, ...]) -> str | None:
    """The display an Xvfb command line serves (':95'), or None if not an Xvfb."""
    if not argv or Path(argv[0]).name != "Xvfb":
        return None
    for arg in argv[1:]:
        if arg.startswith(":") and arg[1:].isdigit():
            return arg
    return ":0"  # Xvfb with no display argument serves :0


def is_factorio(argv: tuple[str, ...]) -> bool:
    return bool(argv) and "factorio" in Path(argv[0]).name


def pick_display(procs: list[Proc]) -> Choice | None:
    """Choose the bot display from a process listing; None if no Xvfb runs."""
    servers: dict[str, int] = {}  # display -> newest start
    for p in procs:
        d = xvfb_display(p.argv)
        if d is not None:
            servers[d] = max(servers.get(d, p.start), p.start)
    if not servers:
        return None
    with_game = {p.display for p in procs if is_factorio(p.argv) and p.display in servers}
    best = max(servers, key=lambda d: (d in with_game, servers[d]))
    ordered = tuple(sorted(servers, key=lambda d: int(d[1:])))
    return Choice(best, ordered, best in with_game)


def _read_proc(pid_dir: Path) -> Proc | None:
    try:
        raw = (pid_dir / "cmdline").read_bytes()
        stat = (pid_dir / "stat").read_text()
    except OSError:
        return None  # exited, or not ours to read
    argv = tuple(a.decode(errors="replace") for a in raw.split(b"\0") if a)
    if not argv:
        return None  # kernel thread
    # comm (field 2) may hold spaces and parens: split after its closing paren.
    start = int(stat[stat.rindex(")") + 2 :].split()[19])
    display = None
    if is_factorio(argv):
        try:
            for var in (pid_dir / "environ").read_bytes().split(b"\0"):
                if var.startswith(b"DISPLAY="):
                    display = var[8:].decode(errors="replace")
        except OSError:
            pass  # the process has gone or is not ours: it names no display
    return Proc(int(pid_dir.name), argv, start, display)


def scan_proc(root: Path = Path("/proc"), uid: int | None = None) -> list[Proc]:
    """Every process owned by `uid` (default: this user), as `Proc`s."""
    uid = os.getuid() if uid is None else uid
    procs = []
    for d in root.iterdir():
        if not d.name.isdigit():
            continue
        try:
            if d.stat().st_uid != uid:
                continue
        except OSError:
            continue
        p = _read_proc(d)
        if p is not None:
            procs.append(p)
    return procs


def find_display(procs: list[Proc] | None = None) -> Choice:
    """The bot display to use; raises RuntimeError if there is none."""
    choice = pick_display(scan_proc() if procs is None else procs)
    if choice is None:
        raise RuntimeError("no bot display found (no Xvfb running): pass --display")
    return choice


def describe(choice: Choice) -> str:
    """One line saying which display was picked, and the others if any."""
    game = "with Factorio" if choice.has_game else "no Factorio on it"
    others = [d for d in choice.candidates if d != choice.display]
    line = f"using display {choice.display} ({game})"
    if others:
        line += f"; also running: {' '.join(others)} (pass --display to pick one)"
    return line


def display_number(display: str) -> int | None:
    """The number of a local display spec (':95', ':95.0' -> 95), or None."""
    spec = display.lstrip(":").split(".", 1)[0]
    return int(spec) if spec.isdigit() else None


def listening_displays(table: str) -> set[int]:
    """Display numbers with a listening X socket in a /proc/net/unix listing."""
    found: set[int] = set()
    for line in table.splitlines()[1:]:
        parts = line.split()
        if len(parts) < 8:
            continue  # an unbound socket has no path
        try:
            flags = int(parts[3], 16)
        except ValueError:
            continue
        m = _X_SOCKET_RE.search(parts[7])
        if m and flags & _SO_ACCEPTCON:
            found.add(int(m.group(1)))
    return found


def displays_in_use(table: Path = PROC_NET_UNIX) -> set[int]:
    """Every display number some X server listens on right now."""
    return listening_displays(table.read_text(errors="replace"))
