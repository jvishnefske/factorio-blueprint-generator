"""Attach a VNC server to a bot display so a human can watch (or take over).

Usage:
    python live/vncview.py [--display :N] [--port P]
    # with no --display, the bot's running Xvfb is found (see xdisplay.py);
    # the port defaults to 5900+N, e.g. :96 -> 5996. Then connect with e.g.:
    #   nix run nixpkgs#tigervnc -- localhost:5996

    python live/vncview.py --watch [--viewer] [--display :N] [--port 5999]
    # keeps running: mirrors whichever bot display is current on ONE fixed
    # port (default 5999), and re-attaches when that display dies or a newer
    # run starts. --viewer also opens a viewer, reopened after each re-attach.
    # --display pins the watch to one display number (re-attached when it
    # comes back, e.g. the next run of the same harness).

The VNC server is view+interact, bound to localhost only, no password — it
mirrors the Xvfb display the bot's game runs on, so a viewer sees exactly what
the bot sees and can grab the keyboard/mouse at any time.
"""

from __future__ import annotations

import argparse
import subprocess
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(1, str(Path(__file__).resolve().parent.parent))
from driver import tool  # noqa: E402
from xdisplay import describe, find_display, pick_display, scan_proc, xvfb_display  # noqa: E402

WATCH_PORT = 5999  # one port for every run, so a viewer never has to change address


def attach_vnc(display: str = ":99", port: int = 5999, view_only: bool = False):
    """Start x11vnc mirroring `display` on localhost:`port`. Returns the process."""
    from factorio_bot.safepath import x_display

    display = x_display(display)  # ':N' rebuilt from its number, nothing else reaches argv
    port = int(port)
    if not 1024 <= port <= 65535:
        raise ValueError(f"VNC port {port} is outside 1024..65535")
    cmd = [
        tool("x11vnc"),
        "-display",
        display,
        "-rfbport",
        str(port),
        "-localhost",
        "-forever",
        "-shared",
        "-nopw",
        "-quiet",
    ]
    if view_only:
        cmd.append("-viewonly")
    import os

    # x11vnc refuses to start when it sees a Wayland session, even with an
    # explicit X display target — scrub Wayland vars and pin DISPLAY.
    env = {k: v for k, v in os.environ.items() if not k.startswith("WAYLAND")}
    env["DISPLAY"] = display
    proc = subprocess.Popen(cmd, env=env, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    time.sleep(1.0)
    if proc.poll() is not None:
        raise RuntimeError(f"x11vnc exited immediately (is {display} up?)")
    return proc


def default_port(display: str) -> int:
    """The conventional VNC port for an X display: 5900 + its number."""
    return 5900 + int(display.lstrip(":").split(".")[0])


def watch_target(procs, pinned: str | None = None) -> str | None:
    """The display a watch should mirror now: the pinned one while its Xvfb
    runs, else the current bot display; None when there is nothing to mirror."""
    if pinned is not None:
        return pinned if any(xvfb_display(p.argv) == pinned for p in procs) else None
    choice = pick_display(procs)
    return None if choice is None else choice.display


def _stop(proc, timeout: float = 5.0) -> None:
    if proc is None or proc.poll() is not None:
        return
    proc.terminate()
    try:
        proc.wait(timeout=timeout)
    except subprocess.TimeoutExpired:
        proc.kill()
        proc.wait()


def spawn_viewer(port: int):
    """Open a VNC viewer on localhost:`port` (TigerVNC)."""
    return subprocess.Popen(
        [tool("vncviewer"), f"localhost:{port}"],
        stdout=subprocess.DEVNULL,
        stderr=subprocess.DEVNULL,
    )


class Watcher:
    """Keeps one x11vnc mirroring the current bot display on a fixed port.

    Each `step` rescans the processes: when the mirrored display has gone
    (x11vnc exits with its X server) or a different display has become the
    target (a newer run), the old server is stopped and a new one attached.
    An attach that fails is retried on the next step. Messages are logged
    only when something changes, so an idle wait prints one line, not one
    per poll.
    """

    def __init__(
        self,
        port: int = WATCH_PORT,
        view_only: bool = False,
        pinned: str | None = None,
        viewer: bool = False,
        scan=scan_proc,
        attach=attach_vnc,
        open_viewer=spawn_viewer,
        log=print,
    ):
        self.port, self.view_only, self.pinned, self.viewer = port, view_only, pinned, viewer
        self.scan, self.attach, self.open_viewer, self.log = scan, attach, open_viewer, log
        self.server = None
        self.display: str | None = None
        self.viewer_proc = None
        self._last = ""

    def _say(self, msg: str) -> None:
        if msg != self._last:
            self.log(msg, flush=True)
            self._last = msg

    def step(self) -> None:
        target = watch_target(self.scan(), self.pinned)
        alive = self.server is not None and self.server.poll() is None
        if alive and target == self.display:
            return
        if self.server is not None:
            if alive:
                self._say(f"{target or 'nothing'} is now current: leaving {self.display}")
            else:
                self._say(f"x11vnc on {self.display} has exited")
            _stop(self.server)
            self.server, self.display = None, None
        if target is None:
            what = f"display {self.pinned}" if self.pinned else "a bot display"
            self._say(f"waiting for {what} ...")
            return
        try:
            self.server = self.attach(target, self.port, self.view_only)
        except RuntimeError as e:
            self._say(f"attach to {target} failed, will retry: {e}")
            return
        self.display = target
        self._say(f"mirroring {target} on localhost:{self.port}")
        if self.viewer:
            _stop(self.viewer_proc)  # a viewer of the old server is stuck on an error
            self.viewer_proc = self.open_viewer(self.port)

    def close(self) -> None:
        _stop(self.server)
        _stop(self.viewer_proc)
        self.server = self.viewer_proc = None

    def run(self, interval: float = 2.0, sleep=time.sleep) -> None:
        try:
            while True:
                self.step()
                sleep(interval)
        except KeyboardInterrupt:
            pass
        finally:
            self.close()


def main() -> int:
    ap = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    ap.add_argument("--display", help="X display to mirror (default: the bot's running Xvfb)")
    ap.add_argument("--port", type=int, help="VNC port (default: 5900 + display number)")
    ap.add_argument("--view-only", action="store_true")
    ap.add_argument(
        "--watch",
        action="store_true",
        help=f"keep running and follow the current bot display (port default {WATCH_PORT})",
    )
    ap.add_argument("--viewer", action="store_true", help="with --watch: also open vncviewer")
    ap.add_argument("--interval", type=float, default=2.0, help="with --watch: poll seconds")
    args = ap.parse_args()
    if args.viewer and not args.watch:
        ap.error("--viewer needs --watch")
    if args.watch:
        port = WATCH_PORT if args.port is None else args.port
        print(f"watching for bot displays; connect with  vncviewer localhost:{port}")
        print("(Ctrl-C here to stop)", flush=True)
        Watcher(port, args.view_only, args.display, args.viewer).run(args.interval)
        return 0
    if args.display is None:
        try:
            choice = find_display()
        except RuntimeError as e:
            ap.error(str(e))
        else:
            print(describe(choice))
            args.display = choice.display
    if args.port is None:
        args.port = default_port(args.display)
    proc = attach_vnc(args.display, args.port, args.view_only)
    print(f"VNC up: connect with  vncviewer localhost:{args.port}")
    print("(view+control; Ctrl-C here to stop mirroring)")
    try:
        proc.wait()
    except KeyboardInterrupt:
        proc.terminate()
    return 0


if __name__ == "__main__":
    sys.exit(main())
