"""Attach a VNC server to a bot display so a human can watch (or take over).

Usage:
    python live/vncview.py [--display :99] [--port 5999]
    # then connect with any viewer, e.g.:
    #   nix-shell -p tigervnc --run 'vncviewer localhost:5999'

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
from driver import _TOOL_FALLBACKS, tool  # noqa: E402

_TOOL_FALLBACKS["x11vnc"] = "/nix/store/d62lx5pxvpqiwmdkrnvb521jrx2r0zsv-x11vnc-0.9.17/bin/x11vnc"


def attach_vnc(display: str = ":99", port: int = 5999, view_only: bool = False):
    """Start x11vnc mirroring `display` on localhost:`port`. Returns the process."""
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


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--display", default=":99")
    ap.add_argument("--port", type=int, default=5999)
    ap.add_argument("--view-only", action="store_true")
    args = ap.parse_args()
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
