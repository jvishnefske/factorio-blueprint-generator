"""A stand-in instance for testing the orchestrator and the ramp runner without a game.

Holds `--mb` megabytes, reports ready and a tick counter at 60 ticks per second like
the real bots (live/scale/botlogic.py), and exits 0 on SIGTERM.
"""

from __future__ import annotations

import argparse
import json
import os
import signal
import sys
import time


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--mb", type=int, default=8)
    ap.add_argument("--seconds", type=float, default=0.0, help="0 = until SIGTERM")
    args = ap.parse_args(argv)
    stop = []
    signal.signal(signal.SIGTERM, lambda *_: stop.append(1))
    held = bytearray(b"\x01") * (args.mb * 1024 * 1024)  # touched, so it is resident
    t0 = time.time()
    print(json.dumps({"event": "ready", "pids": {"bot": os.getpid()}, "port": None}), flush=True)
    while not stop and (not args.seconds or time.time() - t0 < args.seconds):
        now = time.time()
        print(json.dumps({"event": "tick", "wall": now, "tick": int((now - t0) * 60)}), flush=True)
        time.sleep(0.2)
    print(json.dumps({"event": "exit", "reason": "term", "held": len(held)}), flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
