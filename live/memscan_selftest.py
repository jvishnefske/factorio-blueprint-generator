"""End-to-end acceptance test for live/memscan.py against a REAL Factorio GUI.

Starts a GameSession on :98 with the deterministic run1 save, locks a
PoseSensor onto the player position via differential memory scanning, then
verifies that commanded WASD movement is tracked and that closed-loop walk_to
reaches a distant point. Run with: .venv/bin/python live/memscan_selftest.py
"""

from __future__ import annotations

import math
import shutil
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from live.driver import GameSession, ensure_private_dir  # noqa: E402
from live.memscan import PoseSensor, calibrate_speed, walk_to  # noqa: E402

#: The selftest's scratch tree inside the checkout (git-ignored live/runs/);
#: put the run1.zip save under live/saves/ there.
SCRATCH = ROOT / "live" / "runs" / "scratch"
SAVE_SRC = SCRATCH / "live" / "saves" / "run1.zip"
WORKDIR = SCRATCH / "live-scan"
DISPLAY = ":98"


def main() -> None:
    ensure_private_dir(WORKDIR)
    save = WORKDIR / "run1.zip"
    shutil.copy(SAVE_SRC, save)

    session = GameSession(workdir=WORKDIR, save=save, display=DISPLAY)
    sensor = None
    try:
        print("[selftest] starting Factorio ...")
        session.start()
        session.wait_loaded()
        session.key("Tab")  # dismiss intro dialog
        time.sleep(2.0)

        print("[selftest] scanning for player position ...")
        t0 = time.monotonic()
        sensor = PoseSensor.find(session)
        scan_time = time.monotonic() - t0
        print(
            f"[selftest] encoding={sensor.encoding.name} addr=0x{sensor.addr:x} "
            f"mirrors={len(sensor.mirrors)} passes={sensor.info['passes']} "
            f"scan={scan_time:.1f}s subtile={sensor.info['subtile']} "
            f"survivors={sensor.info['survivors']}"
        )

        # read latency
        n = 1000
        t0 = time.monotonic()
        for _ in range(n):
            sensor.read()
        latency_ms = (time.monotonic() - t0) / n * 1e3
        pose = sensor.read()
        print(f"[selftest] pose={pose[0]:.2f},{pose[1]:.2f}  read latency={latency_ms:.3f} ms")
        assert latency_ms < 5.0, f"read too slow: {latency_ms:.3f} ms"

        # commanded east walk: x up 2..20 tiles, y steady
        x0, y0 = sensor.read()
        session.hold("d", 1.0)
        time.sleep(0.4)
        x1, y1 = sensor.read()
        print(f"[selftest] east walk: dx={x1 - x0:+.2f} dy={y1 - y0:+.2f}")
        assert 2.0 <= x1 - x0 <= 20.0, f"east walk dx={x1 - x0:.2f} not in [2, 20]"
        assert abs(y1 - y0) <= 0.5, f"east walk dy={y1 - y0:.2f} exceeds 0.5"

        # commanded south walk: y up 2..20 tiles, x steady
        session.hold("s", 1.0)
        time.sleep(0.4)
        x2, y2 = sensor.read()
        print(f"[selftest] south walk: dx={x2 - x1:+.2f} dy={y2 - y1:+.2f}")
        assert 2.0 <= y2 - y1 <= 20.0, f"south walk dy={y2 - y1:.2f} not in [2, 20]"
        assert abs(x2 - x1) <= 0.5, f"south walk dx={x2 - x1:.2f} exceeds 0.5"

        speeds = calibrate_speed(session, sensor)
        print(f"[selftest] speed east={speeds['east']:.2f} t/s south={speeds['south']:.2f} t/s")

        # closed-loop walk to a point ~25 tiles away; fractional target so a
        # tile-quantized mirror could not pass
        cx, cy = sensor.read()
        tx, ty = cx - 18.3, cy - 17.6  # back toward spawn-ish, ~25.4 tiles
        print(f"[selftest] walk_to ({tx:.1f}, {ty:.1f}) from ({cx:.1f}, {cy:.1f}) ...")
        t0 = time.monotonic()
        fx, fy = walk_to(session, sensor, tx, ty, tol=0.4)
        walk_time = time.monotonic() - t0
        dist = math.hypot(fx - tx, fy - ty)
        print(
            f"[selftest] arrived at ({fx:.2f}, {fy:.2f}), "
            f"error={dist:.2f} tiles in {walk_time:.1f}s"
        )
        assert dist < 1.0, f"walk_to error {dist:.2f} >= 1.0"

        print(
            f"[selftest] PASS  encoding={sensor.encoding.name} "
            f"scan={scan_time:.1f}s passes={sensor.info['passes']} "
            f"mirrors={len(sensor.mirrors)} read={latency_ms:.3f}ms "
            f"walk_to_err={dist:.2f}"
        )
    finally:
        if sensor is not None:
            sensor.close()
        session.stop()


if __name__ == "__main__":
    main()
