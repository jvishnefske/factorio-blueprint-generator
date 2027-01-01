"""End-to-end acceptance test for CountSensor against a REAL Factorio GUI.

Starts a GameSession on :98 with the deterministic run1 save, locks a
PoseSensor, walks the player onto the stone patch interior around (38.5, 11.5),
then locks a CountSensor on the mined-stone count by alternating mine bursts
(hold right mouse on the tile below the player) with idle-stability rounds.
Verifies mining success purely by observing memory. Run with:
.venv/bin/python live/countscan_selftest.py
"""

from __future__ import annotations

import shutil
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from live.driver import GameSession, ensure_private_dir  # noqa: E402
from live.memscan import CountSensor, PoseSensor, walk_to  # noqa: E402

#: The selftest's scratch tree inside the checkout (git-ignored live/runs/);
#: put the run1.zip save under live/saves/ there.
SCRATCH = ROOT / "live" / "runs" / "scratch"
SAVE_SRC = SCRATCH / "live" / "saves" / "run1.zip"
WORKDIR = SCRATCH / "live-scan"
DISPLAY = ":98"
STONE_SPOT = (38.5, 11.5)  # stone patch interior (walkable)
CURSOR = (640, 400)  # screen center + (0, 40): the tile below the player's feet


def cleanup_stale() -> None:
    """Kill leftovers of OUR previous :98 runs only (never touch :99)."""
    for pattern in (f"Xvfb {DISPLAY}", str(WORKDIR)):
        subprocess.run(["pkill", "-f", pattern], check=False)
    time.sleep(1.0)


def main() -> None:
    cleanup_stale()
    ensure_private_dir(WORKDIR)
    save = WORKDIR / "run1.zip"
    shutil.copy(SAVE_SRC, save)

    session = GameSession(workdir=WORKDIR, save=save, display=DISPLAY)
    pose = None
    count = None
    try:
        print("[counttest] starting Factorio ...")
        session.start()
        session.wait_loaded()
        session.ensure_ingame()

        print("[counttest] locking PoseSensor ...")
        pose = PoseSensor.find(session)
        p = pose.read()
        print(f"[counttest] pose={p[0]:.2f},{p[1]:.2f}; walking to stone patch {STONE_SPOT} ...")
        walk_to(session, pose, *STONE_SPOT)
        print(f"[counttest] standing at {pose.read()}")

        def mine_burst() -> None:
            # Stone hand-mining takes ~2s per item, and an autosave freeze can
            # swallow part of a burst: hold 4.5s so every burst lands 1-3 items.
            session.mouse_move(*CURSOR)
            session.mouse_down(3)
            time.sleep(4.5)
            session.mouse_up(3)
            time.sleep(0.4)

        print("[counttest] scanning for mined-item count ...")
        t0 = time.monotonic()
        count = CountSensor.find(session, pose, mine_burst)
        scan_time = time.monotonic() - t0
        print(
            f"[counttest] encoding={count.encoding.name} addr=0x{count.addr:x} "
            f"mirrors={len(count.mirrors)} bursts={count.info['bursts']} "
            f"idles={count.info['idles']} scan={scan_time:.1f}s "
            f"survivors={count.info['survivors']} value={count.info['value_at_lock']}"
        )

        n = 1000
        t0 = time.monotonic()
        for _ in range(n):
            count.read()
        latency_ms = (time.monotonic() - t0) / n * 1e3
        print(f"[counttest] read latency={latency_ms:.3f} ms")
        assert latency_ms < 5.0, f"read too slow: {latency_ms:.3f} ms"

        # acceptance: two bursts must land +2..8 in memory, then stay frozen
        v0 = count.read()
        mine_burst()
        mine_burst()
        time.sleep(0.5)
        v1 = count.read()
        print(f"[counttest] two bursts: {v0} -> {v1} (gain {v1 - v0})")
        assert 2 <= v1 - v0 <= 8, f"two-burst gain {v1 - v0} not in [2, 8]"
        time.sleep(5.0)
        v2 = count.read()
        print(f"[counttest] after 5s idle: {v2}")
        assert v2 == v1, f"count drifted while idle: {v1} -> {v2}"

        # BONUS: does the locked address survive inventory GUI shuffling? Open
        # inventory, screenshot, close, then confirm the address (a) still
        # holds a plausible small count and (b) still TRACKS a fresh mine burst.
        # Report the raw open/close delta so the pilot knows whether a pure GUI
        # op perturbs the value.
        session.key("e")
        time.sleep(2.0)
        session.screenshot(WORKDIR / "inv.png")
        v3 = count.read()
        session.close_guis()
        time.sleep(1.0)
        v4 = count.read()
        gui_delta = v4 - v2
        print(
            f"[counttest] inventory open/close: {v2} -> open={v3} -> closed={v4} "
            f"(delta {gui_delta:+d})"
        )
        assert 0 <= v4 < 10000, f"address went implausible across GUI ops: {v4}"
        mine_burst()
        time.sleep(0.5)
        v5 = count.read()
        print(f"[counttest] post-GUI mine burst: {v4} -> {v5} (gain {v5 - v4})")
        tracks = v5 > v4
        assert tracks, f"address stopped tracking after GUI ops: {v4} -> {v5}"
        survives = tracks and gui_delta == 0

        print(
            f"[counttest] PASS  encoding={count.encoding.name} "
            f"bursts={count.info['bursts']} idles={count.info['idles']} "
            f"scan={scan_time:.1f}s read={latency_ms:.3f}ms "
            f"mirrors={len(count.mirrors)} gain_check={v1 - v0} "
            f"gui_shuffle_delta={gui_delta:+d} "
            f"survives_shuffle_cleanly={survives} still_tracks_after_gui={tracks}"
        )
    finally:
        for s in (pose, count):
            if s is not None:
                s.close()
        session.stop()


if __name__ == "__main__":
    main()
