"""Live ``-m game`` test for live/state.py: boot a fresh deterministic map,
lock the tick and pose sensors, attach the M0 State reader and snapshot.

Slow (one full GUI boot under llvmpipe, ~3 min). Asserts the M0 exit
criteria that do not need an oracle round trip: a decoded start-kit
inventory, entities around the spawn, snapshot latency under 5 ms, and a
pristine (command-free) workdir afterwards.
"""

import json
import shutil
import sys
import time
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from live.driver import GameSession  # noqa: E402
from live.lab import create_save  # noqa: E402
from live.oracle import assert_pristine  # noqa: E402

DISPLAY = ":96"  # private to this test; lab.py uses :97


@pytest.mark.game
def test_state_attach_and_snapshot_live(tmp_path):
    from live.fastinput import XInput
    from live.poselock import find as pose_find
    from live.state import State
    from live.ticksensor import TickSensor

    save = create_save(tmp_path)
    live_save = tmp_path / "game-save.zip"
    shutil.copyfile(save, live_save)
    session = GameSession(
        workdir=tmp_path / "game", save=live_save, display=DISPLAY, fbdir=tmp_path / "fb"
    )
    session.start()
    session.wait_loaded()
    session.ensure_ingame()
    xi = None
    st = None
    try:
        xi = XInput(session.display)
        time.sleep(8)  # post-boot stutter (chunk gen) breaks the tick-rate band
        tick = None
        for attempt in range(3):
            try:
                tick = TickSensor.find(session)
                break
            except RuntimeError:
                if attempt == 2:
                    raise
                time.sleep(5)
        pose = pose_find(session, xi, tick)
        cache = tmp_path / "state-offsets.json"
        st = State.attach(session, pose=pose, tick=tick, xi=xi, offsets_cache=cache)

        snap = st.snapshot(radius=40.0)
        # Freeplay start kit: the inventory decodes to something.
        assert snap.inventory, "empty decoded inventory on a freeplay start"
        assert all(0 < c < 10_000 for c in snap.inventory.values()), snap.inventory
        assert abs(snap.x) < 500 and abs(snap.y) < 500
        assert snap.tick is not None and snap.tick > 0
        # A fresh spawn is surrounded by entities (crash site, trees, ores).
        assert len(snap.entities) >= 10, [e.as_dict() for e in snap.entities]
        assert all(abs(e.x - snap.x) <= 41 and abs(e.y - snap.y) <= 41 for e in snap.entities)

        # Static entities must read back identically (no input in between).
        def static_set(entities):
            return {
                (e.name, e.x, e.y, e.direction)
                for e in entities
                if e.cls not in ("Character", "Unit")
            }

        snap2 = st.snapshot(radius=40.0)
        assert static_set(snap.entities) == static_set(snap2.entities)
        assert snap.inventory == snap2.inventory

        # M0 exit criterion: snapshot under 5 ms (p95 of 100).
        times = []
        for _ in range(100):
            t0 = time.perf_counter()
            st.snapshot(radius=32.0)
            times.append(time.perf_counter() - t0)
        p95 = sorted(times)[94]
        assert p95 < 0.005, f"snapshot p95 {p95 * 1e3:.2f} ms"

        # The offsets cache was written for this build and reloads.
        cached = json.loads(cache.read_text())
        assert cached["syms"]["get_main_inventory"] > 0
        assert len(cached["vtables"]) > 1000
    finally:
        if st is not None:
            st.close()
        if xi is not None:
            xi.close()
        session.stop()

    assert_pristine(session.workdir)
