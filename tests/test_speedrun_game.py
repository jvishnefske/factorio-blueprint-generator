"""Live ``-m game`` test: run the compiled M1 primitive mission on a real game.

This is the M1 exit test from live/ROADMAP.md, executed end to end: boot a
fresh deterministic map as our own child process on a private Xvfb, dump the
*real* map through the oracle (on a copy) so the compiler targets real trees
and real ore, compile M1, and run it through the engine against the live game.

Every step is verified by reading the game's memory back (live/state.py), so
the result is a count of primitives that provably worked rather than a
screenshot that looks right. The test asserts the floor the roadmap asks for
(no silent successes, a majority verified) and writes the full report to
live/runs/ so a regression is diffable; the per-step detail is what tells us
which GUI constant still needs calibration.

Slow: one full GUI boot under llvmpipe plus the mission (~10 min).
"""

import json
import shutil
import sys
import time
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from live import compiler as co  # noqa: E402
from live.driver import GameSession  # noqa: E402
from live.engine import Engine  # noqa: E402
from live.lab import create_save  # noqa: E402
from live.oracle import assert_pristine, dump_map  # noqa: E402
from live.simworld import SimMap  # noqa: E402

DISPLAY = ":94"  # private to this test (:96 state, :97 lab)
RUNS = ROOT / "live" / "runs" / "m1"


@pytest.mark.game
def test_m1_primitives_live(tmp_path):
    from live.actions import LiveBackend
    from live.fastinput import XInput
    from live.poselock import find as pose_find
    from live.state import State
    from live.tickmover import TickMover
    from live.ticksensor import TickSensor

    save = create_save(tmp_path)
    live_save = tmp_path / "game-save.zip"
    shutil.copyfile(save, live_save)

    # Compile against the real map: the oracle reads a COPY of the save, so
    # the live game never sees a command.
    map_db = dump_map(save, tmp_path / "oracle")
    terrain = SimMap.from_oracle(map_db)
    assert terrain.resources, "oracle dump has no resources"
    mission = co.Compiler(terrain=terrain).compile(through="M1")
    mission.validate()

    session = GameSession(
        workdir=tmp_path / "game", save=live_save, display=DISPLAY, fbdir=tmp_path / "fb"
    )
    session.start()
    session.wait_loaded()
    session.ensure_ingame()
    xi = state = None
    report = None
    try:
        xi = XInput(session.display)
        # The pose lock demands exact displacement per tick in each direction,
        # so it has to start on open ground: the crash site's wrecks block the
        # corridor at spawn and a blocked hold fails the lock outright.
        key, blockers = terrain.clearest_direction()
        print(f"[m1-live] repositioning {key} before the scan ({blockers} obstacles)")
        session.hold(key, 3.5)
        time.sleep(1.0)
        time.sleep(8)  # post-boot chunk generation breaks the tick-rate band
        tick = None
        for attempt in range(3):
            try:
                tick = TickSensor.find(session)
                break
            except RuntimeError:
                if attempt == 2:
                    raise
                time.sleep(5)
        # The pose lock needs an unobstructed hold in each direction and a
        # steady host; it occasionally loses every candidate. Retry with a
        # reposition between attempts rather than failing the whole run.
        pose = None
        for attempt in range(3):
            try:
                pose = pose_find(session, xi, tick)
                break
            except RuntimeError as exc:
                print(f"[m1-live] pose lock attempt {attempt + 1} failed: {exc}")
                if attempt == 2:
                    raise
                session.hold(key, 2.5)
                time.sleep(1.5)
        state = State.attach(
            session,
            pose=pose,
            tick=tick,
            xi=xi,
            offsets_cache=tmp_path / "state-offsets.json",
        )
        mover = TickMover(xi, tick, pose)
        backend = LiveBackend(session, state, mover=mover)
        engine = Engine(backend, journal=tmp_path / "journal.jsonl")
        report = engine.run(mission)

        counts = report.counts
        print(f"[m1-live] {report.summary()}")
        for res in report.results:
            if res.status != "verified":
                print(f"[m1-live] {res.status} {res.step_id} {res.kind}: {res.detail}")
                for check in res.checks:
                    print(f"[m1-live]     {check['verdict']}: {check['detail']}")

        # Nothing may pass without evidence: every step the engine ran is
        # recorded with a verdict, and it never counts an unobservable step as
        # a pass. (A run that aborts simply stops recording.)
        assert sum(counts.values()) <= len(mission.steps)
        assert counts["unverified"] == 0, "a step passed without being observable"
        assert report.aborted_at is None, (
            f"aborted at {report.aborted_at}: "
            f"{[r.detail for r in report.results if r.status != 'verified']}"
        )
        assert counts["verified"] == len(mission.steps)
        # The primitives that earlier experiments already proved (walk, mine,
        # craft, place) must all work, or something regressed.
        by_kind: dict[str, list[str]] = {}
        for res in report.results:
            by_kind.setdefault(res.kind, []).append(res.status)
        for kind in ("walk", "mine", "craft", "place"):
            statuses = by_kind.get(kind, [])
            assert statuses, f"no {kind} step ran"
            verified = statuses.count("verified")
            assert verified >= 1, f"no {kind} step verified: {statuses}"
    finally:
        session.screenshot(tmp_path / "m1_final.png")
        if state is not None:
            state.close()
        if xi is not None:
            xi.close()
        session.stop()
        if report is not None:
            RUNS.mkdir(parents=True, exist_ok=True)
            (RUNS / "m1-live-report.json").write_text(
                json.dumps(
                    {
                        "mission": mission.name,
                        "steps": len(mission.steps),
                        "meta": mission.meta,
                        "report": report.as_dict(),
                    },
                    indent=1,
                )
            )

    assert_pristine(session.workdir)
