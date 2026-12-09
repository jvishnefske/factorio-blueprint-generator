"""End-to-end acceptance for the tick-accurate mover on a REAL Factorio GUI.

Boots a fresh deterministic map (seed 424242) on a private display, locks the
tick counter and the tick-exact pose, then runs point-to-point moves and
asserts block accuracy and time efficiency. Needs python-xlib (nix shell, see
live/MOVER.md):

    nix-shell -p "python3.withPackages(p:[p.opencv4 p.numpy p.scipy p.xlib p.pytest])" \
        --run 'python live/tickmover_selftest.py'
"""

from __future__ import annotations

import shutil
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from live import poselock  # noqa: E402
from live.driver import GameSession  # noqa: E402
from live.fastinput import XInput  # noqa: E402
from live.lab import create_save  # noqa: E402
from live.octile import ticks_lower_bound  # noqa: E402
from live.tickmover import TickMover  # noqa: E402
from live.ticksensor import TickSensor  # noqa: E402

DISPLAY = ":96"


def main() -> None:
    rundir = Path(tempfile.mkdtemp(prefix="tickmover-selftest-"))
    save = create_save(rundir)
    live_save = rundir / "game-save.zip"
    shutil.copyfile(save, live_save)
    session = GameSession(
        workdir=rundir / "game", save=live_save, display=DISPLAY, fbdir=rundir / "fb"
    )
    sensors = []
    try:
        print("[selftest] starting Factorio ...")
        session.start()
        session.wait_loaded()
        session.ensure_ingame()
        xi = XInput(session.display)

        tick = TickSensor.find(session)
        sensors.append(tick)
        assert 50.0 <= tick.ups <= 70.0, f"ups {tick.ups}"

        pose = poselock.find(session, xi, tick)
        sensors.append(pose)
        assert pose.info["scan_time"] < 30.0

        mover = TickMover(xi, tick, pose)
        p = pose.read()
        targets = [
            (p[0] + 15.3, p[1] + 0.0),
            (p[0] + 15.3, p[1] - 11.7),
            (p[0], p[1]),
        ]
        worst_err, worst_eff = 0.0, 1.0
        for tx, ty in targets:
            rep = mover.goto(tx, ty)
            ideal_s = ticks_lower_bound(tx - rep.start[0], ty - rep.start[1], mover.model) / 60.0
            eff = ideal_s / rep.wall_s
            worst_err = max(worst_err, rep.error)
            worst_eff = min(worst_eff, eff)
            print(
                f"[selftest] goto({tx:.1f},{ty:.1f}) err={rep.error:.3f} "
                f"eff={eff:.2f} rounds={rep.rounds}"
            )
        assert worst_err <= 0.25, f"block accuracy missed: {worst_err:.3f}"
        assert worst_eff >= 0.6, f"efficiency too low: {worst_eff:.2f}"
        print(f"[selftest] PASS worst_err={worst_err:.3f} worst_eff={worst_eff:.2f}")
    finally:
        for s in sensors:
            s.close()
        session.stop()
        shutil.rmtree(rundir, ignore_errors=True)


if __name__ == "__main__":
    main()
