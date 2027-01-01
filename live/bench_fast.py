"""Benchmark fast mode: UPS headroom and tick accuracy at game.speed = N.

Boots a real game on a fresh seed-424242 map (private Xvfb, the run directory
only; never ~/.factorio), then for each game speed N measures what the bot's
timing rests on:

- **UPS**: the achieved tick rate (target 60·N), and how ticks arrive
  (the largest jump between two reads 1 ms apart: 1 = smooth, more = bursts);
- **mover holds**: hold a direction for k ticks through the tick-exact mover,
  read the displacement from memory, and convert it back to ticks - the
  error in ticks is the input-edge jitter at that speed;
- **mover goto**: walks to fixed open targets through the live navigator,
  final error in tiles, wall seconds, nav attempts that missed, replans;
- **memory sensors**: during a long hold, (tick, pose) read pairs must agree
  with ``pose = start + step * ticks`` - the spread of the residual in ticks;
- **GUI-state reads**: E opens the character screen, E closes it; how long
  (wall ms and ticks) until the memory GUI reader shows each, and how often
  it never did;
- **waits**: ``GameClock.sleep_game(s)`` against the tick counter, overshoot
  in ticks, and the frame-paced ``GameClock.sleep``.

With ``--record`` the same pass runs again with the run recorder capturing
the screen (into the bench directory, not ~/Videos). Fast mode's console
command disables achievements in this bench game; it is a throwaway save.

    python live/bench_fast.py BENCH_DIR [--speeds 1,2,4,6,8,10] [--record]

Writes BENCH_DIR/bench-fast.json and prints the markdown table that goes into
live/FAST.md. The pure parts (statistics, table) are unit-tested.
"""

from __future__ import annotations

import argparse
import json
import math
import shutil
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

CARDINAL = 38 / 256  # tiles per tick, measured (live/MOVER.md)
HOLD_TICKS = (10, 30, 60)
#: Open-ground targets around the seed-424242 spawn (offsets in tiles).
GOTO_OFFSETS = ((8, 3), (-6, 7), (5, -8), (12, 0), (-12, 2), (3, 11), (-2, -12), (9, -6))
GUI_ROUNDS = 5
WAIT_GAME_S = (0.5, 2.0, 5.0)


# -- pure helpers (unit-tested) ------------------------------------------------


def stats(values) -> dict:
    """n, p50, p95, max of absolute values (empty -> n 0)."""
    vals = sorted(abs(float(v)) for v in values)
    if not vals:
        return {"n": 0}

    def pct(p: float) -> float:
        i = min(len(vals) - 1, max(0, math.ceil(p * len(vals)) - 1))
        return vals[i]

    return {"n": len(vals), "p50": pct(0.5), "p95": pct(0.95), "max": vals[-1]}


def hold_error_ticks(displacement: float, ticks: int, step: float = CARDINAL) -> float:
    """Ticks actually walked minus ticks commanded, from a displacement."""
    return abs(displacement) / step - ticks


def residual_spread(pairs, step: float = CARDINAL) -> float:
    """Spread (max - min, in ticks) of ``ticks walked - ticks elapsed``.

    `pairs` are (tick, displacement) reads taken while one direction is held.
    If tick and pose come from the same simulation step the residual is a
    constant (the input latency); a spread above 1 means the two reads
    disagree about where the game is.
    """
    res = [abs(d) / step - t for t, d in pairs]
    return (max(res) - min(res)) if res else 0.0


def fmt(value, digits: int = 2) -> str:
    if value is None:
        return "-"
    if isinstance(value, float):
        return f"{value:.{digits}f}"
    return str(value)


TABLE_COLUMNS = (
    ("N", lambda r: r["speed"]),
    ("rec", lambda r: "on" if r["record"] else "off"),
    ("UPS (target)", lambda r: f"{r['ups']:.0f} ({60 * r['speed']})"),
    ("max tick jump /1 ms", lambda r: r["max_jump"]),
    ("hold err ticks p50/max", lambda r: f"{fmt(r['hold']['p50'], 0)}/{fmt(r['hold']['max'], 0)}"),
    ("goto err tiles p50/max", lambda r: f"{fmt(r['goto']['p50'])}/{fmt(r['goto']['max'])}"),
    ("goto wall s p50", lambda r: fmt(r["goto_wall"]["p50"], 1)),
    ("nav misses", lambda r: r["nav_misses"]),
    ("sensor spread ticks", lambda r: fmt(r["sensor_spread"], 1)),
    (
        "GUI open ms p50 (ticks)",
        lambda r: f"{r['gui_ms']['p50']:.0f} ({r['gui_ticks']['p50']:.0f})",
    ),
    ("GUI misses", lambda r: r["gui_misses"]),
    ("wait overshoot ticks max", lambda r: fmt(r["wait_over"]["max"], 0)),
)


def table(rows: list[dict]) -> str:
    """The markdown table for live/FAST.md."""
    head = "| " + " | ".join(name for name, _ in TABLE_COLUMNS) + " |"
    rule = "|" + "|".join("---" for _ in TABLE_COLUMNS) + "|"
    body = []
    for r in rows:
        cells = []
        for _, get in TABLE_COLUMNS:
            try:
                cells.append(str(get(r)))
            except (KeyError, TypeError, ValueError):
                cells.append("-")
        body.append("| " + " | ".join(cells) + " |")
    return "\n".join([head, rule, *body])


# -- the live measurements (game only) -------------------------------------------


def force_speed(rig, speed: int, log=print) -> float:
    """Set game.speed (up or down) and return the measured UPS."""
    from live import fastmode

    for _ in range(fastmode.SPEED_TRIES):
        fastmode.console_command(rig.session, fastmode.speed_command(speed))
        ups = fastmode.measure_ups(rig.tick, 3.0)
        if abs(ups - 60 * speed) < 0.5 * 60 * speed or (speed > 1 and fastmode.reached(ups, speed)):
            break
    rig.tick.ups = max(ups, 1.0)
    rig.speed = speed
    rig.clock.speed = float(speed)
    rig.suite.speed = speed
    rig.mover.speed = float(speed)
    log(f"[bench] speed {speed}: {ups:.0f} UPS")
    return ups


def max_jump(tick, seconds: float = 1.0) -> int:
    prev, worst = tick.read(), 0
    end = time.monotonic() + seconds
    while time.monotonic() < end:
        time.sleep(0.001)
        now = tick.read()
        worst = max(worst, now - prev)
        prev = now
    return worst


def bench_holds(rig) -> tuple[list[float], float]:
    """Tick errors of commanded holds, and the sensor residual spread."""
    from live.octile import Leg

    errors = []
    for k in HOLD_TICKS:
        for key in ("d", "a"):
            a = rig.pose.read()
            rig.mover.run_legs([Leg(keys=frozenset(key), ticks=k)])
            rig.tick.wait(rig.tick.read() + rig.mover.settle_ticks + 2)
            time.sleep(0.2)
            b = rig.pose.read()
            errors.append(hold_error_ticks(b[0] - a[0], k))
    # sensor agreement: sample (tick, pose) while a long hold runs
    pairs = []
    x0 = rig.pose.read()[0]
    rig.xi.key_down("d")
    try:
        t_first = None
        end = time.monotonic() + 0.6
        while time.monotonic() < end:
            t = rig.tick.read()
            x = rig.pose.read()[0]
            if x != x0:
                if t_first is None:
                    t_first = t
                pairs.append((t - t_first, x - x0))
            time.sleep(0.003)
    finally:
        rig.xi.key_up("d")
    time.sleep(0.3)
    rig.mover.goto(x0, rig.pose.read()[1], tol=0.3)
    return errors, residual_spread(pairs[1:-1])


def bench_goto(rig, home) -> tuple[list[float], list[float], int, int]:
    errs, walls, misses, replans = [], [], 0, 0
    lines: list[str] = []
    old_log = rig.nav.log
    rig.nav.log = lines.append
    try:
        for ox, oy in GOTO_OFFSETS:
            tx, ty = home[0] + ox, home[1] + oy
            w0 = time.monotonic()
            report = rig.nav.goto(tx, ty, tol=0.5)
            walls.append(time.monotonic() - w0)
            here = rig.pose.read()
            errs.append(math.hypot(here[0] - tx, here[1] - ty))
            if report is not None:
                replans += report.replans
        rig.nav.goto(home[0], home[1], tol=0.5)
    finally:
        rig.nav.log = old_log
    misses = sum(1 for line in lines if "attempt" in line)
    return errs, walls, misses, replans


def bench_gui(rig) -> tuple[list[float], list[float], int]:
    from live.gui import WINDOW, WORLD, GuiTimeout

    ms, ticks, misses = [], [], 0
    for _ in range(GUI_ROUNDS):
        for want in (WINDOW, WORLD):
            w0, k0 = time.monotonic(), rig.tick.read()
            rig.session.key("e")
            try:
                rig.gui.wait(want, timeout=5.0)
            except GuiTimeout:
                misses += 1
                rig.gui.close_all()
                continue
            ms.append((time.monotonic() - w0) * 1000)
            ticks.append(rig.tick.read() - k0)
    rig.gui.close_all()
    return ms, ticks, misses


def bench_waits(rig) -> tuple[list[float], list[float]]:
    over, frame_wall = [], []
    for s in WAIT_GAME_S:
        k0 = rig.tick.read()
        rig.clock.sleep_game(s)
        over.append(rig.tick.read() - k0 - 60 * s)
    for s in (0.1, 0.3):
        w0 = time.monotonic()
        rig.clock.sleep(s)
        frame_wall.append(time.monotonic() - w0 - s)
    return over, frame_wall


def bench_speed(rig, speed: int, record: bool, home, log=print) -> dict:
    ups = force_speed(rig, speed, log=log)
    jump = max_jump(rig.tick)
    holds, spread = bench_holds(rig)
    errs, walls, misses, replans = bench_goto(rig, home)
    gui_ms, gui_ticks, gui_misses = bench_gui(rig)
    over, frame_wall = bench_waits(rig)
    row = {
        "speed": speed,
        "record": record,
        "ups": ups,
        "max_jump": jump,
        "hold": stats(holds),
        "hold_raw": holds,
        "goto": stats(errs),
        "goto_raw": errs,
        "goto_wall": stats(walls),
        "nav_misses": misses,
        "replans": replans,
        "sensor_spread": spread,
        "gui_ms": stats(gui_ms),
        "gui_ticks": stats(gui_ticks),
        "gui_misses": gui_misses,
        "wait_over": stats(over),
        "wait_over_raw": over,
        "frame_sleep_over_s": stats(frame_wall),
    }
    log(f"[bench] {json.dumps({k: v for k, v in row.items() if not k.endswith('_raw')})}")
    return row


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("bench_dir")
    ap.add_argument("--speeds", default="1,2,4,6,8,10")
    ap.add_argument("--record", action="store_true", help="also run every speed while recording")
    args = ap.parse_args(argv)

    from factorio_bot.safepath import confined
    from live.driver import ensure_private_dir
    from live.fastmode import FastMode
    from live.lab import create_save
    from live.rig import LiveRig
    from live.video import RunRecorder

    bench = confined(args.bench_dir)
    ensure_private_dir(bench)
    save = create_save(bench)  # fresh seed-424242 map, inside the bench dir
    live_save = bench / "game-save.zip"
    shutil.copyfile(save, live_save)
    if (bench / "game").exists():
        shutil.rmtree(bench / "game")
    speeds = [int(s) for s in args.speeds.split(",")]

    def log(msg: str) -> None:
        print(msg, flush=True)

    # FastMode(2) only so the rig's clocks and sensors are built speed-aware;
    # every pass sets its own speed with force_speed.
    rig = LiveRig(bench, log=log, fast=FastMode(max(2, speeds[0])))
    rows: list[dict] = []
    out = bench / "bench-fast.json"
    try:
        rig.boot(live_save)
        home = rig.pose.read()
        for record in (False, True) if args.record else (False,):
            recorder = None
            if record:
                recorder = RunRecorder(
                    bench / "fb" / "Xvfb_screen0", "bench", root=bench / "videos", log=log
                )
                recorder.start()
                recorder.follow_tick(rig.tick.read)
            try:
                for speed in speeds:
                    if recorder is not None:
                        recorder.status(speed=speed, step=f"bench speed {speed}")
                    rows.append(bench_speed(rig, speed, record, home, log=log))
                    out.write_text(json.dumps(rows, indent=1))
            finally:
                if recorder is not None:
                    recorder.stop()
                    rows[-1]["video"] = recorder.finish(None)
        force_speed(rig, 1, log=log)
    finally:
        rig.close()
    out.write_text(json.dumps(rows, indent=1))
    print(table(rows))
    return 0


if __name__ == "__main__":
    sys.exit(main())
