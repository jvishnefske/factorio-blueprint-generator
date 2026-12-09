"""Benchmark the tick mover against the legacy walk_to on a live game.

Driven from live/lab.py (one booted session) or standalone. Produces the
numbers in live/MOVER.md: final-position error (p50/p95/max), tick-hold
accuracy, wall-time efficiency vs the physical minimum, control-loop CPU
share, and OpenCV ground-truth agreement. Results are dumped as JSON under
the (gitignored) run dir.
"""

from __future__ import annotations

import json
import math
import sys
import threading
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from live.octile import los_free, ticks_lower_bound  # noqa: E402
from live.tickmover import CARDINAL_RAW, DIAGONAL_RAW  # noqa: E402

RNG_SEED = 20261209


def percentiles(values: list[float]) -> dict:
    if not values:
        return {"n": 0}
    arr = np.asarray(values, dtype=np.float64)
    return {
        "n": int(len(arr)),
        "mean": float(arr.mean()),
        "p50": float(np.percentile(arr, 50)),
        "p95": float(np.percentile(arr, 95)),
        "max": float(arr.max()),
    }


def pick_targets(
    rng: np.random.Generator,
    start: tuple[float, float],
    blocked: set[tuple[int, int]],
    n: int,
    dmin: float,
    dmax: float,
    want_obstacles: bool,
    bounds: float = 150.0,
) -> list[tuple[float, float]]:
    """Random reachable targets 5-60 tiles out, chained (each from the last).

    Open-ground targets have a clear straight corridor (1-tile clearance);
    obstacle targets have blocked line of sight but a free landing cell.
    """
    out: list[tuple[float, float]] = []
    cur = start
    tries = 0
    while len(out) < n and tries < 20000:
        tries += 1
        ang = rng.uniform(0, 2 * math.pi)
        dist = rng.uniform(dmin, dmax)
        tx = cur[0] + dist * math.cos(ang)
        ty = cur[1] + dist * math.sin(ang)
        if abs(tx - start[0]) > bounds or abs(ty - start[1]) > bounds:
            continue
        cell = (int(math.floor(tx)), int(math.floor(ty)))
        if cell in blocked:
            continue
        clear = los_free(cur, (tx, ty), blocked, clearance=1.0)
        if want_obstacles == (not clear):
            out.append((tx, ty))
            cur = (tx, ty)
    return out


def bench_mover(mover, targets: list[tuple[float, float]], log=print) -> list[dict]:
    rows = []
    for i, (tx, ty) in enumerate(targets):
        cpu0, wall0 = time.process_time(), time.monotonic()
        rep = mover.goto(tx, ty)
        cpu, wall = time.process_time() - cpu0, time.monotonic() - wall0
        ideal_ticks = ticks_lower_bound(tx - rep.start[0], ty - rep.start[1], mover.model)
        ideal_s = ideal_ticks / max(mover.tick.ups, 1.0)
        rows.append(
            {
                "target": [tx, ty],
                "start": list(rep.start),
                "final": list(rep.final),
                "error": rep.error,
                "dist": math.hypot(tx - rep.start[0], ty - rep.start[1]),
                "planned_ticks": rep.planned_ticks,
                "elapsed_ticks": rep.elapsed_ticks,
                "rounds": rep.rounds,
                "replans": rep.replans,
                "wall_s": rep.wall_s,
                "ideal_s": ideal_s,
                "efficiency": ideal_s / rep.wall_s if rep.wall_s > 0 else 0.0,
                "cpu_share": cpu / wall if wall > 0 else 0.0,
                "max_issue_lag": max((leg.issue_lag_ticks for leg in rep.legs), default=0),
            }
        )
        if (i + 1) % 10 == 0:
            log(f"[bench] mover {i + 1}/{len(targets)}")
    return rows


def bench_walkto(session, sensor, tick, model, targets, log=print, tol: float = 0.4) -> list[dict]:
    from live.memscan import walk_to

    rows = []
    for i, (tx, ty) in enumerate(targets):
        p0 = sensor.read()
        cpu0, wall0 = time.process_time(), time.monotonic()
        try:
            walk_to(session, sensor, tx, ty, tol=tol, timeout=60.0)
            timed_out = False
        except TimeoutError:
            timed_out = True
        wall = time.monotonic() - wall0
        cpu = time.process_time() - cpu0
        fx, fy = sensor.read()
        ideal_ticks = ticks_lower_bound(tx - p0[0], ty - p0[1], model)
        ideal_s = ideal_ticks / max(tick.ups, 1.0)
        rows.append(
            {
                "target": [tx, ty],
                "start": list(p0),
                "final": [fx, fy],
                "error": math.hypot(tx - fx, ty - fy),
                "dist": math.hypot(tx - p0[0], ty - p0[1]),
                "wall_s": wall,
                "ideal_s": ideal_s,
                "efficiency": ideal_s / wall if wall > 0 else 0.0,
                "cpu_share": cpu / wall if wall > 0 else 0.0,
                "timed_out": timed_out,
            }
        )
        if (i + 1) % 10 == 0:
            log(f"[bench] walk_to {i + 1}/{len(targets)}")
    return rows


class _VisionSampler(threading.Thread):
    """Accumulates world scroll in the background during a hold.

    phaseCorrelate on the live frame costs tens of ms; run inline it delays
    the tick-exact release (measured: a 6-tick hold stretched to 14). The
    sampler grabs a frame every `period_s` (well inside phaseCorrelate's
    half-patch range at 60 UPS) without touching the control loop's timing.
    """

    def __init__(self, fb, tracker, period_s: float = 0.12):
        super().__init__(daemon=True)
        self.fb = fb
        self.tracker = tracker
        self.period_s = period_s
        self.n_invalid = 0
        self._stop = threading.Event()

    def run(self) -> None:
        while not self._stop.is_set():
            est = self.tracker.update(self.fb.gray())
            if est is not None and not est.valid:
                self.n_invalid += 1
            self._stop.wait(self.period_s)

    def finish(self) -> None:
        self._stop.set()
        self.join()
        est = self.tracker.update(self.fb.gray())
        if est is not None and not est.valid:
            self.n_invalid += 1


def disp_ticks(keys: str, disp: tuple[float, float]) -> int:
    """Motion ticks implied by a displacement: the simulation is exact
    integer fixed-point, so displacement / per-tick step IS the tick count
    (independent of tracer poll density)."""
    step = (DIAGONAL_RAW if len(keys) == 2 else CARDINAL_RAW) / 256.0
    return round(max(abs(disp[0]), abs(disp[1])) / step)


def bench_holds(
    xi, tick, pose, tracer_cls, n: int, rng: np.random.Generator, fb=None, fv=None, log=print
) -> list[dict]:
    """Random N-tick holds: achieved-vs-commanded ticks and displacement.

    With fb+fv given, every hold is also measured by OpenCV: the world scroll
    is accumulated with fv.ScrollTracker over frames grabbed every ~0.12 s in
    a background thread (a single before/after pair would alias — a long hold
    scrolls several hundred px, past phaseCorrelate's half-patch range), an
    independent displacement measurement to a few hundredths of a tile.
    """
    from live.octile import DIRECTIONS
    from live.traceana import hold_report

    dirs = list(DIRECTIONS)
    rows = []
    for i in range(n):
        keys = set(dirs[rng.integers(len(dirs))])
        n_ticks = int(rng.integers(5, 81))
        tracer = tracer_cls(pose.pid, tick.addr, pose.addr, pose_fmt="<ii", pose_scale=1 / 256)
        sampler = None
        if fb is not None and fv is not None:
            tracker = fv.ScrollTracker()
            tracker.update(fb.gray())  # prime (and warm the FFT) before timing
            sampler = _VisionSampler(fb, tracker)
        tracer.start()
        time.sleep(0.03)
        if sampler is not None:
            sampler.start()
        k0 = tick.read()
        held, t_down = xi.set_keys(keys, set())
        tick.wait(k0 + n_ticks)
        held, t_up = xi.set_keys(set(), held)
        tick.wait(tick.read() + 4)  # settle before the final frame
        if sampler is not None:
            time.sleep(0.05)  # one rendered frame after settle
            sampler.finish()
        trace = tracer.stop()
        tracer.close()
        rep = hold_report(trace, t_down, t_up)
        row = {
            "keys": "".join(sorted(keys)),
            "commanded": n_ticks,
            "tick_commanded": rep.commanded_ticks,
            "achieved": rep.achieved_ticks,
            "achieved_disp": disp_ticks("".join(keys), rep.displacement),
            "disp": list(rep.displacement),
            "press_latency": rep.press_latency,
            "release_latency": rep.release_latency,
        }
        if sampler is not None:
            row["vision_scroll_px"] = list(sampler.tracker.total_px)
            row["vision_valid"] = sampler.n_invalid == 0
        rows.append(row)
        if (i + 1) % 10 == 0:
            log(f"[bench] holds {i + 1}/{n}")
    return rows


def summarize(open_rows, obst_rows, old_rows, hold_rows, px_per_tile: float | None) -> dict:
    def move_stats(rows):
        if not rows:
            return {"n": 0}
        long_rows = [r for r in rows if r["dist"] >= 20.0]
        return {
            "error_tiles": percentiles([r["error"] for r in rows]),
            "efficiency": percentiles([r["efficiency"] for r in rows]),
            "efficiency_long": percentiles([r["efficiency"] for r in long_rows]),
            "cpu_share": percentiles([r["cpu_share"] for r in rows]),
            "wall_s": percentiles([r["wall_s"] for r in rows]),
        }

    hold_err = [
        abs(r.get("achieved_disp", r["achieved"]) - r["commanded"])
        for r in hold_rows
        if r.get("achieved_disp", r["achieved"]) is not None
    ]
    within_1 = sum(1 for e in hold_err if e <= 1) / len(hold_err) if hold_err else 0.0
    vision = {}
    if px_per_tile:
        errs = []
        for r in hold_rows:
            if not r.get("vision_valid"):
                continue
            vx = -r["vision_scroll_px"][0] / px_per_tile
            vy = -r["vision_scroll_px"][1] / px_per_tile
            errs.append(math.hypot(vx - r["disp"][0], vy - r["disp"][1]))
        if errs:
            vision = {
                "px_per_tile": px_per_tile,
                "holds_checked": len(errs),
                "mem_vs_vision_tiles": percentiles(errs),
                "rms_tiles": float(np.sqrt(np.mean(np.square(errs)))),
            }
    return {
        "mover_open": move_stats(open_rows),
        "mover_obstacles": move_stats(obst_rows),
        "walkto_baseline": move_stats(old_rows),
        "hold_tick_error": {
            **percentiles([float(e) for e in hold_err]),
            "within_1_tick": within_1,
        },
        "vision": vision,
    }


def save(results: dict, path: Path) -> None:
    Path(path).write_text(json.dumps(results, indent=1))
