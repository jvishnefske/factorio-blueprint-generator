"""TickMover: frame- and block-accurate character movement.

Everything is phrased in game TICKS, never wall seconds, so it works at any
UPS. Foundations (all measured, see live/MOVER.md):

- the simulation advances the int32 fixed-point position by an exact integer
  step vector each tick a direction is held (38/256 tiles cardinal, 27/256
  per axis diagonal on normal ground);
- key press and release latency are each one constant tick at 60 fps, so a
  key set held from tick counter value k to k+N moves the character for
  exactly N ticks;
- the tick counter (live/ticksensor.py) is readable in ~1 µs and wait()
  returns within microseconds of an increment.

So a move is planned as octile legs with integer tick counts
(live/octile.py), executed by switching the held key set exactly at tick
boundaries (persistent XTEST, live/fastinput.py), chained without stopping —
no inertia — and finished with 1..2-tick correction taps. If the measured
pose falls short of the prediction (collision, terrain modifier), the caller
gets a replan through the optional obstacle grid.
"""

from __future__ import annotations

import math
import sys
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import TYPE_CHECKING

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from live.nav import astar  # noqa: E402
from live.octile import (  # noqa: E402
    DIRECTIONS,
    Leg,
    StepModel,
    path_tick_budget,
    plan_legs,
    smooth,
)

if TYPE_CHECKING:  # pragma: no cover - typing only
    from live.fastinput import XInput
    from live.memscan import PoseSensor
    from live.ticksensor import TickSensor

# Measured per-tick step magnitudes in fixed-point units (tiles * 256).
CARDINAL_RAW = 38
DIAGONAL_RAW = 27


def measured_model(cardinal_raw: int = CARDINAL_RAW, diagonal_raw: int = DIAGONAL_RAW) -> StepModel:
    """StepModel from the measured integer fixed-point steps."""
    steps: dict[frozenset[str], tuple[float, float]] = {}
    for keys, (ux, uy) in DIRECTIONS.items():
        if ux and uy:
            steps[keys] = (ux * diagonal_raw / 256.0, uy * diagonal_raw / 256.0)
        else:
            steps[keys] = (ux * cardinal_raw / 256.0, uy * cardinal_raw / 256.0)
    return StepModel(steps=steps)


def leg_timeout(ticks: int, min_ups: float = 15.0, slack_s: float = 3.0) -> float:
    """Seconds to wait for `ticks` game ticks before calling the sensor dead.

    Generous for a game crawling at `min_ups` (an autosave, a burst), but
    proportional: a dead tick sensor with a direction held walks the character
    at 9 tiles a second for as long as this lasts.
    """
    return max(0, ticks) / min_ups + slack_s


def frame_ticks(frames: int, speed: float) -> int:
    """`frames` rendered frames, in ticks, at game speed `speed` (>= frames)."""
    return max(int(frames), math.ceil(frames * max(1.0, speed)))


def frame_quantum(speed: float) -> float:
    """Tiles an input edge may land late by at game speed `speed`.

    At speed 1 an edge is one constant tick late and the plan accounts for
    it; at speed N the game runs N ticks per rendered frame and the edge
    lands anywhere in that frame - (N - 1) cardinal steps of jitter.
    Measured on the live game (live/FAST.md): +-4 ticks at speed 8.
    """
    return max(0.0, speed - 1.0) * CARDINAL_RAW / 256.0


def schedule(legs: list[Leg], start_tick: int) -> list[tuple[int, frozenset[str]]]:
    """(tick, key set to apply at that tick) boundaries for a leg chain.

    The first entry applies the first leg's keys at start_tick; the last
    entry releases everything. Pure logic (unit-tested).
    """
    out: list[tuple[int, frozenset[str]]] = []
    t = start_tick
    for leg in legs:
        out.append((t, leg.keys))
        t += leg.ticks
    out.append((t, frozenset()))
    return out


@dataclass
class LegReport:
    keys: frozenset[str]
    ticks: int
    issue_tick: int  # tick the key set was commanded at
    issue_lag_ticks: int  # how many ticks late the command was issued


@dataclass
class MoveReport:
    target: tuple[float, float]
    start: tuple[float, float]
    final: tuple[float, float]
    error: float
    planned_ticks: int
    rounds: int
    wall_s: float
    start_tick: int
    end_tick: int
    legs: list[LegReport] = field(default_factory=list)
    replans: int = 0
    pulses: int = 0

    @property
    def elapsed_ticks(self) -> int:
        return self.end_tick - self.start_tick


class TickMover:
    def __init__(
        self,
        xi: XInput,
        tick: TickSensor,
        pose: PoseSensor,
        model: StepModel | None = None,
        blocked: set[tuple[int, int]] | None = None,
        log=None,
        tile_mult=None,
        speed: float = 1.0,
    ):
        self.xi = xi
        self.tick = tick
        self.pose = pose
        self.model = model or measured_model()
        self.blocked = blocked or set()
        self.log = log or (lambda *a, **k: None)
        # optional per-tile walking-speed multiplier hook, (cx, cy) -> float
        # (from live/walkmodel.py tile data); None = all ground is grass-speed
        self.tile_mult = tile_mult
        #: Game speed (fast mode, live/fastmode.py). Keys are sampled once per
        #: rendered frame and the game runs up to `speed` ticks per frame, so
        #: every edge lands up to that many ticks late.
        self.speed = float(speed)

    @property
    def settle_ticks(self) -> int:
        """Ticks before a pose is trusted: 1 tick release latency + 1 margin,
        each a frame - `speed` ticks - in fast mode."""
        return frame_ticks(2, self.speed)

    @property
    def burst_lag_ticks(self) -> int:
        """Leg issue lag that means the game is catching up in bursts."""
        return frame_ticks(3, self.speed)

    @property
    def replan_shortfall(self) -> float:
        """Tiles short of the prediction that mean a collision, not jitter."""
        return 1.0 + frame_quantum(self.speed)

    def tick_budget(self, points: list[tuple[float, float]]) -> float:
        """Ideal ticks along a waypoint path under the per-tile multiplier hook.

        With tile_mult=None this is the plain octile lower bound (numerically
        identical to summing ticks_lower_bound per hop — grass everywhere).
        """
        return path_tick_budget(points, self.model, self.tile_mult)

    # -- execution core ----------------------------------------------------

    def run_legs(self, legs: list[Leg]) -> list[LegReport]:
        """Switch key sets exactly at tick boundaries; returns per-leg timing."""
        if not legs:
            return []
        reports: list[LegReport] = []
        held: set[str] = set()
        start = self.tick.read() + 1  # first boundary: the next tick
        try:
            for bound_tick, keys in schedule(legs, start):
                # Keys stay down until this returns, so the wait is bounded by
                # how long the leg should take, not by a flat half minute.
                now = self.tick.wait(bound_tick, timeout=leg_timeout(bound_tick - self.tick.read()))
                held, _ = self.xi.set_keys(set(keys), held)
                if keys:  # the final release is not a leg
                    reports.append(
                        LegReport(
                            keys=keys,
                            ticks=0,
                            issue_tick=now,
                            issue_lag_ticks=now - bound_tick,
                        )
                    )
        finally:
            if held:
                self.xi.set_keys(set(), held)
        for rep, leg in zip(reports, legs, strict=True):
            rep.ticks = leg.ticks
        return reports

    def _settled_pose(self) -> tuple[float, float]:
        self.tick.wait(self.tick.read() + self.settle_ticks)
        return self.pose.read()

    # -- public API --------------------------------------------------------

    def goto(
        self,
        x: float,
        y: float,
        tol: float = 0.12,
        max_rounds: int = 6,
        replans: int = 3,
    ) -> MoveReport:
        """Move to (x, y): planned open-loop chain + tick-tap correction.

        With an obstacle grid set, routes around it (A* + any-angle smoothing)
        and replans up to `replans` times when a leg chain comes up short
        (collision with something the grid does not know).
        """
        t0 = time.monotonic()
        p0 = self.pose.read()
        k0 = self.tick.read()
        report = MoveReport(
            target=(x, y),
            start=p0,
            final=p0,
            error=math.hypot(x - p0[0], y - p0[1]),
            planned_ticks=0,
            rounds=0,
            wall_s=0.0,
            start_tick=k0,
            end_tick=k0,
        )
        replans_left = replans
        for _ in range(max_rounds):
            px, py = self.pose.read()
            dx, dy = x - px, y - py
            if math.hypot(dx, dy) <= tol:
                break
            waypoints = self._route((px, py), (x, y))
            predicted = (px, py)
            legs: list[Leg] = []
            for wx, wy in waypoints:
                hop = plan_legs(wx - predicted[0], wy - predicted[1], self.model)
                for leg in hop:
                    sx, sy = self.model.step(leg.keys)
                    predicted = (predicted[0] + sx * leg.ticks, predicted[1] + sy * leg.ticks)
                legs.extend(hop)
            if not legs:
                break  # no single tick improves the residual
            report.planned_ticks += sum(leg.ticks for leg in legs)
            round_legs = self.run_legs(legs)
            report.legs.extend(round_legs)
            report.rounds += 1
            fx, fy = self._settled_pose()
            lag = max((lr.issue_lag_ticks for lr in round_legs), default=0)
            if report.rounds >= 2 and lag > self.burst_lag_ticks:
                # catch-up bursts: boundaries can't be hit, rounds won't
                # converge — go straight to the closed-loop finish
                break
            shortfall = math.hypot(predicted[0] - fx, predicted[1] - fy)
            if shortfall > self.replan_shortfall and replans_left > 0:
                # blocked mid-chain: remember the obstacle neighborhood, replan
                replans_left -= 1
                report.replans += 1
                heading = math.atan2(y - fy, x - fx)
                bx = int(math.floor(fx + 1.5 * math.cos(heading)))
                by = int(math.floor(fy + 1.5 * math.sin(heading)))
                for ox in (-1, 0, 1):
                    for oy in (-1, 0, 1):
                        self.blocked.add((bx + ox, by + oy))
                self.log(f"[mover] shortfall {shortfall:.2f} at ({fx:.2f},{fy:.2f}); replanning")
        px, py = self._settled_pose()
        if math.hypot(x - px, y - py) > tol:
            # Burst regime (sim catching up several ticks per input sample —
            # e.g. host stalls): tick-boundary scheduling cannot land edges on
            # a chosen tick, so finish closed-loop on pose readback instead.
            report.pulses = self._pulse_correct(x, y, tol)
        report.final = self._settled_pose()
        report.error = math.hypot(x - report.final[0], y - report.final[1])
        report.end_tick = self.tick.read()
        report.wall_s = time.monotonic() - t0
        return report

    def _pulse_correct(self, x: float, y: float, tol: float, budget_s: float = 30.0) -> int:
        """Closed-loop finish on pose readback (walk_to-style); returns taps.

        Wall-clock holds are deliberate: in the burst regime tick waits are
        exactly what is unreliable. A hold covers `speed` times the ground in
        fast mode, so holds are divided by it; the coast after a tap is the
        release latency, a frame, and stays as it is. Far out, directions are HELD and released
        per-axis on readback (progress accrues whenever the sim runs); close
        in, short taps approach the target, stopping when taps stop
        improving (the burst quantum is the accuracy floor there).
        """
        # One burst of catch-up ticks is the accuracy floor here (a single
        # cardinal tick is 38/256 = 0.148 tiles): demanding finer than ~0.2
        # makes single-tick taps oscillate around the target forever.
        eff_tol = max(tol, 0.2)
        deadline = time.monotonic() + budget_s
        taps = 0
        held: set[str] = set()

        def want_keys(dx: float, dy: float, dead: float) -> set[str]:
            keys: set[str] = set()
            if dx > dead:
                keys.add("d")
            elif dx < -dead:
                keys.add("a")
            if dy > dead:
                keys.add("s")
            elif dy < -dead:
                keys.add("w")
            return keys

        try:
            while time.monotonic() < deadline:
                px, py = self.pose.read()
                dx, dy = x - px, y - py
                dist = math.hypot(dx, dy)
                if dist <= eff_tol:
                    break
                if dist < 2.0:
                    # tap toward the target, then coast and re-read
                    if held:
                        held, _ = self.xi.set_keys(set(), held)
                    keys = want_keys(dx, dy, eff_tol * 0.4)
                    if not keys:
                        break
                    held, _ = self.xi.set_keys(keys, held)
                    time.sleep(min(0.15, 0.03 + dist * 0.02) / self.speed)
                    held, _ = self.xi.set_keys(set(), held)
                    taps += 1
                    time.sleep(0.1)
                    continue
                held, _ = self.xi.set_keys(want_keys(dx, dy, eff_tol * 0.75), held)
                time.sleep(0.03 / self.speed)
        finally:
            if held:
                self.xi.set_keys(set(), held)
        return taps

    def follow(self, points: list[tuple[float, float]], tol: float = 0.12) -> MoveReport:
        """Chain through waypoints without stopping, correct at the last."""
        if not points:
            raise ValueError("empty waypoint list")
        return self.goto(points[-1][0], points[-1][1], tol=tol)

    # -- routing -----------------------------------------------------------

    def _nearest_free(self, cell: tuple[int, int], radius: int = 4) -> tuple[int, int]:
        """Closest unblocked cell within `radius` (BFS); `cell` if none.

        Obstacle boxes are quantized to whole cells, so the character's
        center can legitimately occupy a cell the grid marks blocked (the box
        only covers a sliver of it). A* needs a free start/goal cell or it
        finds no path and the caller would fall back to a straight line into
        the real obstacle.
        """
        if cell not in self.blocked:
            return cell
        from collections import deque

        seen = {cell}
        queue = deque([cell])
        while queue:
            c = queue.popleft()
            for dx in (-1, 0, 1):
                for dy in (-1, 0, 1):
                    n = (c[0] + dx, c[1] + dy)
                    if n in seen or max(abs(n[0] - cell[0]), abs(n[1] - cell[1])) > radius:
                        continue
                    if n not in self.blocked:
                        return n
                    seen.add(n)
                    queue.append(n)
        return cell

    def _route(
        self, start: tuple[float, float], goal: tuple[float, float]
    ) -> list[tuple[float, float]]:
        """Waypoints to the goal: straight line, or A* + smoothing around
        known obstacles. Always ends exactly on the goal point."""
        if not self.blocked:
            return [goal]
        c0 = self._nearest_free((int(math.floor(start[0])), int(math.floor(start[1]))))
        c1 = self._nearest_free((int(math.floor(goal[0])), int(math.floor(goal[1]))))
        path = astar(c0, c1, self.blocked)
        if path is None or len(path) < 2:
            return [goal]
        pts = smooth(path, self.blocked)
        # cell centers are routing scaffolding; the final point is the goal
        if pts:
            pts[-1] = goal
        else:
            pts = [goal]
        return pts
