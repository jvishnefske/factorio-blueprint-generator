"""Walking over the wire: tick-exact legs, closed loop on the character's position.

A StartWalking at closure tick t and a StopWalking at t + n move the character
exactly n ticks (measured live: n x 38/256 tiles, for n = 1, 5, 10, 30, 60). So a
route is cut into straight legs of whole ticks and the whole chain is scheduled
up front (live/netclient.py ``schedule``); afterwards the position read back from
the server's memory says how far it got. A shortfall means something was in the
way (a tree the obstacle grid did not know): the cells ahead are marked blocked
and the route is planned again.

The class has the shape live/livenav.LiveNav expects of a mover: ``pose.read()``,
a ``blocked`` set of cells and ``goto(x, y, tol)``.
"""

from __future__ import annotations

import math
import time
from dataclasses import dataclass

from live import netproto as P
from live.nav import astar
from live.netsession import SessionLost
from live.octile import smooth

#: Tiles the character moves per tick at full speed (38/256, measured live).
TICK_STEP = 38 / 256
#: Ticks between "now" and the first tick a scheduled action can take: the closure for
#: `next_closure_tick` may already be on the wire.
LEAD_TICKS = 2
#: Ticks to wait after the last leg before reading the position back.
SETTLE_TICKS = 4


@dataclass
class Leg:
    dx: float
    dy: float
    ticks: int


@dataclass
class MoveReport:
    target: tuple[float, float]
    start: tuple[float, float]
    final: tuple[float, float]
    rounds: int = 0
    replans: int = 0
    ticks: int = 0
    wall_s: float = 0.0

    @property
    def error(self) -> float:
        return math.hypot(self.target[0] - self.final[0], self.target[1] - self.final[1])


def plan_legs(points: list[tuple[float, float]], start: tuple[float, float]) -> list[Leg]:
    """Straight legs of whole ticks through `points`; each leg aims at the point from where
    the previous (rounded) leg really ends, so rounding errors do not add up."""
    legs: list[Leg] = []
    here = start
    for px, py in points:
        dx, dy = px - here[0], py - here[1]
        n = round(math.hypot(dx, dy) / TICK_STEP)
        if n < 1:
            continue
        d = math.hypot(dx, dy)
        legs.append(Leg(dx / d, dy / d, n))
        here = (here[0] + dx / d * n * TICK_STEP, here[1] + dy / d * n * TICK_STEP)
    return legs


class _Pose:
    def __init__(self, read):
        self.read = read


class NetMover:
    def __init__(self, client, pose, log=print, sleep=time.sleep, clock=time.monotonic):
        self.client = client
        self.pose = _Pose(pose)
        self.log = log
        self.sleep = sleep
        self.clock = clock
        self.blocked: set[tuple[int, int]] = set()

    # -- planning -------------------------------------------------------------------

    def _nearest_free(self, cell: tuple[int, int], radius: int = 4) -> tuple[int, int]:
        if cell not in self.blocked:
            return cell
        best = None
        for dx in range(-radius, radius + 1):
            for dy in range(-radius, radius + 1):
                c = (cell[0] + dx, cell[1] + dy)
                if c in self.blocked:
                    continue
                d = dx * dx + dy * dy
                if best is None or d < best[0]:
                    best = (d, c)
        return best[1] if best else cell

    def route(
        self, start: tuple[float, float], goal: tuple[float, float]
    ) -> list[tuple[float, float]]:
        """Waypoints to the goal (always ending on it): a straight line when nothing is
        known to be in the way, else A* over the blocked cells with any-angle smoothing."""
        if not self.blocked:
            return [goal]
        c0 = self._nearest_free((math.floor(start[0]), math.floor(start[1])))
        c1 = self._nearest_free((math.floor(goal[0]), math.floor(goal[1])))
        path = astar(c0, c1, self.blocked)
        if path is None or len(path) < 2:
            return [goal]
        pts = smooth(path, self.blocked)
        if not pts:
            return [goal]
        pts[-1] = goal
        return list(pts)

    # -- execution ----------------------------------------------------------------------

    def run_legs(self, legs: list[Leg]) -> int:
        """Schedule the chain and wait until it has been played; returns its length in ticks."""
        c = self.client
        t = c.next_closure_tick + LEAD_TICKS
        for leg in legs:
            c.schedule(t, P.ACTION["StartWalking"], (leg.dx * 0.9999, leg.dy * 0.9999))
            t += leg.ticks
        c.schedule(t, P.ACTION["StopWalking"])
        deadline = self.clock() + (t - c.last_server_tick) / 60 + 15.0
        while c.last_server_tick < t + SETTLE_TICKS:
            if c.disconnected_reason is not None:
                raise SessionLost(f"disconnected while walking: {c.disconnected_reason}")
            if self.clock() > deadline:
                raise SessionLost("the walk's ticks never arrived")
            self.sleep(0.01)
        self.sleep(0.03)  # the position in memory is the server's, a tick or two ahead of ours
        return sum(leg.ticks for leg in legs)

    def goto(
        self, x: float, y: float, tol: float = 0.12, max_rounds: int = 6, replans: int = 3
    ) -> MoveReport:
        t0 = self.clock()
        p0 = self.pose.read()
        report = MoveReport(target=(x, y), start=p0, final=p0)
        for _ in range(max_rounds):
            px, py = self.pose.read()
            if math.hypot(x - px, y - py) <= tol:
                break
            legs = plan_legs(self.route((px, py), (x, y)), (px, py))
            if not legs:
                break  # no whole tick gets closer
            report.rounds += 1
            report.ticks += self.run_legs(legs)
            fx, fy = self.pose.read()
            predicted = (
                px + sum(leg.dx * leg.ticks for leg in legs) * TICK_STEP,
                py + sum(leg.dy * leg.ticks for leg in legs) * TICK_STEP,
            )
            if math.hypot(predicted[0] - fx, predicted[1] - fy) > 0.5 and replans > 0:
                replans -= 1
                report.replans += 1
                heading = math.atan2(y - fy, x - fx)
                bx, by = (
                    math.floor(fx + 1.5 * math.cos(heading)),
                    math.floor(fy + 1.5 * math.sin(heading)),
                )
                self.blocked.update((bx + i, by + j) for i in (-1, 0, 1) for j in (-1, 0, 1))
                self.log(f"[netmove] stopped short at ({fx:.2f}, {fy:.2f}); planning around it")
        report.final = self.pose.read()
        report.wall_s = self.clock() - t0
        return report


__all__ = ["TICK_STEP", "Leg", "MoveReport", "NetMover", "plan_legs"]
