"""Obstacle-aware navigation: A* over the oracle's map, memory-read feedback.

walk_to (memscan) is a straight-line closed loop — it shoves into water, trees
and crash debris. Navigator plans around known obstacles on a 1-tile grid and
follows waypoints with live pose feedback; if the character stops making
progress anyway (unknown obstacle, jitter), it sidesteps and replans rather
than grinding against terrain.
"""

from __future__ import annotations

import heapq
import math
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
# By package name: imported as plain "memscan" it would be a second copy of live.memscan
# (and coverage would not measure the first one it met).
from live.memscan import walk_to  # noqa: E402
from live.walkmodel import MovementProfile, WalkModel  # noqa: E402

# Safety margin (tiles) added around each oracle obstacle kind: control-loop
# padding for pose jitter / box quantization, not collision physics.
KIND_PAD = {
    "water": 1,
    "trees": 0,
    "rocks": 0,
    "crash_site": 2,
    "cliffs": 1,  # center point; real collision boxes reach ~2 tiles on one axis
    "nests": 2,
}

# Whether a kind blocks at all comes from prototype collision masks, not from
# this table. Oracle entries that carry a prototype name are checked by name;
# these are the representative prototypes for entries that do not (the dump
# records trees/water/cliffs positionally, without names).
KIND_PROTO = {
    "water": ("tile", "water"),
    "trees": ("entity", "tree"),  # bare type: per-type default mask
    "rocks": ("entity", "simple-entity"),
    "crash_site": ("entity", "container"),
    "cliffs": ("entity", "cliff"),
    "nests": ("entity", "unit-spawner"),
}


def kind_blocks(kind: str, entry: dict, model: WalkModel, profile: MovementProfile) -> bool:
    """Does this oracle entry collide with the profile? (mask intersection)"""
    source, proto = KIND_PROTO[kind]
    if source == "tile":
        return model.blocked_by_tile(proto, profile)
    name = entry.get("name")
    if name is not None:
        try:
            return model.blocked_by_entity(name, profile)
        except KeyError:
            pass  # modded/unknown prototype: fall back to the kind's type
    return model.blocked_by_entity(proto, profile)


def build_blocked(
    map_db: dict,
    model: WalkModel | None = None,
    profile: MovementProfile | None = None,
) -> set[tuple[int, int]]:
    """1-tile obstacle grid from an oracle dump.

    With a WalkModel, which kinds block is decided per entry by collision-mask
    intersection with the movement profile (default: the vanilla character), so
    e.g. a profile without the "player" layer stops treating water as blocked.
    Without a model every kind blocks (the vanilla-character answer).

    Entries with a bounding box (x0, y0, x1, y1 — e.g. cliffs, whose collision
    boxes reach tiles away from the center) block every cell the box touches
    plus the pad; point entries block the pad square around their cell.
    """
    if model is not None and profile is None:
        profile = model.default_profile()
    blocked: set[tuple[int, int]] = set()
    for kind, pad in KIND_PAD.items():
        for e in map_db.get(kind, []):
            if model is not None and not kind_blocks(kind, e, model, profile):
                continue
            if "x0" in e:
                xs = range(int(math.floor(e["x0"])) - pad, int(math.ceil(e["x1"])) + pad)
                ys = range(int(math.floor(e["y0"])) - pad, int(math.ceil(e["y1"])) + pad)
                blocked.update((cx, cy) for cx in xs for cy in ys)
                continue
            cx, cy = int(math.floor(e["x"])), int(math.floor(e["y"]))
            for dx in range(-pad, pad + 1):
                for dy in range(-pad, pad + 1):
                    blocked.add((cx + dx, cy + dy))
    return blocked


def astar(
    start: tuple[int, int],
    goal: tuple[int, int],
    blocked: set[tuple[int, int]],
    limit: int = 200_000,
) -> list[tuple[int, int]] | None:
    """8-connected grid A* avoiding `blocked` cells (no corner cutting).

    A blocked goal is nudged to the nearest free cell within 3 tiles.
    """
    if goal in blocked:
        goal = min(
            (
                (goal[0] + dx, goal[1] + dy)
                for dx in range(-3, 4)
                for dy in range(-3, 4)
                if (goal[0] + dx, goal[1] + dy) not in blocked
            ),
            key=lambda c: (c[0] - goal[0]) ** 2 + (c[1] - goal[1]) ** 2,
            default=None,
        )
        if goal is None:
            return None

    def h(c):
        return math.hypot(c[0] - goal[0], c[1] - goal[1])

    open_q = [(h(start), 0.0, start)]
    came: dict[tuple[int, int], tuple[int, int]] = {}
    gscore = {start: 0.0}
    seen = 0
    while open_q and seen < limit:
        _, g, cur = heapq.heappop(open_q)
        seen += 1
        if cur == goal:
            path = [cur]
            while cur in came:
                cur = came[cur]
                path.append(cur)
            return path[::-1]
        for dx in (-1, 0, 1):
            for dy in (-1, 0, 1):
                if not dx and not dy:
                    continue
                nxt = (cur[0] + dx, cur[1] + dy)
                if nxt in blocked:
                    continue
                if dx and dy:
                    # no diagonal corner-cutting through blocked cells
                    if (cur[0] + dx, cur[1]) in blocked:
                        continue
                    if (cur[0], cur[1] + dy) in blocked:
                        continue
                ng = g + math.hypot(dx, dy)
                if ng < gscore.get(nxt, math.inf):
                    gscore[nxt] = ng
                    came[nxt] = cur
                    heapq.heappush(open_q, (ng + h(nxt), ng, nxt))
    return None


class Navigator:
    def __init__(
        self,
        session,
        sensor,
        map_db: dict,
        log=print,
        cell: float = 1.0,
        tickmover=None,
        model: WalkModel | None = None,
        profile: MovementProfile | None = None,
    ):
        self.session = session
        self.sensor = sensor
        self.log = log
        self.cell = cell
        # opt-in tick-accurate backend (live/tickmover.TickMover); it shares
        # this Navigator's obstacle grid so replans learn obstacles once
        self.tickmover = tickmover
        self.blocked = build_blocked(map_db, model=model, profile=profile)
        if self.tickmover is not None:
            self.tickmover.blocked = self.blocked

    # -- planning ----------------------------------------------------------

    def _astar(
        self, start: tuple[int, int], goal: tuple[int, int], limit: int = 200_000
    ) -> list[tuple[int, int]] | None:
        return astar(start, goal, self.blocked, limit)

    @staticmethod
    def _decimate(path: list[tuple[int, int]], every: int = 4) -> list[tuple[float, float]]:
        pts = [path[i] for i in range(0, len(path), every)]
        if path and pts[-1] != path[-1]:
            pts.append(path[-1])
        return [(x + 0.5, y + 0.5) for x, y in pts]

    # -- execution ---------------------------------------------------------

    def goto(self, x: float, y: float, tol: float = 0.6, replans: int = 3) -> None:
        """Walk to (x, y) around known obstacles, with stuck recovery."""
        if self.tickmover is not None:
            rep = self.tickmover.goto(x, y, tol=min(tol, 0.12), replans=replans)
            if rep.error <= tol:
                return
            self.log(f"[nav] tickmover ended {rep.error:.2f} from target; falling back")
        for attempt in range(replans + 1):
            px, py = self.sensor.read()
            if math.hypot(x - px, y - py) <= tol:
                return
            path = self._astar((int(math.floor(px)), int(math.floor(py))), (int(x), int(y)))
            if path is None:
                raise RuntimeError(f"no route to ({x:.1f},{y:.1f})")
            waypoints = self._decimate(path)
            self.log(
                f"[nav] route to ({x:.1f},{y:.1f}): {len(path)} tiles, "
                f"{len(waypoints)} waypoints (attempt {attempt + 1})"
            )
            if self._follow(waypoints, (x, y), tol):
                return
            # stuck: mark the surroundings blocked and replan from here
            sx, sy = self.sensor.read()
            heading = math.atan2(y - sy, x - sx)
            bx = int(math.floor(sx + 1.5 * math.cos(heading)))
            by = int(math.floor(sy + 1.5 * math.sin(heading)))
            for dx in (-1, 0, 1):
                for dy in (-1, 0, 1):
                    self.blocked.add((bx + dx, by + dy))
            self._sidestep(attempt)
        raise RuntimeError(f"could not reach ({x:.1f},{y:.1f}) after {replans + 1} attempts")

    def _follow(self, waypoints: list[tuple[float, float]], goal, tol: float) -> bool:
        for wx, wy in waypoints:
            if not self._leg(wx, wy, leg_tol=0.9):
                return False
        gx, gy = goal
        return self._leg(gx, gy, leg_tol=tol)

    def _leg(self, wx: float, wy: float, leg_tol: float) -> bool:
        """One waypoint leg with stuck detection (memory-read progress)."""
        last = self.sensor.read()
        last_t = time.time()
        deadline = time.time() + 30
        while time.time() < deadline:
            px, py = self.sensor.read()
            if math.hypot(wx - px, wy - py) <= leg_tol:
                self._release_all()
                return True
            try:
                walk_to(self.session, self.sensor, wx, wy, tol=leg_tol, timeout=2.5)
                return True
            except TimeoutError:
                pass  # evaluate progress below
            now = self.sensor.read()
            if math.hypot(now[0] - last[0], now[1] - last[1]) < 0.35:
                if time.time() - last_t > 2.0:
                    self.log(f"[nav] stuck near ({now[0]:.1f},{now[1]:.1f})")
                    self._release_all()
                    return False
            else:
                last, last_t = now, time.time()
        self._release_all()
        return False

    def _sidestep(self, attempt: int) -> None:
        keys = ["s", "w", "d", "a"]
        key = keys[attempt % len(keys)]
        self.session.hold(key, 0.7)
        time.sleep(0.2)

    def _release_all(self) -> None:
        for key in ("w", "a", "s", "d"):
            self.session.key_up(key)
