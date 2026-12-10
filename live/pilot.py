"""Mission pilot: drive the live game through an early-game vertical slice.

Everything achievement-safe: inputs only. Sensing comes from the memory pose
sensor (live/memscan.py) and the map oracle (live/oracle.py) run on save
COPIES; progress verification reads the game's own autosaves through the
oracle, never the live save.

Mission "first-plates": walk to stone, mine it, craft a stone furnace, place
it, mine coal + iron ore, fuel the furnace, smelt plates. Verified by oracle
on the next autosave: a player-built stone-furnace exists and iron plates are
in its output or the player inventory.
"""

from __future__ import annotations

import math
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from driver import GameSession  # noqa: E402

# -- screen calibration (1280x720 window, UI scale 100%, default zoom) -------
# tiles -> pixels at default zoom. MEASURED, not guessed: 48.13 px/tile by
# phase correlation against a pose-sensed 3-tile walk (live/STATE.md R3), and
# re-confirmed by two blueprint stamps landing with zero anchor error (R4).
# The old nominal 32.0 placed the first furnace a full tile off.
PX_PER_TILE = 48.13
# Mining: resource mining_time for ore is 1.0s at mining speed 0.5 => ~2s/ore.
SECONDS_PER_ORE = 2.2  # with margin
REACH_TILES = 2.2  # stand this close before pointing at the tile


def screen_center(session: GameSession) -> tuple[float, float]:
    wx, wy, ww, wh = session.geometry()
    return wx + ww / 2, wy + wh / 2


def world_to_screen(
    session: GameSession, pose: tuple[float, float], tile: tuple[float, float]
) -> tuple[int, int]:
    cx, cy = screen_center(session)
    px = cx + (tile[0] - pose[0]) * PX_PER_TILE
    py = cy + (tile[1] - pose[1]) * PX_PER_TILE
    return int(round(px)), int(round(py))


def nearest(entries: list[dict], pose: tuple[float, float]) -> dict:
    return min(entries, key=lambda e: (e["x"] - pose[0]) ** 2 + (e["y"] - pose[1]) ** 2)


class Pilot:
    def __init__(self, session: GameSession, sensor, map_db: dict, log=print):
        self.session = session
        self.sensor = sensor
        self.map = map_db
        self.log = log
        # wall-clock multiplier for in-game durations; >1 when the game runs
        # below 60 UPS (set from measured walk speed via calibrate_time_scale)
        self.time_scale = 1.0
        # obstacle-aware router (live/nav.py); approach() prefers it when set
        self.nav = None

    NOMINAL_WALK_SPEED = 9.05  # tiles/sec at 60 UPS on nauvis ground

    def calibrate_time_scale(self) -> float:
        from memscan import calibrate_speed

        speeds = calibrate_speed(self.session, self.sensor)
        measured = max(speeds.values()) if isinstance(speeds, dict) else float(speeds)
        if measured <= 0.5:
            raise RuntimeError(f"walk speed measured at {measured}: game effectively stalled")
        self.time_scale = max(1.0, min(5.0, self.NOMINAL_WALK_SPEED / measured))
        self.log(f"walk speed {measured:.2f} t/s -> time scale x{self.time_scale:.2f}")
        return self.time_scale

    # -- primitives --------------------------------------------------------

    def pose(self) -> tuple[float, float]:
        return self.sensor.read()

    def approach(self, tile: tuple[float, float], reach: float = REACH_TILES) -> None:
        """Walk until the tile is within mining reach (not onto it)."""
        from memscan import walk_to

        x, y = self.pose()
        dx, dy = tile[0] - x, tile[1] - y
        dist = math.hypot(dx, dy)
        if dist <= reach:
            return
        # aim for a point `reach*0.7` short of the tile along the approach line
        scale = (dist - reach * 0.7) / dist
        tx, ty = x + dx * scale, y + dy * scale
        if self.nav is not None:
            self.nav.goto(tx, ty, tol=0.6)
        else:
            walk_to(self.session, self.sensor, tx, ty, tol=0.5)

    def settle(self, timeout: float = 4.0) -> tuple[float, float]:
        """Wait for the character to stop moving; return the resting pose."""
        deadline = time.time() + timeout
        pose = self.pose()
        while time.time() < deadline:
            time.sleep(0.35)
            now = self.pose()
            if abs(now[0] - pose[0]) < 0.05 and abs(now[1] - pose[1]) < 0.05:
                return now
            pose = now
        return pose

    def mine_tile(self, center: tuple[float, float], count: int, per_item: float) -> None:
        """Hold right-click on an entity CENTER (oracle coords are centers,
        e.g. x.5 for 1x1 resource tiles) until `count` items are mined."""
        self.approach(center)
        pose = self.settle()
        sx, sy = world_to_screen(self.session, pose, center)
        self.session.mouse_move(sx, sy)
        self.session.mouse_down(3)
        try:
            time.sleep(count * per_item * self.time_scale + 1.5)
        finally:
            self.session.mouse_up(3)
        time.sleep(0.3)

    def mine_resource(self, kind: str, count: int, pick: int = 0) -> dict:
        patch = [r for r in self.map["resources"] if r["name"] == kind]
        if not patch:
            raise RuntimeError(f"no {kind} in map db")
        # Prefer interior tiles: a slightly-off cursor still lands on the patch.
        occupied = {(r["x"], r["y"]) for r in patch}
        interior = [
            r
            for r in patch
            if sum(
                (r["x"] + dx, r["y"] + dy) in occupied
                for dx, dy in ((1, 0), (-1, 0), (0, 1), (0, -1))
            )
            >= 3
        ]
        pose = self.pose()
        pool = sorted(
            interior or patch,
            key=lambda e: (e["x"] - pose[0]) ** 2 + (e["y"] - pose[1]) ** 2,
        )
        target = pool[min(pick, len(pool) - 1)]
        self.log(f"mining {count}x {kind} at ({target['x']}, {target['y']})")
        self.mine_tile((target["x"], target["y"]), count, SECONDS_PER_ORE)
        return target

    def click_screen(self, sx: int, sy: int, button: int = 1) -> None:
        self.session.click(sx, sy, button)
        time.sleep(0.4)

    def place_from_cursor(self, tile: tuple[float, float]) -> None:
        pose = self.pose()
        sx, sy = world_to_screen(self.session, pose, (tile[0] + 0.5, tile[1] + 0.5))
        self.click_screen(sx, sy, 1)

    def screenshot(self, name: str) -> Path:
        path = self.session.workdir / f"pilot_{name}.png"
        self.session.screenshot(path)
        return path
