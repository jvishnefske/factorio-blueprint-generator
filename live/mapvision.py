"""Find resource patches by looking at the in-game map view (M key).

Fully achievement-safe and seed-agnostic: open the map like a player would,
screenshot it, and color-segment resource patches using the game's own
prototype `map_colors` (from game-data.json) — no oracle required. The
px-per-tile scale is self-calibrated: walk a known distance (measured by the
memory pose sensor) and phase-correlate the map shift.

numpy + scipy.ndimage only (no OpenCV needed for color-blob work).
"""

from __future__ import annotations

import subprocess
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
REPO = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO))

from driver import GameSession, tool  # noqa: E402

from factorio_bot import gamedata  # noqa: E402

# UI-free crop of the 1280x720 frame (avoids minimap panel, quickbar, borders)
CROP_X = (48, 1040)
CROP_Y = (48, 600)


def _grab(session: GameSession) -> np.ndarray:
    """Screenshot -> HxWx3 uint8 array (via imagemagick, no PIL dependency)."""
    shot = session.workdir / ".mapshot.png"
    session.screenshot(shot)
    res = subprocess.run(
        [tool("magick"), str(shot), "-depth", "8", "rgb:-"],
        capture_output=True,
        check=True,
    )
    w, h = session.size
    return np.frombuffer(res.stdout, dtype=np.uint8).reshape(h, w, 3)


def phase_shift(a: np.ndarray, b: np.ndarray) -> tuple[float, float]:
    """(dx, dy) in pixels such that b ~ a shifted by (dx, dy)."""
    fa = np.fft.rfft2(a)
    fb = np.fft.rfft2(b)
    cross = fa * np.conj(fb)
    cross /= np.abs(cross) + 1e-9
    corr = np.fft.irfft2(cross, s=a.shape)
    peak = np.unravel_index(np.argmax(corr), corr.shape)
    dy, dx = peak
    if dy > a.shape[0] / 2:
        dy -= a.shape[0]
    if dx > a.shape[1] / 2:
        dx -= a.shape[1]
    return -float(dx), -float(dy)


class MapVision:
    def __init__(self, session: GameSession, sensor, gd=None):
        self.session = session
        self.sensor = sensor
        self.gd = gd or gamedata.load()
        self.px_per_tile: float | None = None

    def _toggle_map(self) -> None:
        self.session.key("m")
        time.sleep(2.0)

    def _map_frame(self) -> np.ndarray:
        frame = _grab(self.session)
        return frame[CROP_Y[0] : CROP_Y[1], CROP_X[0] : CROP_X[1]]

    def calibrate(self, walk_tiles: float = 6.0) -> float:
        """Walk east a measured distance and derive the map's px/tile scale."""
        from memscan import walk_to

        x0, y0 = self.sensor.read()
        self._toggle_map()
        frame_a = self._map_frame().mean(axis=2)
        self._toggle_map()  # close: WASD pans the map while it is open
        walk_to(self.session, self.sensor, x0 + walk_tiles, y0, tol=0.4)
        x1, _ = self.sensor.read()
        moved = x1 - x0
        self._toggle_map()
        frame_b = self._map_frame().mean(axis=2)
        self._toggle_map()
        dx, _dy = phase_shift(frame_a, frame_b)
        if moved < 1.0 or abs(dx) < 2.0:
            raise RuntimeError(f"calibration failed: moved {moved:.2f} tiles, shift {dx:.1f}px")
        self.px_per_tile = abs(dx) / moved
        return self.px_per_tile

    def find_patches(self, resource: str, tolerance: int = 18, min_pixels: int = 12) -> list[dict]:
        """Color-segment `resource` patches from the open-map screenshot.

        Returns [{x, y, pixels, tiles}] in world coordinates, nearest first.
        """
        from scipy import ndimage

        if self.px_per_tile is None:
            raise RuntimeError("call calibrate() first")
        color = self.gd.map_colors.get(resource)
        if color is None:
            raise ValueError(f"no map color for {resource!r}")
        pose = self.sensor.read()
        self._toggle_map()
        frame = self._map_frame()
        self._toggle_map()

        diff = np.abs(frame.astype(int) - np.array(color)[None, None, :])
        mask = (diff <= tolerance).all(axis=2)
        labels, n = ndimage.label(mask)
        if not n:
            return []
        centers = ndimage.center_of_mass(mask, labels, range(1, n + 1))
        sizes = ndimage.sum_labels(mask, labels, range(1, n + 1))

        # the map view is centered on the player; crop shifts the center
        cx = (CROP_X[0] + CROP_X[1]) / 2 - CROP_X[0]
        cy = (CROP_Y[0] + CROP_Y[1]) / 2 - CROP_Y[0]
        full_cx = self.session.size[0] / 2
        full_cy = self.session.size[1] / 2
        offx = full_cx - (CROP_X[0] + cx)
        offy = full_cy - (CROP_Y[0] + cy)

        out = []
        for (py, px), size in zip(centers, sizes, strict=True):
            if size < min_pixels:
                continue
            wx = pose[0] + (px - cx - offx) / self.px_per_tile
            wy = pose[1] + (py - cy - offy) / self.px_per_tile
            out.append(
                {
                    "x": round(wx, 1),
                    "y": round(wy, 1),
                    "pixels": int(size),
                    "tiles": round(size / self.px_per_tile**2, 1),
                }
            )
        out.sort(key=lambda e: (e["x"] - pose[0]) ** 2 + (e["y"] - pose[1]) ** 2)
        return out
