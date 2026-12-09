"""Software watchpoint: high-rate change-only tracing of game variables.

A Tracer polls (tick, pose_x, pose_y[, extra int32 cells]) straight from
/proc/<pid>/mem in a dedicated thread — three preads per iteration, a few µs
each, giving well over 5 kHz without measurably disturbing the game (preads
release the GIL; the sampled process is never stopped). Only CHANGES are
recorded: (monotonic_ns, tick, x, y) rows append when any watched value moved.
Key events from the input layer are timestamped into the same trace, so
analysis (live/traceana.py) can express input latency in game ticks.

Read-only observation — never writes game memory (achievement-safe).
"""

from __future__ import annotations

import os
import struct
import sys
import threading
import time
from dataclasses import dataclass
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from live.traceana import Trace  # noqa: E402


@dataclass
class WatchSpec:
    """One extra watched cell: absolute address + struct format (e.g. "<i")."""

    name: str
    addr: int
    fmt: str = "<i"


class Tracer:
    """Change-only poller of tick + pose (+ extras) in its own thread."""

    def __init__(
        self,
        pid: int,
        tick_addr: int,
        pose_addr: int,
        pose_fmt: str = "<ii",
        pose_scale: float = 1.0 / 256.0,
        extras: list[WatchSpec] | None = None,
        target_hz: float = 20_000.0,
    ):
        self.pid = pid
        self.tick_addr = tick_addr
        self.pose_addr = pose_addr
        self.pose_fmt = pose_fmt  # struct fmt of the (x, y) pair
        self.pose_scale = pose_scale  # raw -> tiles (1/256 for int32, 1.0 for floats)
        self.extras = extras or []
        self.min_interval_ns = int(1e9 / target_hz) if target_hz > 0 else 0
        self.mem_fd = os.open(f"/proc/{pid}/mem", os.O_RDONLY)
        self.rows: list[tuple[int, int, float, float]] = []
        self.extra_rows: list[tuple[int, str, int]] = []
        self.key_events: list[tuple[int, str, bool]] = []
        self.iterations = 0
        self._thread: threading.Thread | None = None
        self._stop = threading.Event()

    # -- input-layer hook ---------------------------------------------------

    def note_key(self, t_ns: int, key: str, down: bool) -> None:
        self.key_events.append((t_ns, key, down))

    # -- lifecycle ----------------------------------------------------------

    def start(self) -> None:
        self._stop.clear()
        self._thread = threading.Thread(target=self._run, daemon=True)
        self._thread.start()

    def stop(self) -> Trace:
        self._stop.set()
        if self._thread:
            self._thread.join(timeout=5.0)
        trace = Trace.from_rows(self.rows, key_events=list(self.key_events))
        return trace

    def close(self) -> None:
        os.close(self.mem_fd)

    @property
    def achieved_hz(self) -> float:
        if len(self.rows) < 2:
            return 0.0
        span_s = (self.rows[-1][0] - self.rows[0][0]) / 1e9
        return self.iterations / span_s if span_s > 0 else 0.0

    # -- the loop -----------------------------------------------------------

    def _run(self) -> None:
        pread = os.pread
        unpack_u32 = struct.Struct("<I").unpack
        pose_struct = struct.Struct(self.pose_fmt)
        unpack_pose, pose_size = pose_struct.unpack, pose_struct.size
        tick_addr, pose_addr, scale = self.tick_addr, self.pose_addr, self.pose_scale
        fd = self.mem_fd
        extras = [(w.name, w.addr, struct.Struct(w.fmt).unpack) for w in self.extras]
        last = (-1, float("nan"), float("nan"))
        last_extra: dict[str, int] = {}
        next_ns = 0
        rows_append = self.rows.append
        extra_append = self.extra_rows.append
        while not self._stop.is_set():
            now = time.monotonic_ns()
            if now < next_ns:
                continue
            next_ns = now + self.min_interval_ns
            try:
                (tick,) = unpack_u32(pread(fd, 4, tick_addr))
                rx, ry = unpack_pose(pread(fd, pose_size, pose_addr))
            except OSError:
                break
            x, y = rx * scale, ry * scale
            cur = (tick, x, y)
            if cur != last:
                rows_append((now, tick, x, y))
                last = cur
            for name, addr, unpack in extras:
                try:
                    (v,) = unpack(pread(fd, struct.calcsize("<i"), addr))
                except OSError:
                    continue
                if last_extra.get(name) != v:
                    extra_append((now, name, v))
                    last_extra[name] = v
            self.iterations += 1
