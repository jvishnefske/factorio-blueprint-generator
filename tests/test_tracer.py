"""Tracer test against our own process memory (/proc/self/mem is always
readable for ourselves under Yama scope 1 — no game needed)."""

import os
import struct
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from live.tracer import Tracer  # noqa: E402


def test_tracer_records_changes_from_own_memory():
    # watched cells: [tick:u32][x:i32][y:i32] in our own address space
    buf = np.zeros(3, dtype=np.int32)
    base = buf.ctypes.data
    tracer = Tracer(
        os.getpid(), tick_addr=base, pose_addr=base + 4, pose_fmt="<ii", target_hz=50_000
    )
    tracer.start()
    time.sleep(0.02)
    for k in range(1, 6):
        buf[0] = k
        buf[1] = k * 38
        buf[2] = -k * 38
        time.sleep(0.01)
    t_key = time.monotonic_ns()
    tracer.note_key(t_key, "d", True)
    time.sleep(0.02)
    trace = tracer.stop()
    tracer.close()

    assert len(trace) >= 5
    assert trace.tick[-1] == 5
    # change-only: consecutive rows differ
    rows = list(zip(trace.tick, trace.x, trace.y, strict=True))
    assert all(a != b for a, b in zip(rows, rows[1:], strict=False))
    # pose scale applied (int32/256)
    (idx,) = np.nonzero(trace.tick == 5)
    assert abs(trace.x[idx[-1]] - 5 * 38 / 256) < 1e-9
    assert trace.key_events == [(t_key, "d", True)]
    assert tracer.achieved_hz > 1000  # well above the 5 kHz goal on real hw


def test_tracer_extras_recorded():
    from live.tracer import WatchSpec

    buf = np.zeros(4, dtype=np.int32)
    base = buf.ctypes.data
    tracer = Tracer(
        os.getpid(),
        tick_addr=base,
        pose_addr=base + 4,
        pose_fmt="<ii",
        extras=[WatchSpec("extra", base + 12, "<i")],
    )
    tracer.start()
    time.sleep(0.02)
    buf[3] = 7
    time.sleep(0.02)
    tracer.stop()
    tracer.close()
    assert ("extra", 7) in [(n, v) for _, n, v in tracer.extra_rows]


def test_struct_fmt_sizes():
    assert struct.calcsize("<ii") == 8 and struct.calcsize("<ff") == 8
