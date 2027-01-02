"""Tick-exact lock on the authoritative int32 MapPosition of the player.

The generic PoseSensor scan (live/memscan.py) filters on "moved the right way
during commanded walks", which camera/listener followers and render-side
scratch variables can also satisfy — one such float32 mirror passed all 14
passes and then turned out to freeze during real holds. The discriminator
that only the simulation's own position passes is TICK EXACTNESS: over an
interval of dk ticks measured on the tick counter (live/ticksensor.py) while
a direction key is held steadily, the authoritative int32 fixed-point
position advances by dk * step_raw within ±ROUND_TOL fixed-point units
(step_raw = speed * 256 per tick, e.g. 38.4 east: the sequence alternates
38/39 by rounding, so the sum tracks the real-valued product exactly).

Two entry points:
- find(): differential scan (one full snapshot + banded walk diffs) refined
  by the tick-exactness check. ~15 s.
- find_by_value(): when the position is roughly known (oracle spawn, a
  previous session's save), skip the snapshot diffing: single pass keeping
  int32 pairs inside the expected box, then the same exactness check. ~10 s,
  and the basis for millisecond re-locks after a save reload.

All reads are /proc/<pid>/mem preads of our own child (never writes).
"""

from __future__ import annotations

import math
import os
import struct
import sys
import time
from functools import partial
from pathlib import Path
from typing import TYPE_CHECKING

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from live.memscan import (  # noqa: E402
    Encoding,
    PoseSensor,
    Region,
    parse_maps,
    read_values,
    snapshot_all,
    stopped,
)
from live.procmem import scan_mem  # noqa: E402

if TYPE_CHECKING:  # pragma: no cover - typing only
    from live.fastinput import XInput
    from live.ticksensor import TickSensor

INT32 = Encoding("int32", "i", "<i4", 4, 1.0 / 256.0)
NOMINAL_STEP_RAW = 0.15 * 256.0  # cardinal tiles/tick in fixed-point units
ROUND_TOL = 2.0  # fixed-point units of slack for the rounding sequence


def _stopped_read(pid: int, mem_fd: int, tick_addr: int, addrs: np.ndarray):
    """Consistent (tick, raw int32 values at addrs) under SIGSTOP."""
    with stopped(pid):
        (k,) = struct.unpack("<I", os.pread(mem_fd, 4, tick_addr))
        vals = read_values(mem_fd, addrs, INT32) * 256.0  # back to raw units
    return k, vals


def exactness_filter(
    v1: np.ndarray, v2: np.ndarray, dk: int, step_raw: float, tol: float = ROUND_TOL
) -> np.ndarray:
    """Mask of candidates whose raw delta equals dk*step_raw within tol."""
    return np.isfinite(v1) & np.isfinite(v2) & (np.abs((v2 - v1) - dk * step_raw) <= tol)


def _tick_hold(xi: XInput, tick: TickSensor, keys: set[str], ticks: int) -> None:
    k0 = tick.read()
    held, _ = xi.set_keys(keys, set())
    try:
        tick.wait(k0 + ticks)
    finally:
        xi.set_keys(set(), held)


def lock_from_candidates(
    session,
    xi: XInput,
    tick: TickSensor,
    mem_fd: int,
    addrs: np.ndarray,
    verbose: bool = True,
    exact_ticks: int = 24,
) -> PoseSensor:
    """Refine candidate x-addresses down to tick-exact pose mirrors.

    Protocol (keys via the persistent XTEST connection, intervals measured on
    the tick counter, reads under SIGSTOP for consistency):
      1. hold east: x must advance ~step_raw per tick, exactly;
      2. idle: bit-frozen;
      3. hold south: y (addr+4) advances exactly while x is frozen;
      4. hold north-west (diagonal): both advance negatively at the diagonal
         rate — pins the pair and measures the diagonal step.
    """
    pid = session.pid
    log = print if verbose else (lambda *a, **k: None)

    def exact_round(keys: set[str], axis_off: int, step_sign: float, expected: float):
        """Returns (mask, measured step raw/tick) for a steady hold.

        `expected` is the nominal |step| in raw units for this hold (cardinal
        or diagonal per-axis). The reference step is the plausible candidate
        delta CLOSEST to it — not the bare median: scaled mirrors of the pose
        in other coordinate frames (e.g. ~1.13x render-space followers) can
        outnumber the true int32 mirrors, and a median latches onto whichever
        cluster is larger. Proximity to the known walking speed is the tie
        breaker that survives that.
        """
        probe = addrs + axis_off
        held, _ = xi.set_keys(keys, set())
        try:
            k0 = tick.read()
            tick.wait(k0 + 10)  # latency + rounding warm-up: motion is steady now
            k1, v1 = _stopped_read(pid, mem_fd, tick.addr, probe)
            tick.wait(k1 + exact_ticks)
            k2, v2 = _stopped_read(pid, mem_fd, tick.addr, probe)
        finally:
            xi.set_keys(set(), held)
        dk = k2 - k1
        if dk <= 0:
            raise RuntimeError("tick counter did not advance during hold")
        deltas = (v2 - v1) / dk
        plausible = deltas[
            np.isfinite(deltas)
            & (deltas * step_sign >= 0.5 * NOMINAL_STEP_RAW / np.sqrt(2.0))
            & (deltas * step_sign <= 2.0 * NOMINAL_STEP_RAW)
        ]
        if not len(plausible):
            raise RuntimeError(f"no candidate moved at walking speed for {keys}")
        med = float(plausible[np.argmin(np.abs(plausible - step_sign * expected))])
        mask = exactness_filter(v1, v2, dk, med)
        return mask, med, dk

    # 1. east: x exact
    mask, step_e, dk = exact_round({"d"}, 0, +1.0, NOMINAL_STEP_RAW)
    addrs = addrs[mask]
    log(f"[pose] east exact ({dk} ticks, step {step_e:.2f}/256): {len(addrs)} left")
    if not len(addrs):
        raise RuntimeError("no tick-exact candidate on east hold")

    # 2. idle bit-frozen (after a margin for release latency + leftover motion)
    tick.wait(tick.read() + 15)
    k0 = tick.read()
    _, v1 = _stopped_read(pid, mem_fd, tick.addr, addrs)
    tick.wait(k0 + 15)
    _, v2 = _stopped_read(pid, mem_fd, tick.addr, addrs)
    mask = np.isfinite(v1) & (v1 == v2)
    addrs = addrs[mask]
    log(f"[pose] idle frozen: {len(addrs)} left")

    # 3. south: y exact, x frozen
    _, x1 = _stopped_read(pid, mem_fd, tick.addr, addrs)
    mask_y, step_s, dk = exact_round({"s"}, 4, +1.0, NOMINAL_STEP_RAW)
    _, x2 = _stopped_read(pid, mem_fd, tick.addr, addrs)
    mask = mask_y & (x1 == x2)
    addrs = addrs[mask]
    log(f"[pose] south exact + x frozen ({dk} ticks): {len(addrs)} left")

    # 4. diagonal north-west: both axes negative at diagonal rate
    mask_x, step_dx, _ = exact_round({"w", "a"}, 0, -1.0, NOMINAL_STEP_RAW / math.sqrt(2.0))
    addrs = addrs[mask_x]
    if not len(addrs):
        raise RuntimeError("no candidate survived the diagonal hold")
    diag_ratio = abs(step_dx) / ((abs(step_e) + abs(step_s)) / 2.0)
    log(
        f"[pose] diagonal exact: {len(addrs)} left "
        f"(diag/cardinal = {diag_ratio:.4f}, expect ~0.707)"
    )

    sensor = PoseSensor(
        pid=pid,
        addr=int(addrs[0]),
        encoding=INT32,
        mem_fd=mem_fd,
        mirrors=[int(a) for a in addrs],
        info={
            "method": "tick-exact",
            "step_raw_east": step_e,
            "step_raw_south": step_s,
            "step_raw_diag_axis": step_dx,
            "diag_ratio": diag_ratio,
        },
    )
    x, y = sensor.read()
    log(f"[pose] locked int32 @ 0x{sensor.addr:x} pose=({x:.3f},{y:.3f})")
    return sensor


def find(
    session,
    xi: XInput,
    tick: TickSensor,
    region_max: int = 1 << 30,
    verbose: bool = True,
    walk_ticks: int = 30,
) -> PoseSensor:
    """Differential int32 scan + tick-exact refinement (no prior knowledge)."""
    return scan_mem(
        session.pid,
        partial(
            _find_on,
            session=session,
            xi=xi,
            tick=tick,
            region_max=region_max,
            verbose=verbose,
            walk_ticks=walk_ticks,
        ),
    )


def _find_on(
    mem_fd: int,
    session,
    xi: XInput,
    tick: TickSensor,
    region_max: int = 1 << 30,
    verbose: bool = True,
    walk_ticks: int = 30,
) -> PoseSensor:
    """find() over an open ``/proc/<pid>/mem`` descriptor, which the result then owns."""
    t0 = time.monotonic()
    pid = session.pid
    log = print if verbose else (lambda *a, **k: None)

    regions = parse_maps(Path(f"/proc/{pid}/maps").read_text(), max_size=region_max)
    with stopped(pid):
        snap = snapshot_all(mem_fd, regions)
    _tick_hold(xi, tick, {"d"}, walk_ticks)
    # banded diff: delta in tiles over walk_ticks (+latency margin) of east walk
    lo = walk_ticks * 0.08  # well below nominal 0.15/tick: terrain modifiers
    hi = (walk_ticks + 15) * 0.25
    from live.memscan import diff_against

    with stopped(pid):
        cands = diff_against(mem_fd, snap, (INT32,), sign=+1, lo=lo, hi=hi)
    snap.clear()
    addrs, _ = cands[INT32.name]
    log(f"[pose] diff east: {len(addrs)} int32 candidates")
    sensor = lock_from_candidates(session, xi, tick, mem_fd, addrs, verbose=verbose)
    sensor.info["scan_time"] = time.monotonic() - t0
    log(f"[pose] total {sensor.info['scan_time']:.1f}s")
    return sensor


_CHUNK = 1 << 26


def _read_region(mem_fd: int, r: Region) -> bytes:
    """The bytes of `r`: in one read when it is small, else in 64 MB chunks up to the
    first that fails (b"" when none can be read)."""
    data = os.pread(mem_fd, r.size, r.start) if r.size <= _CHUNK else b""
    if data:
        return data
    chunks = []
    pos = r.start
    while pos < r.end:
        n = min(_CHUNK, r.end - pos)
        try:
            chunks.append(os.pread(mem_fd, n, pos))
        except OSError:
            break
        pos += n
    return b"".join(chunks)


def _pairs_in_box(
    data: bytes, start: int, x_box: tuple[float, float], y_box: tuple[float, float]
) -> np.ndarray:
    """Addresses of the int32 pairs (x at the address, y after it) in `data`, which was
    read from `start`, that lie inside both boxes (raw units, bounds included)."""
    arr = np.frombuffer(data, dtype="<i4", count=len(data) // 4)
    x_ok = (arr[:-1] >= x_box[0]) & (arr[:-1] <= x_box[1])
    y_ok = (arr[1:] >= y_box[0]) & (arr[1:] <= y_box[1])
    return np.nonzero(x_ok & y_ok)[0].astype(np.int64) * 4 + start


def find_by_value(
    session,
    xi: XInput,
    tick: TickSensor,
    expect: tuple[float, float],
    tol_tiles: float = 40.0,
    region_max: int = 1 << 30,
    verbose: bool = True,
) -> PoseSensor:
    """Value-prior scan: keep int32 (x,y) pairs inside the expected box, then
    tick-exact refinement. Fast path when the oracle knows the position."""
    return scan_mem(
        session.pid,
        partial(
            _find_by_value_on,
            session=session,
            xi=xi,
            tick=tick,
            expect=expect,
            tol_tiles=tol_tiles,
            region_max=region_max,
            verbose=verbose,
        ),
    )


def _find_by_value_on(
    mem_fd: int,
    session,
    xi: XInput,
    tick: TickSensor,
    expect: tuple[float, float],
    tol_tiles: float = 40.0,
    region_max: int = 1 << 30,
    verbose: bool = True,
) -> PoseSensor:
    """find_by_value() over an open ``/proc/<pid>/mem`` descriptor, which the result then owns."""
    t0 = time.monotonic()
    pid = session.pid
    log = print if verbose else (lambda *a, **k: None)
    lo_x, hi_x = (expect[0] - tol_tiles) * 256, (expect[0] + tol_tiles) * 256
    lo_y, hi_y = (expect[1] - tol_tiles) * 256, (expect[1] + tol_tiles) * 256

    regions = parse_maps(Path(f"/proc/{pid}/maps").read_text(), max_size=region_max)
    found: list[np.ndarray] = []
    with stopped(pid):
        for r in regions:
            data = _read_region(mem_fd, r)
            if data:
                found.append(_pairs_in_box(data, r.start, (lo_x, hi_x), (lo_y, hi_y)))
    addrs = np.concatenate(found) if found else np.empty(0, np.int64)
    log(f"[pose] value prior: {len(addrs)} candidate pairs")
    if not len(addrs):
        raise RuntimeError("no int32 pair near the expected position")
    sensor = lock_from_candidates(session, xi, tick, mem_fd, addrs, verbose=verbose)
    sensor.info["scan_time"] = time.monotonic() - t0
    sensor.info["method"] = "value-prior+tick-exact"
    log(f"[pose] total {sensor.info['scan_time']:.1f}s")
    return sensor
