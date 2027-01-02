"""Lock onto the player position in a live Factorio process by reading its memory.

Cheat-engine style differential scan over /proc/<pid>/mem: the player only moves
when we command it (WASD via xdotool), so snapshotting memory before/after a
commanded walk and keeping only addresses whose interpreted value moved the
right way quickly converges on the position (or a per-tick mirror of it, which
is just as good). The game is our child process, so Yama ptrace scope 1 lets us
read its memory without ptrace attach. We never WRITE game memory and never use
console commands, so achievements stay enabled.

Interpretations tried, in order of preference:
  float64  x,y in tiles, adjacent 8-byte doubles
  float32  x,y in tiles, adjacent 4-byte floats
  int32    x,y in tiles*256 fixed point (Factorio's classic MapPosition)
"""

from __future__ import annotations

import contextlib
import math
import os
import signal
import struct
import time
from collections.abc import Callable
from contextlib import contextmanager
from dataclasses import dataclass, field
from functools import partial
from pathlib import Path
from typing import TYPE_CHECKING

import numpy as np

from live.procmem import scan_mem

if TYPE_CHECKING:  # pragma: no cover - typing only
    from live.driver import GameSession

PAGE = 4096
# Values (in tiles) with magnitude above this are not plausible map coordinates.
MAX_COORD = 1.0e5
# Per-pass movement band, in tiles: a commanded ~0.8 s walk must move the value
# by at least DELTA_LO and at most DELTA_HI in the commanded direction. Wide on
# purpose: llvmpipe can drop UPS and terrain can slow the player.
DELTA_LO = 0.05
DELTA_HI = 80.0


# --------------------------------------------------------------------------
# region enumeration (pure logic, unit-testable)
# --------------------------------------------------------------------------


@dataclass(frozen=True)
class Region:
    start: int
    end: int
    path: str = ""

    @property
    def size(self) -> int:
        return self.end - self.start


def parse_maps(
    text: str,
    min_size: int = PAGE,
    max_size: int = 1 << 30,
) -> list[Region]:
    """Candidate regions from /proc/<pid>/maps text.

    Keeps writable, private, anonymous mappings (plus [heap]); skips
    file-backed mappings, the stack, and regions outside [min_size, max_size]
    (huge mappings are usually graphics/arena reservations, tiny ones guards).
    """
    regions: list[Region] = []
    for line in text.splitlines():
        parts = line.split(maxsplit=5)
        if len(parts) < 5:
            continue
        addr, perms = parts[0], parts[1]
        path = parts[5].strip() if len(parts) == 6 else ""
        if len(perms) < 4 or "w" not in perms or perms[3] != "p":
            continue
        if path and path != "[heap]":
            continue
        try:
            lo_s, hi_s = addr.split("-")
            start, end = int(lo_s, 16), int(hi_s, 16)
        except ValueError:
            continue
        size = end - start
        if size < min_size or size > max_size:
            continue
        regions.append(Region(start, end, path))
    return regions


# --------------------------------------------------------------------------
# value encodings
# --------------------------------------------------------------------------


@dataclass(frozen=True)
class Encoding:
    name: str
    fmt: str  # struct format for one value
    dtype: str  # numpy dtype string
    itemsize: int
    scale: float  # raw -> tiles

    @property
    def pair_fmt(self) -> str:
        return "<" + self.fmt * 2

    def decode_pair(self, raw: bytes) -> tuple[float, float]:
        x, y = struct.unpack(self.pair_fmt, raw[: 2 * self.itemsize])
        return x * self.scale, y * self.scale


ENCODINGS: tuple[Encoding, ...] = (
    Encoding("float64", "d", "<f8", 8, 1.0),
    Encoding("float32", "f", "<f4", 4, 1.0),
    Encoding("int32", "i", "<i4", 4, 1.0 / 256.0),
)

# Plain integer item counts (inventory stack sizes); preference order.
COUNT_ENCODINGS: tuple[Encoding, ...] = (
    Encoding("int32", "i", "<i4", 4, 1.0),
    Encoding("int16", "h", "<i2", 2, 1.0),
)
# Per-burst gain band (items) and plausibility ceiling for counts.
COUNT_LO = 1.0
COUNT_HI = 5.0
MAX_COUNT = 1.0e5


# --------------------------------------------------------------------------
# filter arithmetic (pure logic, unit-testable)
# --------------------------------------------------------------------------


def diff_candidates(
    buf_a: bytes,
    buf_b: bytes,
    enc: Encoding,
    sign: int,
    lo: float = DELTA_LO,
    hi: float = DELTA_HI,
    max_coord: float = MAX_COORD,
    min_val: float | None = None,
) -> tuple[np.ndarray, np.ndarray]:
    """Offsets (bytes) where value moved by [lo, hi] units in direction `sign`.

    Values are read at natural alignment (every itemsize bytes). Returns
    (offsets, new_values) in scaled units (tiles for positions, items for
    counts). `min_val` additionally requires BOTH old and new value to be at
    least that (counts are non-negative; coordinates may not be).
    """
    n = min(len(buf_a), len(buf_b)) // enc.itemsize
    if n == 0:
        return np.empty(0, np.int64), np.empty(0, np.float64)
    with np.errstate(invalid="ignore", over="ignore"):
        a = np.frombuffer(buf_a, dtype=enc.dtype, count=n).astype(np.float64) * enc.scale
        b = np.frombuffer(buf_b, dtype=enc.dtype, count=n).astype(np.float64) * enc.scale
        delta = (b - a) * sign
        mask = (
            np.isfinite(a)
            & np.isfinite(b)
            & (np.abs(a) < max_coord)
            & (np.abs(b) < max_coord)
            & (delta >= lo)
            & (delta <= hi)
        )
        if min_val is not None:
            mask &= (a >= min_val) & (b >= min_val)
    offs = np.nonzero(mask)[0].astype(np.int64) * enc.itemsize
    return offs, b[mask]


def refine_mask(
    prev_vals: np.ndarray,
    cur_vals: np.ndarray,
    sign: int,
    lo: float = DELTA_LO,
    hi: float = DELTA_HI,
    max_coord: float = MAX_COORD,
    min_val: float | None = None,
) -> np.ndarray:
    """Boolean mask of candidates whose value kept tracking commanded motion."""
    delta = (cur_vals - prev_vals) * sign
    mask = np.isfinite(cur_vals) & (np.abs(cur_vals) < max_coord) & (delta >= lo) & (delta <= hi)
    if min_val is not None:
        mask &= cur_vals >= min_val
    return mask


def stable_mask(prev_vals: np.ndarray, cur_vals: np.ndarray, tol: float = 0.75) -> np.ndarray:
    """Mask of candidates whose value stayed put (for the untouched axis)."""
    return np.isfinite(cur_vals) & (np.abs(cur_vals - prev_vals) <= tol)


# --------------------------------------------------------------------------
# process memory access
# --------------------------------------------------------------------------


def _proc_state(pid: int) -> str:
    try:
        stat = Path(f"/proc/{pid}/stat").read_text()
        return stat.rsplit(")", 1)[1].split()[0]
    except (OSError, IndexError):
        return "?"


@contextmanager
def stopped(pid: int):
    """SIGSTOP the process (all threads) for a consistent memory snapshot."""
    os.kill(pid, signal.SIGSTOP)
    for _ in range(400):
        if _proc_state(pid) in ("T", "t"):
            break
        time.sleep(0.005)
    try:
        yield
    finally:
        os.kill(pid, signal.SIGCONT)


def _pread_all(fd: int, size: int, offset: int) -> bytes:
    chunks = []
    remaining, pos = size, offset
    while remaining > 0:
        try:
            chunk = os.pread(fd, min(remaining, 1 << 24), pos)
        except OSError:
            break
        if not chunk:
            break
        chunks.append(chunk)
        pos += len(chunk)
        remaining -= len(chunk)
    return b"".join(chunks)


def snapshot_all(mem_fd: int, regions: list[Region]) -> dict[Region, bytes]:
    """Read every region's bytes. Call under stopped() for consistency."""
    snap: dict[Region, bytes] = {}
    for r in regions:
        data = _pread_all(mem_fd, r.size, r.start)
        if data:
            snap[r] = data
    return snap


def diff_against(
    mem_fd: int,
    snap_a: dict[Region, bytes],
    encodings: tuple[Encoding, ...],
    sign: int,
    lo: float,
    hi: float,
    max_coord: float = MAX_COORD,
    min_val: float | None = None,
) -> dict[str, tuple[np.ndarray, np.ndarray]]:
    """Re-read each snapshotted region and diff it against the snapshot.

    Call under stopped(). Returns {encoding name: (absolute addrs, values)}.
    Works in 64 MB chunks so float64 temporaries stay bounded.
    """
    chunk_size = 1 << 26  # multiple of every itemsize: no value straddles a chunk
    per_enc: dict[str, list[tuple[np.ndarray, np.ndarray]]] = {e.name: [] for e in encodings}
    for r, a_bytes in snap_a.items():
        a_view = memoryview(a_bytes)
        for off in range(0, len(a_bytes), chunk_size):
            a_chunk = a_view[off : off + chunk_size]
            b_chunk = _pread_all(mem_fd, len(a_chunk), r.start + off)
            if not b_chunk:
                continue
            for enc in encodings:
                offs, vals = diff_candidates(
                    a_chunk, b_chunk, enc, sign, lo, hi, max_coord, min_val
                )
                if len(offs):
                    per_enc[enc.name].append((offs + r.start + off, vals))
    out: dict[str, tuple[np.ndarray, np.ndarray]] = {}
    for enc in encodings:
        pieces = per_enc[enc.name]
        if pieces:
            out[enc.name] = (
                np.concatenate([p[0] for p in pieces]),
                np.concatenate([p[1] for p in pieces]),
            )
        else:
            out[enc.name] = (np.empty(0, np.int64), np.empty(0, np.float64))
    return out


def read_values(mem_fd: int, addrs: np.ndarray, enc: Encoding) -> np.ndarray:
    """Current values (in tiles) at absolute addresses; NaN where unreadable."""
    vals = np.full(len(addrs), np.nan, dtype=np.float64)
    cache: dict[int, bytes] = {}
    for i, a in enumerate(addrs):
        a = int(a)
        pg = a & ~(PAGE - 1)
        buf = cache.get(pg)
        if buf is None:
            try:
                buf = os.pread(mem_fd, PAGE, pg)
            except OSError:
                buf = b""
            cache[pg] = buf
        off = a - pg
        if len(buf) >= off + enc.itemsize:
            (raw,) = struct.unpack_from("<" + enc.fmt, buf, off)
            v = raw * enc.scale
            if math.isfinite(v):
                vals[i] = v
    return vals


# --------------------------------------------------------------------------
# scan steps (the sensors' find() dances, one step per method)
# --------------------------------------------------------------------------

_POSE_ENCODING = {e.name: e for e in ENCODINGS}


def _tally(cands: dict[str, tuple[np.ndarray, np.ndarray]]) -> str:
    """``name=count`` per encoding, for the scan log."""
    return ", ".join(f"{n}={len(c[0])}" for n, c in cands.items())


def _tally_addrs(found: dict[str, np.ndarray]) -> str:
    return ", ".join(f"{n}={len(a)}" for n, a in found.items())


def _sub_tile(vals: np.ndarray) -> np.ndarray:
    """Mask of the values that sit between whole tiles (finer than 1/512 tile)."""
    return np.isfinite(vals) & (np.abs(vals - np.round(vals)) > 1.0 / 512.0)


def _quiet(*_args, **_kwargs) -> None:
    """The log of a scan that was asked not to print."""


@dataclass
class _PoseScan:
    """State of one PoseSensor scan: the descriptor, the walks and the pass count.

    Each method is one step of the differential scan; between steps the candidates
    (``{encoding name: (addrs, values)}``) only shrink.
    """

    mem_fd: int
    session: GameSession
    hold: float
    settle: float
    log: Callable[..., object]
    passes: int = 0
    finalists: dict[str, np.ndarray] = field(default_factory=dict)
    frac: dict[str, np.ndarray] = field(default_factory=dict)

    @property
    def pid(self) -> int:
        return self.session.pid

    def _walk(self, key: str) -> None:
        self.session.hold(key, self.hold)
        time.sleep(self.settle)

    def east(self, regions: list[Region]) -> dict[str, tuple[np.ndarray, np.ndarray]]:
        """Pass 1: snapshot, walk east, keep every value that rose like x."""
        with stopped(self.pid):
            snap_a = snapshot_all(self.mem_fd, regions)
        self._walk("d")
        with stopped(self.pid):
            cands = diff_against(self.mem_fd, snap_a, ENCODINGS, sign=+1, lo=DELTA_LO, hi=DELTA_HI)
        snap_a.clear()
        self.passes = 1
        self.log("[scan] pass 1 (east): " + _tally(cands))
        return cands

    def _refined(self, pair: tuple[np.ndarray, np.ndarray], enc: Encoding, sign: int):
        addrs, vals = pair
        if not len(addrs):
            return addrs, vals
        cur = read_values(self.mem_fd, addrs, enc)
        keep = refine_mask(vals, cur, sign)
        return addrs[keep], cur[keep]

    def alternate_x(
        self, cands: dict[str, tuple[np.ndarray, np.ndarray]], max_passes: int, converge_at: int
    ) -> dict[str, tuple[np.ndarray, np.ndarray]]:
        """Alternating west/east walks on x until few candidates remain."""
        sign = -1  # next walk is west
        while self.passes < max_passes:
            alive = [c for c in cands.values() if len(c[0])]
            if not alive:
                raise RuntimeError("scan lost all candidates on every encoding")
            best = min(len(c[0]) for c in alive)
            if best and best <= converge_at and self.passes >= 3:
                break
            key = "d" if sign > 0 else "a"
            self._walk(key)
            with stopped(self.pid):
                new = {enc.name: self._refined(cands[enc.name], enc, sign) for enc in ENCODINGS}
            self.passes += 1
            if all(len(pair[0]) == 0 for pair in new.values()):
                # every encoding went dark: the player was probably blocked.
                # Keep previous candidates and try the opposite direction.
                self.log(f"[scan] pass {self.passes} ({key}): blocked? keeping candidates")
            else:
                cands = new
                self.log(f"[scan] pass {self.passes} ({key}): " + _tally(cands))
            sign = -sign
        return cands

    def _xy(self, addrs: np.ndarray, enc: Encoding) -> tuple[np.ndarray, np.ndarray]:
        return (
            read_values(self.mem_fd, addrs, enc),
            read_values(self.mem_fd, addrs + enc.itemsize, enc),
        )

    def south(self, cands: dict[str, tuple[np.ndarray, np.ndarray]]) -> None:
        """y verification: walk south; y (at addr+itemsize) must rise while x stays put."""
        with stopped(self.pid):
            pre = {
                enc.name: self._xy(cands[enc.name][0], enc)
                for enc in ENCODINGS
                if len(cands[enc.name][0])
            }
        self._walk("s")
        with stopped(self.pid):
            for enc in ENCODINGS:
                if enc.name not in pre:
                    continue
                addrs = cands[enc.name][0]
                x0, y0 = pre[enc.name]
                x1, y1 = self._xy(addrs, enc)
                keep = refine_mask(y0, y1, +1) & stable_mask(x0, x1)
                cands[enc.name] = (addrs[keep], x1[keep])
        self.passes += 1
        self.log(f"[scan] pass {self.passes} (s, y-check): " + _tally(cands))

    def north(self, cands: dict[str, tuple[np.ndarray, np.ndarray]]) -> None:
        """Live verification without SIGSTOP: undo the south walk; y must fall."""
        before: dict[str, tuple[np.ndarray, np.ndarray]] = {}
        for enc in ENCODINGS:
            addrs = cands[enc.name][0]
            if len(addrs):
                before[enc.name] = (addrs, read_values(self.mem_fd, addrs + enc.itemsize, enc))
        self._walk("w")
        self.finalists = {}
        for name, (addrs, y_before) in before.items():
            enc = _POSE_ENCODING[name]
            y_after = read_values(self.mem_fd, addrs + enc.itemsize, enc)
            ok = refine_mask(y_before, y_after, -1)
            if np.any(ok):
                self.finalists[name] = addrs[ok]
        self.passes += 1
        self.log(f"[scan] pass {self.passes} (w, live): " + _tally_addrs(self.finalists))
        if not self.finalists:
            raise RuntimeError(
                "no candidate survived live verification; encodings had " + _tally(cands)
            )
        self.frac = {n: np.zeros(len(a), dtype=bool) for n, a in self.finalists.items()}

    def _poses(self) -> dict[str, tuple[np.ndarray, np.ndarray]]:
        return {n: self._xy(a, _POSE_ENCODING[n]) for n, a in self.finalists.items()}

    def _keep(self, name: str, ok: np.ndarray) -> None:
        self.finalists[name] = self.finalists[name][ok]
        self.frac[name] = self.frac[name][ok]

    def strict_walk(self, key: str, axis: int, sign: int) -> None:
        """One commanded walk read before, halfway and after, all via plain reads.

        A true position mirror tracks the walk on `axis` the whole way and keeps the
        other axis still; a frame-scratch mirror that only holds position-shaped values
        now and then does not.
        """
        before = self._poses()
        self.session.key_down(key)
        time.sleep(self.hold / 2)
        mid = self._poses()
        time.sleep(self.hold / 2)
        self.session.key_up(key)
        time.sleep(self.settle)
        after = self._poses()
        self.passes += 1
        for name in self.finalists:
            m0, s0 = before[name][axis], before[name][1 - axis]
            mm, sm = mid[name][axis], mid[name][1 - axis]
            m1, s1 = after[name][axis], after[name][1 - axis]
            ok = (
                refine_mask(m0, m1, sign)
                & refine_mask(m0, mm, sign, lo=0.0)
                & refine_mask(mm, m1, sign, lo=0.0)
                & stable_mask(s0, s1, tol=0.5)
                & stable_mask(s0, sm, tol=0.5)
            )
            self.frac[name] = self.frac[name] | _sub_tile(mm) | _sub_tile(m1) | _sub_tile(sm)
            self._keep(name, ok)
        self.log(f"[scan] pass {self.passes} ({key}, strict): " + _tally_addrs(self.finalists))

    def strict_idle(self) -> None:
        """No input: a position mirror is frozen."""
        time.sleep(0.4)
        p0 = self._poses()
        time.sleep(0.6)
        p1 = self._poses()
        self.passes += 1
        for name in self.finalists:
            (x0, y0), (x1, y1) = p0[name], p1[name]
            self._keep(name, stable_mask(x0, x1, tol=0.01) & stable_mask(y0, y1, tol=0.01))
        self.log(f"[scan] pass {self.passes} (idle, strict): " + _tally_addrs(self.finalists))

    def ranked(self) -> tuple[list[tuple[int, int, Encoding, int]], dict[str, list[int]]]:
        """Survivors as (whole-tile?, encoding preference, encoding, addr), and by encoding.

        Sub-tile resolution ranks first: some mirrors are whole-tile quantized (chart and
        minimap centers) and would break closed-loop control with tol < 1.
        """
        ranked: list[tuple[int, int, Encoding, int]] = []
        survivors: dict[str, list[int]] = {}
        for pref, enc in enumerate(ENCODINGS):  # float64, float32, int32
            addrs_ok = self.finalists.get(enc.name)
            if addrs_ok is None:
                continue
            survivors[enc.name] = [int(a) for a in addrs_ok]
            for a, subtile in zip(addrs_ok, self.frac[enc.name], strict=True):
                ranked.append((0 if subtile else 1, pref, enc, int(a)))
        return ranked, survivors

    def order(
        self,
        ranked: list[tuple[int, int, Encoding, int]],
        expect: tuple[float, float] | None,
        expect_tol: float,
    ) -> list[tuple[int, int, Encoding, int]]:
        """Best candidate first.

        A mirror can track every commanded walk and still live in another coordinate
        frame (chart/render space). When the caller knows roughly where the player IS
        (oracle spawn + walks), candidates far from it are deprioritized hard.
        """
        if expect is None:
            return sorted(ranked, key=lambda t: (t[0], t[1], t[3]))
        ex, ey = expect
        scored = []
        for subtile_rank, pref, enc, a in ranked:
            x, y = self._xy(np.array([a]), enc)
            dx, dy = abs(float(x[0]) - ex), abs(float(y[0]) - ey)
            near = 0 if (dx <= expect_tol and dy <= expect_tol) else 1
            scored.append((near, subtile_rank, pref, enc, a))
        scored.sort(key=lambda t: (t[0], t[1], t[2], t[4]))
        if scored[0][0] == 1:
            self.log("[scan] WARNING: no candidate near expected position; values may be offset")
        return [(st, pf, e_, a_) for _, st, pf, e_, a_ in scored]


@dataclass
class _CountScan:
    """State of one CountSensor scan: candidates plus the burst and idle rounds run."""

    mem_fd: int
    mine_burst: Callable[[], object]
    settle: float
    idle_time: float
    log: Callable[..., object]
    cands: dict[str, tuple[np.ndarray, np.ndarray]] = field(default_factory=dict)
    bursts: int = 0
    idles: int = 0

    def first_burst(self, pid: int, regions: list[Region]) -> None:
        with stopped(pid):
            snap_a = snapshot_all(self.mem_fd, regions)
        self.mine_burst()
        time.sleep(self.settle)
        with stopped(pid):
            self.cands = diff_against(
                self.mem_fd,
                snap_a,
                COUNT_ENCODINGS,
                sign=+1,
                lo=COUNT_LO,
                hi=COUNT_HI,
                max_coord=MAX_COUNT,
                min_val=0.0,
            )
        snap_a.clear()
        self.bursts, self.idles = 1, 0
        self.log("[count] burst 1: " + _tally(self.cands))

    def counts(self) -> int:
        return sum(len(c[0]) for c in self.cands.values())

    def idle_round(self) -> None:
        """Nothing happens: a count is exactly frozen."""
        time.sleep(self.idle_time)
        for enc in COUNT_ENCODINGS:
            addrs, vals = self.cands[enc.name]
            if not len(addrs):
                continue
            cur = read_values(self.mem_fd, addrs, enc)
            keep = stable_mask(vals, cur, tol=0.0)
            self.cands[enc.name] = (addrs[keep], cur[keep])
        self.idles += 1
        self.log(f"[count] idle {self.idles}: " + _tally(self.cands))

    def _gained(self, pair: tuple[np.ndarray, np.ndarray], enc: Encoding):
        addrs, vals = pair
        if not len(addrs):
            return addrs, vals
        cur = read_values(self.mem_fd, addrs, enc)
        keep = refine_mask(
            vals, cur, +1, lo=COUNT_LO, hi=COUNT_HI, max_coord=MAX_COUNT, min_val=0.0
        )
        return addrs[keep], cur[keep]

    def burst_round(self) -> None:
        """One mining burst: a count rises by the mined amount."""
        self.mine_burst()
        time.sleep(self.settle)
        new = {enc.name: self._gained(self.cands[enc.name], enc) for enc in COUNT_ENCODINGS}
        self.bursts += 1
        if all(len(v[0]) == 0 for v in new.values()) and self.counts() > 0:
            # a whole burst produced nothing (blocked cursor? autosave freeze?): keep
            # the previous candidates and let the caller's rounds budget retry.
            self.log(f"[count] burst {self.bursts}: no survivors, keeping candidates (retry)")
            return
        self.cands.update(new)
        self.log(f"[count] burst {self.bursts}: " + _tally(self.cands))

    def refine(self, rounds: int, converge_at: int, max_extra: int) -> None:
        """Alternating idle/burst rounds, then extra pairs until at most `converge_at` remain."""
        for i in range(rounds):
            if self.counts() == 0:
                break
            if self.counts() <= 3 and self.idles >= 2 and self.bursts >= 3:
                break  # already converged
            if i % 2 == 0:
                self.idle_round()
            else:
                self.burst_round()
        extra = 0
        while self.counts() > converge_at and extra < max_extra:
            self.idle_round()
            self.burst_round()
            extra += 2
        if self.counts() == 0:
            raise RuntimeError("count scan lost all candidates on every encoding")

    def ranked(self, expect_range: tuple[int, int]):
        """Candidates best first, and the survivors' addresses by encoding.

        Value inside the caller's expected stack range first (this rejects monotonic
        production-statistics counters that pass every rise/freeze filter but hold
        lifetime totals), then plausible small totals, int32 over int16, low address.
        """
        ranked: list[tuple[int, int, int, Encoding, int, int]] = []
        survivors: dict[str, list[int]] = {}
        lo, hi = expect_range
        for pref, enc in enumerate(COUNT_ENCODINGS):
            addrs, vals = self.cands[enc.name]
            survivors[enc.name] = [int(a) for a in addrs]
            for a, v in zip(addrs, vals, strict=True):
                in_range = 0 if lo <= v <= hi else 1
                plausible = 0 if 0 < v < 10000 else 1
                ranked.append((in_range, plausible, pref, enc, int(a), int(v)))
        ranked.sort(key=lambda t: (t[0], t[1], t[2], t[4]))
        return ranked, survivors


# --------------------------------------------------------------------------
# the sensor
# --------------------------------------------------------------------------


@dataclass
class PoseSensor:
    """Fast reader of the player map position from live process memory."""

    pid: int
    addr: int  # absolute address of x; y follows at addr + encoding.itemsize
    encoding: Encoding
    mem_fd: int
    mirrors: list[int] = field(default_factory=list)  # other addresses that also track
    info: dict = field(default_factory=dict)  # scan diagnostics

    def read(self) -> tuple[float, float]:
        """Current (x, y) in tiles. Single pread, no SIGSTOP, sub-millisecond."""
        raw = os.pread(self.mem_fd, 2 * self.encoding.itemsize, self.addr)
        return self.encoding.decode_pair(raw)

    def close(self) -> None:
        with contextlib.suppress(OSError):
            os.close(self.mem_fd)

    # -- the scan dance ----------------------------------------------------

    @classmethod
    def find(
        cls,
        session: GameSession,
        max_passes: int = 14,
        hold: float = 0.8,
        settle: float = 0.4,
        converge_at: int = 40,
        region_max: int = 1 << 30,
        verbose: bool = True,
        expect: tuple[float, float] | None = None,
        expect_tol: float = 120.0,
    ) -> PoseSensor:
        """Full differential scan against a running GameSession.

        Protocol: full snapshot, walk east, keep addresses that increased
        plausibly; alternate west/east walks refining; then verify the y value
        sits right after x by walking south; finally live-verify (no SIGSTOP)
        that the winner tracks a commanded walk.
        """
        return scan_mem(
            session.pid,
            partial(
                cls._find_on,
                session=session,
                max_passes=max_passes,
                hold=hold,
                settle=settle,
                converge_at=converge_at,
                region_max=region_max,
                verbose=verbose,
                expect=expect,
                expect_tol=expect_tol,
            ),
        )

    @classmethod
    def _find_on(
        cls,
        mem_fd: int,
        session: GameSession,
        max_passes: int = 14,
        hold: float = 0.8,
        settle: float = 0.4,
        converge_at: int = 40,
        region_max: int = 1 << 30,
        verbose: bool = True,
        expect: tuple[float, float] | None = None,
        expect_tol: float = 120.0,
    ) -> PoseSensor:
        """find() over an open ``/proc/<pid>/mem`` descriptor, which the result then owns."""
        t0 = time.monotonic()
        pid = session.pid
        scan = _PoseScan(mem_fd, session, hold, settle, print if verbose else _quiet)

        maps_text = Path(f"/proc/{pid}/maps").read_text()
        regions = parse_maps(maps_text, max_size=region_max)
        total = sum(r.size for r in regions)
        scan.log(f"[scan] {len(regions)} regions, {total / 1e6:.0f} MB to snapshot")

        cands = scan.alternate_x(scan.east(regions), max_passes, converge_at)
        scan.south(cands)
        scan.north(cands)
        # live verification pass B (strict, mirrors the acceptance criteria): several
        # commanded walks plus an idle-persistence check, all via plain reads.
        scan.strict_walk("d", axis=0, sign=+1)  # east: x up, y still
        scan.strict_idle()  # no input: both frozen
        scan.strict_walk("s", axis=1, sign=+1)  # south: y up, x still
        scan.strict_walk("a", axis=0, sign=-1)  # west: x down, y still

        ranked, survivors = scan.ranked()
        if not ranked:
            raise RuntimeError(
                "no candidate survived strict live verification; y-check finalists had "
                + _tally(cands)
            )
        subtile_rank, _, enc, addr = scan.order(ranked, expect, expect_tol)[0]
        mirrors = survivors[enc.name]
        subtile = subtile_rank == 0
        scan_time = time.monotonic() - t0
        scan.log(
            f"[scan] locked {enc.name} @ 0x{addr:x} "
            f"({'sub-tile' if subtile else 'TILE-QUANTIZED'}, {len(mirrors)} mirror(s), "
            f"{scan.passes} passes, {scan_time:.1f}s)"
        )
        return cls(
            pid=pid,
            addr=addr,
            encoding=enc,
            mem_fd=mem_fd,
            mirrors=mirrors,
            info={
                "passes": scan.passes,
                "scan_time": scan_time,
                "candidates": {n: len(c[0]) for n, c in cands.items()},
                "finalists": {n: len(a) for n, a in scan.finalists.items()},
                "survivors": {n: len(a) for n, a in survivors.items()},
                "subtile": subtile,
                "snapshot_bytes": total,
            },
        )


# --------------------------------------------------------------------------
# item-count sensor
# --------------------------------------------------------------------------


@dataclass
class CountSensor:
    """Fast reader of one mined-item count from live process memory.

    Locked via the same differential technique as PoseSensor, but driven by a
    caller-provided mine_burst() that gains 1..5 of ONE resource per call:
    burst rounds keep addresses that increased by the mined amount band, idle
    rounds keep only addresses that are exactly frozen while nothing happens —
    which kills tick counters, totals and other drifters.
    """

    pid: int
    addr: int
    encoding: Encoding
    mem_fd: int
    mirrors: list[int] = field(default_factory=list)
    info: dict = field(default_factory=dict)

    def read(self) -> int:
        """Current item count. Single pread, no SIGSTOP, sub-millisecond."""
        raw = os.pread(self.mem_fd, self.encoding.itemsize, self.addr)
        (v,) = struct.unpack("<" + self.encoding.fmt, raw)
        return int(v)

    def close(self) -> None:
        with contextlib.suppress(OSError):
            os.close(self.mem_fd)

    @classmethod
    def find(
        cls,
        session: GameSession,
        sensor: PoseSensor,
        mine_burst,
        rounds: int = 6,
        settle: float = 0.6,
        idle_time: float = 1.5,
        converge_at: int = 50,
        max_extra: int = 8,
        region_max: int = 1 << 30,
        verbose: bool = True,
        expect_range: tuple[int, int] = (2, 40),
    ) -> CountSensor:
        """Lock onto a memory address tracking how many of a mined item the
        player holds.

        `mine_burst()` must mine approximately 1-3 items of one resource (the
        caller guarantees the player is standing at a resource with cursor
        mining working). `sensor` is the already-locked PoseSensor; it is used
        to confirm the player does not wander during the scan. After `rounds`
        alternating idle/burst refinements, extra pairs run until at most
        `converge_at` candidates remain; the winner is the first candidate
        holding a plausible small total (< 10000), preferring int32 over int16.
        """
        return scan_mem(
            session.pid,
            partial(
                cls._find_on,
                session=session,
                sensor=sensor,
                mine_burst=mine_burst,
                rounds=rounds,
                settle=settle,
                idle_time=idle_time,
                converge_at=converge_at,
                max_extra=max_extra,
                region_max=region_max,
                verbose=verbose,
                expect_range=expect_range,
            ),
        )

    @classmethod
    def _find_on(
        cls,
        mem_fd: int,
        session: GameSession,
        sensor: PoseSensor,
        mine_burst,
        rounds: int = 6,
        settle: float = 0.6,
        idle_time: float = 1.5,
        converge_at: int = 50,
        max_extra: int = 8,
        region_max: int = 1 << 30,
        verbose: bool = True,
        expect_range: tuple[int, int] = (2, 40),
    ) -> CountSensor:
        """find() over an open ``/proc/<pid>/mem`` descriptor, which the result then owns."""
        t0 = time.monotonic()
        pid = session.pid
        scan = _CountScan(mem_fd, mine_burst, settle, idle_time, print if verbose else _quiet)
        pose_start = sensor.read()

        regions = parse_maps(Path(f"/proc/{pid}/maps").read_text(), max_size=region_max)
        total = sum(r.size for r in regions)
        scan.log(f"[count] {len(regions)} regions, {total / 1e6:.0f} MB to snapshot")

        scan.first_burst(pid, regions)
        scan.refine(rounds, converge_at, max_extra)
        ranked, survivors = scan.ranked(expect_range)
        if ranked[0][0] == 1:
            scan.log(f"[count] WARNING: no candidate value inside expected range {expect_range}")
        _, _, _, enc, addr, value = ranked[0]

        pose_end = sensor.read()
        drift = math.hypot(pose_end[0] - pose_start[0], pose_end[1] - pose_start[1])
        if drift > 1.0:
            scan.log(f"[count] WARNING: player drifted {drift:.2f} tiles during the scan")
        scan_time = time.monotonic() - t0
        scan.log(
            f"[count] locked {enc.name} @ 0x{addr:x} value={value} "
            f"({len(survivors[enc.name])} mirror(s), {scan.bursts} bursts + {scan.idles} idles, "
            f"{scan_time:.1f}s)"
        )
        return cls(
            pid=pid,
            addr=addr,
            encoding=enc,
            mem_fd=mem_fd,
            mirrors=survivors[enc.name],
            info={
                "bursts": scan.bursts,
                "idles": scan.idles,
                "scan_time": scan_time,
                "survivors": {n: len(a) for n, a in survivors.items()},
                "value_at_lock": value,
                "pose_drift": drift,
                "snapshot_bytes": total,
            },
        )


# --------------------------------------------------------------------------
# closed-loop motion helpers
# --------------------------------------------------------------------------


def calibrate_speed(
    session: GameSession, sensor: PoseSensor, duration: float = 1.0
) -> dict[str, float]:
    """Measured walk speed in tiles per real second, east and south."""
    out: dict[str, float] = {}
    for name, key, axis in (("east", "d", 0), ("south", "s", 1)):
        p0 = sensor.read()
        session.hold(key, duration)
        time.sleep(0.3)
        p1 = sensor.read()
        out[name] = (p1[axis] - p0[axis]) / duration
    return out


def _wanted_keys(dx: float, dy: float, deadband: float) -> set[str]:
    keys: set[str] = set()
    if dx > deadband:
        keys.add("d")
    elif dx < -deadband:
        keys.add("a")
    if dy > deadband:
        keys.add("s")
    elif dy < -deadband:
        keys.add("w")
    return keys


def walk_to(
    session: GameSession,
    sensor: PoseSensor,
    x: float,
    y: float,
    tol: float = 0.4,
    timeout: float = 120.0,
    poll: float = 0.05,
) -> tuple[float, float]:
    """Walk the player to map position (x, y) with closed-loop WASD control.

    8-direction movement: holds up to one key per axis, releasing each axis as
    it enters its deadband. Near the target it switches to short pulses to
    avoid overshooting on slow/laggy frames. Returns the final pose; raises
    TimeoutError if the target is not reached in time. Always releases keys.
    """
    held: set[str] = set()
    deadline = time.monotonic() + timeout
    try:
        while True:
            px, py = sensor.read()
            dx, dy = x - px, y - py
            dist = math.hypot(dx, dy)
            if dist <= tol:
                return px, py
            if time.monotonic() > deadline:
                raise TimeoutError(f"walk_to({x:.1f},{y:.1f}): still {dist:.2f} tiles away")
            if dist < 2.0:
                # pulse mode: tap toward the target, then coast and re-read
                for k in held:
                    session.key_up(k)
                held.clear()
                want = _wanted_keys(dx, dy, deadband=tol * 0.4)
                for k in want:
                    session.key_down(k)
                time.sleep(min(0.15, 0.03 + dist * 0.02))
                for k in want:
                    session.key_up(k)
                time.sleep(0.1)
                continue
            want = _wanted_keys(dx, dy, deadband=tol * 0.75)
            for k in held - want:
                session.key_up(k)
            for k in want - held:
                session.key_down(k)
            held = want
            time.sleep(poll)
    finally:
        for k in held:
            session.key_up(k)
