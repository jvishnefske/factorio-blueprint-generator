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
from contextlib import contextmanager
from dataclasses import dataclass, field
from pathlib import Path
from typing import TYPE_CHECKING

import numpy as np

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
        mem_fd = os.open(f"/proc/{session.pid}/mem", os.O_RDONLY)
        try:
            return cls._find_on(
                mem_fd,
                session=session,
                max_passes=max_passes,
                hold=hold,
                settle=settle,
                converge_at=converge_at,
                region_max=region_max,
                verbose=verbose,
                expect=expect,
                expect_tol=expect_tol,
            )
        except BaseException:
            os.close(mem_fd)  # the result owns the descriptor once this returns
            raise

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
        log = print if verbose else (lambda *a, **k: None)

        maps_text = Path(f"/proc/{pid}/maps").read_text()
        regions = parse_maps(maps_text, max_size=region_max)
        total = sum(r.size for r in regions)
        log(f"[scan] {len(regions)} regions, {total / 1e6:.0f} MB to snapshot")

        # pass 0: full snapshot A
        with stopped(pid):
            snap_a = snapshot_all(mem_fd, regions)

        # pass 1: walk east, snapshot B region-by-region, diff all encodings
        session.hold("d", hold)
        time.sleep(settle)
        with stopped(pid):
            cands = diff_against(mem_fd, snap_a, ENCODINGS, sign=+1, lo=DELTA_LO, hi=DELTA_HI)
        snap_a.clear()
        passes = 1
        log(
            "[scan] pass 1 (east): "
            + ", ".join(f"{e.name}={len(cands[e.name][0])}" for e in ENCODINGS)
        )

        # alternating refinement passes on x
        sign = -1  # next walk is west
        while passes < max_passes:
            alive = {n: c for n, c in cands.items() if len(c[0])}
            if not alive:
                raise RuntimeError("scan lost all candidates on every encoding")
            best = min(len(c[0]) for c in alive.values())
            if best and best <= converge_at and passes >= 3:
                break
            key = "d" if sign > 0 else "a"
            session.hold(key, hold)
            time.sleep(settle)
            with stopped(pid):
                new: dict[str, tuple[np.ndarray, np.ndarray]] = {}
                for enc in ENCODINGS:
                    addrs, vals = cands[enc.name]
                    if not len(addrs):
                        new[enc.name] = (addrs, vals)
                        continue
                    cur = read_values(mem_fd, addrs, enc)
                    keep = refine_mask(vals, cur, sign)
                    new[enc.name] = (addrs[keep], cur[keep])
            passes += 1
            if all(len(new[n][0]) == 0 for n in new):
                # every encoding went dark: the player was probably blocked.
                # Keep previous candidates and try the opposite direction.
                log(f"[scan] pass {passes} ({key}): blocked? keeping candidates")
                sign = -sign
                continue
            cands = new
            log(
                f"[scan] pass {passes} ({key}): "
                + ", ".join(f"{e.name}={len(cands[e.name][0])}" for e in ENCODINGS)
            )
            sign = -sign

        # y verification: walk south; y (at addr+itemsize) must increase while
        # x stays put.
        pre: dict[str, tuple[np.ndarray, np.ndarray]] = {}
        with stopped(pid):
            for enc in ENCODINGS:
                addrs, _ = cands[enc.name]
                if not len(addrs):
                    pre[enc.name] = (np.empty(0), np.empty(0))
                    continue
                pre[enc.name] = (
                    read_values(mem_fd, addrs, enc),
                    read_values(mem_fd, addrs + enc.itemsize, enc),
                )
        session.hold("s", hold)
        time.sleep(settle)
        with stopped(pid):
            for enc in ENCODINGS:
                addrs, _ = cands[enc.name]
                if not len(addrs):
                    continue
                x0, y0 = pre[enc.name]
                x1 = read_values(mem_fd, addrs, enc)
                y1 = read_values(mem_fd, addrs + enc.itemsize, enc)
                keep = refine_mask(y0, y1, +1) & stable_mask(x0, x1)
                cands[enc.name] = (addrs[keep], x1[keep])
        passes += 1
        log(
            f"[scan] pass {passes} (s, y-check): "
            + ", ".join(f"{e.name}={len(cands[e.name][0])}" for e in ENCODINGS)
        )

        # live verification without SIGSTOP, pass A: undo the south walk; y
        # (at addr+itemsize) must decrease on a commanded walk north.
        live_before: dict[str, tuple[np.ndarray, np.ndarray]] = {}
        for enc in ENCODINGS:
            addrs, _ = cands[enc.name]
            if len(addrs):
                live_before[enc.name] = (addrs, read_values(mem_fd, addrs + enc.itemsize, enc))
        session.hold("w", hold)
        time.sleep(settle)
        finalists: dict[str, np.ndarray] = {}
        for enc in ENCODINGS:
            if enc.name not in live_before:
                continue
            addrs, y_before = live_before[enc.name]
            y_after = read_values(mem_fd, addrs + enc.itemsize, enc)
            ok = refine_mask(y_before, y_after, -1)
            if np.any(ok):
                finalists[enc.name] = addrs[ok]
        passes += 1
        log(
            f"[scan] pass {passes} (w, live): "
            + ", ".join(f"{n}={len(a)}" for n, a in finalists.items())
        )
        if not finalists:
            raise RuntimeError(
                "no candidate survived live verification; encodings had "
                + ", ".join(f"{n}={len(c[0])}" for n, c in cands.items())
            )

        # live verification pass B (strict, mirrors the acceptance criteria):
        # several commanded walks plus an idle-persistence check, all via plain
        # reads. This kills frame-scratch mirrors that only transiently hold
        # position-shaped values: a true position mirror tracks EVERY commanded
        # walk on the right axis, keeps the other axis still, and is frozen
        # while no movement key is held.
        frac: dict[str, np.ndarray] = {
            n: np.zeros(len(a), dtype=bool) for n, a in finalists.items()
        }

        def bulk_pose(name: str) -> tuple[np.ndarray, np.ndarray]:
            enc_ = next(e for e in ENCODINGS if e.name == name)
            a = finalists[name]
            return read_values(mem_fd, a, enc_), read_values(mem_fd, a + enc_.itemsize, enc_)

        def note_frac(name: str, *arrays: np.ndarray) -> None:
            f = frac[name]
            for v in arrays:
                f |= np.isfinite(v) & (np.abs(v - np.round(v)) > 1.0 / 512.0)

        def live_round(key: str, axis: int, sign: int) -> None:
            nonlocal passes
            before = {n: bulk_pose(n) for n in finalists}
            session.key_down(key)
            time.sleep(hold / 2)
            mid = {n: bulk_pose(n) for n in finalists}
            time.sleep(hold / 2)
            session.key_up(key)
            time.sleep(settle)
            after = {n: bulk_pose(n) for n in finalists}
            passes += 1
            for name in list(finalists):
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
                note_frac(name, mm, m1, sm)
                finalists[name] = finalists[name][ok]
                frac[name] = frac[name][ok]
            log(
                f"[scan] pass {passes} ({key}, strict): "
                + ", ".join(f"{n}={len(a)}" for n, a in finalists.items())
            )

        def idle_round() -> None:
            nonlocal passes
            time.sleep(0.4)
            p0 = {n: bulk_pose(n) for n in finalists}
            time.sleep(0.6)
            p1 = {n: bulk_pose(n) for n in finalists}
            passes += 1
            for name in list(finalists):
                (x0, y0), (x1, y1) = p0[name], p1[name]
                ok = stable_mask(x0, x1, tol=0.01) & stable_mask(y0, y1, tol=0.01)
                finalists[name] = finalists[name][ok]
                frac[name] = frac[name][ok]
            log(
                f"[scan] pass {passes} (idle, strict): "
                + ", ".join(f"{n}={len(a)}" for n, a in finalists.items())
            )

        live_round("d", axis=0, sign=+1)  # east: x up, y still
        idle_round()  # no input: both frozen
        live_round("s", axis=1, sign=+1)  # south: y up, x still
        live_round("a", axis=0, sign=-1)  # west: x down, y still

        # rank survivors: sub-tile resolution first (some mirrors are
        # whole-tile quantized — e.g. chart/minimap centers — and would break
        # closed-loop control with tol < 1), then encoding preference order.
        ranked: list[tuple[int, int, Encoding, int]] = []
        survivors: dict[str, list[int]] = {}
        for pref, enc in enumerate(ENCODINGS):  # float64, float32, int32
            if enc.name not in finalists:
                continue
            addrs_ok = finalists[enc.name]
            survivors[enc.name] = [int(a) for a in addrs_ok]
            for a, subtile in zip(addrs_ok, frac[enc.name], strict=True):
                ranked.append((0 if subtile else 1, pref, enc, int(a)))
        if not ranked:
            raise RuntimeError(
                "no candidate survived strict live verification; y-check finalists had "
                + ", ".join(f"{n}={len(c[0])}" for n, c in cands.items())
            )
        # absolute cross-check: a mirror can track every commanded walk and
        # still live in another coordinate frame (chart/render space). When the
        # caller knows roughly where the player IS (oracle spawn + walks),
        # candidates far from it are deprioritized hard.
        if expect is not None:
            ex, ey = expect
            scored = []
            for subtile_rank, pref, enc_, a in ranked:
                x = float(read_values(mem_fd, np.array([a]), enc_)[0])
                y = float(read_values(mem_fd, np.array([a]) + enc_.itemsize, enc_)[0])
                near = 0 if (abs(x - ex) <= expect_tol and abs(y - ey) <= expect_tol) else 1
                scored.append((near, subtile_rank, pref, enc_, a))
            scored.sort(key=lambda t: (t[0], t[1], t[2], t[4]))
            if scored[0][0] == 1:
                log("[scan] WARNING: no candidate near expected position; values may be offset")
            ranked = [(st, pf, e_, a_) for _, st, pf, e_, a_ in scored]

        if expect is None:
            ranked.sort(key=lambda t: (t[0], t[1], t[3]))
        _, _, enc_won, addr_won = ranked[0]
        chosen = (enc_won, addr_won)
        mirrors = survivors[enc_won.name]

        enc, addr = chosen
        subtile = ranked[0][0] == 0
        scan_time = time.monotonic() - t0
        log(
            f"[scan] locked {enc.name} @ 0x{addr:x} "
            f"({'sub-tile' if subtile else 'TILE-QUANTIZED'}, {len(mirrors)} mirror(s), "
            f"{passes} passes, {scan_time:.1f}s)"
        )
        return cls(
            pid=pid,
            addr=addr,
            encoding=enc,
            mem_fd=mem_fd,
            mirrors=mirrors,
            info={
                "passes": passes,
                "scan_time": scan_time,
                "candidates": {n: len(c[0]) for n, c in cands.items()},
                "finalists": {n: len(a) for n, a in finalists.items()},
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
        mem_fd = os.open(f"/proc/{session.pid}/mem", os.O_RDONLY)
        try:
            return cls._find_on(
                mem_fd,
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
            )
        except BaseException:
            os.close(mem_fd)  # the result owns the descriptor once this returns
            raise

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
        log = print if verbose else (lambda *a, **k: None)
        pose_start = sensor.read()

        regions = parse_maps(Path(f"/proc/{pid}/maps").read_text(), max_size=region_max)
        total = sum(r.size for r in regions)
        log(f"[count] {len(regions)} regions, {total / 1e6:.0f} MB to snapshot")

        with stopped(pid):
            snap_a = snapshot_all(mem_fd, regions)
        mine_burst()
        time.sleep(settle)
        with stopped(pid):
            cands = diff_against(
                mem_fd,
                snap_a,
                COUNT_ENCODINGS,
                sign=+1,
                lo=COUNT_LO,
                hi=COUNT_HI,
                max_coord=MAX_COUNT,
                min_val=0.0,
            )
        snap_a.clear()
        bursts, idles = 1, 0
        log(
            "[count] burst 1: "
            + ", ".join(f"{e.name}={len(cands[e.name][0])}" for e in COUNT_ENCODINGS)
        )

        def counts() -> int:
            return sum(len(c[0]) for c in cands.values())

        def idle_round() -> None:
            nonlocal idles
            time.sleep(idle_time)
            for enc in COUNT_ENCODINGS:
                addrs, vals = cands[enc.name]
                if not len(addrs):
                    continue
                cur = read_values(mem_fd, addrs, enc)
                keep = stable_mask(vals, cur, tol=0.0)
                cands[enc.name] = (addrs[keep], cur[keep])
            idles += 1
            log(
                f"[count] idle {idles}: "
                + ", ".join(f"{e.name}={len(cands[e.name][0])}" for e in COUNT_ENCODINGS)
            )

        def burst_round() -> None:
            nonlocal bursts
            prev = {n: c for n, c in cands.items()}
            mine_burst()
            time.sleep(settle)
            new: dict[str, tuple[np.ndarray, np.ndarray]] = {}
            for enc in COUNT_ENCODINGS:
                addrs, vals = prev[enc.name]
                if not len(addrs):
                    new[enc.name] = (addrs, vals)
                    continue
                cur = read_values(mem_fd, addrs, enc)
                keep = refine_mask(
                    vals, cur, +1, lo=COUNT_LO, hi=COUNT_HI, max_coord=MAX_COUNT, min_val=0.0
                )
                new[enc.name] = (addrs[keep], cur[keep])
            bursts += 1
            if all(len(v[0]) == 0 for v in new.values()) and counts() > 0:
                # a whole burst produced nothing (blocked cursor? autosave
                # freeze?) — keep the previous candidates and let the caller's
                # rounds budget retry.
                log(f"[count] burst {bursts}: no survivors, keeping candidates (retry)")
                return
            cands.update(new)
            log(
                f"[count] burst {bursts}: "
                + ", ".join(f"{e.name}={len(cands[e.name][0])}" for e in COUNT_ENCODINGS)
            )

        for i in range(rounds):
            if counts() == 0:
                break
            if counts() <= 3 and idles >= 2 and bursts >= 3:
                break  # already converged
            if i % 2 == 0:
                idle_round()
            else:
                burst_round()
        extra = 0
        while counts() > converge_at and extra < max_extra:
            idle_round()
            burst_round()
            extra += 2
        if counts() == 0:
            raise RuntimeError("count scan lost all candidates on every encoding")

        # choose: value inside the caller's expected stack range first (this
        # rejects monotonic production-statistics counters that pass every
        # rise/freeze filter but hold lifetime totals), then plausible small
        # totals, int32 over int16, low address
        ranked: list[tuple[int, int, int, Encoding, int, int]] = []
        survivors: dict[str, list[int]] = {}
        lo, hi = expect_range
        for pref, enc in enumerate(COUNT_ENCODINGS):
            addrs, vals = cands[enc.name]
            survivors[enc.name] = [int(a) for a in addrs]
            for a, v in zip(addrs, vals, strict=True):
                in_range = 0 if lo <= v <= hi else 1
                plausible = 0 if 0 < v < 10000 else 1
                ranked.append((in_range, plausible, pref, enc, int(a), int(v)))
        ranked.sort(key=lambda t: (t[0], t[1], t[2], t[4]))
        if ranked[0][0] == 1:
            log(f"[count] WARNING: no candidate value inside expected range {expect_range}")
        ranked = [(p_, pf, e_, a_, v_) for _, p_, pf, e_, a_, v_ in ranked]
        _, _, enc, addr, value = ranked[0]

        pose_end = sensor.read()
        drift = math.hypot(pose_end[0] - pose_start[0], pose_end[1] - pose_start[1])
        if drift > 1.0:
            log(f"[count] WARNING: player drifted {drift:.2f} tiles during the scan")
        scan_time = time.monotonic() - t0
        log(
            f"[count] locked {enc.name} @ 0x{addr:x} value={value} "
            f"({len(survivors[enc.name])} mirror(s), {bursts} bursts + {idles} idles, "
            f"{scan_time:.1f}s)"
        )
        return cls(
            pid=pid,
            addr=addr,
            encoding=enc,
            mem_fd=mem_fd,
            mirrors=survivors[enc.name],
            info={
                "bursts": bursts,
                "idles": idles,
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
