"""Locate and read the game's tick counter in a live Factorio process.

The character's motion is a pure function of game TICKS (fixed-step 60 Hz
simulation), not wall time, so tick-accurate control needs the game's own tick
counter. There is no static symbol for it (the ELF's 191k .symtab was checked:
every "tick" hit is RTTI/SDL/OpenSSL noise — see live/elfsym_notes.md); the
counter lives in heap game-state objects, so we find it cheat-engine style with
a differential scan over /proc/<pid>/mem (read-only; our own child process):

  1. snapshot anonymous writable memory, wait a measured wall interval, and
     keep int32 cells whose increase matches a plausible tick rate;
  2. refine over more timed intervals (delta must track elapsed time);
  3. the discriminator no frame/render counter survives: ESC opens the menu,
     which PAUSES the simulation in singleplayer while rendering continues —
     tick mirrors freeze exactly, frame counters keep advancing;
  4. unpause and require advancement again.

The winner cluster is cross-checked for unit increments (no jumps > 1 between
sub-tick-spaced reads). read() is a single pread (~1 µs); wait(target) spins
on it with a sleep prelude so busy-wait stays under a tick period.
"""

from __future__ import annotations

import contextlib
import json
import os
import struct
import sys
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import TYPE_CHECKING

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from live.memscan import (  # noqa: E402
    Encoding,
    diff_against,
    parse_maps,
    read_values,
    snapshot_all,
    stopped,
)

if TYPE_CHECKING:  # pragma: no cover - typing only
    from live.driver import GameSession

# Raw int32 counter interpretation (scale 1.0: value == ticks).
TICK_ENC = Encoding("int32", "i", "<i4", 4, 1.0)
# Plausible tick rate band for a *running* sensor (UPS can sag under llvmpipe).
RATE_LO_HZ = 15.0
RATE_HI_HZ = 90.0
MAX_TICK = 2**31 - 1

# The band the SCAN accepts is much wider, on purpose. On a shared host the
# simulation runs in bursts (nothing for a few hundred ms, then a catch-up),
# and a scan that demanded 15-90 ticks/s over each 0.25 s window threw the
# real mirrors away: five scans in a row kept 3-14 candidates out of ~1500,
# none of them the tick (live, load average 14-25 from other jobs). Rate was
# never what identifies the tick anyway. What does: it freezes exactly when
# the menu pauses the simulation, runs again afterwards, and ~140 cells agree
# on its value. So the scan only asks "did it move, and not absurdly fast".
SCAN_LO_HZ = 1.0
SCAN_HI_HZ = 400.0
SCAN_WINDOW_S = 1.0  # long enough to span a burst
MIN_CLUSTER = 3  # agreeing cells before a value is believed to be the tick


def advanced_mask(prev, cur, elapsed: float, lo_hz: float = SCAN_LO_HZ, hi_hz: float = SCAN_HI_HZ):
    """Candidates whose value rose by a plausible number of ticks in `elapsed`."""
    delta = cur - prev
    return np.isfinite(cur) & (delta >= max(1.0, elapsed * lo_hz)) & (delta <= elapsed * hi_hz)


def pause_mask(v_pause0, v_pause1, v_run):
    """Frozen across the pause, and counting again after it.

    Frame and render counters keep moving while the menu is up; anything that
    stays frozen after the menu closes was not the simulation's clock either.
    """
    return np.isfinite(v_pause0) & (v_pause0 == v_pause1) & (v_run - v_pause1 >= 1.0)


def tick_cluster(addrs, values, min_size: int = MIN_CLUSTER):
    """(addresses, value) of the largest group of cells holding the same value.

    Real tick mirrors all hold the same number at one instant. Returns
    (empty array, None) when no group reaches `min_size`.
    """
    finite = np.isfinite(values)
    if not finite.any():
        return addrs[:0], None
    uniq, counts = np.unique(values[finite], return_counts=True)
    best = int(np.argmax(counts))
    if counts[best] < min_size:
        return addrs[:0], None
    return addrs[values == uniq[best]], uniq[best]


@dataclass
class TickSensor:
    """Sub-microsecond reader of the game tick counter."""

    pid: int
    addr: int
    mem_fd: int
    mirrors: list[int] = field(default_factory=list)
    ups: float = 60.0  # last measured ticks/second
    info: dict = field(default_factory=dict)

    def read(self) -> int:
        return self.read_at(self.addr)

    def read_at(self, addr: int) -> int:
        raw = os.pread(self.mem_fd, 4, addr)
        (v,) = struct.unpack("<I", raw)
        return v

    #: Wall seconds without a new tick before wait() asks the other mirrors.
    STALL_CHECK_S = 0.03
    #: How many of the known mirrors that check reads.
    STALL_MIRRORS = 24

    def _live_mirror(self, now: int) -> int | None:
        """A mirror that is counting while the one we read is not, if any.

        A paused game (menu, autosave) freezes every mirror alike; a freed
        cell freezes alone. Two or more mirrors agreeing on a tick ahead of
        ours mean ours died: return the one to read instead.
        """
        ahead: list[tuple[int, int]] = []
        for addr in self.mirrors[: self.STALL_MIRRORS]:
            if addr == self.addr:
                continue
            try:
                v = self.read_at(addr)
            except (OSError, OverflowError, struct.error, ValueError):
                continue
            if now < v <= now + 10_000_000:
                ahead.append((v, addr))
        if len(ahead) < 2:
            return None
        ahead.sort()
        median = ahead[len(ahead) // 2][0]
        agree = [(v, a) for v, a in ahead if abs(v - median) <= 64]
        return agree[len(agree) // 2][1] if len(agree) >= 2 else None

    def measure_ups(self, sample_s: float = 0.5) -> float:
        """Measured tick rate over a wall interval; updates self.ups."""
        t0, k0 = time.monotonic(), self.read()
        time.sleep(sample_s)
        t1, k1 = time.monotonic(), self.read()
        if k1 > k0 and t1 > t0:
            self.ups = (k1 - k0) / (t1 - t0)
        return self.ups

    def wait(self, target: int, timeout: float = 30.0) -> int:
        """Return as soon as tick >= target: sleep most of the way, then spin."""
        deadline = time.monotonic() + timeout
        period = 1.0 / max(self.ups, 1.0)
        last, moved = None, time.monotonic()
        while True:
            now = self.read()
            if now >= target:
                return now
            wall = time.monotonic()
            if now != last:
                last, moved = now, wall
            elif wall - moved > self.STALL_CHECK_S:
                # Live m5-0224 (run-20261214-043846): the cell we read froze
                # while the game ran on at x10. The mover held its key for the
                # whole 30 s timeout and the character ended 34 tiles off in
                # a forest. Ask the other mirrors instead of waiting it out.
                alive = self._live_mirror(now)
                if alive is not None:
                    self.info.setdefault("switches", []).append((self.addr, alive, now))
                    self.addr = alive
                    continue
                moved = wall  # all frozen alike: a paused game; check again later
            if wall > deadline:
                raise TimeoutError(f"tick {target} not reached (now {now})")
            remaining = (target - now) * period
            if remaining > 2.5 * period:
                time.sleep(min(remaining - 2 * period, self.STALL_CHECK_S))
            # else: pure spin — read() is ~1 µs, so this burns < 2 tick periods

    def close(self) -> None:
        with contextlib.suppress(OSError):
            os.close(self.mem_fd)

    # -- persistence -------------------------------------------------------

    def save_lock(self, path: Path) -> None:
        Path(path).write_text(
            json.dumps({"addr": self.addr, "mirrors": self.mirrors, "ups": self.ups})
        )

    @classmethod
    def try_relock(
        cls, path: Path, pid: int, verify_s: float = 0.35, verbose: bool = True
    ) -> TickSensor | None:
        """Re-attach to persisted addresses if one still behaves like a tick
        counter (advances at a plausible rate with unit increments). Costs
        ~verify_s. Addresses survive within one game process (e.g. after a
        save reload) but not across processes under ASLR — then returns None
        and the caller falls back to find()."""
        path = Path(path)
        if not path.exists():
            return None
        meta = json.loads(path.read_text())
        try:
            mem_fd = os.open(f"/proc/{pid}/mem", os.O_RDONLY)
        except OSError:
            return None
        for addr in [meta["addr"], *meta.get("mirrors", [])]:
            sensor = cls(pid=pid, addr=addr, mem_fd=mem_fd, mirrors=meta.get("mirrors", []))
            try:
                k0 = sensor.read()
            except OSError:
                continue
            time.sleep(verify_s)
            k1 = sensor.read()
            rate = (k1 - k0) / verify_s
            if 0 <= k0 <= MAX_TICK and RATE_LO_HZ <= rate <= RATE_HI_HZ:
                sensor.ups = rate
                if verbose:
                    print(f"[tick] relocked @ 0x{addr:x} rate={rate:.1f}/s")
                return sensor
        os.close(mem_fd)
        return None

    # -- the scan ----------------------------------------------------------

    @classmethod
    def find(
        cls,
        session: GameSession,
        refine_passes: int = 3,
        region_max: int = 1 << 30,
        verbose: bool = True,
        pause=None,
        unpause=None,
        speed: float = 1.0,
    ) -> TickSensor:
        """Differential scan for the tick counter (see module docstring).

        `pause`/`unpause` default to pressing Escape via the session (opens /
        closes the menu, which pauses a singleplayer game). The world view
        must be showing when called. `speed` is the game speed (fast mode,
        live/fastmode.py): the scan accepts up to that many times the rate.
        """
        mem_fd = os.open(f"/proc/{session.pid}/mem", os.O_RDONLY)
        try:
            return cls._find_on(
                mem_fd,
                session=session,
                refine_passes=refine_passes,
                region_max=region_max,
                verbose=verbose,
                pause=pause,
                unpause=unpause,
                speed=speed,
            )
        except BaseException:
            os.close(mem_fd)  # the result owns the descriptor once this returns
            raise

    @classmethod
    def _find_on(
        cls,
        mem_fd: int,
        session: GameSession,
        refine_passes: int = 3,
        region_max: int = 1 << 30,
        verbose: bool = True,
        pause=None,
        unpause=None,
        speed: float = 1.0,
    ) -> TickSensor:
        """find() over an open ``/proc/<pid>/mem`` descriptor, which the result then owns."""
        hi_hz = SCAN_HI_HZ * max(1.0, float(speed))
        t0 = time.monotonic()
        log = print if verbose else (lambda *a, **k: None)
        pid = session.pid
        pause = pause or (lambda: session.key("Escape"))
        unpause = unpause or (lambda: session.key("Escape"))

        regions = parse_maps(Path(f"/proc/{pid}/maps").read_text(), max_size=region_max)
        log(f"[tick] {len(regions)} regions, {sum(r.size for r in regions) / 1e6:.0f} MB")

        with stopped(pid):
            snap_a = snapshot_all(mem_fd, regions)
        wall0 = time.monotonic()
        time.sleep(SCAN_WINDOW_S)
        elapsed = time.monotonic() - wall0
        with stopped(pid):
            cands = diff_against(
                mem_fd,
                snap_a,
                (TICK_ENC,),
                sign=+1,
                lo=max(1.0, elapsed * SCAN_LO_HZ),
                hi=elapsed * hi_hz,
                max_coord=MAX_TICK,
                min_val=0.0,
            )
        snap_a.clear()
        addrs, vals = cands[TICK_ENC.name]
        log(f"[tick] pass 1: {len(addrs)} candidates after {elapsed:.2f}s")

        # refinement: it must keep counting (see SCAN_LO_HZ for why not "at 60/s")
        for i in range(refine_passes):
            if len(addrs) == 0:
                raise RuntimeError("tick scan lost all candidates")
            wall0 = time.monotonic()
            time.sleep(SCAN_WINDOW_S)
            elapsed = time.monotonic() - wall0
            cur = read_values(mem_fd, addrs, TICK_ENC)
            keep = advanced_mask(vals, cur, elapsed, hi_hz=hi_hz)
            addrs, vals = addrs[keep], cur[keep]
            log(f"[tick] refine {i + 1}: {len(addrs)} candidates")
        if len(addrs) == 0:
            raise RuntimeError("tick scan lost all candidates")

        # pause discriminator: simulation freezes, rendering does not
        pause()
        time.sleep(1.2)  # menu opening animation / input latency / a slow frame
        v_pause0 = read_values(mem_fd, addrs, TICK_ENC)
        time.sleep(0.8)
        v_pause1 = read_values(mem_fd, addrs, TICK_ENC)
        unpause()
        time.sleep(SCAN_WINDOW_S)
        v_run = read_values(mem_fd, addrs, TICK_ENC)
        advancing = pause_mask(v_pause0, v_pause1, v_run)
        n_frame_counters = int(len(addrs) - (np.isfinite(v_pause0) & (v_pause0 == v_pause1)).sum())
        addrs, vals = addrs[advancing], v_run[advancing]
        log(
            f"[tick] pause check: {len(addrs)} frozen-then-advancing "
            f"({n_frame_counters} kept moving while paused)"
        )
        if len(addrs) == 0:
            raise RuntimeError("no candidate froze on pause and resumed after")

        # true tick mirrors all hold the SAME value at one instant: take the
        # largest equal-value cluster from one consistent (stopped) read
        with stopped(pid):
            final_vals = read_values(mem_fd, addrs, TICK_ENC)
        cluster, best_val = tick_cluster(addrs, final_vals)
        if best_val is None:
            raise RuntimeError("no group of cells agrees on a tick value")
        log(f"[tick] value cluster: {len(cluster)} mirrors at tick={int(best_val)}")

        sensor = cls(
            pid=pid,
            addr=int(cluster[0]),
            mem_fd=mem_fd,
            mirrors=[int(a) for a in cluster],
            info={"scan_time": time.monotonic() - t0, "n_cluster": len(cluster)},
        )

        # unit-increment check: with reads spaced well under a tick period,
        # the counter must never jump by more than 1 between adjacent reads
        prev = sensor.read()
        jumps = 0
        for _ in range(400):
            time.sleep(0.002)
            now = sensor.read()
            if now - prev > 1:
                jumps += 1
            prev = now
        sensor.info["multi_tick_jumps"] = jumps
        sensor.measure_ups(0.5)
        log(
            f"[tick] locked @ 0x{sensor.addr:x} ({len(cluster)} mirrors, "
            f"{sensor.info['scan_time']:.1f}s, ups={sensor.ups:.1f}, "
            f"jumps>1 in 400 reads: {jumps})"
        )
        return sensor
