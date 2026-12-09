"""Pure-logic analysis of high-rate (tick, pose) traces of a live Factorio process.

A separate tracer polls /proc/<pid>/mem at >=5 kHz and records a sample whenever
any of (tick, x, y) changed, plus key press/release events from the input layer.
This module turns those raw traces into per-tick series and motion/latency
reports. Ticks may be missing under sampling jitter (the game ticks 60/s with
multiple variable writes per tick), so per-tick displacement is recovered by
dividing observed displacement by the tick gap. numpy + stdlib only; no process
access here.
"""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

# A per-tick step larger than this (in tiles) counts as motion.
MOVE_EPS = 1e-6


# --------------------------------------------------------------------------
# trace container and persistence
# --------------------------------------------------------------------------


@dataclass
class Trace:
    """Raw change-triggered samples: (t_ns, tick, x, y) plus key events."""

    t_ns: np.ndarray  # int64, monotonic nanoseconds
    tick: np.ndarray  # int64, game tick counter (non-decreasing)
    x: np.ndarray  # float64, tiles
    y: np.ndarray  # float64, tiles
    key_events: list[tuple[int, str, bool]] = field(default_factory=list)

    @classmethod
    def from_rows(
        cls,
        rows: list[tuple],
        key_events: list[tuple[int, str, bool]] | None = None,
    ) -> Trace:
        """Build from (t_ns, tick, x, y) tuples (column-wise, exact int64)."""
        return cls(
            t_ns=np.array([r[0] for r in rows], dtype=np.int64),
            tick=np.array([r[1] for r in rows], dtype=np.int64),
            x=np.array([r[2] for r in rows], dtype=np.float64),
            y=np.array([r[3] for r in rows], dtype=np.float64),
            key_events=list(key_events) if key_events else [],
        )

    def __len__(self) -> int:
        return len(self.t_ns)


def save_npz(trace: Trace, path: str | Path) -> None:
    """Compressed binary persistence; key names go through a vocab array
    (no object arrays, so loading never needs allow_pickle)."""
    keys = [k for _, k, _ in trace.key_events]
    vocab = sorted(set(keys))
    index = {k: i for i, k in enumerate(vocab)}
    width = max((len(k) for k in vocab), default=1) or 1
    with open(path, "wb") as fh:
        np.savez_compressed(
            fh,
            t_ns=trace.t_ns.astype(np.int64),
            tick=trace.tick.astype(np.int64),
            x=trace.x.astype(np.float64),
            y=trace.y.astype(np.float64),
            key_t_ns=np.array([t for t, _, _ in trace.key_events], dtype=np.int64),
            key_idx=np.array([index[k] for k in keys], dtype=np.int64),
            key_down=np.array([d for _, _, d in trace.key_events], dtype=np.bool_),
            key_vocab=np.array(vocab, dtype=f"U{width}"),
        )


def load_npz(path: str | Path) -> Trace:
    with np.load(path) as d:
        vocab = d["key_vocab"]
        events = [
            (int(t), str(vocab[i]), bool(down))
            for t, i, down in zip(d["key_t_ns"], d["key_idx"], d["key_down"], strict=True)
        ]
        return Trace(
            t_ns=d["t_ns"].astype(np.int64),
            tick=d["tick"].astype(np.int64),
            x=d["x"].astype(np.float64),
            y=d["y"].astype(np.float64),
            key_events=events,
        )


def save_jsonl(trace: Trace, path: str | Path) -> None:
    """One JSON object per line: samples {"t","tick","x","y"}, then key
    events {"t","key","down"}."""
    with open(path, "w", encoding="utf-8") as fh:
        for t, tick, x, y in zip(trace.t_ns, trace.tick, trace.x, trace.y, strict=True):
            fh.write(json.dumps({"t": int(t), "tick": int(tick), "x": float(x), "y": float(y)}))
            fh.write("\n")
        for t, key, down in trace.key_events:
            fh.write(json.dumps({"t": int(t), "key": key, "down": bool(down)}))
            fh.write("\n")


def load_jsonl(path: str | Path) -> Trace:
    rows: list[tuple] = []
    events: list[tuple[int, str, bool]] = []
    with open(path, encoding="utf-8") as fh:
        for raw in fh:
            line = raw.strip()
            if not line:
                continue
            obj = json.loads(line)
            if "key" in obj:
                events.append((int(obj["t"]), str(obj["key"]), bool(obj["down"])))
            else:
                rows.append((obj["t"], obj["tick"], obj["x"], obj["y"]))
    return Trace.from_rows(rows, key_events=events)


# --------------------------------------------------------------------------
# per-tick collapse
# --------------------------------------------------------------------------


@dataclass
class TickSeries:
    """One row per observed game tick (last sample of each tick wins).

    dx/dy/step are per-tick rates: raw displacement divided by the tick gap to
    the previous observed tick, so skipped ticks do not inflate the step. The
    first element of each derived array is NaN (no previous tick).
    """

    tick: np.ndarray  # int64, strictly increasing
    t_ns: np.ndarray  # int64, time the tick was first observed
    x: np.ndarray  # float64, tiles (last sample of the tick)
    y: np.ndarray  # float64, tiles
    dx: np.ndarray  # float64, tiles per tick
    dy: np.ndarray  # float64, tiles per tick
    step: np.ndarray  # float64, Euclidean tiles per tick
    moving: np.ndarray  # bool, step > MOVE_EPS

    def __len__(self) -> int:
        return len(self.tick)


def per_tick(trace: Trace) -> TickSeries:
    """Collapse change-triggered samples to one row per observed tick."""
    n = len(trace)
    if n == 0:
        empty_i = np.empty(0, np.int64)
        empty_f = np.empty(0, np.float64)
        return TickSeries(
            tick=empty_i,
            t_ns=empty_i.copy(),
            x=empty_f,
            y=empty_f.copy(),
            dx=empty_f.copy(),
            dy=empty_f.copy(),
            step=empty_f.copy(),
            moving=np.empty(0, np.bool_),
        )
    ticks, first = np.unique(trace.tick, return_index=True)
    last = np.append(first[1:], n) - 1
    x = trace.x[last]
    y = trace.y[last]
    m = len(ticks)
    dx = np.full(m, np.nan)
    dy = np.full(m, np.nan)
    step = np.full(m, np.nan)
    if m > 1:
        gap = np.diff(ticks).astype(np.float64)
        dx[1:] = np.diff(x) / gap
        dy[1:] = np.diff(y) / gap
        step[1:] = np.hypot(np.diff(x), np.diff(y)) / gap
    moving = np.nan_to_num(step, nan=0.0) > MOVE_EPS
    return TickSeries(
        tick=ticks,
        t_ns=trace.t_ns[first],
        x=x,
        y=y,
        dx=dx,
        dy=dy,
        step=step,
        moving=moving,
    )


# --------------------------------------------------------------------------
# motion and latency analysis
# --------------------------------------------------------------------------


def motion_bounds(ts: TickSeries) -> tuple[int, int] | None:
    """First and last tick with moving=True, or None if never moving."""
    idx = np.flatnonzero(ts.moving)
    if idx.size == 0:
        return None
    return int(ts.tick[idx[0]]), int(ts.tick[idx[-1]])


def _tick_at(ts: TickSeries, t_ns: int) -> int | None:
    """Game tick current at wall time t_ns: the last tick observed <= t_ns."""
    i = int(np.searchsorted(ts.t_ns, t_ns, side="right")) - 1
    if i < 0:
        return None
    return int(ts.tick[i])


def latency_ticks(
    ts: TickSeries,
    key_t_ns: int,
    down: bool,
    window_ticks: int = 120,
) -> int | None:
    """Ticks between the game tick current at key_t_ns and the first later
    tick where motion starts (down=True) or stops (down=False).

    None if the key fired before the first observed tick or no transition
    happens within window_ticks.
    """
    i = int(np.searchsorted(ts.t_ns, key_t_ns, side="right")) - 1
    if i < 0:
        return None
    t0 = int(ts.tick[i])
    want = ts.moving if down else ~ts.moving
    for j in range(i + 1, len(ts)):
        if int(ts.tick[j]) - t0 > window_ticks:
            return None
        if want[j]:
            return int(ts.tick[j]) - t0
    return None


@dataclass
class HoldReport:
    """Commanded vs achieved motion for one key hold."""

    commanded_ticks: int | None  # ticks elapsed between down/up game ticks
    achieved_ticks: int  # moving ticks between motion start and end
    displacement: tuple[float, float]  # total (dx, dy) over the moving span
    mean_step: float  # mean per-tick step while moving (tiles)
    press_latency: int | None  # ticks from key-down to motion start
    release_latency: int | None  # ticks from key-up to motion stop


def hold_report(trace: Trace, key_down_ns: int, key_up_ns: int) -> HoldReport:
    """Analyze one hold: ticks commanded by the key hold vs motion achieved."""
    ts = per_tick(trace)
    tick_down = _tick_at(ts, key_down_ns)
    tick_up = _tick_at(ts, key_up_ns)
    commanded = None if tick_down is None or tick_up is None else tick_up - tick_down
    idx = np.flatnonzero(ts.moving)
    if idx.size:
        m0, m1 = int(idx[0]), int(idx[-1])
        gaps = np.diff(ts.tick)
        achieved = int(gaps[ts.moving[1:]].sum())
        displacement = (float(ts.x[m1] - ts.x[m0 - 1]), float(ts.y[m1] - ts.y[m0 - 1]))
        mean_step = float(np.mean(ts.step[ts.moving]))
    else:
        achieved = 0
        displacement = (0.0, 0.0)
        mean_step = float("nan")
    return HoldReport(
        commanded_ticks=commanded,
        achieved_ticks=achieved,
        displacement=displacement,
        mean_step=mean_step,
        press_latency=latency_ticks(ts, key_down_ns, down=True),
        release_latency=latency_ticks(ts, key_up_ns, down=False),
    )


# --------------------------------------------------------------------------
# rates and report statistics
# --------------------------------------------------------------------------


def tick_rate_hz(ts: TickSeries) -> float:
    """Measured tick rate from a linear fit of tick vs time. NaN if degenerate."""
    if len(ts) < 2 or ts.t_ns[0] == ts.t_ns[-1]:
        return float("nan")
    t_s = (ts.t_ns - ts.t_ns[0]).astype(np.float64) * 1e-9
    slope = np.polyfit(t_s, ts.tick.astype(np.float64), 1)[0]
    return float(slope)


def speed_tiles_per_s(ts: TickSeries) -> float:
    """Median per-tick step over moving ticks times the measured tick rate."""
    if not np.any(ts.moving):
        return float("nan")
    return float(np.median(ts.step[ts.moving]) * tick_rate_hz(ts))


def jitter_stats(values: np.ndarray | list) -> dict:
    """n/mean/std/p50/p95/max of a sample; empty input gives n=0 and NaNs."""
    v = np.asarray(values, dtype=np.float64)
    if v.size == 0:
        nan = float("nan")
        return {"n": 0, "mean": nan, "std": nan, "p50": nan, "p95": nan, "max": nan}
    return {
        "n": int(v.size),
        "mean": float(np.mean(v)),
        "std": float(np.std(v)),
        "p50": float(np.percentile(v, 50)),
        "p95": float(np.percentile(v, 95)),
        "max": float(np.max(v)),
    }


def histogram(values: np.ndarray | list, bin_width: float) -> dict[float, int]:
    """Binned counts keyed by bin lower edge, for plain-text report printing."""
    v = np.asarray(values, dtype=np.float64)
    if v.size == 0:
        return {}
    edges = np.floor(v / bin_width) * bin_width
    uniq, counts = np.unique(edges, return_counts=True)
    return {float(b): int(c) for b, c in zip(uniq, counts, strict=True)}
