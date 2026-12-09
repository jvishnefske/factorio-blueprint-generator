"""Unit tests for live/traceana.py pure trace-analysis logic (no game needed)."""

import math
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from live.traceana import (  # noqa: E402
    Trace,
    histogram,
    hold_report,
    jitter_stats,
    latency_ticks,
    load_jsonl,
    load_npz,
    motion_bounds,
    per_tick,
    save_jsonl,
    save_npz,
    speed_tiles_per_s,
    tick_rate_hz,
)

T0 = 1_000_000_000
DT = 16_666_667  # one 60 Hz tick in nanoseconds


def walk_rows(
    n_ticks: int = 300,
    start: int = 100,
    stop: int = 160,
    speed: float = 0.15,
) -> list[tuple]:
    """Perfect 60 Hz ticking; x advances `speed` per tick on ticks start+1..stop."""
    rows = []
    for tick in range(n_ticks):
        x = speed * (min(max(tick, start), stop) - start)
        rows.append((T0 + tick * DT, tick, x, 0.0))
    return rows


def t_of(tick: int) -> int:
    return T0 + tick * DT


# --------------------------------------------------------------------------
# per-tick collapse
# --------------------------------------------------------------------------


def test_per_tick_last_sample_wins_and_first_time() -> None:
    rows = [
        (T0, 10, 0.0, 0.0),
        (T0 + 1_000, 10, 0.5, 0.1),  # same tick, later write: wins for pose
        (T0 + 2_000, 11, 0.6, 0.1),
    ]
    ts = per_tick(Trace.from_rows(rows))
    assert list(ts.tick) == [10, 11]
    assert ts.t_ns[0] == T0  # first observation time of tick 10
    assert ts.x[0] == 0.5 and ts.y[0] == 0.1
    assert np.isnan(ts.step[0]) and not ts.moving[0]
    assert math.isclose(ts.step[1], math.hypot(0.1, 0.0))
    assert bool(ts.moving[1])
    assert np.all(np.diff(ts.tick) > 0)


def test_per_tick_gap_division_recovers_step() -> None:
    rows = walk_rows()
    del rows[::3]  # drop every 3rd sample: ticks go missing
    ts = per_tick(Trace.from_rows(rows))
    checked = 0
    for j in range(1, len(ts)):
        prev, cur = int(ts.tick[j - 1]), int(ts.tick[j])
        if prev >= 100 and cur <= 160:  # interval fully inside the moving span
            assert math.isclose(ts.step[j], 0.15, rel_tol=1e-9)
            assert math.isclose(ts.dx[j], 0.15, rel_tol=1e-9)
            assert ts.dy[j] == 0.0
            checked += 1
    assert checked > 10


def test_motion_bounds() -> None:
    ts = per_tick(Trace.from_rows(walk_rows()))
    assert motion_bounds(ts) == (101, 160)
    still = per_tick(Trace.from_rows([(t_of(t), t, 3.0, 4.0) for t in range(50)]))
    assert motion_bounds(still) is None


# --------------------------------------------------------------------------
# hold report and latency
# --------------------------------------------------------------------------


def test_hold_report_perfect_walk() -> None:
    trace = Trace.from_rows(walk_rows())
    down_ns = t_of(95) + DT // 2  # pressed mid-tick 95
    up_ns = t_of(155) + DT // 2  # released mid-tick 155
    r = hold_report(trace, down_ns, up_ns)
    assert r.commanded_ticks == 60  # ticks 95 -> 155
    assert r.achieved_ticks == 60  # moving ticks 101..160
    assert math.isclose(r.displacement[0], 9.0, rel_tol=1e-9)
    assert r.displacement[1] == 0.0
    assert math.isclose(r.mean_step, 0.15, rel_tol=1e-9)
    assert r.press_latency == 101 - 95
    assert r.release_latency == 161 - 155


def test_latency_key_between_tick_observations() -> None:
    ts = per_tick(Trace.from_rows(walk_rows()))
    key_ns = t_of(96) + DT // 3  # between observations of ticks 96 and 97
    assert latency_ticks(ts, key_ns, down=True) == 101 - 96
    # release while already stopped: next non-moving tick is the very next one
    assert latency_ticks(ts, t_of(10), down=False) == 1
    # no motion transition inside the window
    assert latency_ticks(ts, t_of(200), down=True, window_ticks=50) is None
    # key before the first observed tick
    assert latency_ticks(ts, T0 - 1, down=True) is None


# --------------------------------------------------------------------------
# rates
# --------------------------------------------------------------------------


def test_tick_rate_and_speed_on_steady_segment() -> None:
    ts = per_tick(Trace.from_rows(walk_rows()))
    assert math.isclose(tick_rate_hz(ts), 1e9 / DT, rel_tol=1e-6)
    assert math.isclose(speed_tiles_per_s(ts), 0.15 * 1e9 / DT, rel_tol=1e-6)


def test_pause_lowers_whole_trace_fit_but_segment_reads_60() -> None:
    rows = [(t_of(t), t, 0.0, 0.0) for t in range(100)]
    pause_end = t_of(99) + 5_000_000_000  # tick frozen 5 s while t_ns advances
    rows += [(pause_end + (t - 99) * DT, t, 0.0, 0.0) for t in range(100, 200)]
    full = tick_rate_hz(per_tick(Trace.from_rows(rows)))
    assert full < 59.0  # pause drags the whole-trace fit down
    segment = tick_rate_hz(per_tick(Trace.from_rows(rows[:100])))
    assert math.isclose(segment, 1e9 / DT, rel_tol=1e-3)


# --------------------------------------------------------------------------
# persistence round-trips
# --------------------------------------------------------------------------


def _sample_trace() -> Trace:
    trace = Trace.from_rows(walk_rows(n_ticks=50))
    trace.key_events = [
        (t_of(5) + 123, "d", True),
        (t_of(30) + 456, "d", False),
        (t_of(40), "w", True),
    ]
    return trace


def _assert_round_trip(a: Trace, b: Trace) -> None:
    assert np.array_equal(a.t_ns, b.t_ns) and b.t_ns.dtype == np.int64
    assert np.array_equal(a.tick, b.tick) and b.tick.dtype == np.int64
    assert np.allclose(a.x, b.x, atol=1e-9)
    assert np.allclose(a.y, b.y, atol=1e-9)
    assert a.key_events == b.key_events


def test_npz_round_trip(tmp_path: Path) -> None:
    trace = _sample_trace()
    path = tmp_path / "trace.npz"
    save_npz(trace, path)
    _assert_round_trip(trace, load_npz(path))


def test_jsonl_round_trip(tmp_path: Path) -> None:
    trace = _sample_trace()
    path = tmp_path / "trace.jsonl"
    save_jsonl(trace, path)
    _assert_round_trip(trace, load_jsonl(path))


def test_round_trip_empty(tmp_path: Path) -> None:
    empty = Trace.from_rows([])
    save_npz(empty, tmp_path / "e.npz")
    save_jsonl(empty, tmp_path / "e.jsonl")
    assert len(load_npz(tmp_path / "e.npz")) == 0
    assert len(load_jsonl(tmp_path / "e.jsonl")) == 0


# --------------------------------------------------------------------------
# report statistics
# --------------------------------------------------------------------------


def test_jitter_stats_known_values() -> None:
    v = np.arange(1.0, 11.0)  # 1..10
    s = jitter_stats(v)
    assert s["n"] == 10
    assert s["mean"] == 5.5
    assert s["std"] == float(np.std(v))
    assert s["p50"] == float(np.percentile(v, 50)) == 5.5
    assert s["p95"] == float(np.percentile(v, 95))  # numpy linear interpolation
    assert math.isclose(s["p95"], 9.55, rel_tol=1e-12)
    assert s["max"] == 10.0


def test_jitter_stats_empty() -> None:
    s = jitter_stats([])
    assert s["n"] == 0
    for key in ("mean", "std", "p50", "p95", "max"):
        assert math.isnan(s[key])


def test_histogram() -> None:
    assert histogram([0.1, 0.15, 0.34, 0.9], 0.25) == {0.0: 2, 0.25: 1, 0.75: 1}
    assert histogram([], 0.25) == {}


# --------------------------------------------------------------------------
# degenerate inputs
# --------------------------------------------------------------------------


def test_empty_trace_never_crashes() -> None:
    trace = Trace.from_rows([])
    assert len(trace) == 0
    ts = per_tick(trace)
    assert len(ts) == 0
    assert motion_bounds(ts) is None
    assert math.isnan(tick_rate_hz(ts))
    assert math.isnan(speed_tiles_per_s(ts))
    assert latency_ticks(ts, T0, down=True) is None
    r = hold_report(trace, T0, T0 + DT)
    assert r.commanded_ticks is None
    assert r.achieved_ticks == 0
    assert r.displacement == (0.0, 0.0)
    assert math.isnan(r.mean_step)
    assert r.press_latency is None and r.release_latency is None


def test_single_sample_trace() -> None:
    trace = Trace.from_rows([(T0, 42, 1.0, 2.0)])
    ts = per_tick(trace)
    assert len(ts) == 1
    assert np.isnan(ts.step[0]) and not ts.moving[0]
    assert motion_bounds(ts) is None
    assert math.isnan(tick_rate_hz(ts))
    assert math.isnan(speed_tiles_per_s(ts))
    assert latency_ticks(ts, T0 + 1, down=True) is None
    r = hold_report(trace, T0, T0 + 1)
    assert r.commanded_ticks == 0
    assert r.achieved_ticks == 0
