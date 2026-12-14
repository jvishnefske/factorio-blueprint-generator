"""Unit and property tests for live/awaiting.py (fake clocks, 100% branch coverage)."""

import json
import random
import sys
import threading
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from live.awaiting import (  # noqa: E402
    WAIT_LOG,
    WaitLog,
    WaitTimeout,
    timed_sleep,
    wait_stable,
    wait_until,
)


class FakeClock:
    def __init__(self, start: float = 0.0) -> None:
        self.now = float(start)
        self.sleeps: list[float] = []

    def __call__(self) -> float:
        return self.now

    def sleep(self, seconds: float) -> None:
        assert seconds >= 0
        self.sleeps.append(seconds)
        self.now += seconds


# -- WaitTimeout ---------------------------------------------------------------


def test_wait_timeout_carries_fields_and_formats_message():
    exc = WaitTimeout("x server", 1.5, last_value="refused")
    assert isinstance(exc, RuntimeError)
    assert exc.what == "x server"
    assert exc.waited == 1.5
    assert exc.last_value == "refused"
    assert "x server" in str(exc)
    assert "1.500s" in str(exc)
    assert "'refused'" in str(exc)


# -- WaitLog -------------------------------------------------------------------


def test_wait_log_summarises_sites_and_is_json_serialisable():
    log = WaitLog()
    assert log.summary() == {}
    log.record("boot.xvfb", 0.2, "ok")
    log("boot.xvfb", 0.6, "fallback")
    log.record("boot.xvfb", 0.4, "timeout")
    log.record("boot.tick", 1.0, "ok")
    summary = log.summary()
    assert list(summary) == ["boot.tick", "boot.xvfb"]
    xvfb = summary["boot.xvfb"]
    assert xvfb["count"] == 3
    assert xvfb["total"] == pytest.approx(1.2)
    assert xvfb["max"] == pytest.approx(0.6)
    assert xvfb["mean"] == pytest.approx(0.4)
    assert xvfb["outcomes"] == {"ok": 1, "fallback": 1, "timeout": 1}
    roundtrip = json.loads(json.dumps(summary))
    assert roundtrip == summary
    log.clear()
    assert log.summary() == {}


def test_wait_log_rejects_unknown_outcome_and_clamps_negative_duration():
    log = WaitLog()
    with pytest.raises(ValueError, match="invalid wait outcome"):
        log.record("site", 0.1, "bogus")
    log.record("site", -2.0, "ok")
    assert log.summary()["site"]["total"] == 0.0


def test_wait_log_is_thread_safe():
    log = WaitLog()
    threads = []
    n_threads, n_each = 8, 250

    def worker(tid: int) -> None:
        for i in range(n_each):
            log.record(f"site.{tid % 2}", 0.01 * ((i % 5) + 1), "ok")

    for tid in range(n_threads):
        t = threading.Thread(target=worker, args=(tid,))
        t.start()
        threads.append(t)
    for t in threads:
        t.join()

    summary = log.summary()
    assert summary["site.0"]["count"] == (n_threads // 2) * n_each
    assert summary["site.1"]["count"] == (n_threads // 2) * n_each
    assert summary["site.0"]["max"] == pytest.approx(0.05)


def test_module_wait_log_is_a_wait_log():
    assert isinstance(WAIT_LOG, WaitLog)


def test_timed_sleep_records_duration_with_and_without_clock_and_log():
    slept: list[float] = []
    log = WaitLog()
    timed_sleep("site.plain", 1.25, sleep=slept.append, log=log)
    assert slept == [1.25]
    assert log.summary()["site.plain"]["count"] == 1
    assert log.summary()["site.plain"]["total"] == pytest.approx(1.25)
    assert log.summary()["site.plain"]["outcomes"] == {"ok": 1, "fallback": 0, "timeout": 0}

    clock = FakeClock(5.0)
    timed_sleep("site.clocked", 0.5, sleep=clock.sleep, log=log, clock=clock)
    assert clock.now == pytest.approx(5.5)
    assert log.summary()["site.clocked"]["total"] == pytest.approx(0.5)

    # log=None still sleeps without recording
    timed_sleep("site.unlogged", 0.25, sleep=slept.append, log=None)
    assert slept == [1.25, 0.25]
    assert "site.unlogged" not in log.summary()


# -- wait_until ----------------------------------------------------------------


def test_wait_until_returns_immediately_when_truthy():
    clock = FakeClock(10.0)
    log = WaitLog()
    val = wait_until(
        lambda: {"ready": 1}, 5.0, what="immediate", clock=clock, sleep=clock.sleep, record=log
    )
    assert val == {"ready": 1}
    assert clock.sleeps == []
    assert log.summary()["immediate"]["outcomes"]["ok"] == 1
    assert log.summary()["immediate"]["total"] == 0.0


def test_wait_until_polls_until_truthy_without_record():
    clock = FakeClock()
    val = wait_until(
        lambda: "up" if clock.now >= 0.22 else "",
        1.0,
        what="service",
        clock=clock,
        sleep=clock.sleep,
        poll=0.1,
    )
    assert val == "up"
    assert clock.now == pytest.approx(0.3)
    assert clock.sleeps == [0.1, 0.1, 0.1]


def test_wait_until_treats_transient_errors_as_not_ready_and_keeps_last_error():
    clock = FakeClock()
    errs = iter([OSError("e1"), ValueError("e2"), RuntimeError("e3")])

    def flaky():
        try:
            raise next(errs)
        except StopIteration:
            return "recovered"

    assert (
        wait_until(flaky, 1.0, what="flaky", clock=clock, sleep=clock.sleep, poll=0.1)
        == "recovered"
    )
    assert clock.now == pytest.approx(0.3)

    # All transient errors until timeout -> last exception is carried in WaitTimeout
    clock2 = FakeClock()
    log = WaitLog()
    last_exc = RuntimeError("still broken")
    with pytest.raises(WaitTimeout) as info:
        wait_until(
            lambda: (_ for _ in ()).throw(last_exc),
            0.25,
            what="always-err",
            clock=clock2,
            sleep=clock2.sleep,
            poll=0.1,
            record=log,
        )
    assert info.value.what == "always-err"
    assert info.value.waited == pytest.approx(0.25)
    assert info.value.last_value is last_exc
    assert log.summary()["always-err"]["outcomes"]["timeout"] == 1


def test_wait_until_propagates_non_transient_errors():
    clock = FakeClock()
    with pytest.raises(KeyError):
        wait_until(
            lambda: {}["missing"],
            1.0,
            what="bug",
            clock=clock,
            sleep=clock.sleep,
        )


def test_wait_until_timeout_without_record_or_fallback_keeps_last_falsy_value():
    clock = FakeClock()
    with pytest.raises(WaitTimeout) as info:
        wait_until(lambda: 0, 0.0, what="zero-budget", clock=clock, sleep=clock.sleep)
    assert info.value.last_value == 0
    assert info.value.waited == 0.0
    assert clock.sleeps == []


def test_wait_until_fallback_sleeps_exact_remaining_and_logs():
    # fallback_s > timeout: sleeps remaining fallback_s - waited
    clock = FakeClock()
    log = WaitLog()
    messages: list[str] = []
    res = wait_until(
        lambda: False,
        0.5,
        what="boot.settle",
        clock=clock,
        sleep=clock.sleep,
        poll=0.2,
        fallback_s=2.0,
        record=log,
        log=messages.append,
    )
    assert res is None
    assert clock.now == pytest.approx(2.0)
    assert sum(clock.sleeps) == pytest.approx(2.0)
    assert len(messages) == 1
    assert "boot.settle" in messages[0]
    assert "fallback" in messages[0]
    assert log.summary()["boot.settle"]["outcomes"]["fallback"] == 1
    assert log.summary()["boot.settle"]["total"] == pytest.approx(2.0)

    # fallback_s == timeout (rem == 0) and no log/record
    clock2 = FakeClock()
    res2 = wait_until(
        lambda: None,
        1.5,
        what="boot.xvfb",
        clock=clock2,
        sleep=clock2.sleep,
        poll=0.4,
        fallback_s=1.5,
    )
    assert res2 is None
    assert clock2.now == pytest.approx(1.5)
    assert sum(clock2.sleeps) == pytest.approx(1.5)


def test_wait_until_validates_arguments():
    clock = FakeClock()
    with pytest.raises(ValueError, match="timeout"):
        wait_until(lambda: True, -0.1, what="bad", clock=clock, sleep=clock.sleep)
    with pytest.raises(ValueError, match="poll"):
        wait_until(lambda: True, 1.0, what="bad", clock=clock, sleep=clock.sleep, poll=0.0)


# -- wait_stable ---------------------------------------------------------------


def test_wait_stable_waits_for_unchanged_value_including_falsy():
    clock = FakeClock()
    log = WaitLog()
    # Falsy value 0 stable immediately when still_for == 0
    assert (
        wait_stable(lambda: 0, still_for=0.0, timeout=1.0, what="z", clock=clock, sleep=clock.sleep)
        == 0
    )
    assert clock.now == 0.0

    # Value changes at t=0.15, then stays at "steady"
    def reader():
        if clock.now < 0.15:
            return int(clock.now * 100)
        return "steady"

    val = wait_stable(
        reader,
        still_for=0.25,
        timeout=1.0,
        what="sensor",
        clock=clock,
        sleep=clock.sleep,
        poll=0.1,
        record=log,
    )
    assert val == "steady"
    # First saw "steady" at t=0.2, then stable for 0.25 -> returns at t=0.45
    assert clock.now == pytest.approx(0.45)
    assert log.summary()["sensor"]["outcomes"]["ok"] == 1


def test_wait_stable_resets_on_transient_errors_and_times_out_or_falls_back():
    clock = FakeClock()
    calls = 0

    def unstable():
        nonlocal calls
        calls += 1
        if calls == 2:
            raise OSError("glitched")
        return calls

    with pytest.raises(WaitTimeout) as info:
        wait_stable(
            unstable,
            still_for=0.3,
            timeout=0.25,
            what="jitter",
            clock=clock,
            sleep=clock.sleep,
            poll=0.1,
        )
    assert info.value.what == "jitter"
    assert clock.now == pytest.approx(0.25)

    # Fallback when reader always raises
    clock2 = FakeClock()
    log = WaitLog()
    res = wait_stable(
        lambda: (_ for _ in ()).throw(ValueError("bad")),
        still_for=0.2,
        timeout=0.3,
        what="broken",
        clock=clock2,
        sleep=clock2.sleep,
        poll=0.1,
        fallback_s=0.5,
        record=log,
    )
    assert res is None
    assert clock2.now == pytest.approx(0.5)
    assert log.summary()["broken"]["outcomes"]["fallback"] == 1


def test_wait_stable_validates_arguments():
    clock = FakeClock()
    with pytest.raises(ValueError, match="still_for"):
        wait_stable(lambda: 1, still_for=-1.0, timeout=1.0, clock=clock, sleep=clock.sleep)
    with pytest.raises(ValueError, match="timeout"):
        wait_stable(lambda: 1, still_for=0.1, timeout=-0.1, clock=clock, sleep=clock.sleep)
    with pytest.raises(ValueError, match="poll"):
        wait_stable(lambda: 1, still_for=0.1, timeout=1.0, clock=clock, sleep=clock.sleep, poll=0)


# -- property tests (seeded random loop; hypothesis not in repo dev deps) ------


def test_property_wait_until_bounds():
    """Result is never later than timeout and never earlier than pred becoming true."""
    rng = random.Random(20261214)
    for _ in range(500):
        start = rng.uniform(0.0, 1000.0)
        timeout = rng.uniform(0.0, 10.0)
        poll = rng.uniform(0.005, 1.5)
        ready_offset = rng.uniform(-0.5, 15.0)
        ready_at = start + ready_offset
        clock = FakeClock(start)

        def pred(clock=clock, ready_at=ready_at):
            return "ok" if clock.now >= ready_at else None

        if ready_offset <= timeout:
            got = wait_until(pred, timeout, what="prop", clock=clock, sleep=clock.sleep, poll=poll)
            assert got == "ok"
            assert clock.now >= max(start, ready_at) - 1e-12
            assert clock.now <= start + timeout + 1e-9
        else:
            with pytest.raises(WaitTimeout) as info:
                wait_until(pred, timeout, what="prop", clock=clock, sleep=clock.sleep, poll=poll)
            assert clock.now == pytest.approx(start + timeout, abs=1e-9)
            assert info.value.waited == pytest.approx(timeout, abs=1e-9)


def test_property_wait_until_fallback_is_exact_upper_bound():
    """With fallback_s == timeout: never earlier than ready_at, never later than fallback_s."""
    rng = random.Random(20261215)
    for _ in range(300):
        start = rng.uniform(0.0, 500.0)
        fallback_s = rng.uniform(0.05, 8.0)
        timeout = rng.uniform(0.0, fallback_s)
        poll = rng.uniform(0.01, 1.0)
        ready_offset = rng.uniform(0.0, fallback_s * 2.0)
        ready_at = start + ready_offset
        clock = FakeClock(start)

        res = wait_until(
            lambda clock=clock, ready_at=ready_at: clock.now >= ready_at,
            timeout,
            what="fb",
            clock=clock,
            sleep=clock.sleep,
            poll=poll,
            fallback_s=fallback_s,
        )
        if ready_offset <= timeout:
            assert res is True
            assert clock.now >= ready_at - 1e-12
            assert clock.now <= start + timeout + 1e-9
        else:
            assert res is None
            assert clock.now == pytest.approx(start + fallback_s, abs=1e-9)


def test_property_wait_stable_bounds():
    """wait_stable never returns earlier than settled_at + still_for nor later than timeout."""
    rng = random.Random(20261216)
    for _ in range(300):
        start = rng.uniform(0.0, 100.0)
        timeout = rng.uniform(0.1, 6.0)
        still_for = rng.uniform(0.0, 2.0)
        poll = rng.uniform(0.01, 0.5)
        settle_offset = rng.uniform(0.0, 5.0)
        settled_at = start + settle_offset
        clock = FakeClock(start)
        counter = [0]

        def read(clock=clock, settled_at=settled_at, counter=counter):
            if clock.now < settled_at:
                counter[0] += 1
                return f"changing-{counter[0]}"
            return "final"

        try:
            got = wait_stable(
                read,
                still_for=still_for,
                timeout=timeout,
                what="stable-prop",
                clock=clock,
                sleep=clock.sleep,
                poll=poll,
            )
        except WaitTimeout:
            assert clock.now == pytest.approx(start + timeout, abs=1e-9)
        else:
            assert got == "final"
            assert clock.now >= settled_at + still_for - 1e-9
            assert clock.now <= start + timeout + 1e-9
