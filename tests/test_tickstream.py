"""Deterministic unit tests for live/tickstream.py (no game, no threads, no wall-clock)."""

from __future__ import annotations

import sys
import time
from pathlib import Path

import pytest
import reactivex as rx
from reactivex import operators as ops
from reactivex.subject import Subject

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from live.tickstream import (  # noqa: E402
    TickScheduler,
    TickTimeout,
    wait_for,
    world_stream,
)


class FakeClock:
    """Manual tick source for deterministic tests."""

    def __init__(self, start: int = 0) -> None:
        self.tick = start

    def read(self) -> int:
        return self.tick

    def step(self, delta: int = 1) -> int:
        self.tick += delta
        return self.tick


class TestTickScheduler:
    def test_due_actions_run_in_due_order_with_fifo_ties(self) -> None:
        clock = FakeClock(100)
        sched = TickScheduler(clock.read)
        ran: list[tuple[str, int]] = []

        sched.schedule_relative(10, lambda s, _: ran.append(("t110-first", s.tick)))
        sched.schedule_relative(3, lambda s, _: ran.append(("t103", s.tick)))
        sched.schedule_relative(10, lambda s, _: ran.append(("t110-second", s.tick)))
        sched.schedule_absolute(105, lambda s, _: ran.append(("t105", s.tick)))
        sched.schedule_relative(12, lambda s, _: ran.append(("t112-future", s.tick)))

        clock.step(10)  # tick 110
        assert sched.advance() == 110
        assert ran == [
            ("t103", 103),
            ("t105", 105),
            ("t110-first", 110),
            ("t110-second", 110),
        ]

        clock.step(2)  # tick 112
        assert sched.advance() == 112
        assert ran[-1] == ("t112-future", 112)

    def test_action_scheduled_mid_advance_runs_at_its_due_tick(self) -> None:
        clock = FakeClock(0)
        sched = TickScheduler(clock.read)
        ran: list[tuple[str, int]] = []

        def first(s: TickScheduler, _: object) -> None:
            ran.append(("first", s.tick))
            s.schedule_relative(2, lambda s2, __: ran.append(("nested", s2.tick)))

        sched.schedule_relative(5, first)
        sched.schedule_relative(10, lambda s, _: ran.append(("later", s.tick)))

        clock.step(10)
        sched.advance()
        assert ran == [("first", 5), ("nested", 7), ("later", 10)]

    def test_cancelled_action_is_skipped(self) -> None:
        clock = FakeClock(0)
        sched = TickScheduler(clock.read)
        ran: list[str] = []

        disp = sched.schedule_relative(5, lambda _s, _: ran.append("cancelled"))
        sched.schedule_relative(5, lambda _s, _: ran.append("kept"))
        disp.dispose()

        clock.step(5)
        sched.advance()
        assert ran == ["kept"]

    def test_paused_game_fires_nothing(self) -> None:
        clock = FakeClock(50)
        sched = TickScheduler(clock.read)
        fired: list[object] = []

        sched.schedule_relative(1, lambda _s, _: fired.append("rel1"))
        sched.schedule_relative(5, lambda _s, _: fired.append("rel5"))
        rx.interval(1, scheduler=sched).subscribe(fired.append)

        for _ in range(20):
            assert sched.advance() == 50
        assert fired == []

        clock.step(1)
        assert sched.advance() == 51
        assert fired == ["rel1", 0]

    def test_rx_delay_debounce_and_timeout_use_ticks(self) -> None:
        clock = FakeClock(0)
        sched = TickScheduler(clock.read)
        src: Subject[str] = Subject()

        delayed: list[tuple[str, int]] = []
        debounced: list[tuple[str, int]] = []
        timed_out: list[Exception] = []

        src.pipe(ops.delay(4, scheduler=sched)).subscribe(lambda v: delayed.append((v, sched.tick)))
        src.pipe(ops.debounce(3, scheduler=sched)).subscribe(
            lambda v: debounced.append((v, sched.tick))
        )
        src.pipe(ops.timeout(6, scheduler=sched)).subscribe(
            on_next=lambda _: None,
            on_error=timed_out.append,
        )

        # Emit "a" at tick 1, then "b" at tick 3 (within debounce window of 3).
        clock.step(1)
        sched.advance()
        src.on_next("a")

        clock.step(2)  # tick 3
        sched.advance()
        src.on_next("b")
        assert delayed == []
        assert debounced == []

        clock.step(2)  # tick 5 -> "a" delayed by 4 ticks arrives; debounce still pending (3+3=6)
        sched.advance()
        assert delayed == [("a", 5)]
        assert debounced == []

        clock.step(1)  # tick 6 -> debounce for "b" fires (3+3=6)
        sched.advance()
        assert debounced == [("b", 6)]
        assert timed_out == []

        clock.step(1)  # tick 7 -> "b" delayed by 4 ticks arrives (3+4=7)
        sched.advance()
        assert delayed == [("a", 5), ("b", 7)]

        clock.step(1)  # tick 8 -> 5 ticks since "b" at tick 3; timeout (6) not due yet
        sched.advance()
        assert timed_out == []

        clock.step(1)  # tick 9 -> 6 ticks since "b" at tick 3; timeout fires
        sched.advance()
        assert len(timed_out) == 1


class TestWorldStream:
    def test_tick_jump_of_five_emits_once_and_counts_four_dropped(self) -> None:
        clock = FakeClock(100)
        sched = TickScheduler(clock.read)
        observe_calls = 0

        def observe() -> dict[str, int]:
            nonlocal observe_calls
            observe_calls += 1
            return {"iron": clock.tick}

        stream = world_stream(clock.read, observe, sched)
        seen: list[tuple[int, dict[str, int]]] = []
        stream.subscribe(seen.append)

        clock.step(5)  # 100 -> 105
        sched.advance()

        assert seen == [(105, {"iron": 105})]
        assert stream.dropped == 4
        assert observe_calls == 1

    def test_duplicate_ticks_and_paused_game_emit_nothing(self) -> None:
        clock = FakeClock(10)
        sched = TickScheduler(clock.read)
        observe_calls = 0

        def observe() -> int:
            nonlocal observe_calls
            observe_calls += 1
            return clock.tick

        stream = world_stream(clock.read, observe, sched)
        seen: list[tuple[int, int]] = []
        stream.subscribe(seen.append)

        for _ in range(5):
            sched.advance()
        assert seen == []
        assert observe_calls == 0
        assert stream.dropped == 0

        clock.step(1)
        sched.advance()
        sched.advance()  # duplicate tick 11
        assert seen == [(11, 11)]
        assert observe_calls == 1
        assert stream.dropped == 0

    def test_multicast_observes_once_per_tick_and_stops_after_unsubscribe(self) -> None:
        clock = FakeClock(0)
        sched = TickScheduler(clock.read)
        observe_calls: list[int] = []  # one entry per observe()

        def observe() -> int:
            observe_calls.append(len(observe_calls) + 1)
            return len(observe_calls)

        stream = world_stream(clock.read, observe, sched)
        a: list[tuple[int, int]] = []
        b: list[tuple[int, int]] = []
        sub_a = stream.subscribe(a.append)
        sub_b = stream.subscribe(b.append)

        clock.step(1)
        sched.advance()
        assert len(observe_calls) == 1
        assert a == [(1, 1)]
        assert b == [(1, 1)]

        sub_a.dispose()
        sub_b.dispose()
        clock.step(3)
        sched.advance()
        assert len(observe_calls) == 1
        assert stream.dropped == 0

    def test_observe_exception_propagates_to_on_error(self) -> None:
        clock = FakeClock(0)
        sched = TickScheduler(clock.read)

        def broken_observe() -> int:
            raise RuntimeError("mem read failed")

        stream = world_stream(clock.read, broken_observe, sched)
        errors: list[Exception] = []
        stream.subscribe(on_next=lambda _: None, on_error=errors.append)

        clock.step(1)
        sched.advance()
        assert len(errors) == 1
        assert isinstance(errors[0], RuntimeError)


class TestWaitFor:
    def test_passes_the_moment_predicate_holds(self) -> None:
        clock = FakeClock(200)
        sched = TickScheduler(clock.read)
        plates = 0

        stream = world_stream(clock.read, lambda: {"plates": plates}, sched)
        results: list[dict[str, int]] = []
        errors: list[Exception] = []
        completed: list[bool] = []

        wait_for(stream, lambda w: w["plates"] >= 5, timeout_ticks=30).subscribe(
            on_next=results.append,
            on_error=errors.append,
            on_completed=lambda: completed.append(True),
        )

        for n in range(1, 5):
            plates = n
            clock.step(1)
            sched.advance()
            assert results == []
            assert completed == []
            assert errors == []

        # Tick 205: predicate becomes true right now.
        plates = 5
        clock.step(1)
        sched.advance()
        assert results == [{"plates": 5}]
        assert completed == [True]
        assert errors == []

        # Advancing well past the original timeout does not error or re-emit.
        clock.step(100)
        sched.advance()
        assert results == [{"plates": 5}]
        assert errors == []

    def test_times_out_at_exact_tick_budget_not_before(self) -> None:
        clock = FakeClock(100)
        sched = TickScheduler(clock.read)
        stream = world_stream(clock.read, lambda: {"tick": clock.tick, "ready": False}, sched)

        results: list[dict[str, object]] = []
        errors: list[Exception] = []

        wait_for(stream, lambda w: bool(w["ready"]), timeout_ticks=10).subscribe(
            on_next=results.append,
            on_error=errors.append,
        )

        # Ticks 101..109 (9 ticks elapsed): must NOT time out yet.
        for expected_tick in range(101, 110):
            clock.step(1)
            assert sched.advance() == expected_tick
            assert errors == []
            assert results == []

        # Tick 110 (exactly 10 ticks elapsed): must time out now with latest world.
        clock.step(1)
        assert sched.advance() == 110
        assert results == []
        assert len(errors) == 1
        err = errors[0]
        assert isinstance(err, TickTimeout)
        assert err.ticks == 10
        assert err.last_world == {"tick": 110, "ready": False}

    def test_predicate_holding_on_exact_budget_tick_passes(self) -> None:
        clock = FakeClock(100)
        sched = TickScheduler(clock.read)
        stream = world_stream(clock.read, lambda: clock.tick, sched)

        results: list[int] = []
        errors: list[Exception] = []
        wait_for(stream, lambda w: w == 110, timeout_ticks=10).subscribe(
            on_next=results.append,
            on_error=errors.append,
        )

        for _ in range(10):
            clock.step(1)
            sched.advance()

        assert results == [110]
        assert errors == []

    def test_paused_game_does_not_expire_wait_for(self) -> None:
        clock = FakeClock(0)
        sched = TickScheduler(clock.read)
        stream = world_stream(clock.read, lambda: clock.tick, sched)

        errors: list[Exception] = []
        wait_for(stream, lambda _w: False, timeout_ticks=5).subscribe(
            on_next=lambda _: None,
            on_error=errors.append,
        )

        clock.step(4)
        sched.advance()
        assert errors == []

        # Game pauses at tick 4 for many advance() calls.
        for _ in range(50):
            sched.advance()
        assert errors == []

        # One more tick hits the 5-tick budget.
        clock.step(1)
        sched.advance()
        assert len(errors) == 1
        assert isinstance(errors[0], TickTimeout)
        assert errors[0].ticks == 5

    def test_unaffected_by_wall_time_zero_sleep(self) -> None:
        # 10 game minutes = 36,000 ticks; runs with zero sleep in a fraction of a second.
        budget = 60 * 60 * 10
        clock = FakeClock(0)
        sched = TickScheduler(clock.read)
        stream = world_stream(clock.read, lambda: clock.tick, sched)

        errors: list[Exception] = []
        t0 = time.monotonic()
        wait_for(stream, lambda _w: False, timeout_ticks=budget).subscribe(
            on_next=lambda _: None,
            on_error=errors.append,
        )

        # 1 tick short of 10 game minutes: still waiting.
        clock.step(budget - 1)
        sched.advance()
        assert errors == []

        # Final tick expires immediately without sleeping.
        clock.step(1)
        sched.advance()
        elapsed_wall = time.monotonic() - t0

        assert len(errors) == 1
        assert isinstance(errors[0], TickTimeout)
        assert errors[0].ticks == budget
        assert errors[0].last_world == budget
        assert elapsed_wall < 1.0

    def test_jump_past_timeout_reports_none_last_world(self) -> None:
        clock = FakeClock(10)
        sched = TickScheduler(clock.read)
        stream = world_stream(clock.read, lambda: clock.tick, sched)

        errors: list[Exception] = []
        wait_for(stream, lambda _w: False, timeout_ticks=5).subscribe(
            on_next=lambda _: None,
            on_error=errors.append,
        )

        clock.step(20)  # jumps past deadline 15 straight to 30
        sched.advance()
        assert len(errors) == 1
        err = errors[0]
        assert isinstance(err, TickTimeout)
        assert err.ticks == 5
        assert err.last_world is None

    def test_validation_errors(self) -> None:
        clock = FakeClock(0)
        sched = TickScheduler(clock.read)
        stream = world_stream(clock.read, lambda: 0, sched)

        with pytest.raises(ValueError):
            wait_for(stream, lambda _: True, timeout_ticks=-1)

        raw: Subject[tuple[int, int]] = Subject()
        with pytest.raises(ValueError):
            wait_for(raw, lambda _: True, timeout_ticks=5).subscribe()

    def test_multiple_independent_subscriptions(self) -> None:
        clock = FakeClock(0)
        sched = TickScheduler(clock.read)
        stream = world_stream(clock.read, lambda: clock.tick, sched)
        obs = wait_for(stream, lambda w: w >= 8, timeout_ticks=5)

        err1: list[Exception] = []
        res2: list[int] = []
        err2: list[Exception] = []

        # Sub 1 starts at tick 0 -> deadline 5 (will time out before tick 8).
        obs.subscribe(on_next=lambda _: None, on_error=err1.append)

        clock.step(4)  # tick 4
        sched.advance()
        # Sub 2 starts at tick 4 -> deadline 9 (will see tick 8 and pass).
        obs.subscribe(on_next=res2.append, on_error=err2.append)

        for _ in range(5):  # ticks 5..9
            clock.step(1)
            sched.advance()

        assert len(err1) == 1 and isinstance(err1[0], TickTimeout)
        assert err1[0].last_world == 5
        assert res2 == [8]
        assert err2 == []


def test_wait_for_budget_starts_at_subscription_not_at_last_advance():
    t = [100]
    sched = TickScheduler(lambda: t[0])
    stream = world_stream(lambda: t[0], lambda: t[0], sched)
    t[0] = 200  # the game moved on; nobody advanced the scheduler yet
    out: list = []
    wait_for(stream, lambda w: w >= 1000, 50).subscribe(
        on_error=lambda e: out.append(e), on_next=out.append
    )
    t[0] = 249
    sched.advance()
    assert out == []  # 49 ticks since subscribing: not timed out
    t[0] = 250
    sched.advance()
    assert len(out) == 1 and isinstance(out[0], TickTimeout)
