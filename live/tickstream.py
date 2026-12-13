"""ReactiveX (RxPY v4) tick-driven scheduler and world stream.

Game simulation time in Factorio is measured in 60 Hz ticks, not wall clock
seconds (see ``live/ticksensor.py``). :class:`TickScheduler` maps RxPY time
units directly to game ticks (1.0 == 1 tick), so ``delay``, ``debounce``,
``timeout``, ``interval`` and ``wait_for`` all operate in game ticks and freeze
naturally when the game is paused.
"""

from __future__ import annotations

import contextlib
import heapq
import itertools
import weakref
from collections.abc import Callable
from datetime import datetime, timedelta
from typing import Any, TypeVar

import reactivex as rx
from reactivex import Observable, abc, typing
from reactivex import operators as ops
from reactivex.disposable import Disposable
from reactivex.internal.constants import UTC_ZERO
from reactivex.scheduler import ImmediateScheduler
from reactivex.scheduler.periodicscheduler import PeriodicScheduler
from reactivex.scheduler.scheduleditem import ScheduledItem

T = TypeVar("T")
_TState = TypeVar("_TState")


class TickScheduler(PeriodicScheduler):
    """RxPY scheduler whose clock is the game tick returned by ``read_tick()``.

    Time values passed to Rx operators (delays, timeouts, debounce windows,
    intervals) are interpreted as game ticks. Nothing runs until :meth:`advance`
    is called; when the game is paused (``read_tick()`` stops increasing), no
    delayed action fires.
    """

    def __init__(self, read_tick: Callable[[], int]) -> None:
        self._read_tick = read_tick
        self._tick: float = int(read_tick())
        self._seq = itertools.count()
        self._queue: list[tuple[float, int, ScheduledItem]] = []
        self._listeners: list[weakref.WeakMethod[Callable[[int], None]]] = []
        self._advancing = False

    @property
    def tick(self) -> int:
        """Current scheduler time in game ticks."""
        return int(self._tick)

    @property
    def now(self) -> datetime:
        """Scheduler clock as an epoch-anchored UTC datetime (1 s == 1 tick)."""
        return UTC_ZERO + timedelta(seconds=self._tick)

    def schedule(
        self,
        action: abc.ScheduledAction[_TState],
        state: _TState | None = None,
    ) -> abc.DisposableBase:
        return self.schedule_absolute(self._tick, action, state)

    def schedule_relative(
        self,
        duetime: typing.RelativeTime,
        action: abc.ScheduledAction[_TState],
        state: _TState | None = None,
    ) -> abc.DisposableBase:
        delay = max(0.0, float(self.to_seconds(duetime)))
        return self.schedule_absolute(self._tick + delay, action, state)

    def schedule_absolute(
        self,
        duetime: typing.AbsoluteTime,
        action: abc.ScheduledAction[_TState],
        state: _TState | None = None,
    ) -> abc.DisposableBase:
        due = float(self.to_seconds(duetime))
        item = ScheduledItem(self, state, action, UTC_ZERO + timedelta(seconds=due))
        heapq.heappush(self._queue, (due, next(self._seq), item))
        return item.disposable

    def _add_listener(self, cb: Callable[[int], None]) -> None:
        self._listeners.append(weakref.WeakMethod(cb))

    def _notify_listeners(self, tick: int) -> None:
        alive: list[weakref.WeakMethod[Callable[[int], None]]] = []
        for ref in self._listeners:
            fn = ref()
            if fn is not None:
                alive.append(ref)
                fn(tick)
        self._listeners = alive

    def _drain(self, limit: float, *, strict_lt: bool) -> None:
        while self._queue:
            due = self._queue[0][0]
            if (due >= limit) if strict_lt else (due > limit):
                break
            _, _, item = heapq.heappop(self._queue)
            if item.is_cancelled():
                continue
            if due > self._tick:
                self._tick = due
            item.invoke()

    def advance(self) -> int:
        """Read the current tick and run every action with ``due <= now`` in order."""
        target = max(self._tick, int(self._read_tick()))
        if self._advancing:
            return self.tick
        self._advancing = True
        try:
            self._drain(target, strict_lt=True)
            self._tick = target
            self._notify_listeners(int(target))
            self._drain(target, strict_lt=False)
        finally:
            self._advancing = False
        return self.tick


class WorldStream(Observable[tuple[int, T]]):
    """Observable emitting ``(tick, world)`` once per new tick seen by ``advance()``."""

    def __init__(
        self,
        read_tick: Callable[[], int],
        observe: Callable[[], T],
        scheduler: TickScheduler,
    ) -> None:
        self.scheduler = scheduler
        self.dropped: int = 0
        self._read_tick = read_tick
        self._observe = observe
        self._same_clock = read_tick == scheduler._read_tick
        self._last_tick: int = scheduler.tick if self._same_clock else int(read_tick())
        self._observers: list[abc.ObserverBase[tuple[int, T]]] = []
        super().__init__(self._subscribe)
        scheduler._add_listener(self._on_advance)

    def _subscribe(
        self,
        observer: abc.ObserverBase[tuple[int, T]],
        scheduler: abc.SchedulerBase | None = None,
    ) -> abc.DisposableBase:
        self._observers.append(observer)

        def dispose() -> None:
            with contextlib.suppress(ValueError):
                self._observers.remove(observer)

        return Disposable(dispose)

    def _on_advance(self, sched_tick: int) -> None:
        tick = sched_tick if self._same_clock else int(self._read_tick())
        if tick <= self._last_tick:
            return
        delta = tick - self._last_tick
        self._last_tick = tick
        if not self._observers:
            return
        if delta > 1:
            self.dropped += delta - 1
        try:
            world = self._observe()
        except Exception as exc:
            observers = list(self._observers)
            self._observers.clear()
            for obs in observers:
                obs.on_error(exc)
            return
        sample = (tick, world)
        for obs in list(self._observers):
            if obs in self._observers:
                obs.on_next(sample)


def world_stream(
    read_tick: Callable[[], int],
    observe: Callable[[], T],
    scheduler: TickScheduler,
) -> WorldStream[T]:
    """Create a :class:`WorldStream` driven by ``scheduler.advance()``."""
    return WorldStream(read_tick, observe, scheduler)


class TickTimeout(TimeoutError):
    """Raised by :func:`wait_for` when its game-tick budget is exhausted."""

    def __init__(self, last_world: Any, ticks: int) -> None:
        self.last_world = last_world
        self.ticks = ticks
        super().__init__(f"timed out after {ticks} ticks")


def wait_for(
    stream: Observable[tuple[int, T]],
    predicate: Callable[[T], bool],
    timeout_ticks: int,
    scheduler: abc.SchedulerBase | None = None,
) -> Observable[T]:
    """Emit the first world satisfying ``predicate`` and complete, or error with TickTimeout."""
    if timeout_ticks < 0:
        raise ValueError(f"timeout_ticks must be >= 0, got {timeout_ticks}")

    def subscribe(
        observer: abc.ObserverBase[T],
        scheduler_: abc.SchedulerBase | None = None,
    ) -> abc.DisposableBase:
        sched = scheduler or getattr(stream, "scheduler", None) or scheduler_
        if sched is None:
            raise ValueError("wait_for requires a scheduler (pass one or use world_stream)")
        # The timeout budget starts now: bring the scheduler clock up to the game's
        # tick first, or a stale clock charges the caller ticks that passed before.
        advance = getattr(sched, "advance", None)
        if advance is not None:
            advance()
        last_world: list[T | None] = [None]

        def remember(world: T) -> None:
            last_world[0] = world

        def on_timeout(_: abc.SchedulerBase) -> Observable[T]:
            return rx.throw(
                TickTimeout(last_world[0], timeout_ticks),
                scheduler=ImmediateScheduler.singleton(),
            )

        pipeline: Observable[T] = stream.pipe(
            ops.map(lambda pair: pair[1]),
            ops.do_action(remember),
            ops.filter(predicate),
            ops.take(1),
            ops.timeout(timeout_ticks, other=rx.defer(on_timeout), scheduler=sched),
        )
        return pipeline.subscribe(observer, scheduler=scheduler_)

    return Observable(subscribe)


__all__ = [
    "TickScheduler",
    "TickTimeout",
    "WorldStream",
    "wait_for",
    "world_stream",
]
