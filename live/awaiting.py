"""Pure, clock-injectable waiting primitives and per-site wait accounting.

Replaces fixed ``time.sleep`` calls with observed conditions while keeping the
old duration as an upper-bound fallback:

- :func:`wait_until`: poll ``pred()`` until it returns a truthy value, or time
  out (:class:`WaitTimeout` or ``fallback_s``).
- :func:`wait_stable`: poll ``read()`` until the returned value stays unchanged
  for ``still_for`` seconds.
- :class:`WaitLog`: thread-safe per-site wait histogram with JSON-serialisable
  :meth:`WaitLog.summary`.

No I/O is performed here; ``clock`` and ``sleep`` default to
:func:`time.monotonic` and :func:`time.sleep` and are injectable for unit tests
with fake clocks.
"""

from __future__ import annotations

import threading
import time
from collections.abc import Callable
from dataclasses import dataclass, field
from typing import Any, TypeVar

T = TypeVar("T")

#: Exceptions from a predicate / reader that mean "not ready yet".
TRANSIENT_ERRORS = (OSError, ValueError, RuntimeError)

#: Permitted outcome labels for :class:`WaitLog`.
VALID_OUTCOMES = frozenset({"ok", "fallback", "timeout"})


class WaitTimeout(RuntimeError):
    """A condition did not hold before its timeout elapsed."""

    def __init__(self, what: str, waited: float, last_value: Any = None) -> None:
        self.what = what
        self.waited = float(waited)
        self.last_value = last_value
        super().__init__(
            f"timed out waiting for {what} after {self.waited:.3f}s (last={last_value!r})"
        )


@dataclass
class _SiteStats:
    count: int = 0
    total: float = 0.0
    max: float = 0.0
    outcomes: dict[str, int] = field(default_factory=lambda: {"ok": 0, "fallback": 0, "timeout": 0})


class WaitLog:
    """Thread-safe recorder of wait durations and outcomes, grouped by site."""

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._sites: dict[str, _SiteStats] = {}

    def record(self, site: str, waited_s: float, outcome: str = "ok") -> None:
        if outcome not in VALID_OUTCOMES:
            raise ValueError(f"invalid wait outcome {outcome!r}; expected one of {VALID_OUTCOMES}")
        dur = max(0.0, float(waited_s))
        with self._lock:
            stats = self._sites.get(site)
            if stats is None:
                stats = _SiteStats()
                self._sites[site] = stats
            stats.count += 1
            stats.total += dur
            if dur > stats.max:
                stats.max = dur
            stats.outcomes[outcome] += 1

    __call__ = record

    def clear(self) -> None:
        with self._lock:
            self._sites.clear()

    def summary(self) -> dict[str, dict[str, Any]]:
        """JSON-serialisable per-site stats: count, total, max, mean, outcomes."""
        with self._lock:
            return {
                site: {
                    "count": s.count,
                    "total": round(s.total, 6),
                    "max": round(s.max, 6),
                    "mean": round(s.total / s.count, 6),
                    "outcomes": dict(s.outcomes),
                }
                for site, s in sorted(self._sites.items())
            }


#: Process-wide default wait log (reported in run reports).
WAIT_LOG = WaitLog()


def timed_sleep(
    site: str,
    seconds: float,
    sleep: Callable[[float], Any] = time.sleep,
    log: WaitLog | None = WAIT_LOG,
    clock: Callable[[], float] | None = None,
) -> None:
    """Sleep ``seconds`` via ``sleep`` and record the wait under ``site``.

    Preserves exact sleep durations while giving every sleep call site a stable
    name in :data:`WAIT_LOG`. When ``clock`` is provided, elapsed time on that
    clock is recorded; otherwise ``max(0.0, float(seconds))`` is recorded.
    """
    t0 = clock() if clock is not None else None
    sleep(seconds)
    waited = max(0.0, clock() - t0) if t0 is not None else max(0.0, float(seconds))
    if log is not None:
        log.record(site, waited, "ok")


def _finish_timeout(
    what: str,
    waited: float,
    last_value: Any,
    *,
    fallback_s: float | None,
    sleep: Callable[[float], Any],
    clock: Callable[[], float],
    start: float,
    record: Callable[[str, float, str], Any] | None,
    log: Callable[[str], Any] | None,
) -> None:
    if fallback_s is not None:
        rem = fallback_s - waited
        if rem > 0:
            sleep(rem)
            waited = max(0.0, clock() - start)
        if log is not None:
            log(f"[await] {what}: fallback after {waited:.3f}s (last={last_value!r})")
        if record is not None:
            record(what, waited, "fallback")
        return None
    if record is not None:
        record(what, waited, "timeout")
    raise WaitTimeout(what, waited, last_value)


def _check_timeout_and_poll(timeout: float, poll: float) -> None:
    if timeout < 0:
        raise ValueError(f"timeout must be non-negative, got {timeout}")
    if poll <= 0:
        raise ValueError(f"poll must be positive, got {poll}")


class _Stability:
    """Tracks how long a polled value has stayed the same."""

    def __init__(self, still_for: float) -> None:
        self._still_for = still_for
        self._has_value = False
        self._value: Any = None
        self._stable_until = 0.0

    def reset(self) -> None:
        self._has_value = False

    def settled(self, val: Any, now: float) -> bool:
        """Record `val` read at `now`; True once it has been unchanged for still_for."""
        if not self._has_value or val != self._value:
            self._has_value = True
            self._value = val
            self._stable_until = now + self._still_for
        return now >= self._stable_until

    def next_step(self, step: float, now: float) -> float:
        """Shorten a poll step so it does not oversleep the moment the value settles."""
        if self._has_value:
            return min(step, self._stable_until - now)
        return step


def wait_until(
    pred: Callable[[], T],
    timeout: float,
    *,
    what: str,
    clock: Callable[[], float] = time.monotonic,
    sleep: Callable[[float], Any] = time.sleep,
    poll: float = 0.05,
    fallback_s: float | None = None,
    record: Callable[[str, float, str], Any] | None = None,
    log: Callable[[str], Any] | None = None,
) -> T | None:
    """Poll ``pred()`` until truthy or ``timeout`` elapses.

    Transient exceptions (``OSError``, ``ValueError``, ``RuntimeError``) from
    ``pred`` are treated as "not ready yet" and retained as ``last_value`` for
    diagnostics.

    When ``fallback_s`` is given, timing out does not raise; instead any
    remaining ``fallback_s - waited`` seconds are slept, a fallback event is
    logged/recorded, and ``None`` is returned.
    """
    if timeout < 0:
        raise ValueError(f"timeout must be non-negative, got {timeout}")
    if poll <= 0:
        raise ValueError(f"poll must be positive, got {poll}")

    start = clock()
    deadline = start + timeout
    last_value: Any = None
    while True:
        try:
            val = pred()
        except TRANSIENT_ERRORS as exc:
            last_value = exc
        else:
            if val:
                waited = max(0.0, clock() - start)
                if record is not None:
                    record(what, waited, "ok")
                return val
            last_value = val

        now = clock()
        if now >= deadline:
            return _finish_timeout(
                what,
                max(0.0, now - start),
                last_value,
                fallback_s=fallback_s,
                sleep=sleep,
                clock=clock,
                start=start,
                record=record,
                log=log,
            )
        sleep(min(poll, deadline - now))


def wait_stable(
    read: Callable[[], T],
    *,
    still_for: float,
    timeout: float,
    what: str = "stable value",
    clock: Callable[[], float] = time.monotonic,
    sleep: Callable[[float], Any] = time.sleep,
    poll: float = 0.05,
    fallback_s: float | None = None,
    record: Callable[[str, float, str], Any] | None = None,
    log: Callable[[str], Any] | None = None,
) -> T | None:
    """Poll ``read()`` until its value stays unchanged for ``still_for`` seconds."""
    if still_for < 0:
        raise ValueError(f"still_for must be non-negative, got {still_for}")
    _check_timeout_and_poll(timeout, poll)

    start = clock()
    deadline = start + timeout
    tracker = _Stability(still_for)
    last_value: Any = None
    while True:
        now = clock()
        try:
            val = read()
        except TRANSIENT_ERRORS as exc:
            tracker.reset()
            last_value = exc
        else:
            last_value = val
            if tracker.settled(val, now):
                if record is not None:
                    record(what, max(0.0, now - start), "ok")
                return val

        if now >= deadline:
            return _finish_timeout(
                what,
                max(0.0, now - start),
                last_value,
                fallback_s=fallback_s,
                sleep=sleep,
                clock=clock,
                start=start,
                record=record,
                log=log,
            )
        sleep(tracker.next_step(min(poll, deadline - now), now))
