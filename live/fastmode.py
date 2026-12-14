"""Fast mode: run the live game at ``game.speed`` = N (``speedrun.py --fast N``).

The default run never sends a console command: achievements stay enabled and
``assert_pristine`` audits every log for it (live/DESIGN.md). Fast mode is the
one, flagged exception. It types ``/c game.speed=N`` into the game's console
through the same XTEST input as everything else - the first ``/c`` of a game
only prints "Using Lua console commands will disable achievements. Please
repeat the command to proceed.", the second one runs - and that disables
achievements for this game (a fresh save in the run directory; ~/.factorio is
never touched). The run report then says ``fast: N`` and ``pristine: false``.

**Exact-count inputs run at speed 1.** The drop key hands one item to the
entity under the cursor per press, and auto-repeats while held. Measured on
the live game (live/FAST.md): the game samples keys once per rendered frame
and runs up to N ticks per frame, so at N >= 4 one press hands over 0 or 2
items, never reliably 1 - and an over-fuelled drill leaves the furnace two
steps later without coal (run-20261212-193756 stopped there). So the one
input whose *count* matters is wrapped in :func:`slowed`: speed 1 for the
presses, then back to N, both verified on the tick rate.

Nothing else changes in kind: input stays XTEST, memory reads stay read-only.
The speed is *verified*, not assumed: the tick rate is measured before and
after, and the command is repeated until the game runs faster or the tries
run out (:class:`FastModeError`). Whatever the host could reach is recorded
(``achieved_ups``); below 60·N the bot's game-tick clocks
(live/gameclock.py) keep every wait correct anyway.
"""

from __future__ import annotations

import time
from contextlib import contextmanager
from dataclasses import dataclass, field

from live.awaiting import timed_sleep

TICKS_PER_SECOND = 60
CONSOLE_KEY = "grave"
CONSOLE_OPEN_S = 0.4  # console key -> the input line takes keys
TYPE_SETTLE_S = 0.2  # text typed -> Return
COMMAND_SETTLE_S = 1.0  # Return -> the command has run
MEASURE_S = 2.0  # wall seconds the tick rate is measured over
SPEED_TRIES = 3  # the first /c only asks for confirmation; one spare
MAX_SPEED = 64
SWITCH_MEASURE_S = 0.5  # a speed change inside a run is checked on a shorter sample
SWITCH_SETTLE_S = 0.3  # ... and measured sooner (the measurement is the check)


class FastModeError(RuntimeError):
    """The game did not speed up."""


def validate_speed(speed) -> int | None:
    """`--fast` value -> an int game speed >= 2, or None for the default run."""
    if speed is None:
        return None
    n = int(speed)
    if n == 1:
        return None
    if not 2 <= n <= MAX_SPEED:
        raise ValueError(f"--fast must be between 2 and {MAX_SPEED}, got {speed}")
    return n


def speed_command(speed: int) -> str:
    return f"/c game.speed={int(speed)}"


def reached(ups: float, speed: int) -> bool:
    """Did the game speed up? Halfway from 60 to 60·N counts (the host may cap it)."""
    return ups >= TICKS_PER_SECOND * (1 + (speed - 1) / 2)


def measure_ups(tick, seconds: float = MEASURE_S, wall=time.monotonic, sleep=time.sleep) -> float:
    """Ticks per wall second over `seconds` (0.0 when the game did not move)."""
    w0, k0 = wall(), tick.read()
    timed_sleep("fastmode.measure_ups", seconds, sleep=sleep)
    w1, k1 = wall(), tick.read()
    if w1 <= w0 or k1 <= k0:
        return 0.0
    return (k1 - k0) / (w1 - w0)


def console_command(session, text: str, sleep=time.sleep, settle: float = COMMAND_SETTLE_S) -> None:
    """Type one console command: open the console, type, Return."""
    session.key(CONSOLE_KEY)
    timed_sleep("fastmode.console.open", CONSOLE_OPEN_S, sleep=sleep)
    session.type_text(text)
    timed_sleep("fastmode.console.type", TYPE_SETTLE_S, sleep=sleep)
    session.key("Return")
    timed_sleep("fastmode.console.settle", settle, sleep=sleep)


@dataclass
class FastMode:
    """What fast mode did to the game, for the run report."""

    speed: int
    commands: int = 0
    slowdowns: int = 0  # exact-count inputs run at speed 1 (see slowed())
    ups_before: float = 0.0
    achieved_ups: float = 0.0
    history: list[dict] = field(default_factory=list)

    def report(self) -> dict:
        return {
            "fast": self.speed,
            "pristine": False,
            "fast_mode": {
                "command": speed_command(self.speed),
                "commands_sent": self.commands,
                "slowdowns": self.slowdowns,
                "ups_before": round(self.ups_before, 1),
                "achieved_ups": round(self.achieved_ups, 1),
                "target_ups": TICKS_PER_SECOND * self.speed,
                "boots": self.history,
            },
        }


def set_game_speed(
    session,
    tick,
    speed: int,
    tries: int = SPEED_TRIES,
    measure=measure_ups,
    sleep=time.sleep,
    log=print,
) -> tuple[float, float, int]:
    """Send ``/c game.speed=N`` until the game runs faster.

    Returns (ups before, ups after, commands sent). A save that already has
    the speed (a restart from an autosave of a fast game) is measured first
    and gets no command at all.
    """
    before = measure(tick)
    if reached(before, speed):
        log(f"[fast] the game already runs at {before:.0f} UPS (speed {speed}); no command sent")
        return before, before, 0
    sent = 0
    after = before
    for _ in range(tries):
        console_command(session, speed_command(speed), sleep=sleep)
        sent += 1
        after = measure(tick)
        log(f"[fast] sent {speed_command(speed)!r} ({sent}): {before:.0f} -> {after:.0f} UPS")
        if reached(after, speed):
            return before, after, sent
    raise FastModeError(
        f"game speed {speed} not reached after {sent} commands ({before:.0f} -> {after:.0f} UPS)"
    )


def at_speed(ups: float, speed: int) -> bool:
    """Has a speed change between 1 and `speed` taken effect?

    Inside a run the game is only ever at 1 or at N, so the question is which
    side of 1.5x it is on - not whether the host lets it reach 60·N. On a
    host whose other jobs took 14 of 20 cores (run-20261212-204422), speed 10
    measured 121-162 UPS right after the command had run.
    """
    if speed <= 1:
        return 0 < ups <= TICKS_PER_SECOND * 1.5
    return ups > TICKS_PER_SECOND * 1.5


def switch_speed(
    session,
    tick,
    speed: int,
    tries: int = SPEED_TRIES,
    measure=measure_ups,
    sleep=time.sleep,
    log=print,
    strict: bool = True,
) -> tuple[float, int]:
    """Change the speed of a game that already took a ``/c`` (no confirmation).

    After each command the rate is measured, and measured once more over a
    longer window before the command is sent again (an autosave stalls the
    game for a moment). Returns (measured UPS, commands sent). When the game
    never shows the new speed: :class:`FastModeError` if `strict`, else a
    log line and the last measurement (the command is idempotent and the
    clocks run on ticks whatever the rate).
    """
    ups = 0.0
    for sent in range(1, tries + 1):
        console_command(session, speed_command(speed), sleep=sleep, settle=SWITCH_SETTLE_S)
        for window in (SWITCH_MEASURE_S, 2 * SWITCH_MEASURE_S):
            ups = measure(tick, window)
            if at_speed(ups, speed):
                return ups, sent
        log(f"[fast] {speed_command(speed)!r} ({sent}): the game runs at {ups:.0f} UPS")
    if strict:
        raise FastModeError(
            f"game speed {speed} not reached after {tries} commands ({ups:.0f} UPS)"
        )
    log(f"[fast] speed {speed} not confirmed after {tries} commands ({ups:.0f} UPS); going on")
    return ups, tries


@contextmanager
def slowed(fast: FastMode | None, session, tick, on_speed, log=print, **kw):
    """Run the block at game speed 1, then put the run's speed back.

    `on_speed(speed, ups)` is told every change, so the clocks, the mover and
    the sensors follow. The default run (`fast` None) sends nothing and the
    block runs as it is.

    Slowing down must be confirmed (it raises before the block has done
    anything). Speeding up again never raises: the block has already acted -
    pressed the drop key - and a raise here made the engine retry the step
    and feed the coal twice (run-20261212-204422, m2-0052).
    """
    if fast is None:
        yield
        return
    ups, sent = switch_speed(session, tick, 1, log=log, **kw)
    fast.commands += sent
    fast.slowdowns += 1
    on_speed(1, ups)
    try:
        yield
    finally:
        ups, sent = switch_speed(session, tick, fast.speed, log=log, strict=False, **kw)
        fast.commands += sent
        on_speed(fast.speed, ups)


def apply(fast: FastMode | None, session, tick, log=print, **kw) -> float | None:
    """Put the game at the run's speed; the default run (None) sends nothing.

    Updates `tick.ups` (live/ticksensor.TickSensor.wait sleeps by it) and the
    report record. Returns the achieved UPS, or None for the default run.
    """
    if fast is None:
        return None
    before, after, sent = set_game_speed(session, tick, fast.speed, log=log, **kw)
    fast.commands += sent
    if not fast.history:
        fast.ups_before = before
    fast.achieved_ups = after
    fast.history.append({"ups_before": round(before, 1), "ups": round(after, 1), "sent": sent})
    if hasattr(tick, "ups"):
        tick.ups = after
    return after
