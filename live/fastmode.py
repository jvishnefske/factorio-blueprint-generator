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
CONSOLE_TRIES = 3  # presses of the console key / Return / Escape before giving up
CONSOLE_POLL_S = 1.0  # how long a press may take to show on the screen
CONSOLE_POLL_STEP_S = 0.1
SAVE_WAIT_S = 30.0  # how long a blocking autosave may hold the Return back
TICK_POLL_S = 0.05
TICK_RUNS_S = 0.1  # the tick must be seen advancing across this much wall time


class FastModeError(RuntimeError):
    """The game did not speed up."""


class ConsoleError(FastModeError):
    """The console did not open, or could not be closed again."""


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
    """Did the game speed up? Anything a speed-1 game cannot do counts.

    A game at speed 1 never runs above 60 UPS, so 1.5x is proof the command
    ran; how close to 60·N it gets is the host's business. (Halfway to 60·N
    was the bar until a host at load 50 on 20 cores ran a speed-10 save at
    131-208 UPS and the boot refused it: "game speed 10 not reached".)
    """
    return ups >= TICKS_PER_SECOND * 1.5


def measure_ups(tick, seconds: float = MEASURE_S, wall=time.monotonic, sleep=time.sleep) -> float:
    """Ticks per wall second over `seconds` (0.0 when the game did not move)."""
    w0, k0 = wall(), tick.read()
    timed_sleep("fastmode.measure_ups", seconds, sleep=sleep)
    w1, k1 = wall(), tick.read()
    if w1 <= w0 or k1 <= k0:
        return 0.0
    return (k1 - k0) / (w1 - w0)


def console_state(session) -> bool | None:
    """Is the console's input line open? None when the session cannot tell.

    The console is not a GUI to the game (memory reads the world view with it
    open), so the session looks at the screen (live/driver.GameSession.console_open).
    """
    probe = getattr(session, "console_open", None)
    if probe is None:
        return None
    seen = probe()
    return None if seen is None else bool(seen)


def _console_reaches(session, want: bool, sleep, timeout: float = CONSOLE_POLL_S) -> bool | None:
    """Poll until the console is `want` (open/closed); the last reading."""
    seen = console_state(session)
    waited = 0.0
    while seen is not None and seen is not want and waited < timeout:
        timed_sleep("fastmode.console.poll", CONSOLE_POLL_STEP_S, sleep=sleep)
        waited += CONSOLE_POLL_STEP_S
        seen = console_state(session)
    return seen


def close_console(session, sleep=time.sleep, log=print, tries: int = CONSOLE_TRIES) -> None:
    """Escape out of an open console (its text is dropped); raise if it stays."""
    for _ in range(tries):
        if not console_state(session):  # closed, or a session that cannot tell
            return
        session.key("Escape")
        _console_reaches(session, False, sleep)
    if console_state(session):
        raise ConsoleError(f"the console is still open after {tries} Escapes")


def open_console(session, sleep=time.sleep, log=print, tries: int = CONSOLE_TRIES) -> bool:
    """Open an *empty* console line and see it open; False if it never opened.

    The console key toggles (live spike, run-20270101-103430's autosave): on
    a line a lost Return left open it closes the line, and the command is
    then typed into the world as key presses - E opens the character screen,
    the letters walk. So a line that is already open is closed first (Escape
    drops its text), and nothing is typed until the line is seen open.
    """
    if console_state(session):
        log("[fast] the console was left open; closing it before the command")
        close_console(session, sleep=sleep, log=log)
    for attempt in range(1, tries + 1):
        session.key(CONSOLE_KEY)
        timed_sleep("fastmode.console.open", CONSOLE_OPEN_S, sleep=sleep)
        seen = _console_reaches(session, True, sleep)
        if seen is None or seen:
            return True
        log(f"[fast] the console did not open (try {attempt}/{tries})")
    return False


def game_runs(tick, sleep=time.sleep, timeout: float = SAVE_WAIT_S) -> bool | None:
    """Wait until the simulation is seen running. False: it stood still for
    `timeout`. None: this tick cannot be read, so there is nothing to wait on.

    "Running" is the tick advancing on two looks at least TICK_RUNS_S apart:
    the game has then read its input and updated since the first look.
    """
    try:
        last = tick.read()
        waited, moved_at = 0.0, None
        while waited < timeout:
            timed_sleep("fastmode.console.tick", TICK_POLL_S, sleep=sleep)
            waited += TICK_POLL_S
            now = tick.read()
            if now != last:
                if moved_at is not None and waited - moved_at >= TICK_RUNS_S:
                    return True
                moved_at = waited if moved_at is None else moved_at
                last = now
    except (OSError, RuntimeError, AttributeError):
        return None
    return False


def console_command(
    session,
    text: str,
    sleep=time.sleep,
    settle: float = COMMAND_SETTLE_S,
    log=print,
    tick=None,
) -> bool:
    """Type one console command: open the console, type, Return - each seen.

    A session that can see the console (``console_open``) is asked before the
    text is typed and after the Return. A Return that did not register is
    pressed again (the text is still in the line). True when the line took
    the command; False when it never opened or never took the Return - it is
    then closed with Escape, so the keys are the game's again. A line that
    cannot be closed is a :class:`ConsoleError`: every later key would be
    typed into it (run-20261214-181058, m5-0456).

    With a `tick`, the Return waits until the simulation is seen running
    after the text was typed. While an autosave blocks the game the line
    still takes text and Return, but the key presses are kept for the next
    update - and if the line is closed by then, that update reads them as
    controls: "game.speed" opened the map (M) and the ghost-cursor picker (E)
    and the run stood still in remote view (run-20270101-190121, m5-0779;
    run.mp4 at 1:48:35). An update with the line still open drops them.
    """
    if not open_console(session, sleep=sleep, log=log):
        log(f"[fast] the console never opened; {text!r} not sent")
        return False
    session.type_text(text)
    timed_sleep("fastmode.console.type", TYPE_SETTLE_S, sleep=sleep)
    if tick is not None and game_runs(tick, sleep=sleep) is False:
        log(f"[fast] the tick stood still for {SAVE_WAIT_S:.0f} s with {text!r} typed: Return now")
    for attempt in range(1, CONSOLE_TRIES + 1):
        session.key("Return")
        if not _console_reaches(session, False, sleep):
            timed_sleep("fastmode.console.settle", settle, sleep=sleep)
            return True
        log(f"[fast] Return did not close the console (try {attempt}/{CONSOLE_TRIES})")
    close_console(session, sleep=sleep, log=log)
    log(f"[fast] the console never took Return; closed it with Escape, {text!r} not sent")
    return False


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
        console_command(session, speed_command(speed), sleep=sleep, log=log, tick=tick)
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
        console_command(
            session, speed_command(speed), sleep=sleep, settle=SWITCH_SETTLE_S, log=log, tick=tick
        )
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
