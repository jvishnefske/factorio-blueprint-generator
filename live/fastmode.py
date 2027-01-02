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
The speed is *verified*, not assumed, and on game ticks per wall second
against what a speed-1 game can do (:func:`measure_pace`), not against 60·N:
a loaded host runs a speed-10 game at anything from 18 to 600 UPS, and a
speed-1 game that fell behind catches up in bursts above 60. The answer has
three values - faster than speed 1 can be, steady at 60, or "the host is the
limit" - and the last one is never read as "the command did not run".
Whatever the host could reach is recorded (``achieved_ups``); below 60·N the
bot's game-tick clocks (live/gameclock.py) keep every wait correct anyway.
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
SWITCH_SETTLE_S = 0.3  # a speed change inside a run is measured sooner (that is the check)
# The pace of the game against speed 1 (measure_pace; numbers in live/FAST.md, "Pace").
SPEED1_MAX_UPS = TICKS_PER_SECOND * 1.05  # what a speed-1 game averages at most
SPEED1_BURST_TICKS = 90  # how far ahead of that a catch-up burst takes it (60 measured)
STEADY_SPAN_S = 0.5  # "steady at 60": two spans of this, one after the other ...
STEADY_BAND = 0.1  # ... each within this of 60 UPS
PACE_POLL_S = 0.1
PACE_MIN_S = 1.0  # nothing but "fast" is said before this much was seen
PACE_MAX_S = 5.0  # a game that is neither fast nor steady by then is host-limited
SWITCH_PACE_MAX_S = 3.0  # the same, for a speed change inside a run
FAST = "fast"  # more ticks than a speed-1 game can make: the speed is above 1
NORMAL = "normal"  # steady at 60 UPS: a speed-1 game on a host that keeps up
UNCLEAR = "unclear"  # neither: the host is the limit, the rate says nothing
STALLED = "stalled"  # no tick to speak of (an autosave, a dialog, a wrong counter)
CRAWL_UPS = 10  # under this it is "stalled": the most starved game made 18, a wrong counter 1-6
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
    """Is a rate measured over seconds on a quiet host above speed 1? (Benches.)

    1.5x of 60 UPS over a window of 2 s or more; how close to 60·N the game
    gets is the host's business. The run itself asks :func:`measure_pace`:
    on a loaded host a speed-1 game catching up reads 104 UPS over a second,
    and a starved speed-10 game reads 18-82.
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


@dataclass(frozen=True)
class Pace:
    """Game ticks over wall seconds, and what that says about the game speed."""

    ticks: int
    seconds: float
    verdict: str

    @property
    def ups(self) -> float:
        if self.ticks <= 0 or self.seconds <= 0:
            return 0.0
        return self.ticks / self.seconds


def _steady(samples: list[tuple[float, int]]) -> bool:
    """Do the last two spans of STEADY_SPAN_S both show 60 UPS?"""
    rates = []
    end_t, end_k = samples[-1]
    for t, k in reversed(samples[:-1]):
        if end_t - t >= STEADY_SPAN_S:
            rates.append((end_k - k) / (end_t - t))
            if len(rates) == 2:
                break
            end_t, end_k = t, k
    return len(rates) == 2 and all(
        abs(rate - TICKS_PER_SECOND) <= STEADY_BAND * TICKS_PER_SECOND for rate in rates
    )


def judge_pace(
    samples: list[tuple[float, int]], want_slow: bool = False, final: bool = False
) -> str | None:
    """What (wall seconds, ticks) readings since the first say, or None: look on.

    A speed-1 game makes 60 ticks a second, and when the host held it up it
    catches up: its count never runs more than a bounded burst ahead of 60·t
    (live, with the game pinned to one CPU shared with 32 busy loops at load
    234: 60 ticks ahead at most, while 1 s windows read 6-104 UPS). So

    - more ticks than ``SPEED1_MAX_UPS·t + SPEED1_BURST_TICKS`` is a game
      above speed 1 (:data:`FAST`), however far below 60·N the host keeps it;
    - two spans in a row at 60 UPS is a speed-1 game on a host that keeps up
      (:data:`NORMAL`): a starved game of any speed is not that even;
    - anything else is the host (:data:`UNCLEAR`). A speed-10 game starved
      that far ran at 18-55 UPS and a speed-1 game beside it at 57-62, in
      windows of 0-165: the rate cannot tell them apart, so it is not asked.

    `want_slow` is the check after slowing down, where "not fast" is the
    answer wanted: it is given as soon as PACE_MIN_S was seen and the tick
    moved no faster than speed 1 averages. A count inside the burst allowance
    is looked at to the end, since a starved fast game is there too.
    """
    t, k = samples[-1]
    if t > 0 and k > SPEED1_MAX_UPS * t + SPEED1_BURST_TICKS:
        return FAST
    if t < PACE_MIN_S and not final:
        return None
    if _steady(samples):
        return NORMAL
    if want_slow and 0 < k <= SPEED1_MAX_UPS * t:
        return UNCLEAR
    if not final:
        return None
    return UNCLEAR if t > 0 and k >= CRAWL_UPS * t else STALLED


def pace_of(ups: float, seconds: float = PACE_MAX_S) -> Pace:
    """The pace of a game seen running evenly at `ups` for `seconds`."""
    steps = max(1, round(seconds / PACE_POLL_S))
    samples = [(i * PACE_POLL_S, int(i * PACE_POLL_S * ups)) for i in range(steps + 1)]
    verdict = judge_pace(samples, final=True) or STALLED  # final: never None
    return Pace(samples[-1][1], samples[-1][0], verdict)


def measure_pace(
    tick,
    want_slow: bool = False,
    max_s: float = PACE_MAX_S,
    wall=time.monotonic,
    sleep=time.sleep,
) -> Pace:
    """Watch the tick until its pace against speed 1 is known (:func:`judge_pace`).

    A game well above speed 1 answers on the first or second look (0.1-0.2 s
    at 600 UPS); a steady speed-1 game after PACE_MIN_S; a starved one gets
    `max_s` to show more ticks than speed 1 can make before it is "unclear".
    """
    w0, k0 = wall(), tick.read()
    samples = [(0.0, 0)]
    looks = int(max_s / PACE_POLL_S) + 1  # a wall clock that stands still ends here
    while True:
        timed_sleep("fastmode.pace", PACE_POLL_S, sleep=sleep)
        samples.append((wall() - w0, tick.read() - k0))
        final = samples[-1][0] >= max_s or len(samples) > looks
        verdict = judge_pace(samples, want_slow=want_slow, final=final)
        if verdict is not None:
            return Pace(samples[-1][1], samples[-1][0], verdict)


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


def _set_game_speed(session, tick, speed, tries, pace, sleep, log) -> tuple[Pace, Pace, int]:
    before = pace(tick)
    if before.verdict == FAST:
        log(
            f"[fast] the game already runs at {before.ups:.0f} UPS (speed {speed}); no command sent"
        )
        return before, before, 0
    sent = taken = 0
    after = before
    for _ in range(tries):
        taken += bool(
            console_command(session, speed_command(speed), sleep=sleep, log=log, tick=tick)
        )
        sent += 1
        after = pace(tick)
        log(
            f"[fast] sent {speed_command(speed)!r} ({sent}): "
            f"{before.ups:.0f} -> {after.ups:.0f} UPS ({after.verdict})"
        )
        if after.verdict == FAST:
            return before, after, sent
    if after.verdict == UNCLEAR and taken >= 2:
        # Confirmation and command both went in, and this is not a steady
        # speed-1 game: the host is the limit, not the command.
        log(
            f"[fast] speed {speed} commanded {taken} times; the host shows {after.ups:.0f} UPS, "
            "unsteady: too loaded to show the speed. Going on, unconfirmed"
        )
        return before, after, sent
    raise FastModeError(
        f"game speed {speed} not reached after {sent} commands "
        f"({before.ups:.0f} -> {after.ups:.0f} UPS, {after.verdict})"
    )


def set_game_speed(
    session,
    tick,
    speed: int,
    tries: int = SPEED_TRIES,
    pace=measure_pace,
    sleep=time.sleep,
    log=print,
) -> tuple[float, float, int]:
    """Send ``/c game.speed=N`` until the game runs faster than speed 1 can.

    Returns (ups before, ups after, commands sent). A save that already has
    the speed (a restart from an autosave of a fast game) is measured first
    and gets no command at all.

    On a host too loaded to show any speed (:data:`UNCLEAR`) the commands are
    still sent, and when the console took at least two of them - the first
    ``/c`` of a game only asks for confirmation - the boot goes on,
    unconfirmed. :class:`FastModeError` is for a game that holds the speed-1
    pace, stands still, or never took the command.
    """
    before, after, sent = _set_game_speed(session, tick, speed, tries, pace, sleep, log)
    return before.ups, after.ups, sent


def switch_speed(
    session,
    tick,
    speed: int,
    tries: int = SPEED_TRIES,
    pace=measure_pace,
    sleep=time.sleep,
    log=print,
    strict: bool = True,
) -> tuple[float, int]:
    """Change the speed of a game that already took a ``/c`` (no confirmation).

    After each command the pace is measured (:func:`measure_pace`; a stall -
    an autosave - is waited out inside it). Going down to 1, a steady 60
    counts, and so does anything that moves no faster than speed 1 can once
    the console was seen taking the command. Going up to N, more
    ticks than speed 1 can make counts, and so does a host that shows no
    speed at all once the console was seen taking the command: sending it
    again would prove nothing (run-20270101-190121 read 59 and 82 UPS right
    after ``game.speed=10``). Returns (measured UPS, commands sent). When the
    game never shows the new speed: :class:`FastModeError` if `strict`, else
    a log line and the last measurement (the command is idempotent and the
    clocks run on ticks whatever the rate).
    """
    seen = Pace(0, 0.0, STALLED)
    for sent in range(1, tries + 1):
        taken = console_command(
            session, speed_command(speed), sleep=sleep, settle=SWITCH_SETTLE_S, log=log, tick=tick
        )
        if speed <= 1:
            seen = pace(tick, want_slow=True, max_s=SWITCH_PACE_MAX_S)
            if seen.verdict == NORMAL or (seen.verdict == UNCLEAR and taken):
                return seen.ups, sent
        else:
            seen = pace(tick, max_s=SWITCH_PACE_MAX_S)
            if seen.verdict == FAST:
                return seen.ups, sent
            if seen.verdict == UNCLEAR and taken:
                log(
                    f"[fast] {speed_command(speed)!r} ({sent}) taken; the host shows "
                    f"{seen.ups:.0f} UPS, unsteady: too loaded to show the speed"
                )
                return seen.ups, sent
        log(
            f"[fast] {speed_command(speed)!r} ({sent}): "
            f"the game runs at {seen.ups:.0f} UPS ({seen.verdict})"
        )
    if strict:
        raise FastModeError(
            f"game speed {speed} not reached after {tries} commands "
            f"({seen.ups:.0f} UPS, {seen.verdict})"
        )
    log(
        f"[fast] speed {speed} not confirmed after {tries} commands "
        f"({seen.ups:.0f} UPS, {seen.verdict}); going on"
    )
    return seen.ups, tries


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


def apply(
    fast: FastMode | None,
    session,
    tick,
    log=print,
    tries: int = SPEED_TRIES,
    pace=measure_pace,
    sleep=time.sleep,
) -> float | None:
    """Put the game at the run's speed; the default run (None) sends nothing.

    Updates `tick.ups` (live/ticksensor.TickSensor.wait sleeps by it) and the
    report record. Returns the achieved UPS, or None for the default run.
    """
    if fast is None:
        return None
    before, after, sent = _set_game_speed(session, tick, fast.speed, tries, pace, sleep, log)
    fast.commands += sent
    if not fast.history:
        fast.ups_before = before.ups
    fast.achieved_ups = after.ups
    fast.history.append(
        {
            "ups_before": round(before.ups, 1),
            "ups": round(after.ups, 1),
            "sent": sent,
            "pace": after.verdict,
        }
    )
    if hasattr(tick, "ups"):
        tick.ups = after.ups
    return after.ups
