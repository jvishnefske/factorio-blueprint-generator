"""Unit tests for fast mode (live/fastmode.py) and the rig's use of it (live/rig.py).

The console is a recording fake session and the game a fake whose tick rate
reacts to the commands typed into it. No game, no X server, no real sleeps.
"""

import functools
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from live import fastmode  # noqa: E402
from live.fastmode import FastMode, FastModeError  # noqa: E402
from live.gameclock import GameClock  # noqa: E402


class Recorder:
    """Records every attribute anyone touches and every call made through it."""

    def __init__(self):
        self.calls = []

    def __getattr__(self, name):
        if name.startswith("__"):
            raise AttributeError(name)
        self.calls.append(("get", name))

        def call(*args, **kw):
            self.calls.append((name, args, kw))

        return call


class Console:
    """A game console: `/c game.speed=N` runs on the `confirm_after`-th time.

    The first /c of a game only prints the achievements warning; the game's
    rate is `base_ups` until the command has run, then `fast_ups`.
    """

    def __init__(self, base_ups=60.0, fast_ups=480.0, confirm_after=2):
        self.calls = []
        self.typed = []
        self.base_ups = base_ups
        self.fast_ups = fast_ups
        self.confirm_after = confirm_after

    def key(self, name):
        self.calls.append(("key", name))

    def type_text(self, text):
        self.calls.append(("type_text", text))
        if text.startswith("/c game.speed="):
            self.typed.append(text)

    @property
    def ups(self):
        if self.confirm_after is not None and len(self.typed) >= self.confirm_after:
            return self.fast_ups
        return self.base_ups

    def measure(self, tick):
        return self.ups


class Tick:
    """A tick counter of a running game: every look finds it further on."""

    def __init__(self, value=1000):
        self.value = value
        self.ups = 60.0

    def read(self):
        self.value += 1
        return self.value - 1


def quiet(*_):
    return None


# -- the pure helpers ------------------------------------------------------------


@pytest.mark.parametrize(
    ("given", "want"),
    [(None, None), (1, None), ("1", None), (2, 2), ("8", 8), (8.0, 8), (64, 64)],
)
def test_validate_speed_turns_the_flag_into_a_speed_or_the_default(given, want):
    assert fastmode.validate_speed(given) == want


@pytest.mark.parametrize("bad", [0, -1, 65, 1000])
def test_validate_speed_refuses_values_out_of_range(bad):
    with pytest.raises(ValueError, match="between 2 and 64"):
        fastmode.validate_speed(bad)


def test_validate_speed_refuses_something_that_is_not_a_number():
    with pytest.raises(ValueError):
        fastmode.validate_speed("fast")


def test_speed_command_is_the_lua_console_line():
    assert fastmode.speed_command(8) == "/c game.speed=8"
    assert fastmode.speed_command(4.0) == "/c game.speed=4"


def test_reached_wants_more_than_a_speed_one_game_can_do():
    assert fastmode.reached(90.0, 8)
    assert not fastmode.reached(89.9, 8)
    assert fastmode.reached(90.0, 2) and not fastmode.reached(89.0, 2)
    assert not fastmode.reached(60.0, 8)
    assert fastmode.reached(480.0, 8)
    # a host at load 50: a speed-10 save measured 131-208 UPS and the boot refused it
    assert fastmode.reached(131.0, 10)


class Wall:
    def __init__(self):
        self.now = 0.0
        self.slept = []

    def __call__(self):
        return self.now

    def sleep(self, seconds):
        self.slept.append(seconds)
        self.now += seconds


class RunningTick:
    """A tick at `ups` per fake wall second."""

    def __init__(self, wall, ups):
        self.wall = wall
        self.ups = ups

    def read(self):
        return 1000 + int(self.wall.now * self.ups)


def test_measure_ups_is_ticks_per_wall_second_over_the_window():
    wall = Wall()
    ups = fastmode.measure_ups(RunningTick(wall, 480), seconds=2.0, wall=wall, sleep=wall.sleep)
    assert ups == pytest.approx(480.0)
    assert wall.slept == [2.0]


def test_measure_ups_defaults_to_the_measure_window():
    wall = Wall()
    fastmode.measure_ups(RunningTick(wall, 60), wall=wall, sleep=wall.sleep)
    assert wall.slept == [fastmode.MEASURE_S]


def test_measure_ups_is_zero_for_a_frozen_game_a_reset_counter_or_no_time():
    wall = Wall()
    assert fastmode.measure_ups(RunningTick(wall, 0), 1.0, wall=wall, sleep=wall.sleep) == 0.0

    reads = iter([5000, 100])  # a reloaded save: the counter went back

    class Back:
        def read(self):
            return next(reads)

    assert fastmode.measure_ups(Back(), 1.0, wall=wall, sleep=wall.sleep) == 0.0
    stopped = Wall()  # the wall clock did not move
    tick = RunningTick(Wall(), 60)
    assert fastmode.measure_ups(tick, 1.0, wall=stopped, sleep=lambda s: None) == 0.0


def test_console_command_opens_the_console_types_and_presses_return():
    session, slept = Console(), []
    fastmode.console_command(session, "/c game.speed=8", sleep=slept.append)
    assert session.calls == [
        ("key", "grave"),
        ("type_text", "/c game.speed=8"),
        ("key", "Return"),
    ]
    assert slept == [fastmode.CONSOLE_OPEN_S, fastmode.TYPE_SETTLE_S, fastmode.COMMAND_SETTLE_S]


# -- set_game_speed ------------------------------------------------------------------


def test_a_save_that_already_runs_fast_gets_no_command():
    """A restart of a fast run loads an autosave that keeps game.speed."""
    console = Console(base_ups=480.0)
    said = []
    got = fastmode.set_game_speed(
        console, Tick(), 8, measure=console.measure, sleep=quiet, log=said.append
    )
    assert got == (480.0, 480.0, 0)
    assert console.calls == []
    assert any("no command sent" in line for line in said)


def test_the_first_command_only_asks_for_confirmation_so_a_second_is_sent():
    console = Console(confirm_after=2)
    said = []
    got = fastmode.set_game_speed(
        console, Tick(), 8, measure=console.measure, sleep=quiet, log=said.append
    )
    assert got == (60.0, 480.0, 2)
    assert console.typed == ["/c game.speed=8", "/c game.speed=8"]
    assert console.calls.count(("key", "grave")) == 2
    assert len(said) == 2 and "60 -> 60 UPS" in said[0] and "60 -> 480 UPS" in said[1]


def test_a_host_that_caps_far_below_the_target_is_accepted():
    console = Console(fast_ups=131.0, confirm_after=1)
    got = fastmode.set_game_speed(
        console, Tick(), 8, measure=console.measure, sleep=quiet, log=quiet
    )
    assert got == (60.0, 131.0, 1)


def test_a_game_that_never_speeds_up_is_a_fast_mode_error():
    console = Console(confirm_after=None)
    with pytest.raises(FastModeError, match=r"game speed 8 not reached after 3 commands"):
        fastmode.set_game_speed(console, Tick(), 8, measure=console.measure, sleep=quiet, log=quiet)
    assert len(console.typed) == fastmode.SPEED_TRIES


def test_the_number_of_tries_is_bounded_by_the_caller():
    console = Console(confirm_after=None)
    with pytest.raises(FastModeError, match="after 5 commands"):
        fastmode.set_game_speed(
            console, Tick(), 4, tries=5, measure=console.measure, sleep=quiet, log=quiet
        )
    assert len(console.typed) == 5


# -- the report record and apply() ---------------------------------------------------


def test_a_fresh_fast_mode_report_says_fast_and_not_pristine():
    report = FastMode(8).report()
    assert report["fast"] == 8 and report["pristine"] is False
    assert report["fast_mode"] == {
        "command": "/c game.speed=8",
        "commands_sent": 0,
        "slowdowns": 0,
        "ups_before": 0.0,
        "achieved_ups": 0.0,
        "target_ups": 480,
        "boots": [],
    }


def test_the_default_run_sends_no_console_command_at_all():
    """apply(None, ...) - the default run - must not touch the session, the
    tick or the log: no key, no typed text, not even a measurement."""
    session, tick, log = Recorder(), Recorder(), Recorder()
    assert fastmode.apply(None, session, tick, log=log) is None
    assert session.calls == []
    assert tick.calls == []
    assert log.calls == []


def test_apply_puts_the_game_at_speed_and_records_it():
    console, tick, fast = Console(), Tick(), FastMode(8)
    got = fastmode.apply(fast, console, tick, log=quiet, measure=console.measure, sleep=quiet)
    assert got == 480.0
    assert tick.ups == 480.0  # TickSensor.wait sleeps by it
    assert fast.commands == 2 and fast.ups_before == 60.0 and fast.achieved_ups == 480.0
    assert fast.history == [{"ups_before": 60.0, "ups": 480.0, "sent": 2}]
    report = fast.report()["fast_mode"]
    assert report["commands_sent"] == 2 and report["achieved_ups"] == 480.0
    assert report["boots"] == fast.history


def test_apply_after_a_restart_measures_and_keeps_the_first_boots_baseline():
    fast = FastMode(8)
    first = Console()
    fastmode.apply(fast, first, Tick(), log=quiet, measure=first.measure, sleep=quiet)
    restarted = Console(base_ups=470.0)  # the autosave keeps the speed
    got = fastmode.apply(fast, restarted, Tick(), log=quiet, measure=restarted.measure, sleep=quiet)
    assert got == 470.0 and restarted.calls == []
    assert fast.commands == 2 and fast.ups_before == 60.0 and fast.achieved_ups == 470.0
    assert fast.history[-1] == {"ups_before": 470.0, "ups": 470.0, "sent": 0}
    assert len(fast.history) == 2


def test_apply_leaves_a_tick_without_a_rate_alone():
    console = Console()
    bare = object()  # no `ups` attribute (and none can be set)
    assert (
        fastmode.apply(FastMode(2), console, bare, log=quiet, measure=console.measure, sleep=quiet)
        == 480.0
    )


def test_apply_passes_the_failure_on():
    console = Console(confirm_after=None)
    fast = FastMode(8)
    with pytest.raises(FastModeError):
        fastmode.apply(fast, console, Tick(), log=quiet, measure=console.measure, sleep=quiet)
    assert fast.history == [] and fast.commands == 0


# -- the rig (live/rig.py) without a game ----------------------------------------------


def make_rig(tmp_path, fast=None):
    from live.rig import LiveRig

    return LiveRig(tmp_path, display=":199", log=quiet, fast=fast)


def test_the_default_rig_runs_at_speed_one_and_apply_speed_sends_nothing(tmp_path):
    rig = make_rig(tmp_path)
    assert rig.fast is None and rig.speed == 1
    assert isinstance(rig.clock, GameClock) and rig.clock.speed == 1.0
    rig.session, rig.tick = Recorder(), Recorder()
    assert rig.apply_speed() is None
    assert rig.session.calls == [] and rig.tick.calls == []


def test_a_fast_rig_sends_the_command_until_the_game_speeds_up(tmp_path, monkeypatch):
    console = Console(base_ups=60.0, fast_ups=240.0, confirm_after=2)
    monkeypatch.setattr(
        fastmode, "apply", functools.partial(fastmode.apply, measure=console.measure, sleep=quiet)
    )
    fast = FastMode(4)
    rig = make_rig(tmp_path, fast=fast)
    assert rig.speed == 4 and rig.clock.speed == 4.0
    rig.session, rig.tick = console, Tick()
    assert rig.apply_speed() == 240.0
    assert console.typed == ["/c game.speed=4"] * 2
    assert fast.commands == 2 and rig.tick.ups == 240.0


def test_the_rig_clock_reads_whichever_tick_sensor_the_rig_has(tmp_path):
    rig = make_rig(tmp_path)
    with pytest.raises(OSError, match="no tick sensor"):
        rig._read_tick()
    assert rig.clock.game() >= 0.0  # no sensor yet: the clock still answers
    rig.tick = Tick(4321)
    assert rig._read_tick() == 4321


# -- slowing down for exact-count inputs --------------------------------------------


class SpeedConsole:
    """A game that already took its /c: every speed command runs at once."""

    def __init__(self, speed=8, ignore=0):
        self.speed = speed
        self.typed = []
        self.calls = []
        self.ignore = ignore  # this many commands are lost (a console that did not open)

    def key(self, name):
        self.calls.append(("key", name))

    def type_text(self, text):
        self.calls.append(("type_text", text))
        self.typed.append(text)
        if self.ignore:
            self.ignore -= 1
            return
        self.speed = int(text.rsplit("=", 1)[1])

    def measure(self, tick, seconds=None):
        return 60.0 * self.speed


@pytest.mark.parametrize(
    ("ups", "speed", "want"),
    [
        (60, 1, True),
        (75, 1, True),
        (0, 1, False),
        (480, 1, False),
        (480, 8, True),
        (60, 8, False),
        (150, 10, True),  # a starved host: the command ran, the game cannot keep up
        (95, 2, True),
        (85, 2, False),
    ],
)
def test_at_speed_reads_a_speed_change_either_way(ups, speed, want):
    assert fastmode.at_speed(ups, speed) is want


def test_switch_speed_goes_down_and_up_and_retries_a_lost_command():
    console = SpeedConsole(speed=8, ignore=1)
    ups, sent = fastmode.switch_speed(
        console, Tick(), 1, measure=console.measure, sleep=quiet, log=quiet
    )
    assert (ups, sent) == (60.0, 2) and console.speed == 1
    ups, sent = fastmode.switch_speed(
        console, Tick(), 8, measure=console.measure, sleep=quiet, log=quiet
    )
    assert (ups, sent) == (480.0, 1)


def test_switch_speed_gives_up_loudly():
    console = SpeedConsole(speed=8, ignore=99)
    with pytest.raises(FastModeError, match="speed 1 not reached after 3"):
        fastmode.switch_speed(console, Tick(), 1, measure=console.measure, sleep=quiet, log=quiet)


def test_slowed_runs_the_block_at_speed_one_and_restores_the_run_speed():
    console = SpeedConsole(speed=8)
    fast = FastMode(8)
    seen = []
    with fastmode.slowed(
        fast,
        console,
        Tick(),
        lambda speed, ups: seen.append((speed, ups)),
        log=quiet,
        measure=console.measure,
        sleep=quiet,
    ):
        assert console.speed == 1
    assert console.speed == 8
    assert seen == [(1, 60.0), (8, 480.0)]
    assert console.typed == ["/c game.speed=1", "/c game.speed=8"]
    assert fast.slowdowns == 1 and fast.commands == 2


def _fail_the_block():
    raise RuntimeError("boom")


def test_slowed_restores_the_speed_even_when_the_block_fails():
    console = SpeedConsole(speed=6)
    with (
        pytest.raises(RuntimeError, match="boom"),
        fastmode.slowed(
            FastMode(6),
            console,
            Tick(),
            lambda *_: None,
            log=quiet,
            measure=console.measure,
            sleep=quiet,
        ),
    ):
        _fail_the_block()
    assert console.speed == 6


def test_slowed_in_the_default_run_sends_nothing():
    session, tick = Recorder(), Recorder()
    ran = []
    with fastmode.slowed(None, session, tick, lambda *_: ran.append("speed")):
        ran.append("block")
    assert ran == ["block"]
    assert session.calls == [] and tick.calls == []


def test_the_rig_follows_a_speed_change_and_its_precise_context(tmp_path, monkeypatch):
    console = SpeedConsole(speed=4)
    monkeypatch.setattr(
        fastmode,
        "switch_speed",
        functools.partial(fastmode.switch_speed, measure=console.measure, sleep=quiet),
    )
    rig = make_rig(tmp_path, fast=FastMode(4))

    class Part:
        speed = 4

    rig.session, rig.tick, rig.suite, rig.mover = console, Tick(), Part(), Part()
    with rig.precise():
        assert rig.clock.speed == 1.0 and rig.suite.speed == 1 and rig.mover.speed == 1
        assert rig.tick.ups == 60.0
    assert rig.clock.speed == 4.0 and rig.suite.speed == 4 and rig.mover.speed == 4
    assert rig.tick.ups == 240.0 and console.typed == ["/c game.speed=1", "/c game.speed=4"]


def test_the_default_rig_precise_context_sends_nothing(tmp_path):
    rig = make_rig(tmp_path)
    rig.session, rig.tick = Recorder(), Recorder()
    with rig.precise():
        pass
    assert rig.session.calls == [] and rig.tick.calls == []
    rig.on_speed(1, 0.0)  # a zero rate never overwrites the sensor's
    assert rig.clock.speed == 1.0


def test_a_speed_switch_inside_a_run_settles_briefly_and_lets_the_measurement_check_it():
    console, slept = SpeedConsole(speed=8), []
    fastmode.switch_speed(
        console, Tick(), 1, measure=console.measure, sleep=slept.append, log=quiet
    )
    assert slept == [
        fastmode.CONSOLE_OPEN_S,
        fastmode.TYPE_SETTLE_S,
        *[fastmode.TICK_POLL_S] * 3,  # Return waits until the tick is seen running
        fastmode.SWITCH_SETTLE_S,
    ]
    assert fastmode.SWITCH_SETTLE_S < fastmode.COMMAND_SETTLE_S


def test_a_stalled_first_window_is_measured_again_before_the_command_is_resent():
    console = SpeedConsole(speed=1)
    readings = iter([30.0, 600.0])  # an autosave stalls the first window
    ups, sent = fastmode.switch_speed(
        console, Tick(), 10, measure=lambda tick, s: next(readings), sleep=quiet, log=quiet
    )
    assert (ups, sent) == (600.0, 1) and console.typed == ["/c game.speed=10"]


def test_a_lenient_switch_that_never_confirms_logs_and_goes_on():
    console = SpeedConsole(speed=1, ignore=99)
    logs = []
    ups, sent = fastmode.switch_speed(
        console, Tick(), 10, measure=console.measure, sleep=quiet, log=logs.append, strict=False
    )
    assert (ups, sent) == (60.0, fastmode.SPEED_TRIES)
    assert "not confirmed" in logs[-1] and "going on" in logs[-1]


def test_slowed_never_raises_after_the_block_has_acted():
    """Restoring the speed is lenient: a raise there made the engine retry the
    step and feed the coal twice (run-20261212-204422, m2-0052-insert)."""

    class Starved(SpeedConsole):
        def type_text(self, text):
            super().type_text(text)
            if text.endswith("=10"):
                self.ignore = 99  # the restore is never seen

    console = Starved(speed=10)
    seen, ran = [], []
    with fastmode.slowed(
        FastMode(10),
        console,
        Tick(),
        lambda speed, ups: seen.append((speed, ups)),
        log=quiet,
        measure=console.measure,
        sleep=quiet,
    ):
        ran.append("drop")
    assert ran == ["drop"]
    assert seen[0] == (1, 60.0) and seen[-1][0] == 10  # the run goes on at its speed


def test_slowed_raises_before_the_block_when_it_cannot_slow_down():
    console = SpeedConsole(speed=10, ignore=99)
    ran = []
    with (
        pytest.raises(FastModeError),
        fastmode.slowed(
            FastMode(10),
            console,
            Tick(),
            lambda *_: None,
            log=quiet,
            measure=console.measure,
            sleep=quiet,
        ),
    ):
        ran.append("drop")
    assert ran == []


# -- the console is seen open and seen closed (card t_1017d233) ------------------------


class ScreenConsole:
    """A game whose console line the session can see, with keys that get lost.

    The console key toggles the line, Return runs its text and closes it,
    Escape closes it and drops the text - what the live game does. Text typed
    with the line closed goes to the world as key presses (`world_keys`).
    """

    def __init__(self, speed=8, lose_open=0, lose_return=0, lose_escape=0, left_open=None):
        self.speed = speed
        self.open = left_open is not None
        self.line = left_open or ""
        self.lose_open, self.lose_return, self.lose_escape = lose_open, lose_return, lose_escape
        self.ran, self.world_keys, self.calls = [], [], []

    def console_open(self):
        return self.open

    def key(self, name):
        self.calls.append(("key", name))
        if name == "grave":
            if self.lose_open:
                self.lose_open -= 1
            else:
                self.open, self.line = not self.open, ""
        elif name == "Return" and self.open:
            if self.lose_return:
                self.lose_return -= 1
            else:
                self.ran.append(self.line)
                self.speed = int(self.line.rsplit("=", 1)[1])
                self.open, self.line = False, ""
        elif name == "Escape" and self.open:
            if self.lose_escape:
                self.lose_escape -= 1
            else:
                self.open, self.line = False, ""

    def type_text(self, text):
        self.calls.append(("type_text", text))
        if self.open:
            self.line += text
        else:
            self.world_keys.append(text)

    def measure(self, tick, seconds=None):
        return 60.0 * self.speed


def test_console_state_is_unknown_for_a_session_that_cannot_see_the_console():
    assert fastmode.console_state(object()) is None
    assert fastmode.console_state(Recorder()) is None  # a probe that answers None
    assert fastmode.console_state(ScreenConsole()) is False
    assert fastmode.console_state(ScreenConsole(left_open="x")) is True


def test_a_lost_return_is_pressed_again_and_the_command_runs_once():
    game, said = ScreenConsole(speed=1, lose_return=1), []
    assert fastmode.console_command(game, "/c game.speed=8", sleep=quiet, log=said.append) is True
    assert game.ran == ["/c game.speed=8"]
    assert not game.open
    assert game.world_keys == []
    assert game.calls.count(("key", "Return")) == 2
    assert any("Return did not close the console (try 1/3)" in line for line in said)


def test_a_console_left_open_is_closed_before_its_key_would_toggle_it_shut():
    # run-20261214-181058: the line held "/c game.speed=10" from a lost Return;
    # the next command's console key closed it and the text went to the world.
    game, said = ScreenConsole(speed=1, left_open="/c game.speed=10qqqq"), []
    assert fastmode.console_command(game, "/c game.speed=8", sleep=quiet, log=said.append) is True
    assert game.calls[0] == ("key", "Escape")
    assert game.ran == ["/c game.speed=8"]
    assert game.world_keys == []
    assert not game.open
    assert any("left open" in line for line in said)


def test_nothing_is_typed_until_the_console_is_seen_open():
    game = ScreenConsole(speed=1, lose_open=2)
    assert fastmode.console_command(game, "/c game.speed=8", sleep=quiet, log=quiet) is True
    assert game.calls.count(("key", "grave")) == 3
    assert game.world_keys == []
    assert game.ran == ["/c game.speed=8"]


def test_a_console_that_never_opens_gets_no_text_at_all():
    game, said = ScreenConsole(speed=1, lose_open=99), []
    assert fastmode.console_command(game, "/c game.speed=8", sleep=quiet, log=said.append) is False
    assert game.world_keys == []
    assert game.ran == []
    assert ("type_text", "/c game.speed=8") not in game.calls
    assert any("never opened" in line for line in said)


def test_a_console_that_never_takes_return_is_closed_with_escape():
    game, said = ScreenConsole(speed=1, lose_return=99), []
    assert fastmode.console_command(game, "/c game.speed=8", sleep=quiet, log=said.append) is False
    assert not game.open
    assert game.ran == []
    assert game.calls[-1] == ("key", "Escape")
    assert any("closed it with Escape" in line for line in said)


def test_a_console_that_cannot_be_closed_is_a_loud_error():
    game = ScreenConsole(speed=1, lose_return=99, lose_escape=99)
    with pytest.raises(fastmode.ConsoleError, match="still open after 3 Escapes"):
        fastmode.console_command(game, "/c game.speed=8", sleep=quiet, log=quiet)
    assert issubclass(fastmode.ConsoleError, FastModeError)


def test_close_console_leaves_a_closed_console_alone():
    game = ScreenConsole()
    fastmode.close_console(game, sleep=quiet, log=quiet)
    assert game.calls == []


def test_switch_speed_survives_a_lost_return_with_one_command():
    game = ScreenConsole(speed=8, lose_return=1)
    ups, sent = fastmode.switch_speed(game, Tick(), 1, measure=game.measure, sleep=quiet, log=quiet)
    assert (ups, sent) == (60.0, 1)
    assert game.speed == 1
    assert not game.open


def test_switch_speed_sends_again_after_a_console_that_did_not_open():
    game = ScreenConsole(speed=8, lose_open=3)
    ups, sent = fastmode.switch_speed(game, Tick(), 1, measure=game.measure, sleep=quiet, log=quiet)
    assert (ups, sent) == (60.0, 2)
    assert game.world_keys == []


def test_slowed_leaves_the_console_closed_when_the_speed_up_is_lost():
    # strict=False on the way up: the block has acted, so no raise - but the
    # run must not go on with the console holding the keyboard.
    game, fast, said = ScreenConsole(speed=8), FastMode(8), []
    with fastmode.slowed(
        fast, game, Tick(), lambda *_: None, log=said.append, measure=game.measure, sleep=quiet
    ):
        game.lose_return = 99
    assert game.speed == 1
    assert not game.open
    assert game.world_keys == []
    assert any("speed 8 not confirmed" in line for line in said)


def test_slowed_raises_when_the_console_stays_open_on_the_way_up():
    game, fast = ScreenConsole(speed=8), FastMode(8)
    with (
        pytest.raises(fastmode.ConsoleError),
        fastmode.slowed(
            fast, game, Tick(), lambda *_: None, log=quiet, measure=game.measure, sleep=quiet
        ),
    ):
        game.lose_return = game.lose_escape = 99


# the console line's icon as the screen showed it (live spike on run-20270101-103430's
# autosave): six frame points then the icon's middle, closed and open
CLOSED_PX = [(62, 52, 24), (72, 52, 26), (104, 73, 32), (74, 60, 33), (90, 72, 30), (79, 63, 29)]
OPEN_PX = [(226, 226, 226)] * 6


def test_the_console_line_is_read_from_its_icon():
    from live import driver

    assert driver.console_line_open([*OPEN_PX, (53, 48, 30)]) is True
    assert driver.console_line_open([*CLOSED_PX, (77, 64, 27)]) is False
    # a bright, flat patch of world is not the icon: its middle is bright too
    assert driver.console_line_open([(230, 230, 230)] * 7) is False
    # one frame point under a fading chat line still reads open
    assert driver.console_line_open([(120, 110, 90), *OPEN_PX[1:], (53, 48, 30)]) is True
    assert driver.console_line_open([(120, 110, 90)] * 2 + OPEN_PX[2:] + [(53, 48, 30)]) is False


def test_the_session_probes_the_icon_points(tmp_path):
    from live import driver

    session = driver.GameSession.__new__(driver.GameSession)
    asked = []

    def pixels(coords, shot=None):
        asked.append(list(coords))
        return [*OPEN_PX, (53, 48, 30)]

    session.pixels = pixels
    session.fbdir = None
    assert session.console_open() is True
    assert asked == [[*driver.CONSOLE_ICON, driver.CONSOLE_ICON_MIDDLE]]


def test_the_session_reads_the_icon_from_the_screen_file_when_it_has_one(tmp_path):
    from live import driver
    from tests.test_fastinput import xwd_bytes

    width, height = 840, 606
    px = bytearray(width * height * 4)
    for x, y in driver.CONSOLE_ICON:
        px[(y * width + x) * 4 : (y * width + x) * 4 + 4] = bytes((226, 226, 226, 0))
    x, y = driver.CONSOLE_ICON_MIDDLE
    px[(y * width + x) * 4 : (y * width + x) * 4 + 4] = bytes((30, 48, 53, 0))  # B, G, R, X
    (tmp_path / "Xvfb_screen0").write_bytes(xwd_bytes(width=width, height=height, pixels=bytes(px)))
    session = driver.GameSession(tmp_path / "work", fbdir=tmp_path)
    session.pixels = lambda coords, shot=None: pytest.fail("took a screenshot")
    assert session.screen_pixels([driver.CONSOLE_ICON_MIDDLE]) == [(53, 48, 30)]
    assert session.console_open() is True
    assert session._screen_file() is session._fb[1]  # the mapping is kept
    # Xvfb restarted: a new file is mapped, the old mapping closed
    blank = xwd_bytes(width=width, height=height, pixels=bytes(width * height * 4))
    (tmp_path / "new").write_bytes(blank)
    (tmp_path / "new").replace(tmp_path / "Xvfb_screen0")
    assert session.console_open() is False


def test_the_session_falls_back_to_a_screenshot_without_a_screen_file(tmp_path):
    from live import driver

    session = driver.GameSession(tmp_path / "work", fbdir=tmp_path / "none")
    session.pixels = lambda coords, shot=None: [(1, 2, 3)] * len(coords)
    assert session.screen_pixels([(0, 0)]) == [(1, 2, 3)]
    bare = driver.GameSession(tmp_path / "work")
    bare.pixels = session.pixels
    assert bare.screen_pixels([(0, 0), (1, 1)]) == [(1, 2, 3)] * 2


# -- Return waits for a running game (run-20270101-190121, m5-0779) -------------------


class SavingGame(ScreenConsole):
    """A game whose autosave blocks the simulation for `blocked` looks at the tick.

    Keys typed into the console while it is blocked are kept for the next
    update; if the console is closed by then, that update reads them as
    controls - M opens the map, E the character screen (what the live game did).
    """

    def __init__(self, blocked=0, **kw):
        super().__init__(**kw)
        self.blocked = blocked
        self.tick_value = 5000
        self.kept = ""  # typed while blocked, not yet seen by an update
        self.controls = []  # keys an update took as controls

    def read(self):  # the tick sensor
        if self.blocked:
            self.blocked -= 1
            return self.tick_value
        if self.kept:
            if not self.open:
                self.controls += [c for c in self.kept if c in "me"]
            self.kept = ""
        self.tick_value += 6
        return self.tick_value

    def type_text(self, text):
        super().type_text(text)
        if self.blocked:
            self.kept += text


def test_return_waits_out_an_autosave_so_the_typed_keys_never_reach_the_controls():
    game = SavingGame(blocked=40, speed=1)
    assert fastmode.console_command(game, "/c game.speed=8", sleep=quiet, log=quiet, tick=game)
    assert game.ran == ["/c game.speed=8"]
    assert game.controls == []
    assert game.blocked == 0


def test_without_the_wait_the_same_keys_open_the_map():
    """The fake's rules are the live game's: this is the failure the wait removes."""
    game = SavingGame(blocked=40, speed=1)
    assert fastmode.console_command(game, "/c game.speed=8", sleep=quiet, log=quiet)  # no tick
    game.blocked = 0
    game.read()
    assert game.controls == ["m", "e", "e", "e"]


def test_game_runs_wants_the_tick_seen_advancing_twice_a_moment_apart():
    slept = []
    assert fastmode.game_runs(Tick(), sleep=slept.append) is True
    assert slept == [fastmode.TICK_POLL_S] * 3  # moved at 0.05, still moving at 0.15

    class Frozen:
        def read(self):
            return 7

    slept.clear()
    assert fastmode.game_runs(Frozen(), sleep=slept.append, timeout=1.0) is False
    assert len(slept) == 20

    class Gone:
        def __init__(self, after):
            self.after = after

        def read(self):
            self.after -= 1
            if self.after < 0:
                raise OSError("no tick sensor yet")
            return self.after

    assert fastmode.game_runs(Gone(0), sleep=quiet) is None
    assert fastmode.game_runs(Gone(1), sleep=quiet) is None
    assert fastmode.game_runs(object(), sleep=quiet) is None  # not a tick sensor at all


def test_a_tick_that_never_moves_does_not_hold_the_command_back_for_ever():
    class Frozen(ScreenConsole):
        def read(self):
            return 7

    game, said = Frozen(speed=1), []
    assert fastmode.console_command(
        game, "/c game.speed=8", sleep=quiet, log=said.append, tick=game
    )
    assert game.ran == ["/c game.speed=8"]
    assert any("the tick stood still for 30 s" in line for line in said)


def test_the_map_is_read_from_its_frame(tmp_path):
    from live import driver
    from tests.test_fastinput import xwd_bytes

    grey, terrain = (49, 48, 49), (94, 74, 23)
    assert driver.remote_view_open([grey] * 6) is True
    assert driver.remote_view_open([grey] * 5 + [terrain]) is True  # one point under a tooltip
    assert driver.remote_view_open([grey] * 4 + [terrain] * 2) is False
    assert driver.remote_view_open([terrain] * 6) is False

    bare = driver.GameSession(tmp_path / "work")
    bare.pixels = lambda coords, shot=None: pytest.fail("took a screenshot")
    assert bare.remote_view() is None  # no screen file: cannot tell at that price

    width, height = 1280, 720
    px = bytearray(width * height * 4)
    for x, y in driver.REMOTE_VIEW_FRAME:
        px[(y * width + x) * 4 : (y * width + x) * 4 + 4] = bytes((49, 48, 49, 0))
    (tmp_path / "Xvfb_screen0").write_bytes(xwd_bytes(width=width, height=height, pixels=bytes(px)))
    session = driver.GameSession(tmp_path / "work", fbdir=tmp_path)
    assert session.remote_view() is True
    blank = xwd_bytes(width=width, height=height, pixels=bytes(width * height * 4))
    (tmp_path / "new").write_bytes(blank)
    (tmp_path / "new").replace(tmp_path / "Xvfb_screen0")
    assert session.remote_view() is False
