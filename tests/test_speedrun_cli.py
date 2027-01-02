"""Unit tests for the speedrun driver's own logic (live/speedrun.py), no game."""

import json
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from factorio_bot import gamedata  # noqa: E402
from live import compiler as co  # noqa: E402
from live import speedrun  # noqa: E402
from live.simworld import SimMap  # noqa: E402

GD = gamedata.load()


def test_no_arguments_means_the_supervised_run(monkeypatch):
    """The documented entry point: `python live/speedrun.py` and nothing else."""
    seen = {}

    def fake_run(args):
        seen["args"] = args
        return 7

    monkeypatch.setattr(speedrun, "cmd_run", fake_run)
    assert speedrun.main([]) == 7
    args = seen["args"]
    assert args.command == "run"
    assert args.through == "M10"  # all the way to the launch
    assert args.workdir is None and args.display is None and args.save is None


def test_explicit_commands_still_dispatch(monkeypatch):
    monkeypatch.setattr(speedrun, "cmd_sim", lambda args: 3)
    assert speedrun.main(["sim", "--through", "M1"]) == 3
    with pytest.raises(SystemExit):
        speedrun.main(["frobnicate"])


def test_default_workdir_is_a_stamped_directory_under_the_cache(monkeypatch, tmp_path):
    monkeypatch.setenv("FBOT_RUNS", str(tmp_path))
    path = speedrun.default_workdir(now=0)
    assert path.parent == tmp_path
    assert path.name.startswith("run-19") and len(path.name) == len("run-YYYYmmdd-HHMMSS")
    monkeypatch.delenv("FBOT_RUNS")
    monkeypatch.setenv("HOME", str(tmp_path / "home"))
    assert ".cache/factorio-bot/runs" in str(speedrun.default_workdir(now=0))
    assert ".factorio/" not in str(speedrun.default_workdir(now=0))


def test_tee_prints_and_appends_with_a_timestamp(tmp_path):
    echoed = []
    say = speedrun.Tee(tmp_path / "logs" / "run.log", echo=echoed.append, clock=lambda: 0)
    say("[speedrun] hello")
    say("[speedrun] again")
    lines = (tmp_path / "logs" / "run.log").read_text().splitlines()
    assert lines == echoed
    assert len(lines) == 2 and lines[0].endswith("[speedrun] hello")
    assert lines[0][2] == ":" and lines[0][5] == ":"  # HH:MM:SS


def test_compile_furthest_reaches_the_target_when_the_map_allows():
    said = []
    mission, reached, shortfall = speedrun.compile_furthest(
        SimMap.nauvis_like(), co.Config(), "M2", said.append
    )
    assert reached == "M2" and shortfall is None
    assert mission.milestones() == ["M1", "M2"]
    assert said == []


def test_compile_furthest_falls_back_and_says_why():
    """No stone on the map: M2 needs furnaces, so the plan stops at M1 - and
    the reason is returned for the report rather than swallowed."""
    terrain = SimMap.nauvis_like()
    terrain.resources = {t: n for t, n in terrain.resources.items() if n != "stone"}
    said = []
    mission, reached, shortfall = speedrun.compile_furthest(terrain, co.Config(), "M3", said.append)
    assert reached == "M1"
    assert mission.milestones() == ["M1"]
    assert shortfall.startswith("M3: CompileError") and "stone" in shortfall
    assert len(said) == 2  # M3 and M2 each reported


def test_compile_furthest_refuses_a_map_nothing_compiles_on():
    with pytest.raises(co.CompileError, match="nothing compiles"):
        speedrun.compile_furthest(SimMap(), co.Config(), "M2", lambda *_: None)
    with pytest.raises(co.CompileError, match="unknown milestone"):
        speedrun.compile_furthest(SimMap.nauvis_like(), co.Config(), "M99", lambda *_: None)


def test_craftable_is_decided_from_the_inventory_at_hand():
    craftable = speedrun.make_craftable(GD)
    assert craftable("stone-furnace", {"stone": 5}) is True
    assert craftable("stone-furnace", {"stone": 4}) is False  # would need mining
    assert craftable("iron-gear-wheel", {"iron-plate": 2}) is True
    assert craftable("iron-gear-wheel", {}) is False  # plates come from a furnace
    assert craftable("iron-plate", {"iron-ore": 5}) is False  # not a hand recipe
    assert craftable("no-such-item", {}) is False


# -- the run video is part of the entry point ---------------------------------------


def test_video_is_on_by_default_and_no_video_turns_it_off(monkeypatch):
    seen = {}
    monkeypatch.setattr(speedrun, "cmd_run", lambda args: seen.setdefault("args", args) and 0)
    speedrun.main([])
    assert seen["args"].no_video is False and seen["args"].video_dir is None
    seen.clear()
    speedrun.main(["--no-video", "--video-dir", "/tmp/v"])
    assert seen["args"].no_video is True and seen["args"].video_dir == "/tmp/v"


class Args:
    def __init__(self, **kw):
        self.no_video = False
        self.no_stream = False
        self.video_dir = None
        self.__dict__.update(kw)


def test_the_live_view_is_on_by_default_and_has_its_own_switches(monkeypatch):
    seen = {}
    monkeypatch.setattr(speedrun, "cmd_run", lambda args: seen.setdefault("args", args) and 0)
    speedrun.main([])
    args = seen["args"]
    assert args.no_stream is False and args.stream_port == 8097
    assert args.stream_bind is None and args.stream_allow is None  # -> 192.168.1.148, any client
    seen.clear()
    speedrun.main(
        ["--no-stream", "--stream-bind", "127.0.0.1", "--stream-port", "9000",
         "--stream-allow", "10.0.0.0/8", "--stream-allow", "192.168.1.0/24"]
    )  # fmt: skip
    args = seen["args"]
    assert args.no_stream is True and args.no_video is False  # the recording is separate
    assert (args.stream_bind, args.stream_port) == ("127.0.0.1", 9000)
    assert args.stream_allow == ["10.0.0.0/8", "192.168.1.0/24"]


def test_the_recorder_gets_a_scratch_stream_directory_beside_the_run_not_in_the_archive(
    monkeypatch, tmp_path
):
    from live import video

    monkeypatch.setattr(video.RunRecorder, "start", lambda self: True)
    run = tmp_path / "scratch" / "run-20261212-010203"
    rec = speedrun.start_recorder(
        Args(video_dir=str(tmp_path / "archive"), stream_bind="127.0.0.1", stream_port=9001,
             stream_allow=["10.0.0.0/8"]),
        run,
        print,
    )  # fmt: skip
    assert rec.stream_dir == run / "stream"
    assert not str(rec.stream_dir).startswith(str(tmp_path / "archive"))
    assert (rec.stream_bind, rec.stream_port, rec.stream_allow) == (
        "127.0.0.1",
        9001,
        ["10.0.0.0/8"],
    )
    said = []
    off = speedrun.start_recorder(Args(video_dir=str(tmp_path), no_stream=True), run, said.append)
    assert off.stream_dir is None  # recorded, but not streamed
    assert any("--no-stream" in line for line in said)
    # --no-video turns both off: the stream is a tap of the recording
    assert speedrun.start_recorder(Args(no_video=True, no_stream=False), run, print) is None


def test_start_recorder_records_into_the_run_id_directory(monkeypatch, tmp_path):
    from live import video

    started = []
    monkeypatch.setattr(
        video.RunRecorder, "start", lambda self: started.append(self) is None or True
    )
    said = []
    rec = speedrun.start_recorder(
        Args(video_dir=str(tmp_path / "v")), tmp_path / "run-20261212-010203", said.append
    )
    assert started == [rec]
    assert rec.dir == tmp_path / "v" / "run-20261212-010203"
    assert rec.fb == tmp_path / "run-20261212-010203" / "fb" / "Xvfb_screen0"


def test_no_video_and_a_recorder_that_fails_both_leave_the_run_alone(monkeypatch, tmp_path):
    from live import video

    said = []
    assert speedrun.start_recorder(Args(no_video=True), tmp_path / "run-x", said.append) is None
    assert any("--no-video" in line for line in said)

    monkeypatch.setattr(video.RunRecorder, "start", lambda self: False)
    assert (
        speedrun.start_recorder(Args(video_dir=str(tmp_path)), tmp_path / "r", said.append) is None
    )

    def explode(self, *a, **kw):
        raise RuntimeError("no such directory")

    monkeypatch.setattr(video.RunRecorder, "__init__", explode)
    assert (
        speedrun.start_recorder(Args(video_dir=str(tmp_path)), tmp_path / "r", said.append) is None
    )
    assert any("no video for this run" in line for line in said)


def test_recorder_observer_puts_step_and_milestone_on_the_status_line():
    class Rec:
        def __init__(self):
            self.lines = []

        def status(self, **fields):
            self.lines.append(fields)

    class Step:
        def __init__(self, sid, milestone):
            self.id, self.milestone = sid, milestone

        def describe(self):
            return f"{self.id} walk(x=1)"

    assert speedrun.recorder_observer(None) is None
    rec = Rec()
    observe = speedrun.recorder_observer(rec)
    observe("step", Step("m1-0001-walk", "M1"))
    observe("milestone", Step("m1-0024-checkpoint", "M1"))
    observe("step", Step("m2-0025-walk", "M2"))
    assert rec.lines[0] == {"step": "m1-0001-walk walk(x=1)", "milestone": "M1"}
    assert rec.lines[-1] == {"step": "m2-0025-walk walk(x=1)", "milestone": "M2 (reached M1)"}


# -- the optional OpenCV cross-check ------------------------------------------------


def test_vision_check_is_off_by_default_and_on_by_flag_or_environment(monkeypatch):
    seen = {}
    monkeypatch.setattr(speedrun, "cmd_run", lambda args: seen.setdefault("args", args) and 0)
    monkeypatch.delenv("FBOT_VISION_CHECK", raising=False)
    speedrun.main([])
    assert seen["args"].vision_check is False and not speedrun.vision_wanted(seen["args"])
    monkeypatch.setenv("FBOT_VISION_CHECK", "1")
    assert speedrun.vision_wanted(seen["args"])
    monkeypatch.setenv("FBOT_VISION_CHECK", "0")
    assert not speedrun.vision_wanted(seen["args"])
    seen.clear()
    speedrun.main(["--vision-check"])
    assert speedrun.vision_wanted(seen["args"])


def test_the_default_run_gets_a_checker_that_does_nothing(monkeypatch, tmp_path):
    monkeypatch.delenv("FBOT_VISION_CHECK", raising=False)
    said = []
    checker = speedrun.vision_checker(Args(vision_check=False), lambda: None, tmp_path, said.append)
    assert checker.summary() == {"enabled": False, "reason": "vision check is off"}
    assert said == [] and not (tmp_path / "vision").exists()


def test_asking_for_vision_without_opencv_says_so_and_the_run_goes_on(monkeypatch, tmp_path):
    from live import visioncheck

    monkeypatch.setattr(visioncheck, "_cv2_error", lambda: "No module named 'cv2'")
    said = []
    checker = speedrun.vision_checker(Args(vision_check=True), lambda: None, tmp_path, said.append)
    summary = checker.summary()
    assert summary["enabled"] is False and "cv2" in summary["reason"]
    assert any("asked for but not running" in line for line in said)


def test_asking_for_vision_with_opencv_turns_the_checker_on(monkeypatch, tmp_path):
    pytest.importorskip("cv2")
    said = []
    checker = speedrun.vision_checker(Args(vision_check=True), lambda: None, tmp_path, said.append)
    summary = checker.summary()
    assert summary["enabled"] is True
    assert summary["agreements"] == summary["disagreements"] == 0
    assert any("vision check on" in line for line in said)


# -- fast mode (--fast N): flagged, run-only, off by default ------------------------


def run_args(monkeypatch, argv):
    seen = {}
    monkeypatch.setattr(speedrun, "cmd_run", lambda args: seen.setdefault("args", args) and 0)
    speedrun.main(argv)
    return seen["args"]


def test_fast_mode_is_off_by_default(monkeypatch):
    args = run_args(monkeypatch, [])
    assert args.fast is None and speedrun.fast_mode(args) is None
    assert speedrun.fast_mode(Args()) is None  # no attribute at all: the default too


def test_fast_n_makes_a_fast_mode_record_and_one_means_the_default(monkeypatch):
    fast = speedrun.fast_mode(run_args(monkeypatch, ["--fast", "8"]))
    assert fast.speed == 8 and fast.commands == 0
    fast = speedrun.fast_mode(run_args(monkeypatch, ["run", "--through", "M3", "--fast", "2"]))
    assert fast.speed == 2
    args = run_args(monkeypatch, ["--fast", "1"])
    assert args.fast == 1 and speedrun.fast_mode(args) is None


@pytest.mark.parametrize("command", ["sim", "compile", "describe", "live"])
def test_fast_is_refused_for_every_command_but_run(monkeypatch, capsys, command):
    monkeypatch.setattr(speedrun, f"cmd_{command}", lambda args: pytest.fail("dispatched"))
    with pytest.raises(SystemExit) as exc:
        speedrun.main([command, "--fast", "8"])
    assert exc.value.code == 2
    assert "--fast is only for the run command" in capsys.readouterr().err


@pytest.mark.parametrize("value", ["0", "65", "-3"])
def test_fast_out_of_range_is_a_usage_error(monkeypatch, capsys, value):
    monkeypatch.setattr(speedrun, "cmd_run", lambda args: pytest.fail("dispatched"))
    with pytest.raises(SystemExit) as exc:
        speedrun.main(["--fast", value])
    assert exc.value.code == 2
    assert "between 2 and 64" in capsys.readouterr().err


def test_fast_must_be_a_number(monkeypatch, capsys):
    monkeypatch.setattr(speedrun, "cmd_run", lambda args: pytest.fail("dispatched"))
    with pytest.raises(SystemExit):
        speedrun.main(["--fast", "lots"])
    assert "invalid int value" in capsys.readouterr().err


def test_run_fields_of_the_default_run_carry_the_audit_result():
    assert speedrun.run_fields(None, True) == {"fast": None, "pristine": True}
    assert speedrun.run_fields(None, False) == {"fast": None, "pristine": False}
    assert speedrun.run_fields(None, None) == {"fast": None, "pristine": None}


def test_run_fields_of_a_fast_run_are_never_pristine():
    from live.fastmode import FastMode

    fast = FastMode(8, commands=2, ups_before=60.0, achieved_ups=470.0)
    fields = speedrun.run_fields(fast, True)  # even if the audit somehow passed
    assert fields == fast.report()
    assert fields["fast"] == 8 and fields["pristine"] is False
    assert fields["fast_mode"]["commands_sent"] == 2


def test_stamp_report_merges_into_the_report_on_disk(tmp_path):
    import json

    path = tmp_path / "report.json"
    path.write_text(json.dumps({"furthest_milestone": "M3", "fast": "stale"}))
    said = []
    speedrun.stamp_report(path, {"fast": None, "pristine": True}, said.append)
    assert json.loads(path.read_text()) == {
        "furthest_milestone": "M3",
        "fast": None,
        "pristine": True,
    }
    assert said == []
    speedrun.stamp_report(str(path), {"pristine": False}, said.append)  # a str path works too
    assert json.loads(path.read_text())["pristine"] is False


def test_stamp_report_logs_instead_of_raising_on_a_missing_or_corrupt_report(tmp_path):
    said = []
    missing = tmp_path / "nope" / "report.json"
    speedrun.stamp_report(missing, {"pristine": True, "fast": None}, said.append)
    assert not missing.exists()
    corrupt = tmp_path / "report.json"
    corrupt.write_text("{half")
    speedrun.stamp_report(corrupt, {"pristine": True}, said.append)
    assert corrupt.read_text() == "{half"  # left as it was
    assert len(said) == 2
    assert "could not add ['fast', 'pristine']" in said[0] and str(missing) in said[0]
    assert "could not add ['pristine']" in said[1]


def test_stamp_report_logs_through_the_module_log_by_default(tmp_path, capsys):
    speedrun.stamp_report(tmp_path / "missing.json", {"pristine": True})
    assert "could not add ['pristine']" in capsys.readouterr().out


def test_audit_verdict_default_run_follows_the_log_audit():
    assert speedrun.audit_verdict(None, None) == (
        True,
        "pristine: no console commands in the logs, vanilla + DLC only",
    )
    pristine, line = speedrun.audit_verdict(None, "console command detected in game.log:3")
    assert pristine is False and line.startswith("PRISTINE CHECK FAILED: console command")


def test_audit_verdict_a_fast_run_is_never_pristine_even_with_a_clean_audit():
    from live.fastmode import FastMode

    fast = FastMode(10)
    fast.commands = 80
    pristine, line = speedrun.audit_verdict(fast, None)
    assert pristine is False
    assert "80 console commands typed (game.speed=10)" in line
    assert "cannot see commands typed into a GUI game" in line
    pristine, line = speedrun.audit_verdict(fast, "marker in game.log")
    assert pristine is False and "the log audit found: marker in game.log" in line


# -- the training trace is part of the entry point ---------------------------------------


def test_the_training_trace_is_on_by_default_and_has_its_own_switches(monkeypatch):
    seen = {}
    monkeypatch.setattr(speedrun, "cmd_run", lambda args: seen.setdefault("args", args) and 0)
    speedrun.main([])
    a = seen["args"]
    assert a.no_trace is False and a.trace_dir is None and a.trace_seed is None
    seen.clear()
    speedrun.main(["--no-trace", "--trace-dir", "/tmp/t", "--trace-seed", "7"])
    a = seen["args"]
    assert a.no_trace is True and a.trace_dir == "/tmp/t" and a.trace_seed == 7


def test_the_trace_seed_is_the_fresh_maps_unless_told_and_unknown_on_a_callers_save():
    from live.lab import SEED

    assert speedrun.trace_seed(Args()) == SEED
    assert speedrun.trace_seed(Args(save="x.zip")) is None
    assert speedrun.trace_seed(Args(save="x.zip", trace_seed=11)) == 11


class _Fast:
    speed = 10


class _Video:
    video = Path("/v/run-x/run.mp4")
    started = 50.0
    fps = 10


def _mission():
    from live.mission import Mission, Step, has_item

    return Mission(
        "speedrun-m1", [Step("m1-0001-walk", "walk", {"x": 1, "y": 2}, expect=[has_item("a", 0)])]
    )


def test_start_trace_records_a_run_and_finish_trace_closes_it_with_the_report(
    tmp_path, monkeypatch
):
    monkeypatch.chdir(tmp_path)
    from az.traces import format as fmt
    from live.engine import Engine
    from live.mission import WorldView

    class Backend:
        radius = 24.0

        def observe(self):
            return WorldView(tick=60)

        def do_walk(self, step):
            return "walked"

    said = []
    run = tmp_path / "run-x"
    args = Args(trace_dir=str(tmp_path / "traces"), through="M1", save=None)
    resumed = {"dir": "/somewhere/ck", "pristine": False}
    tracer = speedrun.start_trace(
        args, run, _mission(), _Fast(), _Video(), 24.0, resumed, said.append
    )
    assert tracer is not None and "training trace:" in said[-1]
    Engine(Backend(), log=lambda m: None, observer=tracer).run(_mission())
    report = tmp_path / "report.json"
    report.write_text(json.dumps({"complete": True, "milestone_ticks": {"M1": 60}, "fast": 10}))
    speedrun.finish_trace(tracer, report, said.append)
    assert "training trace closed: 1 steps, 2 snapshots" in said[-1]
    t = fmt.Trace.open(tmp_path / "traces" / "run-x")
    assert fmt.validate(t.dir) == []
    h = t.header
    assert h["backend"] == "gui" and h["speed"] == 10.0 and h["pristine"] is False
    assert h["seed"] == 424242 and h["plan"]["through"] == "M1"
    assert h["resumed_from"] == resumed and h["code"]["git_sha"]
    assert t.steps[0]["video"]["file"] == "run-x/run.mp4"
    assert t.final["complete"] is True and t.milestones == {"M1": 60}
    # a second process of the same run gets its own part; the default run is pristine at x1
    again = speedrun.start_trace(args, run, _mission(), None, None, 24.0, None, said.append)
    assert again.writer.dir.name == "run-x-part2"
    assert again.writer.header["pristine"] is True and again.writer.header["speed"] == 1.0
    speedrun.finish_trace(again, tmp_path / "no-report.json", said.append)
    assert fmt.Trace.open(again.writer.dir).final["complete"] is False


def test_no_trace_and_a_trace_that_fails_both_leave_the_run_alone(monkeypatch, tmp_path):
    monkeypatch.chdir(tmp_path)
    said = []
    off = speedrun.start_trace(
        Args(no_trace=True), tmp_path / "r", _mission(), None, None, 24.0, None, said.append
    )
    assert off is None and "--no-trace" in said[-1]
    speedrun.finish_trace(None, tmp_path / "r.json", said.append)  # nothing to close

    from az.traces import gui

    def boom(*a, **kw):
        raise OSError("read-only disk")

    monkeypatch.setattr(gui, "open_trace", boom)
    args = Args(trace_dir=str(tmp_path / "t"), through="M1", save=None)
    assert (
        speedrun.start_trace(args, tmp_path / "r", _mission(), None, None, 24.0, None, said.append)
        is None
    )
    assert "no training trace for this run" in said[-1]

    class Broken:
        def close(self, final):
            raise OSError("disk full")

    speedrun.finish_trace(Broken(), tmp_path / "r.json", said.append)
    assert "did not close cleanly" in said[-1]


def test_start_trace_refuses_trace_dir_outside_the_allowed_roots(tmp_path, monkeypatch):
    from factorio_bot.safepath import UnsafePathError

    monkeypatch.chdir(tmp_path)
    with pytest.raises(UnsafePathError):
        speedrun.start_trace(
            Args(trace_dir="/etc/evil", through="M1", save=None),
            tmp_path / "r",
            _mission(),
            None,
            None,
            24.0,
            None,
            lambda m: None,
        )


def test_the_default_trace_root_is_the_cache_tree(monkeypatch, tmp_path):
    monkeypatch.setenv("FBOT_TRACES", str(tmp_path / "env-traces"))
    said = []
    args = Args(trace_dir=None, through="M1", save=None)
    tracer = speedrun.start_trace(
        args, tmp_path / "run-y", _mission(), None, None, 24.0, None, said.append
    )
    assert tracer.writer.dir == tmp_path / "env-traces" / "run-y"
    tracer.close()
