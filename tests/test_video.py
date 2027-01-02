"""The run recorder (live/video.py): commands, pacing, subtitles, retention.

No ffmpeg and no X server here - the recorder's logic is tested as logic, and
the one test that encodes a real video is skipped where ffmpeg is missing.
"""

import json
import os
import struct
import subprocess
import sys
import threading
import time
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from live import video  # noqa: E402


def test_importing_the_recorder_needs_no_opencv():
    assert "cv2" not in sys.modules or sys.modules["cv2"] is not None  # never imported by us
    source = Path(video.__file__).read_text()
    assert "import cv2" not in source and "from cv2" not in source


def test_encoder_command_is_h264_yuv420p_capped_and_real_time(tmp_path):
    overlay = tmp_path / "overlay.txt"
    cmd = video.encoder_cmd("ffmpeg", (1280, 720), "bgr0", tmp_path / "run.mp4", overlay=overlay)
    text = " ".join(cmd)
    assert "-f rawvideo -pix_fmt bgr0 -s 1280x720 -i -" in text
    assert "-use_wallclock_as_timestamps 1" in text  # a late frame is a late frame
    assert "-fps_mode cfr -r 10" in text  # ...and the gap is filled: real-time output
    assert "-c:v libx264" in text and "-pix_fmt yuv420p" in text
    assert f"-maxrate {video.MAXRATE_KBPS}k" in text
    # an hour at the cap stays under ~500 MB
    assert video.MAXRATE_KBPS * 1000 / 8 * 3600 <= 500e6
    assert cmd[-1] == str(tmp_path / "run.mp4")


def test_overlay_is_burned_in_only_when_the_font_exists(tmp_path):
    font = tmp_path / "font.ttf"
    font.write_bytes(b"")
    overlay = tmp_path / "overlay.txt"
    with_font = video.encoder_cmd(
        "ffmpeg", (8, 8), "bgr0", "o.mp4", overlay=overlay, font=str(font)
    )
    assert any(f"textfile={overlay}" in part and "reload=1" in part for part in with_font)
    missing = str(tmp_path / "no-such-font.ttf")
    without = video.encoder_cmd("ffmpeg", (8, 8), "bgr0", "o.mp4", overlay=overlay, font=missing)
    assert "-vf" not in without  # no font: the subtitles carry the status instead
    assert "-vf" not in video.encoder_cmd("ffmpeg", (8, 8), "bgr0", "o.mp4")


def test_pixel_format_follows_the_servers_byte_order():
    assert video.pixel_format(0) == "bgr0"
    assert video.pixel_format(1) == "0rgb"


def test_ffmpeg_gets_an_environment_without_ld_library_path(monkeypatch):
    """Measured: the inherited LD_LIBRARY_PATH makes the nix ffmpeg die at load."""
    monkeypatch.setenv("LD_LIBRARY_PATH", "/some/old/alsa")
    env = video.clean_env()
    assert "LD_LIBRARY_PATH" not in env and "PATH" in env


def test_there_is_no_second_video_format():
    """One real-time encode is the only video; the sped-up pass is gone."""
    assert not [name for name in dir(video) if "timelapse" in name.lower()]


def test_remux_is_a_stream_copy_with_the_index_first(tmp_path):
    cmd = video.remux_cmd("ffmpeg", tmp_path / "a.mp4", tmp_path / "b.mp4")
    assert cmd[cmd.index("-c") + 1] == "copy" and "+faststart" in cmd


def test_srt_cues_run_from_one_status_change_to_the_next():
    text = video.srt_text([(0.0, "boot"), (2.5, "m1-0001-walk"), (61.25, "m1-0002-chop")], 70.0)
    assert "1\n00:00:00,000 --> 00:00:02,500\nboot\n" in text
    assert "2\n00:00:02,500 --> 00:01:01,250\nm1-0001-walk\n" in text
    assert "3\n00:01:01,250 --> 00:01:10,000\nm1-0002-chop\n" in text
    assert video.srt_time(3723.004) == "01:02:03,004"
    assert video.srt_text([], 10.0) == ""
    # two changes in the same instant still make a valid (non-empty) cue
    assert "00:00:01,000 --> 00:00:01,001" in video.srt_text([(1.0, "a"), (1.0, "b")], 5.0)


class Clock:
    def __init__(self):
        self.t = 0.0
        self.slept: list[float] = []

    def __call__(self):
        return self.t

    def sleep(self, seconds):
        self.slept.append(seconds)
        self.t += seconds


def test_pacer_keeps_the_rate_when_the_loop_keeps_up():
    clock = Clock()
    pacer = video.Pacer(10, clock=clock, sleep=clock.sleep)
    drops = [pacer.wait() for _ in range(5)]
    assert drops == [0] * 5
    assert clock.t == pytest.approx(0.4)  # first frame at once, then one per 100 ms


def test_pacer_drops_frames_instead_of_catching_up():
    """A recorder that fell behind must not burst to make up for it."""
    clock = Clock()
    pacer = video.Pacer(10, clock=clock, sleep=clock.sleep)
    pacer.wait()
    clock.t += 0.75  # the encoder blocked for seven and a half frame times
    assert pacer.wait() == 6
    slept_before = len(clock.slept)
    assert pacer.wait() == 0
    assert len(clock.slept) == slept_before + 1 and clock.slept[-1] <= 0.1


def xwd_file(path: Path, width=4, height=2, pad=0, byte_order=0) -> bytes:
    """A minimal XWD screen file like Xvfb's -fbdir one; returns its pixels."""
    header_size = 100
    stride = width * 4 + pad
    fields = [0] * 25
    fields[0], fields[1], fields[2] = header_size, 7, 2
    fields[4], fields[5], fields[7] = width, height, byte_order
    fields[11], fields[12], fields[19] = 32, stride, 0
    pixels = b""
    rows = b""
    for y in range(height):
        row = bytes((y * 16 + x) % 256 for x in range(width * 4))
        pixels += row
        rows += row + b"\xee" * pad
    path.write_bytes(struct.pack(">25I", *fields) + rows)
    return pixels


def test_frame_source_reads_tight_pixels_and_follows_a_new_x_server(tmp_path):
    fb = tmp_path / "Xvfb_screen0"
    source = video.FrameSource(fb)
    assert not source.open() and source.stale()  # no server yet
    pixels = xwd_file(fb)
    assert source.open()
    assert source.size == (4, 2) and source.pix_fmt == "bgr0"
    assert source.frame() == pixels and not source.stale()
    # the X server is restarted: a new file under the same name
    fb.unlink()
    assert source.stale()
    padded = xwd_file(fb, pad=4)
    assert source.stale() and source.open()
    assert source.frame() == padded  # row padding is stripped
    source.close()
    assert source.stale()


def test_frame_source_refuses_a_screen_it_cannot_encode(tmp_path):
    fb = tmp_path / "Xvfb_screen0"
    fb.write_bytes(b"not an xwd file at all" * 10)
    assert not video.FrameSource(fb).open()


# -- retention --------------------------------------------------------------------


def run(name, mtime, size=100):
    return {"name": name, "mtime": mtime, "bytes": size}


class Usage:
    """A fake shutil.disk_usage result (total = used + free; free = available)."""

    def __init__(self, used, free):
        self.used, self.free, self.total = used, free, used + free


def at(fraction, total=1000):
    return Usage(round(total * fraction), total - round(total * fraction))


def plan(runs, fraction, **kw):
    u = at(fraction)
    return video.prune_plan(runs, u.used, u.free, **kw)


def test_defaults_are_ninety_prune_eighty_five_target():
    assert (video.VIDEO_PRUNE_ABOVE, video.VIDEO_PRUNE_TARGET) == (0.90, 0.85)


def test_below_the_threshold_nothing_is_deleted():
    runs = [run(f"run-{i}", i) for i in range(1, 8)]
    assert plan(runs, 0.50) == []
    assert plan(runs, 0.90) == []  # exactly at the threshold is not above it


def test_above_the_threshold_deletes_oldest_first_only_until_the_target():
    runs = [run(f"run-{i}", i, 20) for i in range(1, 8)]  # 20 bytes of 1000 each = 2%
    # 95% used, target 85%: 10% = 100 bytes = five runs, oldest first
    assert plan(runs, 0.95) == ["run-1", "run-2", "run-3", "run-4", "run-5"]
    # 91% used: 6% = 60 bytes to free -> three runs
    assert plan(runs, 0.91) == ["run-1", "run-2", "run-3"]
    # a custom target
    assert plan(runs, 0.95, target=0.93) == ["run-1"]


def test_the_newest_run_and_the_keep_set_survive_even_when_the_target_is_out_of_reach():
    runs = [run(f"run-{i}", i, 20) for i in range(1, 5)]
    assert plan(runs, 0.99) == ["run-1", "run-2", "run-3"]  # run-4 is the newest: kept
    assert plan(runs, 0.99, keep={"run-2"}) == ["run-1", "run-3"]
    assert plan(runs, 0.99, keep={"run-1", "run-2", "run-3", "nope"}) == []
    assert plan([run("only", 1, 900)], 0.99) == []


def test_order_is_mtime_then_name_not_size():
    runs = [run("run-a", 1, 5), run("run-b", 9, 500), run("run-c", 5, 5), run("run-d", 5, 5)]
    assert plan(runs, 0.99, target=0.97) == ["run-a", "run-c", "run-d"]
    # an equal mtime: the later name is the newer, so run-d is protected, not run-c
    assert plan([run("run-c", 5), run("run-d", 5)], 0.99) == ["run-c"]


def test_empty_run_list_and_empty_filesystem():
    assert plan([], 0.99) == []
    assert video.prune_plan([run("a", 1)], 0, 0) == []
    assert video.used_fraction(0, 0) == 0.0
    assert video.used_fraction(90, 10) == 0.9


def test_thresholds_argument_beats_environment_beats_default():
    assert video.prune_thresholds(env={}) == (0.90, 0.85)
    env = {"FBOT_VIDEO_PRUNE_ABOVE": "0.8", "FBOT_VIDEO_PRUNE_TARGET": "0.7"}
    assert video.prune_thresholds(env=env) == (0.8, 0.7)
    assert video.prune_thresholds(0.95, None, env=env) == (0.95, 0.7)
    assert video.prune_thresholds(None, 0.5, env=env) == (0.8, 0.5)
    assert video.prune_thresholds(env={"FBOT_VIDEO_PRUNE_ABOVE": "junk"}) == (0.90, 0.85)
    assert video.prune_thresholds(env={"FBOT_VIDEO_PRUNE_TARGET": "x"}) == (0.90, 0.85)
    assert video.prune_thresholds(1.0, 1.0, env={}) == (1.0, 1.0)


@pytest.mark.parametrize("above, target", [(0.5, 0.6), (0.9, 0.0), (1.5, 0.5), (float("nan"), 0.5)])
def test_bad_thresholds_are_rejected(above, target):
    with pytest.raises(ValueError, match="target <= above"):
        video.prune_thresholds(above, target, env={})


def make_runs(root, n, size=1024 * 1024):
    for i in range(1, n + 1):
        d = root / f"run-{i}"
        d.mkdir()
        (d / "run.mp4").write_bytes(b"x" * size)
        os.utime(d, (1000 + i, 1000 + i))
    (root / "stray.txt").write_text("not a run directory")


def test_dir_bytes_counts_allocated_space_and_ignores_a_vanishing_file(tmp_path, monkeypatch):
    (tmp_path / "sub").mkdir()
    (tmp_path / "sub" / "a").write_bytes(b"x" * 10_000)
    assert video.dir_bytes(tmp_path) >= 10_000
    real = os.lstat
    monkeypatch.setattr(video.os, "lstat", lambda p: (_ for _ in ()).throw(FileNotFoundError(p)))
    assert video.dir_bytes(tmp_path) == 0
    monkeypatch.setattr(video.os, "lstat", real)


def test_prune_on_disk_deletes_oldest_first_until_the_target(tmp_path):
    make_runs(tmp_path, 7)
    each = video.dir_bytes(tmp_path / "run-1")
    total = 100 * each
    logs = []
    # 93% used; target 85% = 8 runs' worth of space = more than seven runs hold
    u = Usage(93 * each, total - 93 * each)
    doomed = video.prune(tmp_path, keep={"run-1"}, log=logs.append, usage=lambda _p: u)
    assert doomed == ["run-2", "run-3", "run-4", "run-5", "run-6"]  # run-7 newest, run-1 kept
    assert sorted(p.name for p in tmp_path.iterdir()) == ["run-1", "run-7", "stray.txt"]
    assert any("run-2" in line and "deleted" in line for line in logs)
    # a second pass with the same (now stale) numbers has only protected runs left
    assert video.prune(tmp_path, keep={"run-1"}, log=logs.append, usage=lambda _p: u) == []
    assert any("nothing is deletable" in line for line in logs)


def test_prune_stops_as_soon_as_the_target_is_met(tmp_path):
    make_runs(tmp_path, 7)
    each = video.dir_bytes(tmp_path / "run-1")
    total = 100 * each
    u = Usage(91 * each + each // 2, total)  # 91.5% used: 6.5 runs' worth over the target
    u.free = total - u.used
    doomed = video.prune(tmp_path, log=lambda *_: None, usage=lambda _p: u)
    assert doomed == ["run-1", "run-2", "run-3", "run-4", "run-5", "run-6"][:6]
    assert (tmp_path / "run-7").exists()


def test_prune_below_the_threshold_and_dry_run(tmp_path):
    make_runs(tmp_path, 4)
    each = video.dir_bytes(tmp_path / "run-1")
    low, high = Usage(50, 50), Usage(99 * each, each)
    assert video.prune(tmp_path, usage=lambda _p: low, log=lambda *_: None) == []
    logs = []
    doomed = video.prune(tmp_path, dry_run=True, usage=lambda _p: high, log=logs.append)
    assert doomed == ["run-1", "run-2", "run-3"]
    assert len([p for p in tmp_path.iterdir() if p.is_dir()]) == 4  # dry run deleted nothing
    assert sum("would delete" in line for line in logs) == 3


def test_prune_uses_the_real_disk_usage_by_default_and_never_raises(tmp_path):
    make_runs(tmp_path, 3)
    logs = []
    assert video.prune(tmp_path, above=1.0, target=1.0, log=logs.append) == []  # never above 100%
    assert len(list(tmp_path.glob("run-*"))) == 3
    # above=target=0 is not allowed: a bad threshold is logged, nothing deleted
    assert video.prune(tmp_path, above=0.0, target=0.0, log=logs.append) == []
    assert any("could not prune" in line for line in logs)
    assert video.prune(tmp_path / "missing", log=logs.append) == []
    # a threshold of "anything is too full" really deletes on the real filesystem
    assert video.prune(tmp_path, above=1e-9, target=1e-9, log=logs.append) == ["run-1", "run-2"]
    assert [p.name for p in tmp_path.glob("run-*")] == ["run-3"]


def test_prune_logs_a_directory_it_cannot_delete(tmp_path, monkeypatch):
    make_runs(tmp_path, 3)
    logs = []

    def boom(path):
        raise OSError("busy")

    monkeypatch.setattr(video.shutil, "rmtree", boom)
    each = video.dir_bytes(tmp_path / "run-1")
    u = Usage(99 * each, each)
    assert video.prune(tmp_path, usage=lambda _p: u, log=logs.append) == []
    assert any("could not prune" in line for line in logs)


def test_the_prune_command_dry_run_and_real(tmp_path, monkeypatch, capsys):
    make_runs(tmp_path, 3)
    monkeypatch.setenv("FBOT_VIDEOS", str(tmp_path))
    args = ["prune", "--above", "0.000001", "--target", "0.000001"]
    assert video.main([*args, "--dry-run"]) == 0
    out = capsys.readouterr().out
    assert "would delete the recording of run-1" in out and "would delete 2 run(s)" in out
    assert len(list(tmp_path.glob("run-*"))) == 3
    assert video.main([*args, "--keep", "run-2"]) == 0
    assert "deleted 1 run(s)" in capsys.readouterr().out
    assert [p.name for p in sorted(tmp_path.glob("run-*"))] == ["run-2", "run-3"]
    with pytest.raises(SystemExit):
        video.main(["prune", "--above", "0.5", "--target", "0.9"])
    assert "target <= above" in capsys.readouterr().err


# -- the recorder object ------------------------------------------------------------


@pytest.fixture(autouse=True)
def videos_under_tmp(monkeypatch, tmp_path):
    """The video root is the test's own directory, so the recorder's paths are allowed."""
    monkeypatch.setenv("FBOT_VIDEOS", str(tmp_path))


class FakeProc:
    def __init__(self, returncode=None):
        self.returncode = returncode
        self.signals = []

    def poll(self):
        return self.returncode

    def send_signal(self, sig):
        self.signals.append(sig)
        self.returncode = 0

    def wait(self, timeout=None):
        return self.returncode

    def kill(self):
        self.returncode = -9


def recorder(tmp_path, popen=None, **kw):
    logs: list[str] = []
    clock = Clock()
    made = []

    def fake_popen(cmd, **popen_kw):
        made.append(cmd)
        return FakeProc()

    rec = video.RunRecorder(
        tmp_path / "fb" / "Xvfb_screen0",
        "run-20261212-000000",
        root=tmp_path / "videos",
        log=logs.append,
        clock=clock,
        popen=popen or fake_popen,
        **kw,
    )
    return rec, logs, clock, made


def test_recorder_starts_a_separate_capture_process(tmp_path):
    rec, logs, _, made = recorder(tmp_path)
    assert rec.start()
    cmd = made[0]
    assert cmd[:5] == [sys.executable, "-P", "-m", "live.video", "capture"]
    assert cmd[cmd.index("--out") + 1] == str(tmp_path / "videos" / rec.run_id / "run.mp4")
    assert rec.alive() and any("recording to" in line for line in logs)


def test_a_recorder_that_cannot_start_logs_it_and_the_run_goes_on(tmp_path):
    def broken(cmd, **kw):
        raise OSError("no such interpreter")

    rec, logs, _, _ = recorder(tmp_path, popen=broken)
    assert rec.start() is False
    assert rec.failed and any("goes on without a video" in line for line in logs)
    # every later call is harmless
    rec.status(step="m1-0001-walk")
    rec.follow_tick(lambda: 1)
    rec.stop()
    assert rec.finish(None)["error"]


# -- a recording that cannot start, or stops, is said out loud -----------------------


def outside(tmp_path, monkeypatch) -> Path:
    """A directory no capture root covers: cwd and the video root are elsewhere."""
    inside = tmp_path / "allowed"
    inside.mkdir()
    monkeypatch.chdir(inside)
    monkeypatch.setenv("FBOT_VIDEOS", str(inside / "videos"))
    return tmp_path / "elsewhere"


def test_a_video_directory_the_capture_would_refuse_is_refused_before_anything_starts(
    tmp_path, monkeypatch
):
    elsewhere = outside(tmp_path, monkeypatch)
    logs, made = [], []
    rec = video.RunRecorder(
        tmp_path / "allowed" / "run" / "fb" / "Xvfb_screen0",
        "run-20270101-000000",
        root=elsewhere,
        log=logs.append,
        popen=lambda cmd, **kw: made.append(cmd) or FakeProc(),
    )
    assert "would refuse" in rec.refusal() and str(elsewhere) in rec.refusal()
    assert rec.start() is False
    assert made == [] and not elsewhere.exists()  # nothing spawned, nothing created
    assert "not started" in rec.failed
    assert any("NO RECORDING" in line and str(elsewhere) in line for line in logs)
    assert not rec.alive()
    rec.stop()
    assert "not started" in rec.finish(None)["error"]  # and it reaches the report


def test_refusal_covers_the_screen_file_and_the_stream_directory(tmp_path, monkeypatch):
    elsewhere = outside(tmp_path, monkeypatch)
    allowed = tmp_path / "allowed"

    def rec(fb, stream_dir=None):
        return video.RunRecorder(fb, "r", root=allowed / "videos", stream_dir=stream_dir)

    assert rec(allowed / "fb" / "Xvfb_screen0", allowed / "stream").refusal() is None
    assert str(elsewhere) in rec(elsewhere / "fb" / "Xvfb_screen0").refusal()
    assert str(elsewhere) in rec(allowed / "fb" / "s", elsewhere / "stream").refusal()


def test_refusal_agrees_with_the_real_capture_process(tmp_path, monkeypatch):
    """The regression itself: the paths `refusal` rejects are the ones that kill the capture."""
    elsewhere = outside(tmp_path, monkeypatch)
    allowed = tmp_path / "allowed"
    fb = allowed / "fb" / "Xvfb_screen0"
    rec = video.RunRecorder(fb, "r", root=elsewhere)
    assert rec.refusal()
    done = subprocess.run(
        [sys.executable, "-P", "-m", "live.video", "capture", "--fb", str(fb), "--out"]
        + [str(rec.dir / "run.mp4")],
        cwd=allowed,
        env=video.capture_env(),
        capture_output=True,
        text=True,
        timeout=300,
    )
    assert done.returncode == 2
    assert "refusing to capture" in done.stderr and "Traceback" not in done.stderr
    assert str(elsewhere) in done.stderr


class DyingProc(FakeProc):
    """A capture that runs until `die` is set, then exits with `code`."""

    def __init__(self, code):
        super().__init__()
        self.code = code
        self.die = threading.Event()

    def wait(self, timeout=None):
        if self.returncode is None:
            assert self.die.wait(timeout if timeout is not None else 180)
            self.returncode = self.code
        return self.returncode

    def send_signal(self, sig):
        self.signals.append(sig)
        self.code = 0
        self.die.set()


def test_a_capture_that_dies_under_a_live_run_is_reported_when_it_dies(tmp_path):
    proc = DyingProc(code=1)
    said = threading.Event()
    logs: list[str] = []

    def log(line):
        logs.append(line)
        if "RECORDING STOPPED" in line:
            said.set()

    rec = video.RunRecorder(
        tmp_path / "fb" / "Xvfb_screen0",
        "run-20270101-000001",
        root=tmp_path / "videos",
        log=log,
        popen=lambda cmd, **kw: proc,
    )
    assert rec.start()
    assert not said.is_set() and rec.failed is None  # alive: nothing to report
    rec.video.with_suffix(".capture.log").write_text("[video] no ffmpeg on this host\n")
    proc.die.set()
    assert said.wait(180), logs
    line = next(line for line in logs if "RECORDING STOPPED" in line)
    assert "died (1)" in line and "NOT recorded" in line and "no ffmpeg on this host" in line
    assert "died (1)" in rec.failed and not rec.alive()


def test_a_capture_stopped_by_the_run_is_not_reported_as_dead(tmp_path, monkeypatch):
    monkeypatch.setattr(video, "ffmpeg_path", lambda: None)  # no remux in this test
    proc = DyingProc(code=1)
    logs: list[str] = []
    rec = video.RunRecorder(
        tmp_path / "fb" / "Xvfb_screen0",
        "run-20270101-000002",
        root=tmp_path / "videos",
        log=logs.append,
        popen=lambda cmd, **kw: proc,
    )
    assert rec.start()
    rec.stop()
    for thread in threading.enumerate():
        if thread.name == "video-watch":
            thread.join(180)
    assert proc.signals and rec.failed is None
    assert not any("RECORDING STOPPED" in line for line in logs)


def test_status_updates_the_burned_in_line_atomically_and_the_subtitles(tmp_path):
    rec, _, clock, _ = recorder(tmp_path)
    rec.start()
    clock.t = 3.0
    rec.status(tick=180, step="m1-0001-walk walk(x=1)", milestone="M1")
    assert rec.overlay.read_text() == (
        "run-20261212-000000  wall 0:00:03  tick 180 (game 0:00:03)  M1  m1-0001-walk walk(x=1)\n"
    )
    assert not rec.overlay.with_suffix(".tmp").exists()
    clock.t = 4.0
    rec.status(tick=240)  # a tick alone moves the picture's line, not the subtitles
    assert "tick 240" in rec.overlay.read_text()
    assert [t for t, _ in rec.events] == [0.0, 3.0]
    rec.status(nonsense=1)  # unknown fields are ignored
    assert "nonsense" not in rec.overlay.read_text()


def test_stop_finalises_writes_subtitles_and_reports_a_dead_capture(tmp_path, monkeypatch):
    monkeypatch.setattr(video, "ffmpeg_path", lambda: None)  # no remux in this test
    rec, logs, clock, _ = recorder(tmp_path)
    rec.start()
    clock.t = 2.0
    rec.status(step="m1-0001-walk", milestone="M1")
    clock.t = 9.0
    rec.stop()
    assert rec.proc.signals  # asked to finish, not killed
    srt = (rec.dir / "run.srt").read_text()
    assert "00:00:02,000 --> 00:00:09,000" in srt and "m1-0001-walk" in srt
    assert not rec.overlay.exists()

    dead, logs, _, _ = recorder(tmp_path / "second", popen=lambda cmd, **kw: FakeProc(returncode=1))
    dead.start()
    dead.stop()
    assert "died" in dead.failed and any("recorder problem" in line for line in logs)


def test_a_resumed_run_records_a_new_part_instead_of_overwriting(tmp_path):
    rec, _, _, made = recorder(tmp_path)
    rec.dir.mkdir(parents=True)
    (rec.dir / "run.mp4").write_bytes(b"first part")
    rec.start()
    assert rec.video.name == "run-part2.mp4"
    (rec.dir / "run-part2.mp4").write_bytes(b"second")
    assert [p.name for p in rec.parts()] == ["run.mp4", "run-part2.mp4"]
    assert (rec.dir / "run.mp4").read_bytes() == b"first part"


def test_follow_tick_survives_a_sensor_that_raises(tmp_path):
    rec, _, _, _ = recorder(tmp_path)
    rec.start()
    seen = []

    def read_tick():
        seen.append(1)
        if len(seen) == 1:
            raise OSError("sensor mid-restart")
        rec._ticker_stop.set()
        return 4242

    rec.follow_tick(read_tick, every=0.001)
    rec._ticker.join(timeout=5)
    assert "tick 4242" in rec.overlay.read_text()


def test_finish_copies_the_report_with_what_was_recorded(tmp_path, monkeypatch):
    monkeypatch.setattr(video, "ffmpeg_path", lambda: None)
    monkeypatch.setattr(video, "probe", lambda p: {"ok": False, "path": str(p), "error": "stub"})
    rec, logs, _, _ = recorder(tmp_path)
    rec.start()
    (rec.dir / "run.mp4").write_bytes(b"not really a video")
    report = tmp_path / "report.json"
    report.write_text(json.dumps({"milestones_reached": ["M1"], "verified_steps": 24}))
    info = rec.finish(report)
    copied = json.loads((rec.dir / "report.json").read_text())
    assert copied["milestones_reached"] == ["M1"]
    assert copied["video"]["dir"] == str(rec.dir) == info["dir"]
    assert json.loads(report.read_text())["video"]["parts"][0]["error"] == "stub"


@pytest.mark.skipif(video.ffmpeg_path() is None, reason="no ffmpeg on this host")
def test_capture_encodes_a_real_playable_video_from_a_screen_file(tmp_path):
    """End to end without X: a fake screen file in, H.264 out, probed."""
    fb = tmp_path / "Xvfb_screen0"
    xwd_file(fb, width=64, height=48)
    out = tmp_path / "run.mp4"
    overlay = tmp_path / "overlay.txt"
    overlay.write_text("run-test  tick 1  M1  step\n")
    proc = subprocess.Popen(
        [sys.executable, "-P", "-m", "live.video", "capture", "--fb", str(fb), "--out", str(out),
         "--overlay", str(overlay), "--fps", "10", "--stats", str(tmp_path / "stats.json")],
        cwd=str(tmp_path),  # the capture's cwd is an allowed root, as the run's is
        env=video.capture_env(),
    )  # fmt: skip
    try:
        deadline = time.monotonic() + 20
        while time.monotonic() < deadline and not out.exists():
            time.sleep(0.1)
        time.sleep(1.5)  # a second and a half of "screen"
    finally:
        proc.terminate()
        assert proc.wait(timeout=60) == 0
    stats = json.loads((tmp_path / "stats.json").read_text())
    assert stats["frames"] > 0 and stats["exit"] == 0
    info = video.probe(out)
    assert info["ok"], info
    assert info["codec"] == "h264" and info["pix_fmt"] == "yuv420p"
    assert (info["width"], info["height"]) == (64, 48) and info["frames"] > 0


needs_ffmpeg = pytest.mark.skipif(video.ffmpeg_path() is None, reason="no ffmpeg on this host")


def record_seconds(tmp_path, seconds=1.2, name="run.mp4", size=(64, 48)) -> Path:
    """Run the capture loop in this process on a fake screen file."""
    import threading

    fb = tmp_path / "Xvfb_screen0"
    xwd_file(fb, width=size[0], height=size[1])
    out = tmp_path / name
    stop = threading.Event()
    timer = threading.Timer(seconds, stop.set)
    timer.start()
    try:
        code = video.capture(fb, out, None, fps=10, stats=tmp_path / "stats.json", stop=stop)
    finally:
        timer.cancel()
    assert code == 0
    return out


@needs_ffmpeg
def test_capture_loop_counts_frames_and_finalises(tmp_path):
    out = record_seconds(tmp_path)
    stats = json.loads((tmp_path / "stats.json").read_text())
    assert stats["exit"] == 0 and 5 <= stats["frames"] <= 20
    info = video.probe(out)
    assert info["ok"] and info["codec"] == "h264" and info["frames"] > 0
    assert 0.5 <= info["duration_s"] <= 3.0  # real time, not sped up or stretched


def test_capture_waits_for_the_display_and_stops_cleanly_without_one(tmp_path, monkeypatch):
    """Started before the X server exists (the recorder starts before boot):
    it waits for the screen file, and a stop while waiting is not an error.

    The wait comes before any encoder is started, so this holds whether or not
    the host has an ffmpeg: one is named here and must never be launched."""
    import threading

    def no_encoder(*args, **kwargs):
        raise AssertionError("the encoder started without a display")

    monkeypatch.setattr(video, "ffmpeg_path", lambda: "/nonexistent/ffmpeg")
    monkeypatch.setattr(video.subprocess, "Popen", no_encoder)
    stop = threading.Event()
    threading.Timer(0.3, stop.set).start()
    assert video.capture(tmp_path / "never", tmp_path / "o.mp4", None, stop=stop) == 0
    assert not (tmp_path / "o.mp4").exists()


def test_capture_without_ffmpeg_fails_with_a_message_not_a_traceback(tmp_path, monkeypatch, capsys):
    import threading

    monkeypatch.setattr(video, "ffmpeg_path", lambda: None)
    assert video.capture(tmp_path / "fb", tmp_path / "o.mp4", None, stop=threading.Event()) == 2
    assert "no ffmpeg" in capsys.readouterr().err


def test_probe_reports_a_broken_file_instead_of_raising(tmp_path):
    bad = tmp_path / "bad.mp4"
    bad.write_bytes(b"not a video")
    info = video.probe(bad)
    assert info["ok"] is False


def test_probe_without_ffprobe_says_so(monkeypatch, tmp_path):
    monkeypatch.setattr(video, "ffprobe_path", lambda: None)
    assert video.probe(tmp_path / "x.mp4") == {"ok": False, "error": "no ffprobe"}


@needs_ffmpeg
def test_stop_and_finish_leave_one_seekable_video_and_the_report(tmp_path):
    """The whole after-run path on a real (tiny) recording."""
    rec, logs, clock, _ = recorder(tmp_path)
    rec.start()  # a fake process; the video itself is recorded in-process below
    record_seconds(tmp_path / "videos" / rec.run_id, seconds=1.5, size=(128, 96))
    (tmp_path / "videos" / rec.run_id / "stats.json").rename(rec.video.with_suffix(".stats.json"))
    clock.t = 1.5
    rec.status(step="m1-0001-walk", milestone="M1")
    rec.stop()
    assert rec.failed is None
    # remuxed in place: a plain MP4 whose index comes first (faststart)
    head = rec.video.read_bytes()[:4096]
    assert head.index(b"moov") < head.index(b"mdat")
    report = tmp_path / "report.json"
    report.write_text(json.dumps({"milestones_reached": ["M1"], "verified_steps": 24}))
    info = rec.finish(report)
    assert info["error"] is None and info["parts"][0]["ok"]
    assert info["capture"]["frames"] > 0
    # exactly one video, the real-time capture; no time-lapse anywhere
    assert [p.name for p in rec.dir.glob("*.mp4")] == ["run.mp4"]
    assert not (rec.dir / "timelapse.mp4").exists() and (rec.dir / "report.json").exists()
    assert "timelapse" not in info and "timelapse" not in json.loads(report.read_text())["video"]
    assert "timelapse" not in (rec.dir / "report.json").read_text()
    assert not any("timelapse" in line for line in logs)


def test_finish_prunes_under_disk_pressure_but_never_deletes_its_own_run(tmp_path, monkeypatch):
    monkeypatch.setattr(video, "probe", lambda p: {"ok": False, "path": str(p), "error": "stub"})
    rec, logs, _, _ = recorder(tmp_path)
    videos = tmp_path / "videos"
    for i in range(1, 8):  # seven earlier runs, all newer on disk than this one
        d = videos / f"run-2026120{i}-000000"
        d.mkdir(parents=True, exist_ok=True)
        (d / "run.mp4").write_bytes(b"x" * 8192)
        os.utime(d, (2_000_000_000 + i, 2_000_000_000 + i))
    rec.start()
    os.utime(rec.dir, (1000, 1000))  # this run looks oldest, but it is the one being written
    each = video.dir_bytes(videos / "run-20261201-000000")
    monkeypatch.setattr(video.shutil, "disk_usage", lambda _p: Usage(99 * each, 1 * each))
    rec.finish(None)
    left = sorted(p.name for p in videos.iterdir())
    assert rec.run_id in left and "run-20261207-000000" in left  # own run + the newest
    assert left == ["run-20261207-000000", rec.run_id]
    assert sum("deleted the recording" in line for line in logs) == 6


def test_finish_keeps_every_run_while_the_disk_has_room(tmp_path, monkeypatch):
    monkeypatch.setattr(video, "probe", lambda p: {"ok": False, "path": str(p), "error": "stub"})
    rec, logs, _, _ = recorder(tmp_path)
    videos = tmp_path / "videos"
    for i in range(1, 12):
        (videos / f"run-2026120{i:02d}-000000").mkdir(parents=True, exist_ok=True)
    rec.start()
    monkeypatch.setattr(video.shutil, "disk_usage", lambda _p: Usage(40, 60))
    rec.finish(None)
    assert len(list(videos.iterdir())) == 12
    assert not any("deleted the recording" in line for line in logs)


def test_the_capture_module_is_runnable_as_a_command(tmp_path, monkeypatch):
    seen = {}
    monkeypatch.setattr(video, "capture", lambda *a, **kw: seen.update(args=a, kw=kw) or 0)
    monkeypatch.chdir(tmp_path)  # relative paths resolve against the cwd, an allowed root
    code = video.main(
        ["capture", "--fb", "fb", "--out", "o.mp4", "--overlay", "t.txt", "--fps", "12"]
    )
    assert code == 0
    here = tmp_path.resolve()
    assert seen["args"] == (here / "fb", here / "o.mp4", here / "t.txt")
    assert seen["kw"] == {"fps": 12, "stats": None, "hls_dir": None}


def test_video_root_default_and_override(monkeypatch, tmp_path):
    monkeypatch.setenv("FBOT_VIDEOS", str(tmp_path))
    assert video.video_root() == tmp_path
    monkeypatch.delenv("FBOT_VIDEOS")
    monkeypatch.setenv("HOME", str(tmp_path / "home"))
    assert video.video_root() == tmp_path / "home" / "Videos" / "factorio-speedrun"


@pytest.mark.parametrize(
    ("seconds", "text"),
    [
        (0, "0:00:00"),
        (-5, "0:00:00"),  # negative counts as zero
        (59.9, "0:00:59"),  # whole seconds, truncated
        (61, "0:01:01"),
        (3599, "0:59:59"),
        (3600, "1:00:00"),
        (3725, "1:02:05"),
        (90061, "25:01:01"),  # hours do not wrap at a day
    ],
)
def test_clock_text_is_h_mm_ss(seconds, text):
    assert video.clock_text(seconds) == text


def test_status_line_shows_wall_time_game_time_from_the_tick_and_the_speed(tmp_path):
    rec, _, clock, _ = recorder(tmp_path)
    clock.t = 100.0
    rec.start()  # wall time counts from here
    clock.t = 160.0
    rec.status(tick=480 * 60, speed=8, milestone="M1", step="m1-0001-walk")
    # one wall minute; 28800 ticks are eight game minutes
    assert rec.overlay.read_text() == (
        "run-20261212-000000  wall 0:01:00  tick 28800 (game 0:08:00)  x8  M1  m1-0001-walk\n"
    )
    clock.t = 100.0 + 3725
    rec.status(tick=60 * 3600 * 2)
    assert "wall 1:02:05  tick 432000 (game 2:00:00)  x8" in rec.overlay.read_text()


def test_status_line_of_the_default_run_has_no_speed_and_no_tick_yet(tmp_path):
    rec, _, _, _ = recorder(tmp_path)
    # before the capture starts the wall time is zero
    assert rec._line() == "run-20261212-000000  wall 0:00:00  tick -  -  booting"
    rec.start()
    rec.status(milestone="M1", step="s")
    assert rec.overlay.read_text() == "run-20261212-000000  wall 0:00:00  tick -  M1  s\n"
    assert " x" not in rec.overlay.read_text()
