"""The run recorder (live/video.py): commands, pacing, subtitles, retention.

No ffmpeg and no X server here - the recorder's logic is tested as logic, and
the one test that encodes a real video is skipped where ffmpeg is missing.
"""

import json
import os
import struct
import subprocess
import sys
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


def run(name, mtime):
    return {"name": name, "mtime": mtime}


def test_prune_plan_keeps_the_newest_five_and_deletes_the_rest():
    runs = [run(f"run-{i}", i) for i in range(1, 7)]  # six runs, run-1 the oldest
    assert video.prune_plan(runs) == ["run-1"]
    assert video.VIDEO_KEEP_RUNS == 5
    assert video.prune_plan(runs[:5]) == []  # five or fewer: nothing to do
    assert video.prune_plan([]) == []
    ten = [run(f"run-{i:02d}", i) for i in range(10)]
    assert video.prune_plan(ten) == [f"run-{i:02d}" for i in range(5)]


def test_prune_plan_goes_by_mtime_then_name_not_by_how_far_a_run_got():
    # the oldest run is the only one that ever reached anything: it still goes
    runs = [run("run-a", 1), run("run-b", 9), run("run-c", 8), run("run-d", 7)]
    runs += [run("run-e", 6), run("run-f", 5), run("run-g", 5)]
    assert video.prune_plan(runs) == ["run-a", "run-f"]  # a tie on mtime: the later name is newer


def test_prune_plan_keep_protects_a_run_outside_the_newest_five():
    runs = [run(f"run-{i}", i) for i in range(1, 8)]
    assert video.prune_plan(runs, keep={"run-1"}) == ["run-2", "run-3"]  # run-1 holds a slot
    assert video.prune_plan(runs, keep={"run-7"}) == ["run-1", "run-2"]  # already newest: free
    assert video.prune_plan(runs, keep={"not-there"}) == ["run-1", "run-2"]
    # protecting more than the limit keeps them all and nothing else
    assert video.prune_plan(runs, keep_runs=1, keep={"run-1", "run-2"}) == [
        f"run-{i}" for i in range(3, 8)
    ]


def test_prune_removes_all_but_the_newest_five_directories(tmp_path):
    logs = []
    for i in range(1, 8):
        d = tmp_path / f"run-{i}"
        d.mkdir()
        (d / "run.mp4").write_bytes(b"x" * 10)
        os.utime(d, (1000 + i, 1000 + i))
    (tmp_path / "stray.txt").write_text("not a run directory")
    doomed = video.prune(tmp_path, keep={"run-1"}, log=logs.append)
    assert doomed == ["run-2", "run-3"]
    assert sorted(p.name for p in tmp_path.iterdir()) == [
        "run-1", "run-4", "run-5", "run-6", "run-7", "stray.txt",
    ]  # fmt: skip
    assert any("run-2" in line for line in logs)
    assert video.prune(tmp_path, log=logs.append) == []  # five left: a second pass is a no-op
    assert video.prune(tmp_path, keep_runs=4, log=logs.append) == ["run-1"]  # the oldest goes
    assert video.prune(tmp_path / "missing", log=logs.append) == []  # never raises


def test_prune_logs_a_directory_it_cannot_delete(tmp_path, monkeypatch):
    for i in range(6):
        (tmp_path / f"run-{i}").mkdir()
        os.utime(tmp_path / f"run-{i}", (1000 + i, 1000 + i))
    logs = []

    def boom(path):
        raise OSError("busy")

    monkeypatch.setattr(video.shutil, "rmtree", boom)
    assert video.prune(tmp_path, log=logs.append) == []
    assert any("could not prune" in line for line in logs)


# -- the recorder object ------------------------------------------------------------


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


def test_finish_runs_the_rolling_retention_but_never_deletes_its_own_run(tmp_path, monkeypatch):
    monkeypatch.setattr(video, "probe", lambda p: {"ok": False, "path": str(p), "error": "stub"})
    rec, logs, _, _ = recorder(tmp_path)
    videos = tmp_path / "videos"
    for i in range(1, 8):  # seven earlier runs, all newer on disk than this one
        d = videos / f"run-2026120{i}-000000"
        d.mkdir(parents=True, exist_ok=True)
        os.utime(d, (2_000_000_000 + i, 2_000_000_000 + i))
    rec.start()
    os.utime(rec.dir, (1000, 1000))  # this run looks oldest, but it is the one being written
    rec.finish(None)
    left = sorted(p.name for p in videos.iterdir())
    assert rec.run_id in left and len(left) == video.VIDEO_KEEP_RUNS
    assert left == [f"run-2026120{i}-000000" for i in range(4, 8)] + [rec.run_id]
    assert sum("deleted the recording" in line for line in logs) == 3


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
