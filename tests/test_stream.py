"""The live HLS stream and its file server (live/stream.py), and its hooks in the recorder.

Same approach as test_video.py: the commands and the server are tested as logic
(a real server on a loopback port, fake processes), and the tests that need a
real ffmpeg - a playlist and segments that ffprobe accepts - skip where there is none.
"""

import json
import os
import signal
import subprocess
import sys
import threading
import time
import urllib.error
import urllib.request
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from live import stream, video  # noqa: E402
from tests.test_video import FakeProc, needs_ffmpeg, recorder, xwd_file  # noqa: E402

# -- the ffmpeg command ---------------------------------------------------------------


def test_hls_command_is_a_short_rolling_low_bitrate_stream(tmp_path):
    cmd = stream.hls_cmd("ffmpeg", (1280, 720), "bgr0", tmp_path, fps=10)
    text = " ".join(cmd)
    assert "-f rawvideo -pix_fmt bgr0 -s 1280x720 -i -" in text
    assert "-use_wallclock_as_timestamps 1" in text and "-fps_mode cfr -r 10" in text  # real time
    assert "-f hls -hls_time 2 -hls_list_size 6" in text  # ~2 s segments, a live window of 6
    flags = cmd[cmd.index("-hls_flags") + 1]
    assert {"delete_segments", "independent_segments", "temp_file"} <= set(flags.split("+"))
    # a keyframe every segment, and none in between
    assert cmd[cmd.index("-g") + 1] == "20" and cmd[cmd.index("-sc_threshold") + 1] == "0"
    assert "-pix_fmt yuv420p" in text and "-profile:v main" in text  # what phones decode
    assert cmd[cmd.index("-maxrate") + 1] == f"{stream.STREAM_MAXRATE_KBPS}k"
    assert stream.STREAM_MAXRATE_KBPS < video.MAXRATE_KBPS  # lighter than the archive
    assert cmd[-1] == str(tmp_path / "stream.m3u8")
    assert cmd[cmd.index("-hls_segment_filename") + 1] == str(tmp_path / "seg-%d.ts")


def test_hls_command_scales_down_to_phone_size_and_can_burn_the_status_in(tmp_path):
    plain = stream.hls_cmd("ffmpeg", (8, 8), "bgr0", tmp_path, fps=10)
    vf = plain[plain.index("-vf") + 1]
    assert vf == "scale=-2:'min(480,ih)'"  # never scaled *up*
    with_text = stream.hls_cmd("ffmpeg", (8, 8), "bgr0", tmp_path, 10, overlay_filter="drawtext=x")
    # scaled first, so the text is drawn at its final size and stays readable
    assert with_text[with_text.index("-vf") + 1] == f"{vf},drawtext=x"


def test_the_stream_uses_the_recorders_overlay_filter(tmp_path):
    font = tmp_path / "f.ttf"
    font.write_bytes(b"")
    flt = video.overlay_filter(tmp_path / "overlay.txt", str(font))
    assert flt.startswith("drawtext=") and "reload=1" in flt
    assert video.overlay_filter(None, str(font)) is None
    assert video.overlay_filter(tmp_path / "o", str(tmp_path / "missing.ttf")) is None
    # ...and run.mp4's own encoder still carries exactly that filter
    cmd = video.encoder_cmd(
        "ffmpeg", (8, 8), "bgr0", "o.mp4", overlay=tmp_path / "o", font=str(font)
    )
    assert video.overlay_filter(tmp_path / "o", str(font)) in cmd[cmd.index("-vf") + 1]


# -- the frame tap ------------------------------------------------------------------------


class Pipe:
    """A fake ffmpeg stdin: records writes, can block, can break."""

    def __init__(self):
        self.writes: list[bytes] = []
        self.gate = threading.Event()
        self.gate.set()
        self.broken = False
        self.closed = False

    def write(self, data):
        self.gate.wait(5)
        if self.broken:
            raise BrokenPipeError
        self.writes.append(data)

    def close(self):
        self.closed = True


class TapProc:
    def __init__(self, pipe, code=0, hang=False):
        self.stdin = pipe
        self.code = code
        self.hang = hang
        self.killed = False

    def wait(self, timeout=None):
        if self.hang and not self.killed:
            raise subprocess.TimeoutExpired("ffmpeg", timeout)
        return self.code

    def kill(self):
        self.killed = True


def make_tap(tmp_path, proc):
    return stream.StreamTap(["ffmpeg"], tmp_path / "s.log", {}, popen=lambda *a, **kw: proc)


def wait_for(cond, seconds=5.0):
    deadline = time.monotonic() + seconds
    while time.monotonic() < deadline and not cond():
        time.sleep(0.01)
    return cond()


def test_the_tap_writes_frames_on_a_thread_of_its_own(tmp_path):
    pipe = Pipe()
    tap = make_tap(tmp_path, TapProc(pipe))
    tap.offer(b"one")
    assert wait_for(lambda: pipe.writes == [b"one"])
    assert tap.close() == 0 and pipe.closed and tap.dead is None and tap.frames == 1


def test_a_stalled_encoder_never_makes_the_caller_wait_and_the_newest_frame_wins(tmp_path):
    pipe = Pipe()
    pipe.gate.clear()  # ffmpeg is not reading
    tap = make_tap(tmp_path, TapProc(pipe))
    started = time.monotonic()
    for n in range(500):
        tap.offer(b"frame%d" % n)
    assert time.monotonic() - started < 1.0  # offer() is a mailbox drop, not a pipe write
    pipe.gate.set()
    assert wait_for(lambda: pipe.writes and pipe.writes[-1] == b"frame499")
    assert len(pipe.writes) < 500  # the frames nobody had time for were dropped
    tap.close()


def test_a_dead_encoder_closes_the_tap_and_offering_goes_on_harmlessly(tmp_path):
    pipe = Pipe()
    pipe.broken = True
    tap = make_tap(tmp_path, TapProc(pipe, code=1))
    tap.offer(b"x")
    assert wait_for(lambda: tap.dead is not None)
    tap.offer(b"y")  # no exception, no wait
    assert tap.close() == 1 and "exited" in tap.dead


def test_a_tap_that_cannot_start_ffmpeg_is_dead_not_raising(tmp_path):
    def boom(*a, **kw):
        raise OSError("no ffmpeg")

    tap = stream.StreamTap(["ffmpeg"], tmp_path / "s.log", {}, popen=boom)
    assert "could not start" in tap.dead
    tap.offer(b"x")
    assert tap.close() is None


def test_an_encoder_that_exits_nonzero_at_the_end_is_reported(tmp_path):
    tap = make_tap(tmp_path, TapProc(Pipe(), code=3))
    assert tap.close() == 3 and tap.dead == "the stream encoder exited 3"


def test_an_encoder_that_will_not_finish_is_killed_not_waited_for(tmp_path):
    proc = TapProc(Pipe(), hang=True)
    tap = make_tap(tmp_path, proc)
    tap.offer(b"x")
    assert wait_for(lambda: tap.frames == 1)
    assert tap.close() == -9 and proc.killed and "killed" in tap.dead


# -- the page -----------------------------------------------------------------------------


def test_the_page_plays_the_playlist_natively_or_through_a_pinned_hls_js():
    page = stream.page_html()
    assert '<video id="v" controls autoplay muted playsinline>' in page  # iOS autoplay needs both
    assert 'var src = "stream.m3u8"' in page  # relative: works behind any path/host
    assert "application/vnd.apple.mpegurl" in page and "Hls.isSupported()" in page
    # the third-party script is version-pinned and integrity-checked
    assert f'src="{stream.HLS_JS}" integrity="{stream.HLS_JS_SRI}"' in page
    assert "@1.7.5/" in stream.HLS_JS and stream.HLS_JS_SRI.startswith("sha384-")
    # it keeps trying while the bot is between runs
    assert "waiting for a run" in page and "setTimeout(start" in page


# -- the server ---------------------------------------------------------------------------


@pytest.fixture
def served(tmp_path):
    """A real server on a loopback port, serving a directory with a playlist and segments."""
    (tmp_path / "stream.m3u8").write_text("#EXTM3U\n#EXT-X-VERSION:6\nseg-1.ts\n")
    (tmp_path / "seg-1.ts").write_bytes(b"\x47" * 188)
    (tmp_path / "secret.txt").write_text("not for the phone")
    started = []

    def start(allow=None):
        server = stream.make_server(tmp_path, "127.0.0.1", 0, allow)
        threading.Thread(target=server.serve_forever, daemon=True).start()
        started.append(server)
        return f"http://127.0.0.1:{server.server_address[1]}"

    yield start
    for server in started:
        server.shutdown()
        server.server_close()


def fetch(url, method="GET", data=None):
    req = urllib.request.Request(url, method=method, data=data)
    try:
        with urllib.request.urlopen(req, timeout=5) as res:
            return res.status, dict(res.headers), res.read()
    except urllib.error.HTTPError as err:
        return err.code, dict(err.headers), err.read()


def test_the_server_serves_the_page_the_playlist_and_the_segments(served):
    base = served()
    code, headers, body = fetch(base + "/")
    assert code == 200 and headers["Content-Type"].startswith("text/html")
    assert b"<video" in body and headers["Cache-Control"] == "no-store"
    assert fetch(base + "/index.html")[0] == 200
    code, headers, body = fetch(base + "/stream.m3u8?t=123")  # a cache-buster is harmless
    assert code == 200 and headers["Content-Type"] == "application/vnd.apple.mpegurl"
    assert headers["Cache-Control"] == "no-store" and body.startswith(b"#EXTM3U")
    code, headers, body = fetch(base + "/seg-1.ts")
    assert code == 200 and headers["Content-Type"] == "video/mp2t" and body == b"\x47" * 188
    assert fetch(base + "/healthz")[:1] == (200,)
    assert "Server" in headers and "Python" not in headers["Server"]


def test_the_server_serves_nothing_else(served):
    base = served()
    for path in (
        "/secret.txt",  # a real file in the directory, but not a playlist or a segment
        "/seg-1.ts/../secret.txt",
        "/../secret.txt",
        "/%2e%2e/secret.txt",
        "/seg-x.ts",
        "/seg-1.ts.bak",
        "/seg-2.ts",  # rolled off already
        "/etc/passwd",
    ):
        assert fetch(base + path)[0] == 404, path


def test_the_server_is_read_only_and_head_has_no_body(served):
    base = served()
    for method in ("POST", "PUT", "DELETE", "PATCH", "OPTIONS"):
        assert (
            fetch(base + "/stream.m3u8", method, data=b"x" if method != "OPTIONS" else None)[0]
            == 405
        ), method
    code, headers, body = fetch(base + "/stream.m3u8", "HEAD")
    assert code == 200 and body == b"" and int(headers["Content-Length"]) > 0


def test_the_server_answers_404_until_the_run_has_started_the_playlist(tmp_path):
    server = stream.make_server(tmp_path / "not-yet", "127.0.0.1", 0)
    threading.Thread(target=server.serve_forever, daemon=True).start()
    try:
        assert fetch(f"http://127.0.0.1:{server.server_address[1]}/stream.m3u8")[0] == 404
    finally:
        server.shutdown()
        server.server_close()


def test_the_allow_list_keeps_other_clients_out(served):
    assert fetch(served(allow=["127.0.0.0/8"]) + "/stream.m3u8")[0] == 200
    assert fetch(served(allow=["10.1.2.0/24"]) + "/stream.m3u8")[0] == 403
    assert fetch(served(allow=["10.1.2.0/24"]) + "/")[0] == 403  # the page too


def test_client_allowed_matches_networks_and_rejects_nonsense():
    import ipaddress

    nets = [ipaddress.ip_network("192.168.1.0/24")]
    assert stream.client_allowed("192.168.1.143", nets)
    assert not stream.client_allowed("192.168.2.1", nets)
    assert not stream.client_allowed("not-an-ip", nets)
    assert stream.client_allowed("8.8.8.8", [])  # no list: whoever can reach the bind address


def test_the_default_bind_is_loopback_and_the_environment_overrides_it(monkeypatch):
    monkeypatch.delenv("FBOT_STREAM_BIND", raising=False)
    assert stream.stream_bind() == "127.0.0.1" and stream.STREAM_PORT == 8097
    monkeypatch.setenv("FBOT_STREAM_BIND", "")
    assert stream.stream_bind() == "127.0.0.1"
    for lan in ("127.0.0.9", "10.0.0.7", "172.16.0.5", "192.168.1.50"):
        monkeypatch.setenv("FBOT_STREAM_BIND", lan)
        assert stream.stream_bind() == lan


@pytest.mark.parametrize(
    "bad_bind",
    [
        "",
        "   ",
        "0.0.0.0",
        "8.8.8.8",
        "169.254.169.254",
        "203.0.113.77",
        "255.255.255.255",
        "0127.0.0.1",
        "::1",
        "example.com",
        "--allow",
        "127.0.0.1; id",
    ],
)
def test_stream_rejects_unsafe_or_malformed_bind_addresses(tmp_path, monkeypatch, capsys, bad_bind):
    monkeypatch.setattr(stream, "serve", lambda *a, **k: pytest.fail("serve must not run"))
    with pytest.raises(ValueError):
        stream.validate_bind(bad_bind)
    with pytest.raises(ValueError):
        stream.make_server(tmp_path, bad_bind, 0)
    with pytest.raises(SystemExit) as exc_cli:
        stream.main(["serve", "--dir", str(tmp_path), f"--bind={bad_bind}"])
    assert exc_cli.value.code == 2
    assert capsys.readouterr().err
    if bad_bind != "":
        monkeypatch.setenv("FBOT_STREAM_BIND", bad_bind)
        with pytest.raises(ValueError):
            stream.stream_bind()
        with pytest.raises(SystemExit) as exc_env:
            stream.main(["serve", "--dir", str(tmp_path)])
        assert exc_env.value.code == 2
        assert capsys.readouterr().err
    with pytest.raises(ValueError):
        recorder(tmp_path, stream_dir=tmp_path / "stream", stream_bind=bad_bind)


def test_serve_reports_an_address_it_cannot_bind_instead_of_a_traceback(tmp_path, capsys):
    assert stream.serve(tmp_path, "203.0.113.77", 8097) == 2  # not an address of this host
    assert "cannot serve" in capsys.readouterr().err
    assert stream.serve(tmp_path, "127.0.0.1", 0, allow=["nonsense"]) == 2


def test_the_server_goes_when_the_run_that_started_it_is_gone():
    calls = []
    seen = iter([100, 100, 1])  # the parent changes on the third look
    stream.watch_parent(
        100, lambda: calls.append("shutdown"), getppid=lambda: next(seen), wait=lambda s: None
    )
    assert calls == ["shutdown"]


def test_serve_in_this_process_answers_then_stops_cleanly_on_sigterm(tmp_path, capsys):
    (tmp_path / "stream.m3u8").write_text("#EXTM3U\n")
    port = free_port()
    answers = []

    def client_then_term():
        for _ in range(100):
            try:
                answers.append(fetch(f"http://127.0.0.1:{port}/stream.m3u8")[0])
                break
            except OSError:
                time.sleep(0.05)
        os.kill(os.getpid(), signal.SIGTERM)

    before = {sig: signal.getsignal(sig) for sig in (signal.SIGTERM, signal.SIGINT)}
    threading.Thread(target=client_then_term, daemon=True).start()
    try:
        assert stream.serve(tmp_path, "127.0.0.1", port) == 0
    finally:
        for sig, handler in before.items():
            signal.signal(sig, handler)
    assert answers == [200] and "serving" in capsys.readouterr().err


def test_the_command_line_passes_its_arguments_to_serve(tmp_path, monkeypatch):
    seen = {}
    monkeypatch.setattr(stream, "serve", lambda d, b, p, a: seen.update(args=(d, b, p, a)) or 0)
    monkeypatch.setenv("FBOT_STREAM_BIND", "127.0.0.9")
    assert stream.main(["serve", "--dir", str(tmp_path), "--allow", "10.0.0.0/8"]) == 0
    assert seen["args"] == (tmp_path, "127.0.0.9", 8097, ["10.0.0.0/8"])
    stream.main(["serve", "--dir", str(tmp_path), "--bind", "127.0.0.1", "--port", "9"])
    assert seen["args"] == (tmp_path, "127.0.0.1", 9, [])


def free_port() -> int:
    import socket

    with socket.socket() as sock:
        sock.bind(("127.0.0.1", 0))
        return sock.getsockname()[1]


def test_the_server_runs_as_its_own_process_and_stops_on_sigterm(tmp_path):
    (tmp_path / "stream.m3u8").write_text("#EXTM3U\n")
    port = free_port()
    proc = subprocess.Popen(
        [sys.executable, "-m", "live.stream", "serve", "--dir", str(tmp_path),
         "--bind", "127.0.0.1", "--port", str(port), "--allow", "127.0.0.0/8"],
        cwd=str(video.ROOT), stderr=subprocess.PIPE,
    )  # fmt: skip
    try:
        base = f"http://127.0.0.1:{port}"
        ok = False
        for _ in range(100):
            try:
                ok = fetch(base + "/stream.m3u8")[0] == 200
                break
            except OSError:
                time.sleep(0.1)
        assert ok
    finally:
        proc.send_signal(signal.SIGTERM)
        assert proc.wait(timeout=20) == 0
        assert b"serving" in proc.stderr.read()
        proc.stderr.close()


# -- the recorder runs it -------------------------------------------------------------------


def test_no_stream_dir_means_no_server_and_no_hls_flag(tmp_path):
    rec, logs, _, made = recorder(tmp_path)
    assert rec.start()
    assert len(made) == 1 and "--hls-dir" not in made[0]
    assert not any("[stream]" in line for line in logs)
    rec.stop()  # nothing to stop


@pytest.mark.parametrize("bad_env", ["0.0.0.0", "8.8.8.8", "not-an-ip"])
def test_no_stream_dir_ignores_invalid_stream_bind_env(tmp_path, monkeypatch, bad_env):
    monkeypatch.setenv("FBOT_STREAM_BIND", bad_env)
    rec, logs, _, made = recorder(tmp_path, stream_dir=None)
    assert rec.stream_dir is None
    assert rec.stream_bind is None
    assert rec.start()
    assert len(made) == 1 and "--hls-dir" not in made[0]
    assert not any("[stream]" in line for line in logs)
    rec.stop()


def test_the_recorder_starts_the_capture_with_a_stream_and_its_file_server(tmp_path):
    scratch = tmp_path / "run" / "stream"
    rec, logs, _, made = recorder(
        tmp_path,
        stream_dir=scratch,
        stream_bind="192.168.1.50",
        stream_port=8097,
        stream_allow=["192.168.1.0/24", "10.0.0.0/8"],
    )
    assert rec.start()
    capture, server = made
    assert capture[capture.index("--hls-dir") + 1] == str(scratch)
    assert server[:4] == [sys.executable, "-m", "live.stream", "serve"]
    assert server[server.index("--bind") + 1] == "192.168.1.50"
    assert server[server.index("--port") + 1] == "8097"
    assert server[server.index("--dir") + 1] == str(scratch)
    allows = [server[i + 1] for i, a in enumerate(server) if a == "--allow"]
    assert allows == ["192.168.1.0/24", "10.0.0.0/8"]
    assert scratch.is_dir()
    # the scratch stream is not in the video archive
    assert not str(scratch).startswith(str(rec.dir.parent))
    assert any("live view at http://192.168.1.50:8097/" in line for line in logs)


def test_stopping_the_recording_stops_the_server_and_clears_the_scratch_files(
    tmp_path, monkeypatch
):
    monkeypatch.setattr(video, "ffmpeg_path", lambda: None)  # no remux in this test
    scratch = tmp_path / "stream"
    rec, logs, _, _ = recorder(tmp_path, stream_dir=scratch)
    rec.start()
    for name in ("stream.m3u8", "seg-1.ts", "seg-2.ts.tmp"):
        (scratch / name).write_text("x")
    (scratch / "keep.me").write_text("not ours")
    server = rec.stream_proc
    rec.stop()
    assert server.signals  # asked to stop
    assert rec.stream_proc is None
    assert sorted(p.name for p in scratch.iterdir()) == ["keep.me"]  # only what ffmpeg wrote


def test_a_server_that_cannot_start_is_a_log_line_and_the_recording_goes_on(tmp_path):
    calls = []

    def popen(cmd, **kw):
        calls.append(cmd)
        if "live.stream" in cmd:
            raise OSError("no such interpreter")
        return FakeProc()

    rec, logs, _, _ = recorder(tmp_path, popen=popen, stream_dir=tmp_path / "stream")
    assert rec.start() is True and rec.alive()  # the recording is unaffected
    assert any("no live view" in line and "goes on" in line for line in logs)
    assert rec.stream_proc is None
    rec.stop()


def test_a_server_that_died_is_reported_when_the_run_ends(tmp_path, monkeypatch):
    monkeypatch.setattr(video, "ffmpeg_path", lambda: None)

    def popen(cmd, **kw):
        return FakeProc(returncode=2) if "live.stream" in cmd else FakeProc()

    rec, logs, _, _ = recorder(tmp_path, popen=popen, stream_dir=tmp_path / "stream")
    rec.start()
    rec.stop()
    assert any("file server had exited (2)" in line for line in logs)
    assert not rec.failed  # the *recording* is fine


def test_a_resumed_run_starts_a_fresh_playlist(tmp_path):
    scratch = tmp_path / "stream"
    scratch.mkdir()
    (scratch / "seg-1.ts").write_text("from the part before")
    rec, _, _, _ = recorder(tmp_path, stream_dir=scratch)
    rec.start()
    assert list(scratch.iterdir()) == []


def test_finish_reports_a_stream_that_had_a_problem_without_failing_the_recording(tmp_path):
    rec, logs, _, _ = recorder(tmp_path)
    rec.start()
    rec.video.write_bytes(b"x")
    rec.video.with_suffix(".stats.json").write_text(
        json.dumps({"frames": 5, "dropped": 0, "exit": 0, "stream": {"error": "encoder exited"}})
    )
    info = rec.finish(None)
    assert info["capture"]["stream"]["error"] == "encoder exited"
    assert any("live stream had a problem: encoder exited" in line for line in logs)


# -- the capture loop, with a real ffmpeg -------------------------------------------------------


def record_with_stream(tmp_path, seconds=5.0, size=(64, 48)):
    fb = tmp_path / "Xvfb_screen0"
    xwd_file(fb, width=size[0], height=size[1])
    out, hls = tmp_path / "run.mp4", tmp_path / "stream"
    stop = threading.Event()
    timer = threading.Timer(seconds, stop.set)
    timer.start()
    try:
        code = video.capture(
            fb, out, None, fps=10, stats=tmp_path / "stats.json", stop=stop, hls_dir=hls
        )
    finally:
        timer.cancel()
    return code, out, hls, json.loads((tmp_path / "stats.json").read_text())


@needs_ffmpeg
def test_the_capture_leaves_a_valid_hls_playlist_and_segments_beside_the_run_video(tmp_path):
    code, out, hls, stats = record_with_stream(tmp_path)
    assert code == 0 and stats["stream"]["error"] is None and stats["stream"]["exit"] == 0
    assert stats["stream"]["frames"] > 0
    playlist = (hls / "stream.m3u8").read_text()
    assert playlist.startswith("#EXTM3U") and "#EXT-X-TARGETDURATION:2" in playlist
    segments = [line for line in playlist.splitlines() if line.endswith(".ts")]
    assert 1 <= len(segments) <= stream.PLAYLIST_SEGMENTS
    assert "#EXT-X-ENDLIST" in playlist  # finished cleanly, so a player stops instead of hanging
    for name in segments:
        info = video.probe(hls / name)
        assert info["ok"] and info["codec"] == "h264" and info["pix_fmt"] == "yuv420p", info
    # the run video is the same run, at its own size, unaffected
    info = video.probe(out)
    assert info["ok"] and (info["width"], info["height"]) == (64, 48)
    assert info["frames"] >= stats["stream"]["frames"] - 3  # the tap saw what the recorder saw


@needs_ffmpeg
def test_a_stream_encoder_that_dies_does_not_touch_the_run_video(tmp_path, monkeypatch):
    # an encoder that exits at once: the stream is dead from the first frame
    monkeypatch.setattr(stream, "hls_cmd", lambda *a, **kw: [sys.executable, "-c", "pass"])
    code, out, hls, stats = record_with_stream(tmp_path, seconds=1.5)
    assert code == 0 and stats["exit"] == 0
    assert stats["stream"]["error"]
    info = video.probe(out)
    assert info["ok"] and info["frames"] > 0


@needs_ffmpeg
def test_an_unwritable_stream_directory_costs_the_run_nothing(tmp_path):
    blocked = tmp_path / "stream"
    blocked.write_text("a file where the directory should be")
    fb = tmp_path / "Xvfb_screen0"
    xwd_file(fb, width=64, height=48)
    stop = threading.Event()
    timer = threading.Timer(1.0, stop.set)
    timer.start()
    try:
        code = video.capture(fb, tmp_path / "run.mp4", None, fps=10, stop=stop, hls_dir=blocked)
    finally:
        timer.cancel()
    assert code == 0 and video.probe(tmp_path / "run.mp4")["ok"]


def test_start_tap_is_off_without_a_directory_and_logs_when_it_cannot_start(
    tmp_path, monkeypatch, capsys
):
    assert video.start_tap("ffmpeg", (8, 8), "bgr0", None, 10, None, tmp_path / "o.mp4") is None
    monkeypatch.setattr(
        stream.StreamTap, "__init__", lambda self, *a, **kw: setattr(self, "dead", "no ffmpeg")
    )
    assert (
        video.start_tap("ffmpeg", (8, 8), "bgr0", tmp_path / "s", 10, None, tmp_path / "o.mp4")
        is None
    )
    assert "no live stream: no ffmpeg" in capsys.readouterr().err


def test_the_capture_command_line_accepts_hls_dir(tmp_path, monkeypatch):
    seen = {}

    def fake_capture(fb, out, overlay, fps=10, stats=None, stop=None, hls_dir=None):
        seen.update(hls_dir=hls_dir, out=out)
        return 0

    monkeypatch.setattr(video, "capture", fake_capture)
    monkeypatch.chdir(tmp_path)  # capture paths must lie in the checkout or the cwd
    hls = tmp_path / "hls"
    assert video.main(["capture", "--fb", "f", "--out", "o.mp4", "--hls-dir", str(hls)]) == 0
    assert seen["hls_dir"] == hls.resolve()
    video.main(["capture", "--fb", "f", "--out", "o.mp4"])
    assert seen["hls_dir"] is None


def test_the_environment_is_not_what_ffmpeg_gets_from_the_run():
    """The stream's ffmpeg is launched with the same cleaned environment as run.mp4's."""
    source = Path(video.__file__).read_text()
    assert 'stream.StreamTap(cmd, out.with_suffix(".stream.log"), clean_env())' in source
    assert os.environ.get("LD_LIBRARY_PATH") is None or "LD_LIBRARY_PATH" not in video.clean_env()
