"""Tests for live/videoserve.py (LAN video server with byte-range support)."""

from __future__ import annotations

import http.client
import json
import os
import signal
import socket
import sys
import threading
from collections.abc import Iterator
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from live import videoserve  # noqa: E402


def request(
    port: int,
    method: str,
    target: str,
    headers: dict[str, str] | None = None,
) -> tuple[int, dict[str, str], bytes]:
    """Issue an HTTP request directly to 127.0.0.1:port without client path normalization."""
    conn = http.client.HTTPConnection("127.0.0.1", port, timeout=5)
    try:
        conn.request(method, target, headers=headers or {})
        resp = conn.getresponse()
        body = resp.read()
        resp_headers = {k.lower(): v for k, v in resp.getheaders()}
        return resp.status, resp_headers, body
    finally:
        conn.close()


@pytest.fixture
def video_tree(tmp_path: Path) -> Path:
    """Create a synthetic recordings directory with multiple runs and non-run files."""
    videoserve._summary.cache_clear()

    # Older run with report.json and run.srt
    old_run = tmp_path / "run-2026-01-01-1000"
    old_run.mkdir()
    (old_run / "run.mp4").write_bytes(bytes(i % 251 for i in range(1000)))
    (old_run / "run.srt").write_text("1\n00:00:00,000 --> 00:00:02,000\nhello\n", encoding="utf-8")
    (old_run / "report.json").write_text(
        json.dumps(
            {
                "fast": 8,
                "report": {
                    "furthest_milestone": "M4-green-science",
                    "verified_steps": 12,
                    "total_steps": 20,
                    "stopped_at": "step 13",
                    "wall_seconds": 360,
                },
            }
        ),
        encoding="utf-8",
    )
    (old_run / "secret.txt").write_text("do not serve", encoding="utf-8")

    # Newer run without report.json or srt
    new_run = tmp_path / "run-2026-02-02-2000"
    new_run.mkdir()
    (new_run / "run.mp4").write_bytes(b"NEWMP4" * 50)

    # Incomplete run dir (no run.mp4) should not appear in the index
    empty_run = tmp_path / "run-2026-03-03-3000"
    empty_run.mkdir()
    (empty_run / "report.json").write_text("{}", encoding="utf-8")

    # Non-run directory and top-level secret file
    other = tmp_path / "notes"
    other.mkdir()
    (other / "run.mp4").write_bytes(b"not a run dir")
    (tmp_path / "top-secret.txt").write_text("nope", encoding="utf-8")

    return tmp_path


@pytest.fixture
def server_port(video_tree: Path) -> Iterator[int]:
    """Start videoserve on 127.0.0.1:0 in a background thread and shut it down cleanly."""
    srv = videoserve.make_server(video_tree, "127.0.0.1", 0)
    thread = threading.Thread(target=srv.serve_forever, kwargs={"poll_interval": 0.02}, daemon=True)
    thread.start()
    try:
        yield srv.server_address[1]
    finally:
        srv.shutdown()
        srv.server_close()
        thread.join(timeout=5)


def test_index_lists_runs_newest_first_with_summary(server_port: int) -> None:
    code, headers, body = request(server_port, "GET", "/")
    html = body.decode("utf-8")

    assert code == 200
    assert headers["content-type"] == "text/html; charset=utf-8"
    assert headers["x-content-type-options"] == "nosniff"

    # Newest run appears before older run; incomplete run and non-run dir are omitted.
    pos_new = html.index("run-2026-02-02-2000")
    pos_old = html.index("run-2026-01-01-1000")
    assert pos_new < pos_old
    assert "run-2026-03-03-3000" not in html
    assert "notes" not in html

    # Summary line from report.json and fallback for missing report.json
    assert "furthest M4-green-science, 12/20 steps, stopped at step 13, fast x8, wall 6 min" in html
    assert "no report" in html


def test_run_page_renders_video_and_tracks(server_port: int) -> None:
    code, headers, body = request(server_port, "GET", "/run-2026-01-01-1000/")
    html = body.decode("utf-8")
    assert code == 200
    assert headers["content-type"] == "text/html; charset=utf-8"
    assert "<video controls preload=metadata src='/run-2026-01-01-1000/run.mp4'>" in html
    assert "<track kind=subtitles src='/run-2026-01-01-1000/run.srt' default>" in html
    assert "report.json" in html

    # Run without srt omits the <track> element
    code2, _, body2 = request(server_port, "GET", "/run-2026-02-02-2000/")
    html2 = body2.decode("utf-8")
    assert code2 == 200
    assert "<video controls preload=metadata src='/run-2026-02-02-2000/run.mp4'>" in html2
    assert "<track" not in html2


def test_full_get_allowed_files(server_port: int, video_tree: Path) -> None:
    expected_mp4 = (video_tree / "run-2026-01-01-1000" / "run.mp4").read_bytes()
    code, headers, body = request(server_port, "GET", "/run-2026-01-01-1000/run.mp4")
    assert code == 200
    assert headers["content-type"] == "video/mp4"
    assert headers["accept-ranges"] == "bytes"
    assert headers["content-length"] == str(len(expected_mp4))
    assert "content-range" not in headers
    assert body == expected_mp4

    code_srt, hdr_srt, body_srt = request(server_port, "GET", "/run-2026-01-01-1000/run.srt")
    assert code_srt == 200
    assert hdr_srt["content-type"] == "text/plain; charset=utf-8"
    assert b"hello" in body_srt

    code_rep, hdr_rep, body_rep = request(server_port, "GET", "/run-2026-01-01-1000/report.json")
    assert code_rep == 200
    assert hdr_rep["content-type"] == "application/json"
    assert json.loads(body_rep)["fast"] == 8


def test_byte_range_0_to_99(server_port: int, video_tree: Path) -> None:
    expected = (video_tree / "run-2026-01-01-1000" / "run.mp4").read_bytes()
    code, headers, body = request(
        server_port,
        "GET",
        "/run-2026-01-01-1000/run.mp4",
        headers={"Range": "bytes=0-99"},
    )
    assert code == 206
    assert headers["content-type"] == "video/mp4"
    assert headers["accept-ranges"] == "bytes"
    assert headers["content-range"] == f"bytes 0-99/{len(expected)}"
    assert headers["content-length"] == "100"
    assert body == expected[:100]


def test_open_ended_and_clamped_ranges(server_port: int, video_tree: Path) -> None:
    expected = (video_tree / "run-2026-01-01-1000" / "run.mp4").read_bytes()
    size = len(expected)

    code, headers, body = request(
        server_port,
        "GET",
        "/run-2026-01-01-1000/run.mp4",
        headers={"Range": "bytes=900-"},
    )
    assert code == 206
    assert headers["content-range"] == f"bytes 900-{size - 1}/{size}"
    assert headers["content-length"] == str(size - 900)
    assert body == expected[900:]

    code2, headers2, body2 = request(
        server_port,
        "GET",
        "/run-2026-01-01-1000/run.mp4",
        headers={"Range": "bytes=950-99999"},
    )
    assert code2 == 206
    assert headers2["content-range"] == f"bytes 950-{size - 1}/{size}"
    assert headers2["content-length"] == str(size - 950)
    assert body2 == expected[950:]


def test_suffix_range(server_port: int, video_tree: Path) -> None:
    expected = (video_tree / "run-2026-01-01-1000" / "run.mp4").read_bytes()
    size = len(expected)

    code, headers, body = request(
        server_port,
        "GET",
        "/run-2026-01-01-1000/run.mp4",
        headers={"Range": "bytes=-50"},
    )
    assert code == 206
    assert headers["content-range"] == f"bytes {size - 50}-{size - 1}/{size}"
    assert headers["content-length"] == "50"
    assert body == expected[-50:]

    # Suffix larger than file returns entire file as 206
    code2, headers2, body2 = request(
        server_port,
        "GET",
        "/run-2026-01-01-1000/run.mp4",
        headers={"Range": "bytes=-5000"},
    )
    assert code2 == 206
    assert headers2["content-range"] == f"bytes 0-{size - 1}/{size}"
    assert headers2["content-length"] == str(size)
    assert body2 == expected


@pytest.mark.parametrize(
    "bad_range",
    [
        "bytes=1000-1050",  # start == size
        "bytes=5000-",  # start > size
        "bytes=200-100",  # start > end
        "bytes=-0",  # zero-length suffix
        "bytes=-",  # empty bounds
        "bytes=abc-def",  # non-numeric
        "items=0-10",  # unsupported unit
        "bytes=0-10, 20-30",  # multi-range not supported
    ],
)
def test_unsatisfiable_and_bad_ranges_return_416(server_port: int, bad_range: str) -> None:
    code, headers, _ = request(
        server_port,
        "GET",
        "/run-2026-01-01-1000/run.mp4",
        headers={"Range": bad_range},
    )
    assert code == 416
    assert headers["content-range"] == "bytes */1000"


def test_head_requests_return_headers_with_empty_body(server_port: int) -> None:
    # Index page
    code, headers, body = request(server_port, "HEAD", "/")
    assert code == 200
    assert int(headers["content-length"]) > 0
    assert body == b""

    # Run page
    code, headers, body = request(server_port, "HEAD", "/run-2026-01-01-1000/")
    assert code == 200
    assert int(headers["content-length"]) > 0
    assert body == b""

    # Full file
    code, headers, body = request(server_port, "HEAD", "/run-2026-01-01-1000/run.mp4")
    assert code == 200
    assert headers["content-type"] == "video/mp4"
    assert headers["accept-ranges"] == "bytes"
    assert headers["content-length"] == "1000"
    assert body == b""

    # Range HEAD
    code, headers, body = request(
        server_port,
        "HEAD",
        "/run-2026-01-01-1000/run.mp4",
        headers={"Range": "bytes=0-99"},
    )
    assert code == 206
    assert headers["content-range"] == "bytes 0-99/1000"
    assert headers["content-length"] == "100"
    assert body == b""

    # Missing file
    code, _, body = request(server_port, "HEAD", "/run-2026-01-01-1000/secret.txt")
    assert code == 404
    assert body == b""


@pytest.mark.parametrize(
    "path",
    [
        "/../top-secret.txt",
        "/%2e%2e/top-secret.txt",
        "/run-2026-01-01-1000/../top-secret.txt",
        "/run-2026-01-01-1000/..%2ftop-secret.txt",
        "/run-2026-01-01-1000/..%2fnotes%2frun.mp4",
        "/run-2026-01-01-1000/secret.txt",
        "/run-2026-01-01-1000/run.mp4/extra",
        "/run-2026-01-01-1000/missing.mp4",
        "/run-2026-02-02-2000/report.json",  # allowed name, file absent
        "/notes/",
        "/notes/run.mp4",
        "/top-secret.txt",
        "/run-9999-99-99/",
        "/run-2026-01-01-1000%0a/run.mp4",
        "/etc/passwd",
    ],
)
def test_path_traversal_unknown_files_and_non_run_dirs_return_404(
    server_port: int, path: str
) -> None:
    code, _, _ = request(server_port, "GET", path)
    assert code == 404, path


def test_large_6mb_report_parsed_once_and_cached_by_mtime(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    videoserve._summary.cache_clear()

    run_dir = tmp_path / "run-2026-05-05-0500"
    run_dir.mkdir()
    (run_dir / "run.mp4").write_bytes(b"0" * 128)

    # Build a ~6 MB report.json deterministically
    report_path = run_dir / "report.json"
    padding = "x" * (6 * 1024 * 1024)
    payload = {
        "fast": 4,
        "report": {
            "furthest_milestone": "M9-rocket",
            "verified_steps": 42,
            "total_steps": 50,
            "wall_seconds": 1200,
        },
        "trace_blob": padding,
    }
    report_path.write_text(json.dumps(payload), encoding="utf-8")
    assert report_path.stat().st_size > 6 * 1024 * 1024

    parse_calls = 0
    real_loads = json.loads

    def counting_loads(*args: object, **kwargs: object) -> object:
        nonlocal parse_calls
        parse_calls += 1
        return real_loads(*args, **kwargs)

    monkeypatch.setattr(videoserve.json, "loads", counting_loads)

    srv = videoserve.make_server(tmp_path, "127.0.0.1", 0)
    thread = threading.Thread(target=srv.serve_forever, kwargs={"poll_interval": 0.02}, daemon=True)
    thread.start()
    try:
        port = srv.server_address[1]
        for _ in range(3):
            code, _, body = request(port, "GET", "/")
            assert code == 200
            assert b"furthest M9-rocket, 42/50 steps, fast x4, wall 20 min" in body

        assert parse_calls == 1
        info = videoserve._summary.cache_info()
        assert info.misses == 1
        assert info.hits == 2

        # Bumping mtime invalidates the cache key and triggers exactly one reparse
        st = report_path.stat()
        os.utime(report_path, (st.st_atime, st.st_mtime + 10.0))
        code, _, _ = request(port, "GET", "/")
        assert code == 200
        assert parse_calls == 2
        assert videoserve._summary.cache_info().misses == 2
    finally:
        srv.shutdown()
        srv.server_close()
        thread.join(timeout=5)


def test_empty_and_unreadable_report_edge_cases(tmp_path: Path) -> None:
    videoserve._summary.cache_clear()

    # Non-existent root yields an empty index rather than crashing
    assert "no recordings" in videoserve.index_html(tmp_path / "does-not-exist")

    run_dir = tmp_path / "run-2026-06-06-0600"
    run_dir.mkdir()
    (run_dir / "run.mp4").write_bytes(b"mp4")
    (run_dir / "report.json").write_text("{not valid json", encoding="utf-8")

    html = videoserve.index_html(tmp_path)
    assert "report unreadable" in html


def test_cli_defaults_and_overrides(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("FBOT_VIDEOSERVE_BIND", raising=False)
    seen: list[tuple[Path, str, int]] = []
    monkeypatch.setattr(
        videoserve,
        "serve",
        lambda root, bind, port: seen.append((root, bind, port)) or 0,
    )

    assert videoserve.main([]) == 0
    assert seen[-1] == (
        Path.home() / "Videos" / "factorio-speedrun",
        "127.0.0.1",
        10250,
    )

    monkeypatch.setenv("FBOT_VIDEOSERVE_BIND", "192.168.1.50")
    assert videoserve.main([]) == 0
    assert seen[-1] == (
        Path.home() / "Videos" / "factorio-speedrun",
        "192.168.1.50",
        10250,
    )

    assert videoserve.main(["--root", str(tmp_path), "--bind", "10.0.0.7", "--port", "0"]) == 0
    assert seen[-1] == (tmp_path, "10.0.0.7", 0)


@pytest.mark.parametrize(
    "valid_bind",
    ["127.0.0.1", "127.0.0.9", "10.0.0.7", "172.16.0.5", "192.168.1.50"],
)
def test_validate_bind_accepts_loopback_and_rfc1918_lan(valid_bind: str) -> None:
    assert videoserve.validate_bind(valid_bind) == valid_bind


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
        "224.0.0.1",
        "0127.0.0.1",
        "::1",
        "localhost",
        "example.com",
        "http://127.0.0.1",
        "--port",
        "127.0.0.1; id",
        "127.0.0.1\n",
    ],
)
def test_invalid_bind_is_rejected_across_api_env_and_cli(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
    bad_bind: str,
) -> None:
    monkeypatch.setattr(
        videoserve, "serve", lambda *a, **k: pytest.fail("serve must not run on bad bind")
    )
    with pytest.raises(ValueError):
        videoserve.validate_bind(bad_bind)
    with pytest.raises(ValueError):
        videoserve.make_server(tmp_path, bad_bind, 0)
    with pytest.raises(SystemExit) as exc_cli:
        videoserve.main(["--root", str(tmp_path), f"--bind={bad_bind}"])
    assert exc_cli.value.code == 2
    assert capsys.readouterr().err

    if bad_bind != "":
        monkeypatch.setenv("FBOT_VIDEOSERVE_BIND", bad_bind)
        with pytest.raises(ValueError):
            videoserve.default_bind()
        with pytest.raises(SystemExit) as exc_env:
            videoserve.main(["--root", str(tmp_path)])
        assert exc_env.value.code == 2
        assert capsys.readouterr().err


def test_serve_returns_2_on_invalid_bind_without_traceback(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    assert videoserve.serve(tmp_path, "0.0.0.0", 0) == 2
    assert "cannot serve" in capsys.readouterr().err


def test_deploy_unit_configures_explicit_lan_env_without_hardcoded_site_ip() -> None:
    import re

    unit = (Path(__file__).resolve().parent.parent / "deploy" / "videoserve.service").read_text(
        encoding="utf-8"
    )
    assert "EnvironmentFile=-%h/.config/factorio-bot/videoserve.env" in unit
    assert "FBOT_VIDEOSERVE_BIND" in unit
    assert "python3 -m live.videoserve" in unit
    active_lines = "\n".join(
        line for line in unit.splitlines() if line.strip() and not line.lstrip().startswith("#")
    )
    assert not re.search(r"\b(?:10|172\.(?:1[6-9]|2\d|3[01])|192\.168)\.\d+\.\d+\b", active_lines)
    assert "--bind 0.0.0.0" not in active_lines
    for directive in (
        "NoNewPrivileges=true",
        "ProtectSystem=strict",
        "ProtectHome=read-only",
        "PrivateTmp=true",
    ):
        assert directive in unit


def test_cli_bind_flag_overrides_env_for_deployed_service_compatibility(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("FBOT_VIDEOSERVE_BIND", "127.0.0.1")
    seen: list[tuple[Path, str, int]] = []
    monkeypatch.setattr(
        videoserve,
        "serve",
        lambda root, bind, port: seen.append((root, bind, port)) or 0,
    )
    assert (
        videoserve.main(["--root", str(tmp_path), "--bind", "192.168.1.50", "--port", "10250"]) == 0
    )
    assert seen == [(tmp_path, "192.168.1.50", 10250)]


def test_non_dict_report_shapes_render_as_unreadable(tmp_path: Path) -> None:
    videoserve._summary.cache_clear()

    list_run = tmp_path / "run-2026-07-01-0100"
    list_run.mkdir()
    (list_run / "run.mp4").write_bytes(b"mp4")
    (list_run / "report.json").write_text("[1, 2, 3]", encoding="utf-8")

    bad_nested = tmp_path / "run-2026-07-02-0200"
    bad_nested.mkdir()
    (bad_nested / "run.mp4").write_bytes(b"mp4")
    (bad_nested / "report.json").write_text('{"report": "not-a-dict"}', encoding="utf-8")

    rendered = videoserve.index_html(tmp_path)
    assert rendered.count("report unreadable") == 2


def test_file_stream_handles_early_eof_without_hanging(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    run_dir = tmp_path / "run-2026-08-01-0100"
    run_dir.mkdir()
    mp4 = run_dir / "run.mp4"
    payload = b"A" * 200
    mp4.write_bytes(payload)

    real_open = Path.open

    class TruncatedFile:
        def __init__(self, data: bytes) -> None:
            self._data = data
            self._returned = False

        def seek(self, offset: int) -> int:
            return offset

        def read(self, n: int = -1) -> bytes:
            if self._returned:
                return b""
            self._returned = True
            return self._data[:n]

        def __enter__(self) -> TruncatedFile:
            return self

        def __exit__(self, *exc: object) -> None:
            return None

    def fake_open(self: Path, mode: str = "r", *args: object, **kwargs: object):
        if self == mp4 and mode == "rb":
            return TruncatedFile(payload)
        return real_open(self, mode, *args, **kwargs)

    monkeypatch.setattr(videoserve, "CHUNK_SIZE", 64)
    monkeypatch.setattr(Path, "open", fake_open)

    srv = videoserve.make_server(tmp_path, "127.0.0.1", 0)
    thread = threading.Thread(target=srv.serve_forever, kwargs={"poll_interval": 0.02}, daemon=True)
    thread.start()
    try:
        port = srv.server_address[1]
        conn = http.client.HTTPConnection("127.0.0.1", port, timeout=5)
        try:
            conn.request("GET", "/run-2026-08-01-0100/run.mp4")
            resp = conn.getresponse()
            assert resp.status == 200
            with pytest.raises(http.client.IncompleteRead) as exc:
                resp.read()
            assert exc.value.partial == b"A" * 64
        finally:
            conn.close()

        # Server remains healthy after early EOF.
        code, _, _ = request(port, "GET", "/")
        assert code == 200
    finally:
        srv.shutdown()
        srv.server_close()
        thread.join(timeout=5)


def test_client_disconnect_mid_stream_is_ignored_cleanly(
    video_tree: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(videoserve, "CHUNK_SIZE", 100)
    base_cls = videoserve.make_handler(video_tree)
    errors: list[BaseException] = []
    disconnected = threading.Event()

    class DroppingHandler(base_cls):
        def _file(self, path: Path, ctype: str) -> None:
            real_write = self.wfile.write
            body_writes = 0

            def flaky_write(data: bytes) -> int:
                nonlocal body_writes
                # Allow headers through; drop on second body chunk to mimic a seek abort.
                if path.name == "run.mp4" and len(data) == 100:
                    body_writes += 1
                    if body_writes == 2:
                        disconnected.set()
                        raise BrokenPipeError("client seeked away")
                return real_write(data)

            self.wfile.write = flaky_write  # type: ignore[method-assign]
            try:
                super()._file(path, ctype)
            except BaseException as exc:
                errors.append(exc)
                raise

    srv = videoserve.ThreadingHTTPServer(("127.0.0.1", 0), DroppingHandler)
    srv.daemon_threads = True
    thread = threading.Thread(target=srv.serve_forever, kwargs={"poll_interval": 0.02}, daemon=True)
    thread.start()
    try:
        port = srv.server_address[1]
        conn = http.client.HTTPConnection("127.0.0.1", port, timeout=5)
        try:
            conn.request("GET", "/run-2026-01-01-1000/run.mp4")
            resp = conn.getresponse()
            assert resp.status == 200
            with pytest.raises(http.client.IncompleteRead):
                resp.read()
        finally:
            conn.close()
        assert disconnected.wait(timeout=2)
        assert errors == []

        # Server continues serving subsequent requests normally.
        code, _, _ = request(port, "GET", "/")
        assert code == 200
    finally:
        srv.shutdown()
        srv.server_close()
        thread.join(timeout=5)


def test_serve_handles_requests_and_stops_cleanly_on_sigterm(
    video_tree: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    real_make_server = videoserve.make_server
    bound_port: list[int] = []
    ready = threading.Event()
    client_result: list[tuple[int, bytes]] = []
    client_error: list[BaseException] = []

    def capturing_make_server(root: Path | str, bind: str, port: int):
        srv = real_make_server(root, bind, port)
        bound_port.append(srv.server_address[1])
        ready.set()
        return srv

    monkeypatch.setattr(videoserve, "make_server", capturing_make_server)

    def client_and_stop() -> None:
        try:
            assert ready.wait(timeout=5)
            code, _, body = request(bound_port[0], "GET", "/")
            client_result.append((code, body))
        except BaseException as exc:
            client_error.append(exc)
        finally:
            os.kill(os.getpid(), signal.SIGTERM)

    orig_term = signal.getsignal(signal.SIGTERM)
    orig_int = signal.getsignal(signal.SIGINT)
    worker = threading.Thread(target=client_and_stop, daemon=True)
    worker.start()
    try:
        rc = videoserve.serve(video_tree, "127.0.0.1", 0)
    finally:
        signal.signal(signal.SIGTERM, orig_term)
        signal.signal(signal.SIGINT, orig_int)
        worker.join(timeout=5)

    assert client_error == []
    assert rc == 0
    assert len(client_result) == 1
    assert client_result[0][0] == 200
    assert b"run-2026-01-01-1000" in client_result[0][1]
    assert f"http://127.0.0.1:{bound_port[0]}/" in capsys.readouterr().out


def test_serve_returns_2_when_port_is_already_in_use(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    sock = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
    try:
        sock.bind(("127.0.0.1", 0))
        sock.listen(1)
        busy_port = sock.getsockname()[1]
        assert videoserve.serve(tmp_path, "127.0.0.1", busy_port) == 2
        assert "cannot serve" in capsys.readouterr().err
    finally:
        sock.close()
