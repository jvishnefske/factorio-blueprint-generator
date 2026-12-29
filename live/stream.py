"""Live view of a run: an HLS stream a phone's browser plays, and the file server for it.

A second, independent real-time tap of the frames the recorder already
captures for ``run.mp4`` (live/video.py): one more ffmpeg process, low bitrate,
writing a short rolling HLS playlist (``stream.m3u8`` plus ~2 s ``seg-N.ts``
files). It is "watch now", not an archive - ``run.mp4`` is the archive, and
nothing here is transcoded after the run ends.

HLS because iOS Safari plays it natively in a ``<video>`` tag, and Android
Chrome plays it with hls.js (the page loads it from a CDN, version-pinned and
integrity-checked).

Nothing here may slow or break the run:

- the tap is fed through a one-frame mailbox on its own thread: a stream
  encoder that is slow or dead can make the *stream* skip frames, never the
  ``run.mp4`` capture loop that feeds it;
- the file server is its own niced process (``python -m live.stream serve``),
  not a thread in the bot, bound to one address, and it serves exactly three
  kinds of path and nothing else;
- every failure is a line in a log, not an exception in the run.

The server is plain HTTP and unauthenticated: authentication is done by the
cluster's ingress in front of it (homelab-flux, ``fbot-stream``), the same
trust boundary as any other LAN backend there. Binding to one address keeps it
off the other interfaces; ``--allow`` narrows the *clients* further.

    python -m live.stream serve --dir DIR --bind 127.0.0.1 --port 8097
"""

from __future__ import annotations

import argparse
import contextlib
import ipaddress
import os
import re
import signal
import subprocess
import sys
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

from factorio_bot.safepath import local_bind_address

STREAM_BIND = "127.0.0.1"  # safe loopback default; FBOT_STREAM_BIND / --bind configure a LAN IP
STREAM_BIND_ENV = "FBOT_STREAM_BIND"
STREAM_PORT = 8097
PLAYLIST = "stream.m3u8"
SEGMENT_PATTERN = "seg-%d.ts"
SEGMENT_SECONDS = 2
PLAYLIST_SEGMENTS = 6  # the live window: ~12 s of video, plus the one ffmpeg keeps while deleting
STREAM_HEIGHT = 480  # phone-sized; a smaller source is not scaled up
STREAM_MAXRATE_KBPS = 500

HLS_JS = "https://cdn.jsdelivr.net/npm/hls.js@1.7.5/dist/hls.min.js"
HLS_JS_SRI = "sha384-OYXwUsBNRex9vwWB4Qxhv5BJQXmysScivKT6Q/AC3xiCOcczxtUcVMrTZ4DbM7M2"

SEGMENT_RE = re.compile(r"seg-\d+\.ts")


def validate_bind(addr: str) -> str:
    """Validate an IPv4 loopback or RFC 1918 LAN bind address."""
    return local_bind_address(addr)


def stream_bind() -> str:
    """Configured bind address from ``FBOT_STREAM_BIND``, else loopback ``127.0.0.1``."""
    raw = os.environ.get(STREAM_BIND_ENV)
    if raw is None or raw == "":
        return STREAM_BIND
    return validate_bind(raw)


def hls_cmd(
    ffmpeg: str,
    size: tuple[int, int],
    pix_fmt: str,
    out_dir: Path | str,
    fps: int,
    overlay_filter: str | None = None,
    maxrate_kbps: int = STREAM_MAXRATE_KBPS,
) -> list[str]:
    """The ffmpeg command: raw frames on stdin -> a rolling HLS playlist in `out_dir`.

    Same wall-clock timestamping and constant frame rate as the run video, so
    the stream is real time. A keyframe every segment (``-g`` = fps * seconds,
    no scene-cut keyframes) is what lets a player start on any segment.
    ``temp_file`` writes each file under a temporary name and renames it, so
    the server never hands out half a segment or a half-written playlist.
    """
    out_dir = Path(out_dir)
    filters = [f"scale=-2:'min({STREAM_HEIGHT},ih)'"]
    if overlay_filter:
        filters.append(overlay_filter)
    gop = fps * SEGMENT_SECONDS
    return [
        ffmpeg,
        "-loglevel",
        "error",
        "-y",
        "-use_wallclock_as_timestamps",
        "1",
        "-f",
        "rawvideo",
        "-pix_fmt",
        pix_fmt,
        "-s",
        f"{size[0]}x{size[1]}",
        "-i",
        "-",
        "-vf",
        ",".join(filters),
        "-fps_mode",
        "cfr",
        "-r",
        str(fps),
        "-c:v",
        "libx264",
        "-preset",
        "veryfast",
        "-tune",
        "zerolatency",
        "-profile:v",
        "main",
        "-crf",
        "30",
        "-maxrate",
        f"{maxrate_kbps}k",
        "-bufsize",
        f"{2 * maxrate_kbps}k",
        "-g",
        str(gop),
        "-keyint_min",
        str(gop),
        "-sc_threshold",
        "0",
        "-pix_fmt",
        "yuv420p",
        "-f",
        "hls",
        "-hls_time",
        str(SEGMENT_SECONDS),
        "-hls_list_size",
        str(PLAYLIST_SEGMENTS),
        "-hls_flags",
        "delete_segments+independent_segments+temp_file",
        # epoch-based numbering: a resumed run's stream never reuses a name
        "-hls_start_number_source",
        "epoch",
        "-hls_segment_filename",
        str(out_dir / SEGMENT_PATTERN),
        str(out_dir / PLAYLIST),
    ]


class StreamTap:
    """Feeds frames to the stream's ffmpeg without ever making the caller wait.

    `offer(frame)` leaves the newest frame in a one-slot mailbox and returns;
    a thread of its own writes it to ffmpeg's stdin. A slow encoder means
    skipped frames in the stream (ffmpeg fills the gap, the video stays real
    time); a dead one means the tap closes itself and `offer` does nothing.
    """

    def __init__(self, cmd: list[str], log_path: Path, env: dict[str, str], popen=subprocess.Popen):
        self.frames = 0
        self.dead: str | None = None
        self._slot: bytes | None = None
        self._cond = threading.Condition()
        self._closing = False
        self._proc = None
        self.code: int | None = None
        try:
            self._proc = popen(cmd, stdin=subprocess.PIPE, stderr=log_path.open("wb"), env=env)
        except OSError as exc:
            self.dead = f"could not start ffmpeg: {exc!r}"
            return
        self._thread = threading.Thread(target=self._pump, daemon=True, name="stream-tap")
        self._thread.start()

    def offer(self, frame: bytes) -> None:
        if self.dead is not None:
            return
        with self._cond:
            self._slot = frame
            self._cond.notify()

    def _pump(self) -> None:
        while True:
            with self._cond:
                while self._slot is None and not self._closing:
                    self._cond.wait()
                frame, self._slot = self._slot, None
            if frame is None:
                return
            try:
                self._proc.stdin.write(frame)
                self.frames += 1
            except (BrokenPipeError, ValueError, OSError):
                self.dead = "the stream encoder exited"
                return

    def close(self) -> int | None:
        """Stop feeding, let ffmpeg finish the playlist, return its exit code."""
        if self._proc is None:
            return None
        with self._cond:
            self._closing = True
            self._cond.notify()
        self._thread.join(timeout=5)
        with contextlib.suppress(OSError, ValueError):
            self._proc.stdin.close()
        try:
            self.code = self._proc.wait(timeout=15)
        except subprocess.TimeoutExpired:
            self._proc.kill()
            self.code = -9
            self.dead = self.dead or "the stream encoder had to be killed"
        if self.code not in (0, None) and self.dead is None:
            self.dead = f"the stream encoder exited {self.code}"
        return self.code


# -- the file server -------------------------------------------------------------------


def page_html() -> str:
    """The viewer page: a ``<video>`` that plays the playlist, native or via hls.js."""
    return f"""<!doctype html>
<html lang="en">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1, viewport-fit=cover">
<title>factorio-bot live</title>
<style>
  html, body {{ margin: 0; height: 100%; background: #000; color: #ccc;
    font: 14px system-ui, sans-serif; }}
  body {{ display: flex; flex-direction: column; }}
  video {{ width: 100%; flex: 1; min-height: 0; background: #000; }}
  #msg {{ padding: 6px 10px; }}
</style>
</head>
<body>
<video id="v" controls autoplay muted playsinline></video>
<div id="msg">connecting...</div>
<script src="{HLS_JS}" integrity="{HLS_JS_SRI}" crossorigin="anonymous"></script>
<script>
(function () {{
  var v = document.getElementById("v"), msg = document.getElementById("msg");
  var src = "{PLAYLIST}";
  function say(t) {{ msg.textContent = t; }}
  function start() {{
    // Safari and iOS play HLS natively; elsewhere hls.js feeds the same playlist in.
    if (v.canPlayType("application/vnd.apple.mpegurl")) {{
      v.src = src;
      v.addEventListener("error", function () {{
        say("waiting for a run...");
        setTimeout(start, 3000);
      }}, {{ once: true }});
    }} else if (window.Hls && Hls.isSupported()) {{
      var hls = new Hls({{ liveSyncDurationCount: 2, manifestLoadingMaxRetry: 1000 }});
      hls.loadSource(src);
      hls.attachMedia(v);
      hls.on(Hls.Events.ERROR, function (e, d) {{
        if (!d.fatal) return;
        say("waiting for a run...");
        hls.destroy();
        setTimeout(start, 3000);
      }});
    }} else {{
      say("this browser cannot play HLS");
      return;
    }}
    v.addEventListener("playing", function () {{ say("live"); }}, {{ once: true }});
    v.play().catch(function () {{}});
  }}
  start();
}})();
</script>
</body>
</html>
"""


def client_allowed(
    address: str, allow: list[ipaddress.IPv4Network | ipaddress.IPv6Network]
) -> bool:
    """True when no allow-list is set, or `address` is inside one of its networks."""
    if not allow:
        return True
    try:
        ip = ipaddress.ip_address(address)
    except ValueError:
        return False
    return any(ip in net for net in allow)


def make_handler(directory: Path, allow: list[ipaddress.IPv4Network | ipaddress.IPv6Network]):
    """A request handler that serves the page, the playlist and its segments, only."""
    page = page_html().encode()

    class Handler(BaseHTTPRequestHandler):
        server_version = "fbot-stream"
        sys_version = ""

        def log_message(self, *args):  # a request log line per segment is just noise
            pass

        def _send(self, code: int, ctype: str, body: bytes, cache: str, head: bool) -> None:
            self.send_response(code)
            self.send_header("Content-Type", ctype)
            self.send_header("Content-Length", str(len(body)))
            self.send_header("Cache-Control", cache)
            self.send_header("X-Content-Type-Options", "nosniff")
            self.end_headers()
            if not head:
                self.wfile.write(body)

        def _serve(self, head: bool) -> None:
            if not client_allowed(self.client_address[0], allow):
                return self._send(403, "text/plain", b"forbidden\n", "no-store", head)
            path = self.path.split("?", 1)[0]
            if path in ("/", "/index.html"):
                return self._send(200, "text/html; charset=utf-8", page, "no-store", head)
            if path == "/healthz":
                return self._send(200, "text/plain", b"ok\n", "no-store", head)
            name = path.lstrip("/")
            if name == PLAYLIST:
                ctype, cache = "application/vnd.apple.mpegurl", "no-store"
            elif SEGMENT_RE.fullmatch(name):
                ctype, cache = "video/mp2t", "public, max-age=60"
            else:
                return self._send(404, "text/plain", b"not found\n", "no-store", head)
            try:
                body = (directory / name).read_bytes()
            except OSError:  # not started yet, already rolled off, or the run is over
                return self._send(404, "text/plain", b"not found\n", "no-store", head)
            self._send(200, ctype, body, cache, head)

        def do_GET(self):
            self._serve(head=False)

        def do_HEAD(self):
            self._serve(head=True)

        def _refuse(self):
            self._send(405, "text/plain", b"read-only\n", "no-store", head=False)

        do_POST = do_PUT = do_DELETE = do_PATCH = do_OPTIONS = _refuse

    return Handler


def make_server(
    directory: Path, bind: str, port: int, allow: list[str] | None = None
) -> ThreadingHTTPServer:
    """The configured, bound server (``serve_forever()`` is the caller's)."""
    validated_bind = validate_bind(bind)
    networks = [ipaddress.ip_network(a, strict=False) for a in (allow or [])]
    server = ThreadingHTTPServer((validated_bind, port), make_handler(directory, networks))
    server.daemon_threads = True
    return server


def watch_parent(parent: int, shutdown, every: float = 2.0, getppid=os.getppid, wait=None) -> None:
    """Call `shutdown` once the process that started us is gone (the run died hard)."""
    wait = wait or threading.Event().wait
    while True:
        wait(every)
        if getppid() != parent:
            shutdown()
            return


def serve(directory: Path, bind: str, port: int, allow: list[str] | None = None) -> int:
    """Serve until SIGTERM/SIGINT. 0 on a clean stop, 2 if it could not bind."""
    with contextlib.suppress(OSError):
        os.nice(10)
    try:
        server = make_server(directory, bind, port, allow)
    except (OSError, ValueError) as exc:
        print(f"[stream] cannot serve {directory} on {bind}:{port}: {exc!r}", file=sys.stderr)
        return 2
    for sig in (signal.SIGTERM, signal.SIGINT):
        signal.signal(sig, lambda *_: threading.Thread(target=server.shutdown).start())
    threading.Thread(
        target=watch_parent, args=(os.getppid(), server.shutdown), daemon=True, name="parent-watch"
    ).start()
    print(f"[stream] serving {directory} on http://{bind}:{port}/", file=sys.stderr, flush=True)
    server.serve_forever()
    server.server_close()
    return 0


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("command", choices=("serve",))
    ap.add_argument("--dir", required=True, help="where ffmpeg writes the playlist and segments")
    ap.add_argument(
        "--bind",
        default=None,
        help=f"IPv4 loopback or LAN address to bind (default ${STREAM_BIND_ENV} or {STREAM_BIND})",
    )
    ap.add_argument("--port", type=int, default=STREAM_PORT)
    ap.add_argument(
        "--allow",
        action="append",
        default=[],
        help="only serve clients in this CIDR (repeatable; default: any that can reach the bind)",
    )
    args = ap.parse_args(argv)
    try:
        bind = validate_bind(args.bind) if args.bind is not None else stream_bind()
    except ValueError as exc:
        ap.error(str(exc))
    return serve(Path(args.dir), bind, args.port, args.allow)


if __name__ == "__main__":
    sys.exit(main())
