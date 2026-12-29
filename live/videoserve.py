"""Serve recorded factorio-speedrun videos on the LAN: index page + byte-range file serving.

    python -m live.videoserve [--root DIR] [--bind ADDR] [--port N]

Stdlib only. Byte-range support is required for mp4 playback and seeking in iOS Safari
(``http.server`` has none). Serves only ``<root>/<run-dir>/{run.mp4,run.srt,report.json}``.
Unauthenticated: keep it on the LAN.
"""

from __future__ import annotations

import argparse
import html
import json
import os
import re
import signal
import sys
import threading
import time
from collections.abc import Mapping
from functools import lru_cache
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import unquote, urlsplit

from factorio_bot.safepath import local_bind_address

DEFAULT_BIND = "127.0.0.1"
BIND_ENV = "FBOT_VIDEOSERVE_BIND"
DEFAULT_PORT = 10250

ALLOWED: dict[str, str] = {
    "run.mp4": "video/mp4",
    "run.srt": "text/plain; charset=utf-8",
    "report.json": "application/json",
}
RUN_RE = re.compile(r"run-[0-9-]+")
RANGE_RE = re.compile(r"bytes=(\d*)-(\d*)")
CHUNK_SIZE = 1 << 20  # 1 MiB


def default_root() -> Path:
    """Default directory holding recorded ``run-*`` subdirectories."""
    return Path.home() / "Videos" / "factorio-speedrun"


def validate_bind(addr: str) -> str:
    """Validate an IPv4 loopback or RFC 1918 LAN bind address."""
    return local_bind_address(addr)


def default_bind() -> str:
    """Configured bind address from ``FBOT_VIDEOSERVE_BIND``, else loopback ``127.0.0.1``."""
    raw = os.environ.get(BIND_ENV)
    if raw is None or raw == "":
        return DEFAULT_BIND
    return validate_bind(raw)


@lru_cache(maxsize=64)
def _summary(path: str, mtime: float) -> str:
    """One-line summary from a (possibly 6 MB) ``report.json``, cached by mtime."""
    _ = mtime  # part of the lru_cache key
    try:
        data = json.loads(Path(path).read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return "report unreadable"
    if not isinstance(data, dict):
        return "report unreadable"
    rep = data.get("report", data)
    if not isinstance(rep, dict):
        return "report unreadable"
    parts = [f"furthest {rep.get('furthest_milestone') or '-'}"]
    steps = (rep.get("verified_steps"), rep.get("total_steps"))
    if steps[0] is not None:
        parts.append(f"{steps[0]}/{steps[1]} steps")
    if rep.get("stopped_at"):
        parts.append(f"stopped at {rep['stopped_at']}")
    if data.get("fast"):
        parts.append(f"fast x{data['fast']}")
    if rep.get("wall_seconds"):
        parts.append(f"wall {rep['wall_seconds'] / 60:.0f} min")
    return ", ".join(parts)


def parse_range(header: str, size: int) -> tuple[int, int] | None:
    """Parse a single ``Range: bytes=...`` header into inclusive ``(start, end)``.

    Returns ``None`` when the header is malformed or unsatisfiable for ``size``.
    """
    m = RANGE_RE.fullmatch(header.strip())
    if not m or (not m.group(1) and not m.group(2)):
        return None
    if m.group(1):
        start = int(m.group(1))
        end = min(int(m.group(2)), size - 1) if m.group(2) else size - 1
    else:  # suffix: last N bytes
        suffix = int(m.group(2))
        if suffix == 0:
            return None
        start = max(0, size - suffix)
        end = size - 1
    if start >= size or start > end:
        return None
    return start, end


def index_html(root: Path) -> str:
    """Render the index page listing recorded ``run-*`` directories newest first."""
    rows: list[str] = []
    if root.is_dir():
        run_dirs = sorted(
            (p for p in root.iterdir() if p.is_dir() and RUN_RE.fullmatch(p.name)),
            reverse=True,
        )
        for d in run_dirs:
            mp4 = d / "run.mp4"
            if not mp4.is_file():
                continue
            rep = d / "report.json"
            info = _summary(str(rep), rep.stat().st_mtime) if rep.is_file() else "no report"
            mp4_stat = mp4.stat()
            when = time.strftime("%Y-%m-%d %H:%M", time.localtime(mp4_stat.st_mtime))
            mb = mp4_stat.st_size / 1e6
            name = html.escape(d.name)
            rows.append(
                f"<li><b><a href='/{name}/'>{name}</a></b> &middot; {when} &middot; {mb:.0f} MB"
                f"<br><small>{html.escape(info)}</small></li>"
            )
    body = "\n".join(rows) or "<li>no recordings</li>"
    return (
        "<!doctype html><meta charset=utf-8><meta name=viewport content='width=device-width,"
        "initial-scale=1'><title>factorio-speedrun</title><style>body{font:16px system-ui;"
        "max-width:44em;margin:1em auto;padding:0 1em}li{margin:.8em 0}video{width:100%}"
        "</style><h1>factorio-speedrun</h1><ul>" + body + "</ul>"
    )


def run_html(name: str, run_dir: Path) -> str:
    """Render the per-run viewer page with a ``<video>`` tag and file links."""
    escaped = html.escape(name)
    links = " &middot; ".join(
        f"<a href='/{escaped}/{filename}'>{filename}</a>"
        for filename in ALLOWED
        if (run_dir / filename).is_file()
    )
    sub = (
        f"<track kind=subtitles src='/{escaped}/run.srt' default>"
        if (run_dir / "run.srt").is_file()
        else ""
    )
    return (
        "<!doctype html><meta charset=utf-8><meta name=viewport content='width=device-width,"
        f"initial-scale=1'><title>{escaped}</title><style>body{{font:16px system-ui;max-width:60em;"
        "margin:1em auto;padding:0 1em}video{width:100%}</style>"
        f"<p><a href='/'>&larr; all runs</a></p><h2>{escaped}</h2>"
        f"<video controls preload=metadata src='/{escaped}/run.mp4'>{sub}</video><p>{links}</p>"
    )


def make_handler(root: Path) -> type[BaseHTTPRequestHandler]:
    """Create a request handler class bound to ``root``."""
    base_dir = Path(root)

    class Handler(BaseHTTPRequestHandler):
        server_version = "fbot-videos"
        sys_version = ""

        def _send(
            self,
            code: int,
            ctype: str,
            body: bytes,
            extra: Mapping[str, str] | None = None,
        ) -> None:
            self.send_response(code)
            self.send_header("Content-Type", ctype)
            self.send_header("Content-Length", str(len(body)))
            self.send_header("X-Content-Type-Options", "nosniff")
            for k, v in (extra or {}).items():
                self.send_header(k, v)
            self.end_headers()
            if self.command != "HEAD":
                self.wfile.write(body)

        def do_GET(self) -> None:  # noqa: N802
            parts = [p for p in unquote(urlsplit(self.path).path).split("/") if p]
            if not parts:
                self._send(200, "text/html; charset=utf-8", index_html(base_dir).encode())
                return
            if not RUN_RE.fullmatch(parts[0]) or not (base_dir / parts[0]).is_dir():
                self._send(404, "text/plain", b"not found")
                return
            run_dir = base_dir / parts[0]
            if len(parts) == 1:
                self._send(200, "text/html; charset=utf-8", run_html(parts[0], run_dir).encode())
                return
            if len(parts) != 2 or parts[1] not in ALLOWED or not (run_dir / parts[1]).is_file():
                self._send(404, "text/plain", b"not found")
                return
            self._file(run_dir / parts[1], ALLOWED[parts[1]])

        def do_HEAD(self) -> None:  # noqa: N802
            self.do_GET()

        def _file(self, path: Path, ctype: str) -> None:
            size = path.stat().st_size
            start, end, code = 0, size - 1, 200
            rng = self.headers.get("Range")
            if rng:
                parsed = parse_range(rng, size)
                if parsed is None:
                    self._send(
                        416,
                        "text/plain",
                        b"unsatisfiable",
                        {"Content-Range": f"bytes */{size}"},
                    )
                    return
                start, end = parsed
                code = 206
            length = end - start + 1
            self.send_response(code)
            self.send_header("Content-Type", ctype)
            self.send_header("Accept-Ranges", "bytes")
            self.send_header("Content-Length", str(length))
            self.send_header("X-Content-Type-Options", "nosniff")
            if code == 206:
                self.send_header("Content-Range", f"bytes {start}-{end}/{size}")
            self.end_headers()
            if self.command == "HEAD":
                return
            try:
                with path.open("rb") as f:
                    f.seek(start)
                    left = length
                    while left > 0:
                        chunk = f.read(min(CHUNK_SIZE, left))
                        if not chunk:
                            break
                        self.wfile.write(chunk)
                        left -= len(chunk)
            except (BrokenPipeError, ConnectionResetError):
                pass  # the player seeked away

        def log_message(self, format: str, *args: object) -> None:
            print(f"[videos] {self.address_string()} {format % args}", flush=True)

    return Handler


def make_server(
    root: Path | str,
    bind: str = DEFAULT_BIND,
    port: int = DEFAULT_PORT,
) -> ThreadingHTTPServer:
    """Build a bound ``ThreadingHTTPServer`` for ``root`` (``port=0`` allowed in tests)."""
    validated_bind = validate_bind(bind)
    server = ThreadingHTTPServer((validated_bind, port), make_handler(Path(root)))
    server.daemon_threads = True
    return server


def serve(root: Path, bind: str, port: int) -> int:
    """Serve ``root`` until SIGTERM/SIGINT. Returns 0 on clean stop, 2 if bind fails."""
    try:
        server = make_server(root, bind, port)
    except (OSError, ValueError) as exc:
        print(f"[videos] cannot serve {root} on {bind}:{port}: {exc!r}", file=sys.stderr)
        return 2
    for sig in (signal.SIGTERM, signal.SIGINT):
        signal.signal(sig, lambda *_: threading.Thread(target=server.shutdown, daemon=True).start())
    host, actual_port = server.server_address[:2]
    print(f"[videos] serving {root} on http://{host}:{actual_port}/", flush=True)
    server.serve_forever()
    server.server_close()
    return 0


def build_parser() -> argparse.ArgumentParser:
    """Build the CLI argument parser for ``python -m live.videoserve``."""
    ap = argparse.ArgumentParser(
        prog="python -m live.videoserve",
        description="Serve recorded factorio-speedrun videos over HTTP with byte-range support.",
    )
    ap.add_argument(
        "--root",
        type=Path,
        default=default_root(),
        help="directory containing run-* subdirectories (default: ~/Videos/factorio-speedrun)",
    )
    ap.add_argument(
        "--bind",
        default=None,
        help=f"IPv4 loopback or LAN address to bind (default: ${BIND_ENV} or {DEFAULT_BIND})",
    )
    ap.add_argument(
        "--port",
        type=int,
        default=DEFAULT_PORT,
        help=f"TCP port to listen on (default: {DEFAULT_PORT})",
    )
    return ap


def main(argv: list[str] | None = None) -> int:
    ap = build_parser()
    args = ap.parse_args(argv)
    try:
        bind = validate_bind(args.bind) if args.bind is not None else default_bind()
    except ValueError as exc:
        ap.error(str(exc))
    return serve(args.root, bind, args.port)


if __name__ == "__main__":
    sys.exit(main())
