"""A read-only status page for the orchestrator (stdlib http.server).

    /              auto-refreshing HTML table (the ``status`` columns)
    /status.json   {"daemon": {...}, "jobs": [...]} (``status --all --json``)
    /events.json   events after ``?after=ID`` (up to 1000)
    /results.csv   finished jobs (``results``)

Every request opens its own read-only SQLite connection, so the page never
takes a write lock from the daemon. Binds 127.0.0.1 unless ``lan`` (0.0.0.0).
"""

from __future__ import annotations

import html
import json
import sqlite3
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import parse_qs, urlsplit

from live.orch import db as D
from live.orch import report as R
from live.orch import spec as S

REFRESH_SECONDS = 5


def _slots_total(root: Path) -> int | None:
    try:
        return S.Config.load(root).slots
    except (S.SpecError, ValueError, OSError):
        return None


def render_html(doc: dict) -> str:
    head = "".join(f"<th>{html.escape(h)}</th>" for _, h in R.STATUS_COLUMNS)
    body = "".join(
        "<tr>" + "".join(f"<td>{html.escape(c)}</td>" for c in R.status_cells(row)) + "</tr>"
        for row in doc["jobs"]
    )
    if not doc["jobs"]:
        body = f'<tr><td colspan="{len(R.STATUS_COLUMNS)}">no jobs</td></tr>'
    return (
        "<!doctype html><html><head><meta charset='utf-8'>"
        f"<meta http-equiv='refresh' content='{REFRESH_SECONDS}'>"
        "<title>factorio-bot orchestrator</title>"
        "<style>body{font-family:monospace}table{border-collapse:collapse}"
        "td,th{border:1px solid #999;padding:2px 8px;text-align:left}</style>"
        "</head><body>"
        f"<p>{html.escape(R.header_line(doc['daemon']))}</p>"
        f"<table><thead><tr>{head}</tr></thead><tbody>{body}</tbody></table>"
        "<p><a href='/status.json'>status.json</a> · <a href='/events.json'>events.json</a>"
        " · <a href='/results.csv'>results.csv</a></p>"
        "</body></html>"
    )


def make_handler(root: Path) -> type[BaseHTTPRequestHandler]:
    class Handler(BaseHTTPRequestHandler):
        def log_message(self, format, *args):
            pass  # the daemon's terminal is for the daemon

        def _send(self, code: int, ctype: str, body: str) -> None:
            data = body.encode("utf-8")
            self.send_response(code)
            self.send_header("Content-Type", f"{ctype}; charset=utf-8")
            self.send_header("Content-Length", str(len(data)))
            self.send_header("Cache-Control", "no-store")
            self.end_headers()
            self.wfile.write(data)

        def do_GET(self):
            url = urlsplit(self.path)
            try:
                db = R.open_readonly(root)
            except (D.DBError, sqlite3.Error) as e:
                self._send(503, "text/plain", f"no state: {e}\n")
                return
            try:
                self._route(db, url.path, parse_qs(url.query))
            finally:
                db.close()

        def _route(self, db: D.DB, path: str, query: dict) -> None:
            if path == "/":
                doc = R.status_doc(db, _slots_total(root))
                self._send(200, "text/html", render_html(doc))
            elif path == "/status.json":
                doc = R.status_doc(db, _slots_total(root), all_jobs=True)
                self._send(200, "application/json", json.dumps(doc, sort_keys=True))
            elif path == "/events.json":
                try:
                    after = int(query.get("after", ["0"])[0])
                except ValueError:
                    self._send(400, "text/plain", "after must be an integer\n")
                    return
                evs = db.events(after=after)
                self._send(200, "application/json", json.dumps(evs, sort_keys=True))
            elif path == "/results.csv":
                self._send(200, "text/csv", R.results_csv(R.result_rows(db)))
            else:
                self._send(404, "text/plain", "not found\n")

    return Handler


def make_server(root: Path | str, port: int, lan: bool = False) -> ThreadingHTTPServer:
    """The server, bound and ready (``serve_forever`` it; port 0 picks a free one).

    Creates the state file if it does not exist yet, so the page has a schema
    to read before the daemon's first write.
    """
    root = Path(root)
    D.open_db(root).close()
    server = ThreadingHTTPServer(("0.0.0.0" if lan else "127.0.0.1", port), make_handler(root))
    server.daemon_threads = True
    return server


def serve(root: Path | str, port: int, lan: bool = False, log=print) -> None:
    """Serve until interrupted (blocking)."""
    server = make_server(root, port, lan)
    host, real_port = server.server_address[:2]
    log(f"orchestrator status page: http://{host}:{real_port}/")
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass  # Ctrl-C stops the status page; the server is closed below
    finally:
        server.server_close()
