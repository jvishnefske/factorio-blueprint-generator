"""live.orch status page: real HTTP on 127.0.0.1, port 0."""

from __future__ import annotations

import csv
import io
import json
import threading
import urllib.error
import urllib.request
from pathlib import Path

import pytest

from live.orch import db as D
from live.orch import http as H
from live.orch import report as R


@pytest.fixture
def root(tmp_path: Path) -> Path:
    root = tmp_path / "orch"
    db = D.open_db(root)
    a = db.submit("<b>bold</b>", "rollout", {"kind": "rollout"}, 6, 10, root / "jobs")
    b = db.submit("done-one", "rollout", {"kind": "rollout"}, 3, 10, root / "jobs")
    with db.tx() as c:
        run_id = db.start_run(a, 1, str(root / "r1"), None, conn=c)
        db.set_job(a, conn=c, state=D.RUNNING)
    db.set_run(run_id, tick=500, ticks_per_s=1000.0)
    db.set_job(b, state=D.DONE, finished=db.clock(), result={"ok": True, "milestones": ["M1"]})
    db.close()
    return root


@pytest.fixture
def server(root):
    srv = H.make_server(root, 0)
    t = threading.Thread(target=srv.serve_forever, daemon=True)
    t.start()
    yield srv
    srv.shutdown()
    srv.server_close()
    t.join(5)


def get(srv, path: str) -> tuple[int, str, str]:
    host, port = srv.server_address[:2]
    try:
        with urllib.request.urlopen(f"http://{host}:{port}{path}", timeout=5) as r:
            return r.status, r.headers["Content-Type"], r.read().decode()
    except urllib.error.HTTPError as e:
        return e.code, e.headers["Content-Type"], e.read().decode()


def test_binds_loopback_by_default(server):
    assert server.server_address[0] == "127.0.0.1"


def test_lan_binds_all(root):
    srv = H.make_server(root, 0, lan=True)
    try:
        assert srv.server_address[0] == "0.0.0.0"
    finally:
        srv.server_close()


def test_index_html_escapes(server):
    code, ctype, body = get(server, "/")
    assert code == 200 and ctype.startswith("text/html")
    assert "&lt;b&gt;bold&lt;/b&gt;" in body and "<b>bold</b>" not in body
    assert "http-equiv='refresh'" in body
    assert "daemon: not running | slots 1/" in body
    assert "<td>running</td>" in body and "<td>1000</td>" in body and "done-one" in body


def test_index_no_jobs(tmp_path):
    srv = H.make_server(tmp_path / "empty", 0)
    t = threading.Thread(target=srv.serve_forever, daemon=True)
    t.start()
    try:
        assert "no jobs" in get(srv, "/")[2]
    finally:
        srv.shutdown()
        srv.server_close()


def test_status_json(server):
    code, ctype, body = get(server, "/status.json")
    assert code == 200 and ctype.startswith("application/json")
    doc = json.loads(body)
    assert [j["name"] for j in doc["jobs"]] == ["<b>bold</b>", "done-one"]
    assert doc["jobs"][0]["slot"] == 1 and doc["daemon"]["slots_used"] == 1


def test_events_json(server):
    evs = json.loads(get(server, "/events.json")[2])
    assert [e["kind"] for e in evs] == ["submitted", "submitted"]
    later = json.loads(get(server, f"/events.json?after={evs[0]['id']}")[2])
    assert [e["job_id"] for e in later] == [2]
    code, _, body = get(server, "/events.json?after=x")
    assert code == 400 and "integer" in body


def test_results_csv(server):
    code, ctype, body = get(server, "/results.csv")
    assert code == 200 and ctype.startswith("text/csv")
    rows = list(csv.DictReader(io.StringIO(body)))
    assert [(r["name"], r["ok"], r["milestones"]) for r in rows] == [("done-one", "True", "M1")]


def test_not_found(server):
    assert get(server, "/nope")[0] == 404


def test_missing_state_is_503(root, server):
    (root / "orch.sqlite").rename(root / "moved.sqlite")
    code, _, body = get(server, "/status.json")
    assert code == 503 and "no state" in body


def test_open_readonly_refuses_writes(root):
    db = R.open_readonly(root)
    try:
        assert [j.name for j in db.jobs()] == ["<b>bold</b>", "done-one"]
        with pytest.raises(Exception, match="readonly"):
            db.put("x", "1")
    finally:
        db.close()


def test_serve_logs_and_stops(root, monkeypatch):
    logged = []

    def interrupted(self, poll_interval=0.5):
        raise KeyboardInterrupt

    monkeypatch.setattr(H.ThreadingHTTPServer, "serve_forever", interrupted)
    H.serve(root, 0, log=logged.append)
    assert logged[0].startswith("orchestrator status page: http://127.0.0.1:")


def test_slots_total_bad_config(root):
    (root / "config.json").write_text("{not json")
    assert H._slots_total(root) is None
