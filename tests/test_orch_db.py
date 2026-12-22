"""The orchestrator's SQLite state (live/orch/db.py)."""

from __future__ import annotations

import sqlite3

import pytest

from live.orch import db as D
from tests.orch_fakes import Clock, fake_spec


@pytest.fixture
def clock():
    return Clock(500.0)


@pytest.fixture
def db(tmp_path, clock):
    d = D.open_db(tmp_path, clock=clock)
    yield d
    d.close()


def submit(db, tmp_path, priority=5, name="j", max_preemptions=10):
    return db.submit(
        name, "rollout", fake_spec(priority=priority), priority, max_preemptions, tmp_path / "jobs"
    )


def columns(db, table):
    return {r["name"] for r in db.conn.execute(f"PRAGMA table_info({table})")}


def test_schema_tables_and_columns(db):
    tables = {
        r["name"] for r in db.conn.execute("SELECT name FROM sqlite_master WHERE type='table'")
    }
    assert {"jobs", "runs", "checkpoints", "events", "kv"} <= tables
    assert {
        "id",
        "name",
        "kind",
        "spec",
        "priority",
        "state",
        "request",
        "submitted",
        "enqueued",
        "started",
        "finished",
        "preemptions",
        "max_preemptions",
        "recoveries",
        "tick",
        "job_dir",
        "result",
        "error",
    } == columns(db, "jobs")
    assert {
        "pid",
        "server_pid",
        "slot",
        "attempt",
        "run_dir",
        "from_checkpoint",
        "outcome",
        "exit",
        "start_tick",
        "ticks_per_s",
    } <= columns(db, "runs")
    assert {"path", "manifest_sha256", "tick", "reason", "milestone", "deleted"} <= columns(
        db, "checkpoints"
    )
    assert db.conn.execute("PRAGMA journal_mode").fetchone()[0] == "wal"
    assert db.get("schema_version") == str(D.SCHEMA_VERSION)


def test_check_constraints(db, tmp_path):
    job = submit(db, tmp_path)
    with pytest.raises(sqlite3.IntegrityError):
        db.set_job(job, priority=10)
    with pytest.raises(sqlite3.IntegrityError):
        db.set_job(job, state="bogus")
    with pytest.raises(sqlite3.IntegrityError):
        db.set_job(job, request="explode")
    with pytest.raises(sqlite3.IntegrityError):
        db.submit("x", "spaceship", {}, 5, 1, tmp_path)
    with pytest.raises(sqlite3.IntegrityError):
        db.submit("x", "rollout", {}, -1, 1, tmp_path)
    with db.tx() as c:
        run = db.start_run(job, 0, "/r", None, conn=c)
    with pytest.raises(sqlite3.IntegrityError):
        db.set_run(run, state="sleeping")
    # a failed statement inside tx() rolls the whole transaction back
    with pytest.raises(sqlite3.IntegrityError), db.tx() as c:
        db.set_job(job, conn=c, tick=7)
        db.set_job(job, conn=c, priority=99)
    assert db.job(job).tick is None


def test_schema_version_guard(tmp_path, clock):
    d = D.open_db(tmp_path, clock=clock)
    d.put("schema_version", "999")
    d.close()
    with pytest.raises(D.DBError, match="schema 999"):
        D.open_db(tmp_path, clock=clock)


def test_submit_and_lookup(db, tmp_path, clock):
    a = submit(db, tmp_path, name="alpha", priority=3)
    clock.advance(1)
    b = submit(db, tmp_path, name="alpha", priority=7)
    ja = db.job(a)
    assert ja.state == D.QUEUED and ja.priority == 3 and ja.submitted == 500.0
    assert ja.enqueued == ja.submitted
    assert ja.job_dir.endswith(f"{a:06d}")
    assert ja.spec["entry"] == "fake:job"
    assert db.find_job("alpha").id == b  # newest of that name
    assert db.find_job(str(a)).id == a
    assert db.find_job(a).id == a
    with pytest.raises(D.DBError):
        db.find_job("nope")
    with pytest.raises(D.DBError):
        db.job(999)
    assert [j.id for j in db.jobs()] == [a, b]
    assert [j.id for j in db.jobs((D.RUNNING,))] == []
    assert db.events(a)[0]["kind"] == "submitted"
    assert db.events(a)[0]["detail"]["priority"] == 3
    assert len(db.events()) == 2
    assert db.events(after=db.events()[0]["id"])[0]["job_id"] == b


def test_set_job_serialises_result(db, tmp_path):
    j = submit(db, tmp_path)
    db.set_job(j, result={"ok": True}, state=D.DONE)
    db.set_job(j)  # nothing to do
    assert db.job(j).result == {"ok": True}


def test_request_and_reprioritise(db, tmp_path):
    j = submit(db, tmp_path)
    db.request(j, "pause")
    assert db.job(j).request == "pause"
    with pytest.raises(D.DBError, match="unknown request"):
        db.request(j, "explode")
    with pytest.raises(D.DBError, match="no job"):
        db.request(999, "pause")
    db.reprioritise(j, 9)
    assert db.job(j).priority == 9
    ev = [e for e in db.events(j) if e["kind"] == "reprioritised"][0]
    assert ev["detail"] == {"old": 5, "new": 9}
    with pytest.raises(D.DBError, match="0-9"):
        db.reprioritise(j, 10)
    with pytest.raises(D.DBError, match="no job"):
        db.reprioritise(999, 1)
    db.set_job(j, state=D.DONE)
    with pytest.raises(D.DBError, match="done"):
        db.request(j, "cancel")
    with pytest.raises(D.DBError, match="done"):
        db.reprioritise(j, 1)


def test_runs(db, tmp_path):
    j = submit(db, tmp_path)
    with db.tx() as c:
        r1 = db.start_run(j, 2, "/runs/001", None, conn=c)
    with db.tx() as c:
        r2 = db.start_run(j, 3, "/runs/002", None, conn=c)
    assert db.run(r1).attempt == 1 and db.run(r2).attempt == 2
    db.set_run(r1, state=D.RUN_EXITED, exit={"outcome": "done"})
    db.set_run(r1)
    assert db.run(r1).exit == {"outcome": "done"}
    assert [r.id for r in db.runs(state=D.RUN_RUNNING)] == [r2]
    assert [r.id for r in db.runs(job_id=j)] == [r1, r2]
    with pytest.raises(D.DBError):
        db.run(999)


def test_add_checkpoint_idempotent(db, tmp_path):
    j = submit(db, tmp_path)
    a = db.add_checkpoint(j, None, 100, "periodic", "/cp/a", "sha")
    assert db.add_checkpoint(j, None, 100, "periodic", "/cp/a", "sha") == a
    b = db.add_checkpoint(j, None, 200, "milestone", "/cp/b", "sha2", milestone="M1")
    assert [c.id for c in db.checkpoints(j)] == [a, b]
    assert db.newest_checkpoint(j).id == b
    db.mark_checkpoint_deleted(b)
    assert db.newest_checkpoint(j).id == a
    assert len(db.checkpoints(j, include_deleted=True)) == 2
    assert db.checkpoint(b).deleted is not None
    with pytest.raises(D.DBError):
        db.checkpoint(999)
    with db.tx() as c:
        db.mark_checkpoint_deleted(a, conn=c)
    assert db.newest_checkpoint(j) is None


def test_kv(db):
    assert db.get("x") is None and db.get("x", "d") == "d"
    db.put("x", "1")
    db.put("x", "2")
    assert db.get("x") == "2"
    db.put("x", None)
    assert db.get("x") is None


def test_two_connections_see_each_others_commits(tmp_path, clock):
    a = D.open_db(tmp_path, clock=clock)
    b = D.open_db(tmp_path, clock=clock)
    try:
        j = submit(a, tmp_path)
        assert b.job(j).state == D.QUEUED
        b.request(j, "cancel")
        assert a.job(j).request == "cancel"
        b.put("drain", "1")
        assert a.get("drain") == "1"
    finally:
        a.close()
        b.close()
