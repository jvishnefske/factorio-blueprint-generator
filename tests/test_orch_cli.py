"""live.orch CLI: every subcommand against a tmp root, no daemon, no game."""

from __future__ import annotations

import csv
import io
import json
import os
import sys
import types
from datetime import datetime
from pathlib import Path

import pytest

from live.mission import Mission, Step
from live.orch import cli
from live.orch import db as D
from live.orch import report as R

_OPEN: list[D.DB] = []


def opendb(root: Path) -> D.DB:
    """A DB handle closed at the end of the test."""
    db = D.open_db(root)
    _OPEN.append(db)
    return db


@pytest.fixture(autouse=True)
def _close_dbs():
    yield
    while _OPEN:
        _OPEN.pop().close()


@pytest.fixture
def root(tmp_path: Path) -> Path:
    return tmp_path / "orch"


@pytest.fixture
def mission_file(tmp_path: Path) -> Path:
    m = Mission(name="tiny", steps=[Step(id="s1", kind="wait", params={"ticks": 60})])
    return m.save(tmp_path / "tiny.json")


def run(root: Path, *argv: str) -> int:
    return cli.main(["--root", str(root), *argv])


def submit(root: Path, mission_file: Path, *extra: str, capsys=None) -> int:
    assert run(root, "submit", "--kind", "mission", "--mission", str(mission_file), *extra) == 0
    out = capsys.readouterr().out if capsys else ""
    return int(out.strip().splitlines()[-1]) if out else 0


def make_running(root: Path, job_id: int, slot: int = 2, tick: int = 1234, tps: float = 3456.7):
    db = D.open_db(root)
    run_dir = root / "jobs" / f"{job_id:06d}" / "runs" / "1"
    run_dir.mkdir(parents=True)
    with db.tx() as c:
        run_id = db.start_run(job_id, slot, str(run_dir), None, conn=c)
        db.set_job(job_id, conn=c, state=D.RUNNING, started=db.clock())
    db.set_run(run_id, tick=tick, ticks_per_s=tps, pid=os.getpid())
    db.close()
    return run_id, run_dir


def finish(root: Path, job_id: int, state: str = D.DONE, result: dict | None = None):
    db = D.open_db(root)
    db.set_job(job_id, state=state, finished=db.clock() + job_id, result=result, tick=999)
    db.close()


# -- submit -------------------------------------------------------------------


def test_submit_from_flags(root, mission_file, capsys):
    job_id = submit(
        root,
        mission_file,
        "--through",
        "M2",
        "--priority",
        "7",
        "--name",
        "first",
        "--ticks",
        "1000",
        "--wall",
        "60",
        "--max-preemptions",
        "3",
        capsys=capsys,
    )
    assert job_id == 1
    db = opendb(root)
    job = db.job(1)
    assert (job.name, job.kind, job.priority, job.state) == ("first", "mission", 7, D.QUEUED)
    assert job.max_preemptions == 3
    assert job.spec["through"] == "M2"
    assert job.spec["budget"] == {"ticks": 1000, "wall": 60.0}
    assert job.spec["mission"] == str(mission_file.resolve())
    assert job.job_dir == str(root.resolve() / "jobs" / "000001")


def test_submit_milestones_and_default_name(root, mission_file, capsys):
    submit(root, mission_file, "--milestones", "M1, M2", capsys=capsys)
    submit(root, mission_file, capsys=capsys)
    db = opendb(root)
    assert db.job(1).spec["milestones"] == ["M1", "M2"]
    assert [j.name for j in db.jobs()] == ["mission-1", "mission-2"]
    assert db.job(1).priority == 5


def test_submit_from_file_with_overrides(root, mission_file, tmp_path, capsys):
    spec = tmp_path / "job.json"
    spec.write_text(json.dumps({"kind": "trace", "mission": str(mission_file), "name": "f"}))
    assert run(root, "submit", str(spec), "--priority", "2") == 0
    assert capsys.readouterr().out.strip() == "1"
    job = opendb(root).job(1)
    assert (job.kind, job.name, job.priority) == ("trace", "f", 2)
    assert run(root, "submit", str(spec), "--name", "g") == 0
    assert opendb(root).job(2).name == "g"


def test_submit_rollout(root, capsys):
    rc = run(root, "submit", "--kind", "rollout", "--entry", "m:f", "--args", '{"a": 1}')
    assert rc == 0
    job = opendb(root).job(1)
    assert job.spec["args"] == {"a": 1} and job.spec["entry"] == "m:f"
    assert job.name == "rollout-1"


def test_submit_start_from(root, tmp_path, capsys):
    ck = tmp_path / "ck"
    ck.mkdir()
    (ck / "manifest.json").write_text("{}")
    rc = run(root, "submit", "--kind", "rollout", "--entry", "m:f", "--start-from", str(ck))
    assert rc == 0
    assert opendb(root).job(1).spec["start_from"] == str(ck.resolve())


@pytest.mark.parametrize(
    ("argv", "msg"),
    [
        (["submit"], "needs SPEC.json or --kind"),
        (["submit", "--kind", "live"], "reserved"),
        (["submit", "--kind", "mission", "--mission", "/nonexistent.json"], "no mission file"),
        (["submit", "--kind", "rollout", "--entry", "nocolon"], "module:function"),
        (["submit", "--kind", "rollout", "--entry", "m:f", "--args", "{bad"], "not JSON"),
        (["submit", "--kind", "rollout", "--entry", "m:f", "--ticks", "-1"], "positive"),
        (["submit", "--kind", "rollout", "--entry", "m:f", "--name", "123"], "not all digits"),
        (["submit", "/nonexistent/spec.json"], "cannot read"),
    ],
)
def test_submit_errors(root, argv, msg, capsys):
    assert run(root, *argv) == 2
    assert msg in capsys.readouterr().err


def test_submit_through_and_milestones_conflict(root, mission_file, capsys):
    rc = run(
        root,
        "submit",
        "--kind",
        "mission",
        "--mission",
        str(mission_file),
        "--through",
        "M1",
        "--milestones",
        "M1",
    )
    assert rc == 2
    assert "not both" in capsys.readouterr().err


def test_submit_file_errors(root, tmp_path, capsys):
    bad = tmp_path / "bad.json"
    bad.write_text("{nope")
    assert run(root, "submit", str(bad)) == 2
    assert "not JSON" in capsys.readouterr().err
    arr = tmp_path / "arr.json"
    arr.write_text("[1]")
    assert run(root, "submit", str(arr)) == 2
    assert "JSON object" in capsys.readouterr().err
    assert run(root, "submit", str(arr), "--kind", "rollout") == 2
    assert "excludes --kind" in capsys.readouterr().err


def test_submit_bad_priority_is_argparse_error(root, capsys):
    with pytest.raises(SystemExit) as e:
        run(root, "submit", "--kind", "rollout", "--entry", "m:f", "--priority", "12")
    assert e.value.code == 2
    with pytest.raises(SystemExit):
        run(root, "submit", "--kind", "rollout", "--entry", "m:f", "--priority", "x")


# -- status -------------------------------------------------------------------


def test_status_empty(root, capsys):
    (root).mkdir(parents=True)
    (root / "config.json").write_text(json.dumps({"slots": 3}))
    assert run(root, "status") == 0
    out = capsys.readouterr().out
    assert "daemon: not running | slots 0/3" in out
    assert "no jobs" in out


def test_status_table_and_json(root, mission_file, capsys):
    submit(root, mission_file, "--name", "runner", capsys=capsys)
    submit(root, mission_file, "--name", "waiter", "--priority", "1", capsys=capsys)
    make_running(root, 1, slot=2, tick=1234, tps=3456.7)
    db = opendb(root)
    db.add_checkpoint(1, 1, 100, "periodic", str(root / "ck1"), "sha")
    cp = db.add_checkpoint(1, 1, 200, "periodic", str(root / "ck2"), "sha")
    db.mark_checkpoint_deleted(cp)
    db.set_job(1, preemptions=3, recoveries=1)
    db.request(2, "pause")
    db.put(R.KV_PID, str(os.getpid()))
    db.put(R.KV_HEARTBEAT, repr(db.clock() - 2.0))
    db.put(R.KV_DRAIN, "1")
    db.put(R.KV_SLOTS, "7")  # the running daemon's own slot count wins over config.json
    db.close()

    assert run(root, "status") == 0
    out = capsys.readouterr().out.splitlines()
    assert out[0].startswith(f"daemon: pid {os.getpid()}, heartbeat ")
    assert "slots 1/7" in out[0] and "draining" in out[0]
    assert out[1].split() == [
        "job",
        "name",
        "kind",
        "priority",
        "state",
        "tick",
        "ticks/s",
        "slot",
        "checkpoints",
        "preemptions",
    ]
    assert out[2].split() == [
        "1",
        "runner",
        "mission",
        "5",
        "running",
        "1234",
        "3457",
        "2",
        "1",
        "3",
        "(+1)",
    ]
    assert out[3].split()[:6] == ["2", "waiter", "mission", "1", "queued", "(pause?)"]

    assert run(root, "status", "--json") == 0
    doc = json.loads(capsys.readouterr().out)
    assert doc["daemon"]["running"] is True and doc["daemon"]["slots_used"] == 1
    j1 = doc["jobs"][0]
    assert (j1["slot"], j1["tick"], j1["checkpoints"], j1["recoveries"]) == (2, 1234, 1, 1)
    assert doc["jobs"][1]["slot"] is None and doc["jobs"][1]["request"] == "pause"


def test_status_hides_old_terminal_jobs(root, mission_file, capsys):
    for _ in range(13):
        submit(root, mission_file, capsys=capsys)
    for job_id in range(1, 13):
        finish(root, job_id)
    assert run(root, "status", "--json") == 0
    ids = [j["id"] for j in json.loads(capsys.readouterr().out)["jobs"]]
    assert ids == list(range(3, 14))  # 10 newest terminal + the queued one
    assert run(root, "status", "--all", "--json") == 0
    assert len(json.loads(capsys.readouterr().out)["jobs"]) == 13


def test_status_dead_daemon_and_bad_config(root, capsys):
    root.mkdir(parents=True)
    (root / "config.json").write_text(json.dumps({"bogus": 1}))
    db = opendb(root)
    db.put(R.KV_PID, str(2**22 + 12345))  # above pid_max's default: no such process
    db.put(R.KV_HEARTBEAT, "not-a-number")
    db.close()
    assert run(root, "status") == 0
    assert "daemon: not running | slots 0/?" in capsys.readouterr().out


def test_header_line_variants():
    base = {"pid": 7, "running": True, "heartbeat_age": None, "slots_used": 0}
    assert "no heartbeat yet" in R.header_line({**base, "slots_total": 2, "drain": False})


def test_pid_alive_permission_error(monkeypatch):
    def deny(pid, sig):
        raise PermissionError

    monkeypatch.setattr(R.os, "kill", deny)
    assert R._pid_alive(1) is True


# -- tail -------------------------------------------------------------------


def test_tail(root, mission_file, capsys):
    submit(root, mission_file, "--name", "t", capsys=capsys)
    assert run(root, "tail", "t") == 1
    assert "has not run yet" in capsys.readouterr().err
    _, run_dir = make_running(root, 1)
    (run_dir / "worker.log").write_text("".join(f"line {i}\n" for i in range(30)))
    assert run(root, "tail", "t", "-n", "3") == 0
    assert capsys.readouterr().out == "line 27\nline 28\nline 29\n"
    assert run(root, "tail", "1") == 0
    assert len(capsys.readouterr().out.splitlines()) == 20


def test_tail_lines_large_and_edge(tmp_path):
    p = tmp_path / "big.log"
    p.write_text("".join(f"{i:07d}" + "x" * 100 + "\n" for i in range(3000)))
    lines = cli.tail_lines(p, 1500)
    assert len(lines) == 1500 and lines[0].startswith("0001500") and lines[-1].startswith("0002999")
    assert cli.tail_lines(p, 0) == []
    assert cli.tail_lines(tmp_path / "missing", 5) == []


def test_tail_unknown_job(root, capsys):
    assert run(root, "tail", "nope") == 1
    assert "no job named 'nope'" in capsys.readouterr().err


def test_tail_follow_cli_stops_when_terminal(root, mission_file, capsys, monkeypatch):
    submit(root, mission_file, capsys=capsys)
    _, run_dir = make_running(root, 1)
    (run_dir / "worker.log").write_text("hello\n")
    finish(root, 1)
    monkeypatch.setattr(cli.time, "sleep", lambda s: None)
    assert run(root, "tail", "1", "-f") == 0
    assert capsys.readouterr().out == "hello\n"


def test_follow_streams_switches_runs_and_terminates(root, mission_file, capsys):
    submit(root, mission_file, capsys=capsys)
    db = opendb(root)
    out = io.StringIO()
    sleeps: list[float] = []
    state = {"n": 0}
    run_dirs: list[Path] = []

    def sleep(s):
        """Drive the job: one action per poll."""
        sleeps.append(s)
        state["n"] += 1
        n = state["n"]
        if n == 1:  # first run appears
            _, rd = make_running(root, 1)
            run_dirs.append(rd)
        elif n == 2:
            (run_dirs[0] / "worker.log").write_text("a\nb\n")
        elif n == 3:
            with (run_dirs[0] / "worker.log").open("a") as fh:
                fh.write("c\n")
        elif n == 4:  # preempted and resumed: a second run
            rd = root / "jobs" / "000001" / "runs" / "2"
            rd.mkdir(parents=True)
            (rd / "worker.log").write_text("resumed\n")
            with db.tx() as c:
                db.start_run(1, 0, str(rd), None, conn=c)
        elif n == 5:
            finish(root, 1)

    rc = cli.follow(db, 1, n=5, out=out, sleep=sleep, poll=0.25)
    assert rc == 0
    assert out.getvalue() == "a\nb\nc\n--- run 2 (attempt 2) ---\nresumed\n"
    assert set(sleeps) == {0.25}
    assert state["n"] == 6  # finished at poll 5; one idle poll more, then stop


def test_follow_max_polls_and_interrupt(root, mission_file, capsys):
    submit(root, mission_file, capsys=capsys)
    db = opendb(root)
    out = io.StringIO()
    assert cli.follow(db, 1, out=out, sleep=lambda s: None, max_polls=3) == 0
    assert out.getvalue() == ""

    def interrupt(s):
        raise KeyboardInterrupt

    assert cli.follow(db, 1, out=out, sleep=interrupt) == 0


def test_follow_existing_log_tail_first(root, mission_file, capsys):
    submit(root, mission_file, capsys=capsys)
    _, rd = make_running(root, 1)
    (rd / "worker.log").write_text("1\n2\n3\n")
    db = opendb(root)
    out = io.StringIO()

    def sleep(s):
        with (rd / "worker.log").open("a") as fh:
            fh.write("4\n")

    cli.follow(db, 1, n=2, out=out, sleep=sleep, max_polls=2)
    assert out.getvalue() == "2\n3\n4\n"


# -- events -------------------------------------------------------------------


def test_events(root, mission_file, capsys):
    submit(root, mission_file, "--name", "a", capsys=capsys)
    submit(root, mission_file, "--name", "b", capsys=capsys)
    db = opendb(root)
    db.event("drain")
    db.event("started", 1, 7, slot=0)
    db.close()
    assert run(root, "events") == 0
    lines = capsys.readouterr().out.splitlines()
    assert len(lines) == 4
    assert "job 1 submitted" in lines[0] and "name=a" in lines[0]
    assert lines[2].endswith(" - drain")
    assert "job 1 run 7 started slot=0" in lines[3]
    assert run(root, "events", "a", "-n", "1", "--json") == 0
    evs = [json.loads(x) for x in capsys.readouterr().out.splitlines()]
    assert [(e["kind"], e["job_id"], e["detail"]) for e in evs] == [("started", 1, {"slot": 0})]
    assert run(root, "events", "-n", "2", "--json") == 0
    assert [json.loads(x)["kind"] for x in capsys.readouterr().out.splitlines()] == [
        "drain",
        "started",
    ]
    assert run(root, "events", "zzz") == 1


# -- results ------------------------------------------------------------------


def test_results_csv(root, mission_file, tmp_path, capsys):
    for name in ("ok", "bare", "queued"):
        submit(root, mission_file, "--name", name, capsys=capsys)
    result = {
        "ok": True,
        "milestones": ["M1", "M2"],
        "steps": {"verified": 10, "failed": 0},
        "tick": 50000,
        "game_ticks": 40000,
        "wall_seconds": 12.5,
        "ticks_per_s": 3200.0,
        "provenance": {"git_commit": "abc123", "git_dirty": False},
        "report": "/x/report.json",
    }
    finish(root, 1, D.DONE, result)
    finish(root, 2, D.FAILED, None)
    db = opendb(root)
    db.set_job(1, preemptions=2, recoveries=1)
    cp = db.add_checkpoint(1, None, 10, "periodic", str(root / "c1"), "s")
    db.add_checkpoint(1, None, 20, "milestone", str(root / "c2"), "s", milestone="M1")
    db.mark_checkpoint_deleted(cp)
    db.close()

    assert run(root, "results") == 0
    rows = list(csv.DictReader(io.StringIO(capsys.readouterr().out)))
    assert [r["name"] for r in rows] == ["ok", "bare"]
    r = rows[0]
    assert list(r) == list(R.RESULT_FIELDS)
    assert (r["state"], r["ok"], r["milestones"], r["final_tick"]) == (
        "done",
        "True",
        "M1;M2",
        "50000",
    )
    assert (r["game_ticks"], r["wall_seconds"], r["ticks_per_s"]) == ("40000", "12.5", "3200.0")
    assert (r["preemptions"], r["recoveries"], r["checkpoints"]) == ("2", "1", "2")
    assert (r["git_commit"], r["git_dirty"]) == ("abc123", "False")
    assert datetime.fromisoformat(r["submitted"]) <= datetime.fromisoformat(r["finished"])
    b = rows[1]
    assert (b["state"], b["ok"], b["milestones"], b["final_tick"], b["git_commit"]) == (
        "failed",
        "",
        "",
        "999",
        "",
    )

    out = tmp_path / "res.csv"
    assert run(root, "results", "--out", str(out)) == 0
    assert len(list(csv.DictReader(io.StringIO(out.read_text())))) == 2
    assert "wrote" in capsys.readouterr().err


def test_result_row_tolerates_odd_result(root, mission_file, capsys):
    submit(root, mission_file, capsys=capsys)
    finish(root, 1, D.DONE, {"milestones": "M1", "provenance": "weird"})
    db = opendb(root)
    row = R.result_row(db, db.job(1))
    assert row["milestones"] == "" and row["git_commit"] is None and row["ok"] is None


# -- steering -----------------------------------------------------------------


@pytest.mark.parametrize("what", ["pause", "resume", "cancel"])
def test_requests(root, mission_file, what, capsys):
    submit(root, mission_file, "--name", "j", capsys=capsys)
    assert run(root, what, "j") == 0
    assert f"job 1 (j): {what} requested" in capsys.readouterr().out
    assert opendb(root).job(1).request == what


def test_request_errors(root, mission_file, capsys):
    assert run(root, "pause", "42") == 1
    assert "no job 42" in capsys.readouterr().err
    submit(root, mission_file, capsys=capsys)
    finish(root, 1)
    assert run(root, "cancel", "1") == 1
    assert "job 1 is done" in capsys.readouterr().err


@pytest.mark.parametrize("spelling", ["reprioritise", "reprioritize"])
def test_reprioritise(root, mission_file, spelling, capsys):
    submit(root, mission_file, capsys=capsys)
    assert run(root, spelling, "1", "8") == 0
    assert "priority 5 -> 8" in capsys.readouterr().out
    assert opendb(root).job(1).priority == 8


def test_reprioritise_errors(root, mission_file, capsys):
    assert run(root, "reprioritise", "nope", "3") == 1
    submit(root, mission_file, capsys=capsys)
    finish(root, 1, D.CANCELLED)
    assert run(root, "reprioritise", "1", "3") == 1
    assert "cancelled" in capsys.readouterr().err
    with pytest.raises(SystemExit):
        run(root, "reprioritise", "1", "10")


def test_drain(root, capsys):
    assert run(root, "drain") == 0
    assert "checkpoint" in capsys.readouterr().out
    assert opendb(root).get("drain") == "1"
    assert run(root, "drain", "--cancel") == 0
    assert "cancelled" in capsys.readouterr().out
    assert opendb(root).get("drain") is None


# -- checkpoints / config ------------------------------------------------------


def test_checkpoints(root, mission_file, capsys):
    submit(root, mission_file, "--name", "c", capsys=capsys)
    assert run(root, "checkpoints", "c") == 0
    assert "no checkpoints" in capsys.readouterr().out
    db = opendb(root)
    a = db.add_checkpoint(1, None, 100, "periodic", "/ck/a", "s")
    db.add_checkpoint(1, None, 200, "milestone", "/ck/b", "s", milestone="M1")
    db.mark_checkpoint_deleted(a)
    db.close()
    assert run(root, "checkpoints", "1") == 0
    lines = capsys.readouterr().out.splitlines()
    assert lines[0].split() == ["id", "tick", "reason", "milestone", "path", "deleted"]
    assert lines[1].split()[:4] == ["1", "100", "periodic", "/ck/a"]
    datetime.fromisoformat(lines[1].split()[4])
    assert lines[2].split() == ["2", "200", "milestone", "M1", "/ck/b"]
    assert run(root, "checkpoints", "9") == 1


def test_config(root, capsys):
    root.mkdir(parents=True)
    (root / "config.json").write_text(json.dumps({"slots": 5, "keep_checkpoints": 7}))
    assert run(root, "config") == 0
    out = capsys.readouterr().out
    assert "slots = 5" in out and "keep_checkpoints = 7" in out
    assert run(root, "config", "--json") == 0
    assert json.loads(capsys.readouterr().out)["slots"] == 5
    (root / "config.json").write_text(json.dumps({"nope": 1}))
    assert run(root, "config") == 2
    assert "unknown keys" in capsys.readouterr().err


# -- daemon -------------------------------------------------------------------


@pytest.fixture
def fake_daemon(monkeypatch):
    calls = []

    def run_daemon(root, cfg, runner=None, http_port=None, lan=False, log=print):
        calls.append({"root": root, "cfg": cfg, "http_port": http_port, "lan": lan})
        return 0

    mod = types.ModuleType("live.orch.daemon")
    mod.run_daemon = run_daemon
    monkeypatch.setitem(sys.modules, "live.orch.daemon", mod)
    return calls


def test_daemon(root, fake_daemon):
    assert run(root, "daemon", "--slots", "3", "--http", "8123", "--lan") == 0
    call = fake_daemon[0]
    assert call["root"] == root.resolve()
    assert call["cfg"].slots == 3 and call["http_port"] == 8123 and call["lan"] is True
    assert run(root, "daemon") == 0
    assert fake_daemon[1]["http_port"] is None and fake_daemon[1]["lan"] is False


def test_daemon_errors(root, fake_daemon, capsys):
    assert run(root, "daemon", "--lan") == 2
    assert "--lan needs --http" in capsys.readouterr().err
    assert run(root, "daemon", "--slots", "0") == 2
    assert "slots must be >= 1" in capsys.readouterr().err
    assert fake_daemon == []


# -- plumbing -----------------------------------------------------------------


def test_root_from_env(tmp_path, monkeypatch, capsys):
    monkeypatch.setenv("FBOT_ORCH_ROOT", str(tmp_path / "envroot"))
    assert cli.main(["drain"]) == 0
    assert (tmp_path / "envroot" / "orch.sqlite").exists()


def test_main_module(tmp_path, monkeypatch, capsys):
    import runpy

    monkeypatch.setattr(sys, "argv", ["live.orch", "--root", str(tmp_path), "config", "--json"])
    with pytest.raises(SystemExit) as e:
        runpy.run_module("live.orch", run_name="__main__")
    assert e.value.code == 0
    assert "slots" in json.loads(capsys.readouterr().out)
