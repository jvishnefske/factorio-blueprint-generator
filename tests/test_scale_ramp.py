"""The ramp runner, end to end with a fake bot (no game) plus its helpers."""

from __future__ import annotations

import csv
import json
import shutil
import uuid
from pathlib import Path

import pytest

from factorio_bot.safepath import SCRATCH_ROOT, UnsafePathError
from live.scale import analysis, procstat, ramp
from live.scale.orchestrator import Orchestrator, RampConfig
from live.scale.policy import GB_KB, Config


@pytest.fixture
def outdir():
    path = Path(SCRATCH_ROOT) / "fbot-scale-tests" / uuid.uuid4().hex
    yield path
    shutil.rmtree(path, ignore_errors=True)


def test_parse_steps():
    assert ramp.parse_steps("1, 2,4") == (1, 2, 4)
    for bad in ("", "0,1", "2,2", "4,2", " , "):
        with pytest.raises(ValueError, match="increasing"):
            ramp.parse_steps(bad)


def test_cgroup_limits_reads_this_processes_group(tmp_path):
    proc, cg = tmp_path / "proc", tmp_path / "cg"
    (proc / "self").mkdir(parents=True)
    (proc / "self" / "cgroup").write_text("0::/user.slice/run-1.scope\n")
    d = cg / "user.slice" / "run-1.scope"
    d.mkdir(parents=True)
    (d / "memory.max").write_text("8589934592\n")
    (d / "pids.max").write_text("max\n")
    got = ramp.cgroup_limits(str(proc), str(cg))
    assert got == {"memory.max": "8589934592", "pids.max": "max"}
    assert ramp.memory_capped(got) is True
    assert ramp.memory_capped({"memory.max": "max"}) is False
    assert ramp.memory_capped({}) is False
    assert ramp.cgroup_limits(str(tmp_path / "none"), str(cg)) == {}
    (proc / "self" / "cgroup").write_text("")
    assert ramp.cgroup_limits(str(proc), str(cg)) == {}


def test_read_text_and_baseline_facts():
    assert ramp.read_text("/nonexistent/x") is None
    facts = ramp.baseline_facts(procstat.read_sys())
    assert facts["mem_available_kb"] > 0
    assert len(facts["load"]) == 3
    assert "ksm" in facts
    assert "thp" in facts
    assert facts["ncpu"] >= 1
    json.dumps(facts, default=str)


def test_hog_grows_only_inside_its_safety_margin():
    made = []
    hog = ramp.Hog(stop_kb=9 * GB_KB, chunk_mb=256, alloc=lambda n: made.append(n) or n)
    assert hog.grow(20 * GB_KB, 9 * GB_KB) is True
    assert hog.held_kb == 256 * 1024
    assert hog.grow(9 * GB_KB + 100, 5 * GB_KB) is False  # a chunk more would cross the stop line
    assert hog.grow(9 * GB_KB, 9 * GB_KB) is False  # at the target
    assert hog.chunks == [256 * 1024 * 1024]
    hog.release()
    assert hog.held_kb == 0
    assert ramp.Hog(1).alloc(4) == bytearray(b"\x01" * 4)


def test_current_extra_drops_gone_or_recycled(monkeypatch):
    me = procstat.read_proc(__import__("os").getpid())
    assert ramp.current_extra([me])[0].pid == me.pid
    from dataclasses import replace

    assert ramp.current_extra([replace(me, starttime=me.starttime + 1)]) == []
    assert ramp.current_extra([replace(me, pid=2**22 - 5)]) == []


def test_bot_env_makes_the_checkout_importable(monkeypatch):
    monkeypatch.setenv("PYTHONPATH", "/x")
    env = ramp.bot_env()
    assert env["PYTHONPATH"].endswith("/x")
    assert Path(env["PYTHONPATH"].split(":")[0]) == Path(ramp.__file__).resolve().parents[2]
    monkeypatch.delenv("PYTHONPATH")
    assert ":" not in ramp.bot_env()["PYTHONPATH"]


def run_selftest(out, *extra):
    return ramp.main(
        [
            "--mode", "selftest", "--out", str(out), "--steps", "1,2", "--settle", "1",
            "--add-floor-gb", "0.2", "--close-floor-gb", "0.1", "--est-gb", "0.02",
            "--allow-unlimited-cgroup", "--max-seconds", "120", *extra,
        ]
    )  # fmt: skip


def test_selftest_ramp_writes_every_artifact(outdir, capsys):
    assert run_selftest(outdir) == 0
    summary = json.loads((outdir / "summary.json").read_text())
    assert summary["done"] == "ramp-complete"
    rows = analysis.read_rows(outdir / "steps.csv")
    assert [r["n"] for r in rows] == [1, 2]
    assert all(r["sum_pss_kb"] > 8 * 1024 for r in rows)
    assert rows[0]["ups_min"] is not None
    assert rows[0]["ups_min"] > 30
    inst = list(csv.DictReader((outdir / "per-instance.csv").open()))
    assert len(inst) == 3
    assert inst[0]["id"] == "s000"
    events = [json.loads(line) for line in (outdir / "events.jsonl").read_text().splitlines()]
    kinds = [e["event"] for e in events]
    assert kinds[0] == "begin"
    assert kinds[-1] == "end"
    assert kinds.count("ready") == 2
    base = json.loads((outdir / "baseline.json").read_text())["mem_available_kb"]
    assert base > 0
    assert {r["baseline_available_kb"] for r in rows} == {base}
    assert "ramp-complete" in capsys.readouterr().out


def test_refuses_without_a_memory_cgroup(outdir, monkeypatch, capsys):
    monkeypatch.setattr(ramp, "cgroup_limits", lambda *a, **k: {"memory.max": "max"})
    code = ramp.main(["--mode", "selftest", "--out", str(outdir)])
    assert code == 2
    assert "refusing" in capsys.readouterr().out
    assert not (outdir / "summary.json").exists()


def test_output_directory_is_confined():
    with pytest.raises(UnsafePathError):
        ramp.main(["--mode", "selftest", "--out", "/etc/fbot-scale"])
    with pytest.raises(UnsafePathError):
        ramp.main(["--mode", "selftest", "--out", "/tmp/x", "--stop-file", "/etc/x"])


def test_stop_file_ends_a_run_early(outdir):
    outdir.mkdir(parents=True)
    (outdir / "STOP").touch()
    assert run_selftest(outdir) == 0
    assert json.loads((outdir / "summary.json").read_text())["done"] == "stop-file"


class NoLauncher:
    def start(self, inst_id, index):
        raise AssertionError("not used")


def test_hog_tick_waits_for_its_step_and_stops_after_the_trip(outdir):
    outdir.mkdir(parents=True)
    rec = ramp.Recorder("selftest", outdir, lambda: [])
    args = ramp.build_parser().parse_args(["--mode", "selftest", "--out", "x", "--hog-at", "2"])
    made = []
    hog = ramp.Hog(stop_kb=0, chunk_mb=1, alloc=lambda n: made.append(n))
    tick = ramp.hog_tick(rec, hog, args)
    orch = Orchestrator(
        object(),
        Config(),
        RampConfig(steps=(1,)),
        clock=lambda: 100.0,  # type: ignore[arg-type]
    )
    args.hog_gb = 1.0
    tick(orch)
    assert made == []  # no step recorded yet
    rec.rows.append({"n": 2})
    tick(orch)
    assert len(made) == 1
    orch.state = orch.state.__class__(tripped=True)
    tick(orch)
    assert len(made) == 1  # once the guard tripped it holds its size
    orch.state = orch.state.__class__()
    orch.done = "guard"
    tick(orch)
    assert len(made) == 1


def test_selftest_ramp_with_a_hog_releases_it(outdir):
    assert run_selftest(outdir, "--hog-gb", "0.0") == 0  # a zero hog is no hog
    assert (outdir / "summary.json").exists()


def test_fakebot_runs_and_exits_on_its_own(capsys):
    from live.scale import fakebot

    assert fakebot.main(["--mb", "1", "--seconds", "0.3"]) == 0
    lines = [json.loads(x) for x in capsys.readouterr().out.splitlines()]
    assert lines[0]["event"] == "ready"
    assert lines[-1]["event"] == "exit"
    assert any(x["event"] == "tick" for x in lines)


class FakeServer:
    started = []

    def __init__(self, root, name, port):
        self.pid = __import__("os").getpid()
        self.port = port
        FakeServer.started.append((name, port))

    def start(self):
        return self

    def stop(self):
        FakeServer.started.append("stopped")


def mode_args(mode, *extra):
    return ramp.build_parser().parse_args(["--mode", mode, "--out", "x", *extra])


def test_prepare_mode_builds_each_modes_argv(monkeypatch, tmp_path):
    import live.netserver as ns

    monkeypatch.setattr(ns, "ensure_template", lambda root: tmp_path / "t.zip")
    monkeypatch.setattr(ns, "PristineServer", FakeServer)
    closers, extra = [], []
    h = ramp.prepare_mode(mode_args("headless", "--ksm"), tmp_path, closers, extra)("h001", 1)
    assert "live.scale.bot" in h
    assert "headless" in h
    assert "--ksm" in h
    assert closers == []
    x = ramp.prepare_mode(mode_args("x11", "--size", "800x600"), tmp_path, closers, extra)(
        "x001", 1
    )
    assert "live.scale.xbot" in x
    assert "800x600" in x
    assert x[x.index("--display") + 1].startswith(":2")
    c = ramp.prepare_mode(mode_args("shared"), tmp_path, closers, extra)("s001", 1)
    assert "client" in c
    assert FakeServer.started[0][0] == "shared"
    assert len(closers) == 1
    assert extra[0].pid == __import__("os").getpid()
    closers[0]()
    assert FakeServer.started[-1] == "stopped"


def test_prepare_mode_shared_without_a_readable_server(monkeypatch, tmp_path):
    import live.netserver as ns

    class Ghost(FakeServer):
        def __init__(self, root, name, port):
            super().__init__(root, name, port)
            self.pid = 2**22 - 7

    monkeypatch.setattr(ns, "ensure_template", lambda root: tmp_path / "t.zip")
    monkeypatch.setattr(ns, "PristineServer", Ghost)
    extra = []
    ramp.prepare_mode(mode_args("shared"), tmp_path, [], extra)
    assert extra == []


def test_cgroup_headroom(tmp_path):
    proc, cg = tmp_path / "proc", tmp_path / "cg"
    (proc / "self").mkdir(parents=True)
    (proc / "self" / "cgroup").write_text("0::/s.scope\n")
    (cg / "s.scope").mkdir(parents=True)
    (cg / "s.scope" / "memory.max").write_text("10485760\n")
    (cg / "s.scope" / "memory.current").write_text("4194304\n")
    assert ramp.cgroup_headroom(str(proc), str(cg)) == 6144
    (cg / "s.scope" / "memory.max").write_text("max\n")
    assert ramp.cgroup_headroom(str(proc), str(cg)) is None  # no limit
    assert ramp.cgroup_headroom(str(tmp_path / "none"), str(cg)) is None
    (proc / "self" / "cgroup").write_text("")
    assert ramp.cgroup_headroom(str(proc), str(cg)) is None
