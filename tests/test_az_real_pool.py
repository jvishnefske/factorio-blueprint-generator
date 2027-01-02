"""az/real/pool.py: the RAM guard, ownership checks and the restartable job loop, all faked."""

from __future__ import annotations

import json
import signal

import pytest

from az.real import pool
from az.real.ledger import Ledger

GB = pool.GB_KB


def cfg(**kw):
    return pool.PoolConfig(**{"max_workers": 2, "start_gap_s": 0.0, **kw})


def test_config_validation():
    with pytest.raises(ValueError):
        pool.PoolConfig(start_floor_kb=5 * GB, close_floor_kb=6 * GB)
    with pytest.raises(ValueError):
        pool.PoolConfig(max_workers=0)
    with pytest.raises(ValueError):
        pool.PoolConfig(port_base=35000)
    with pytest.raises(ValueError):
        pool.PoolConfig(port_base=36790, max_workers=50)
    assert pool.PoolConfig().ports(2) == {"port": 36002, "oracle_port": 36102, "rcon_port": 36202}


def test_guard_policy():
    c = cfg()
    assert pool.guard(30 * GB, 0, 3, c) == pool.START
    assert pool.guard(30 * GB, 2, 3, c) == pool.HOLD  # at max_workers
    assert pool.guard(30 * GB, 1, 0, c) == pool.HOLD  # nothing queued
    assert pool.guard(15 * GB, 1, 3, c) == pool.HOLD  # 15 - est 2 < 14: the next one would not fit
    assert pool.guard(9 * GB, 1, 3, c) == pool.CLOSE
    assert pool.guard(9 * GB, 0, 3, c) == pool.HOLD  # nothing of ours to close
    assert pool.guard(10 * GB, 1, 0, c) == pool.HOLD  # exactly at the close floor is not below


def test_parse_mem_available():
    assert pool.parse_mem_available_kb("MemTotal: 1 kB\nMemAvailable:   4096 kB\n") == 4096
    with pytest.raises(ValueError):
        pool.parse_mem_available_kb("MemTotal: 1 kB\n")


def test_read_starttime(tmp_path):
    d = tmp_path / "42"
    d.mkdir()
    fields = ["S"] + ["0"] * 18 + ["777"] + ["0"] * 10
    (d / "stat").write_text("42 (a (b) c) " + " ".join(fields) + "\n")
    assert pool.read_starttime(42, str(tmp_path)) == 777
    assert pool.read_starttime(43, str(tmp_path)) is None
    (d / "stat").write_text("garbage")
    assert pool.read_starttime(42, str(tmp_path)) is None


def test_owned_signals_only_the_process_it_started():
    kills = []
    times = {5: 100}
    o = pool.Owned(5, 100, lambda pid: times.get(pid))
    assert o.alive()
    sent = o.signal(signal.SIGTERM, lambda p, s: kills.append((p, s)))
    assert sent
    times[5] = 101  # the pid was recycled by something else
    assert not o.alive()
    sent = o.signal(signal.SIGTERM, lambda p, s: kills.append((p, s)))
    assert not sent
    assert kills == [(5, signal.SIGTERM)]
    gone = pool.Owned(6, None, lambda pid: None)
    assert not gone.alive()
    sent = gone.signal(signal.SIGKILL, lambda p, s: kills.append(1))
    assert not sent

    def raising(pid, sig):
        raise ProcessLookupError

    times[7] = 9
    assert not pool.Owned(7, 9, lambda pid: times[pid]).signal(signal.SIGTERM, raising)


def test_job_command_fills_ports():
    j = pool.Job("a", ["x", "--port", "{port}", "--o", "{oracle_port}", "-s{slot}"], "/tmp/w")
    assert j.command(1, pool.PoolConfig().ports(1)) == [
        "x",
        "--port",
        "36001",
        "--o",
        "36101",
        "-s1",
    ]


class FakeProc:
    _next = 1000

    def __init__(self):
        FakeProc._next += 1
        self.pid = FakeProc._next
        self.code = None
        self.signals = []

    def poll(self):
        return self.code


class Rig:
    def __init__(self, tmp_path, jobs, avail=40 * GB, **kw):
        self.t = 0.0
        self.avail = avail
        self.spawned: list[tuple[list[str], FakeProc]] = []
        self.kills: list[tuple[int, int]] = []
        self.ledger = Ledger(tmp_path / "ledger.jsonl")
        self.stop = tmp_path / "STOP"
        self.pool = pool.Pool(
            jobs,
            self.ledger,
            cfg(**kw),
            self.stop,
            spawn=self.spawn,
            meminfo=lambda: f"MemAvailable: {self.avail} kB\n",
            now=lambda: self.t,
            sleep=lambda s: None,
            starttime_of=lambda pid: 55,
            kill=lambda pid, sig: self.kills.append((pid, sig)),
            cwd=tmp_path,
            log=lambda m: None,
        )

    def spawn(self, argv, cwd, log):
        p = FakeProc()
        self.spawned.append((argv, p))
        return p


def make_jobs(tmp_path, n):
    out = []
    for i in range(n):
        wd = tmp_path / f"job{i}"
        wd.mkdir()
        out.append(pool.Job(f"j{i}", ["ep", "--port", "{port}"], wd, {"i": i}))
    return out


def finish(rig, idx, code=0, result=None):
    argv, proc = rig.spawned[idx]
    proc.code = code
    if result is not None:
        job = next(r.job for r in rig.pool.running if r.handle is proc)
        (job.workdir / "result.json").write_text(json.dumps(result))


def test_pool_runs_jobs_up_to_the_cap_and_records_them(tmp_path):
    rig = Rig(tmp_path, make_jobs(tmp_path, 3))
    assert rig.pool.tick()
    assert rig.pool.tick()
    assert len(rig.spawned) == 2 and [a[0][-1] for a in rig.spawned] == ["36000", "36001"]
    assert rig.pool.tick()  # at the cap: holds
    assert len(rig.spawned) == 2
    finish(rig, 0, 0, {"m3": 1})
    rig.pool.tick()
    assert len(rig.spawned) == 3 and rig.spawned[2][0][-1] == "36000"  # the freed slot is reused
    finish(rig, 1, 1)  # no result.json: failed
    finish(rig, 2, 0, {"m3": 2})
    while rig.pool.tick():
        pass
    recs = {r["id"]: r for r in rig.ledger.records() if r["status"] != "started"}
    assert recs["j0"]["status"] == "ok" and recs["j0"]["result"] == {"m3": 1}
    assert recs["j1"]["status"] == "failed" and recs["j2"]["status"] == "ok"


def test_pool_skips_jobs_already_in_the_ledger(tmp_path):
    jobs = make_jobs(tmp_path, 2)
    led = Ledger(tmp_path / "ledger.jsonl")
    led.append({"id": "j0", "status": "ok"})
    rig = Rig(tmp_path, jobs)
    rig.pool.tick()
    assert len(rig.spawned) == 1 and jobs[1].id in rig.pool.events[0]


def test_low_memory_blocks_starts(tmp_path):
    rig = Rig(tmp_path, make_jobs(tmp_path, 1), avail=12 * GB)
    assert rig.pool.tick() and rig.spawned == []


def test_memory_pressure_closes_the_newest_and_requeues_it(tmp_path):
    rig = Rig(tmp_path, make_jobs(tmp_path, 2))
    rig.pool.tick()
    rig.t = 1.0
    rig.pool.tick()
    rig.avail = 5 * GB
    rig.t = 2.0
    rig.pool.tick()
    (_, newest) = rig.spawned[1]
    assert rig.kills == [(newest.pid, signal.SIGTERM)]
    rig.t = 30.0  # it ignores SIGTERM for longer than close_wait_s
    rig.pool.tick()
    assert (newest.pid, signal.SIGKILL) in rig.kills
    newest.code = -9
    rig.avail = 40 * GB
    rig.pool.tick()
    st = [r["status"] for r in rig.ledger.records() if r["id"] == "j1"]
    assert "interrupted" in st and "j1" not in rig.ledger.done_ids()
    assert any(r.job.id == "j1" for r in rig.pool.running)  # restarted once memory came back


def test_stop_file_closes_everything_and_starts_nothing(tmp_path):
    rig = Rig(tmp_path, make_jobs(tmp_path, 3))
    rig.pool.tick()
    rig.stop.write_text("")
    assert rig.pool.tick()  # still waiting for the worker to exit
    assert len(rig.spawned) == 1 and rig.kills[0][1] == signal.SIGTERM
    rig.spawned[0][1].code = 0
    assert not rig.pool.tick()
    assert len(rig.spawned) == 1


def test_run_loops_until_done(tmp_path):
    rig = Rig(tmp_path, make_jobs(tmp_path, 1))
    calls = []

    def sleep(s):
        calls.append(s)
        if rig.spawned:
            finish(rig, 0, 0, {"ok": True})

    rig.pool.sleep = sleep
    rig.pool.run()
    assert calls and "j0" in rig.ledger.done_ids()


def test_popen_spawn_runs_a_real_process(tmp_path):
    p = pool.popen_spawn(["sh", "-c", "echo hi"], tmp_path, tmp_path / "logs" / "w.log")
    assert p.wait(timeout=10) == 0
    assert (tmp_path / "logs" / "w.log").read_text() == "hi\n"


def test_workers_run_with_one_blas_thread(tmp_path):
    p = pool.popen_spawn(
        ["sh", "-c", "echo $OMP_NUM_THREADS $OPENBLAS_NUM_THREADS $MKL_NUM_THREADS $X"],
        tmp_path,
        tmp_path / "e.log",
        env={"X": "y"},
    )
    assert p.wait(timeout=10) == 0
    assert (tmp_path / "e.log").read_text() == "1 1 1 y\n"
