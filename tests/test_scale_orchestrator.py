"""The orchestrator against a simulated machine: no game, no real signals."""

from __future__ import annotations

import json
import os
import signal
import subprocess
import sys
import time

import pytest

from live.scale import procstat
from live.scale.orchestrator import (
    EventLog,
    Orchestrator,
    ProcRef,
    RampConfig,
    RealOps,
    SubprocessHandle,
    SubprocessLauncher,
    signal_ref,
)
from live.scale.policy import GB_KB, Config

TOTAL_KB = 64 * GB_KB


class World:
    """A fake kernel: processes with start times and PSS, signals, memory, a clock."""

    def __init__(self, base_used_kb=20 * GB_KB):
        self.now = 0.0
        self.base_used_kb = base_used_kb
        self.procs: dict[int, dict] = {}
        self.next_pid = 1000
        self.sent: list[tuple[int, int]] = []
        self.swap_kb = 0

    def spawn(self, pss_kb, parent=None, term_after=1.0, obeys_term=True):
        pid = self.next_pid
        self.next_pid += 1
        self.procs[pid] = {
            "start": int(self.now * 100) + pid,
            "pss": pss_kb,
            "parent": parent,
            "term_at": None,
            "term_after": term_after,
            "obeys": obeys_term,
            "code": None,
        }
        return pid

    def advance(self, dt):
        self.now += dt
        for pid, p in self.procs.items():
            if p["code"] is None and p["term_at"] is not None and self.now >= p["term_at"]:
                p["code"] = -signal.SIGTERM
                for q in self.procs.values():  # a terminated bot takes its game down with it
                    if q["parent"] == pid and q["code"] is None:
                        q["code"] = -signal.SIGTERM

    def alive(self, pid):
        p = self.procs.get(pid)
        return p is not None and p["code"] is None

    def avail_kb(self):
        used = sum(p["pss"] for p in self.procs.values() if p["code"] is None)
        return TOTAL_KB - self.base_used_kb - used


class FakeOps:
    def __init__(self, world):
        self.w = world

    def starttime(self, pid):
        return self.w.procs[pid]["start"] if self.w.alive(pid) else None

    def sample(self, pid):
        p = self.w.procs.get(pid)
        if not self.w.alive(pid):
            return None
        return procstat.ProcSample(
            pid, p["start"], p["pss"] + 100, p["pss"], 50, 0, 10, p["pss"] - 60, p["pss"] - 70,
            0, 2 * p["pss"], 4, 8, 100, 20,
        )  # fmt: skip

    def descendants(self, pid):
        out = [q for q, p in self.w.procs.items() if p["parent"] == pid and self.w.alive(q)]
        for q in list(out):
            out += self.descendants(q)
        return out

    def send(self, pid, sig):
        self.w.sent.append((pid, sig))
        p = self.w.procs[pid]
        if sig == signal.SIGKILL:
            p["code"] = -signal.SIGKILL
        elif sig == signal.SIGTERM and p["obeys"] and p["term_at"] is None:
            p["term_at"] = self.w.now + p["term_after"]

    def read_sys(self):
        return procstat.SysSample(
            self.w.avail_kb(), 1, 2, self.w.swap_kb, TOTAL_KB, 1.0, 1.0, 1.0, 3
        )


class FakeHandle:
    def __init__(self, world, leader, ready_after, hint="", kids=()):
        self.w = world
        self.leader_pid = leader
        self.ready_at = world.now + ready_after
        self._hint = hint
        self.kids = dict(kids)

    def poll(self):
        return self.w.procs[self.leader_pid]["code"]

    def ready(self):
        return self.w.now >= self.ready_at and self.w.alive(self.leader_pid)

    def reported_pids(self):
        return self.kids if self.ready() else {}

    def ups(self):
        return 60.0

    def hint(self):
        return self._hint


class FakeLauncher:
    def __init__(self, world, pss=1 * GB_KB, ready_after=2.0, die_before_ready=False, **kw):
        self.w = world
        self.pss = pss
        self.ready_after = ready_after
        self.die = die_before_ready
        self.kw = kw
        self.started = []
        self.fail_os = False

    def start(self, inst_id, index):
        if self.fail_os:
            raise OSError("no more fds")
        leader = self.w.spawn(self.pss // 10, **self.kw)
        child = self.w.spawn(self.pss * 9 // 10, parent=leader, **self.kw)
        self.started.append(inst_id)
        if self.die:
            self.w.procs[leader]["code"] = 3
            self.w.procs[child]["code"] = 3
        return FakeHandle(self.w, leader, self.ready_after, "boom: port in use", {"server": child})


def make(world, launcher, steps=(1, 2, 3), settle=5.0, policy=None, stop_file=None, **ramp_kw):
    ramp = RampConfig(
        steps=steps, settle_s=settle, tick_s=1.0, start_timeout_s=30.0, max_seconds=2000.0,
        drain_timeout_s=60.0, pss_interval_s=1.0, **ramp_kw,
    )  # fmt: skip
    steps_seen = []
    orch = Orchestrator(
        launcher,
        policy or Config(add_interval_s=0.0, close_interval_s=3.0, kill_after_s=10.0),
        ramp,
        ops=FakeOps(world),
        events=EventLog(None),
        stop_file=stop_file,
        on_step=steps_seen.append,
        clock=lambda: world.now,
        sleep=world.advance,
    )
    return orch, steps_seen


def kinds(orch):
    return [e["event"] for e in orch.events.events]


def test_ramp_completes_records_steps_and_drains():
    w = World()
    launcher = FakeLauncher(w)
    orch, steps = make(w, launcher)
    summary = orch.run()
    assert summary["done"] == "ramp-complete"
    assert not summary["tripped"]
    assert [s["n"] for s in steps] == [1, 2, 3]
    assert [s["note"] for s in steps] == ["steady"] * 3
    rec = steps[-1]
    assert rec["sys"].mem_available_kb == w.avail_kb() or rec["sys"].mem_available_kb > 0
    assert len(rec["instances"]) == 3
    assert rec["instances"][0]["ups"] == 60.0
    assert len(rec["instances"][0]["procs"]) == 2  # leader + server child
    assert orch.instances == {}
    assert not any(w.alive(p) for p in w.procs)
    assert kinds(orch).count("ready") == 3
    assert kinds(orch).count("closed") == 3
    assert launcher.started == ["i000", "i001", "i002"]


def test_closed_event_carries_cost_of_closing():
    w = World()
    orch, _ = make(w, FakeLauncher(w, term_after=2.0), steps=(1,))
    orch.run()
    (closed,) = [e for e in orch.events.events if e["event"] == "closed"]
    assert closed["reason"] == "stop-file"
    assert 2.0 <= closed["close_s"] <= 4.0
    assert closed["returned_kb"] > 0
    assert closed["killed"] is False


def test_ramp_ends_at_the_add_floor_without_closing_anything():
    w = World(base_used_kb=46 * GB_KB)  # 18 GB free; each instance 2 GB; floor 14
    orch, steps = make(w, FakeLauncher(w, pss=2 * GB_KB), steps=(2, 4, 8, 16))
    summary = orch.run()
    assert summary["done"] == "add-floor"
    assert not summary["tripped"]
    assert steps[-1]["note"] == "add-floor"
    assert steps[-1]["n"] == 2
    assert "close" in kinds(orch)  # only the final drain closes
    assert {e["reason"] for e in orch.events.events if e["event"] == "close"} == {
        "stop-file"
    } or all(e["reason"] != "guard-ram" for e in orch.events.events if e["event"] == "close")


def test_another_job_eating_memory_trips_the_guard():
    w = World(base_used_kb=20 * GB_KB)
    orch, steps = make(w, FakeLauncher(w, pss=2 * GB_KB), steps=(2, 4, 6, 8), settle=5.0)
    orig = w.advance

    def sleeper(dt):
        orig(dt)
        if len([p for p in w.procs.values() if p["code"] is None]) >= 6 and not w.swap_kb:
            w.base_used_kb = 64 * GB_KB - 2 * 3 * GB_KB - 8 * GB_KB  # 8 GB free with 3 instances
            w.swap_kb = 1

    orch.sleep = sleeper
    summary = orch.run()
    assert summary["done"] == "guard"
    assert summary["tripped"]
    trips = [e for e in orch.events.events if e["event"] == "guard-trip"]
    assert len(trips) == 1
    assert trips[0]["avail_kb"] < 10 * GB_KB
    closes = [e for e in orch.events.events if e["event"] == "close" and e["reason"] == "guard-ram"]
    assert [c["id"] for c in closes] == sorted(
        (c["id"] for c in closes), reverse=True
    )  # newest first
    last_trip = max(i for i, e in enumerate(orch.events.events) if e["event"] == "guard-trip")
    assert "start" not in [e["event"] for e in orch.events.events[last_trip:]]
    assert steps[-1]["note"] == "post-guard"
    assert steps[-1]["sys"].mem_available_kb >= 10 * GB_KB


def test_term_ignored_escalates_to_kill():
    w = World()
    orch, _ = make(w, FakeLauncher(w, obeys_term=False), steps=(1,))
    orch.run()
    ev = [e for e in orch.events.events if e["event"] == "kill"]
    assert ev
    assert ev[0]["reason"] in ("close-timeout", "drain-timeout")
    (closed,) = [e for e in orch.events.events if e["event"] == "closed"]
    assert closed["killed"] is True
    assert ev[0]["pids"]
    assert all((pid, signal.SIGKILL) in w.sent for pid in ev[0]["pids"])


def test_recycled_pid_is_never_signalled():
    w = World()
    ops = FakeOps(w)
    pid = w.spawn(1000)
    good = ProcRef(pid, w.procs[pid]["start"], "leader")
    stale = ProcRef(pid, w.procs[pid]["start"] + 1, "leader")
    assert signal_ref(ops, stale, signal.SIGTERM) is False
    assert w.sent == []
    assert signal_ref(ops, good, signal.SIGTERM) is True
    assert w.sent == [(pid, signal.SIGTERM)]
    w.procs[pid]["code"] = 0
    assert signal_ref(ops, good, signal.SIGTERM) is False  # gone


def test_signal_ref_survives_a_race_with_exit():
    class Racy(FakeOps):
        def send(self, pid, sig):
            raise ProcessLookupError

    w = World()
    pid = w.spawn(1000)
    assert signal_ref(Racy(w), ProcRef(pid, w.procs[pid]["start"], "x"), 15) is False


def test_stop_file_closes_everything(tmp_path):
    w = World()
    stop = tmp_path / "STOP"
    orch, _ = make(w, FakeLauncher(w), steps=(3, 4), settle=1000.0, stop_file=stop)
    orig = w.advance

    def sleeper(dt):
        orig(dt)
        if w.now > 20:
            stop.touch()

    orch.sleep = sleeper
    summary = orch.run()
    assert summary["done"] == "stop-file"
    assert "stop" in kinds(orch)
    assert not any(w.alive(p) for p in w.procs)
    reasons = {e["reason"] for e in orch.events.events if e["event"] == "close"}
    assert reasons <= {"stop-file"}


def test_programmatic_stop_during_ticks():
    w = World()
    orch, _ = make(w, FakeLauncher(w), steps=(2,), settle=1000.0)
    for _ in range(6):
        orch.tick()
        w.advance(1.0)
    orch.stopping = True
    orch.drain()
    assert orch.instances == {}


def test_repeated_start_failures_end_the_ramp_with_the_hint():
    w = World()
    orch, _ = make(w, FakeLauncher(w, die_before_ready=True), steps=(5,))
    summary = orch.run()
    assert summary["done"] == "start-failures"
    failed = [e for e in orch.events.events if e["event"] == "start-failed"]
    assert len(failed) == 3
    assert "boom" in failed[0]["hint"]


def test_os_error_on_launch_counts_as_start_failure():
    w = World()
    launcher = FakeLauncher(w)
    launcher.fail_os = True
    orch, _ = make(w, launcher, steps=(2,))
    assert orch.run()["done"] == "start-failures"
    assert (
        "no more fds" in [e for e in orch.events.events if e["event"] == "start-failed"][0]["why"]
    )


def test_start_timeout_closes_and_counts():
    w = World()
    orch, _ = make(w, FakeLauncher(w, ready_after=10_000.0), steps=(1,))
    summary = orch.run()
    assert summary["done"] == "start-failures"
    assert "start-timeout" in kinds(orch)


def test_leader_death_with_children_alive_cleans_them_up():
    w = World()
    launcher = FakeLauncher(w)
    orch, _ = make(w, launcher, steps=(1,), settle=1000.0)
    for _ in range(5):
        orch.tick()
        w.advance(1.0)
    (inst,) = orch.instances.values()
    first = [inst.handle.leader_pid, *inst.handle.kids.values()]
    w.procs[inst.handle.leader_pid]["code"] = 9  # the bot is killed from outside
    for _ in range(40):
        orch.tick()
        w.advance(1.0)
    assert "died" in kinds(orch)
    assert not any(w.alive(p) for p in first)
    assert any(e["event"] == "kill" for e in orch.events.events)


def test_leader_death_before_ready_with_orphans_counts_as_start_failure():
    w = World()
    launcher = FakeLauncher(w, ready_after=100.0)
    orch, _ = make(w, launcher, steps=(1,), settle=1000.0)
    orch.tick()
    (inst,) = orch.instances.values()
    w.procs[inst.handle.leader_pid]["code"] = 1
    w.advance(1.0)
    orch.tick()
    assert orch.start_failures == 1


def test_pss_cap_closes_a_fat_instance():
    w = World()
    cfg = Config(add_interval_s=0.0, close_interval_s=3.0, pss_cap_kb=GB_KB // 2)
    orch, _ = make(w, FakeLauncher(w, pss=GB_KB), steps=(1,), policy=cfg, settle=1000.0)
    for _ in range(12):
        orch.tick()
        w.advance(1.0)
    assert any(e["event"] == "close" and e["reason"] == "pss-cap" for e in orch.events.events)


def test_a_dying_straggler_free_instance_is_not_double_counted():
    w = World()
    orch, _ = make(w, FakeLauncher(w), steps=(1,), settle=1000.0)
    for _ in range(4):
        orch.tick()
        w.advance(1.0)
    (inst,) = orch.instances.values()
    for p in (inst.handle.leader_pid, *inst.handle.kids.values()):
        w.procs[p]["code"] = 0
    orch.tick()
    assert [e for e in orch.events.events if e["event"] == "died"][0]["hint"] == "boom: port in use"


def test_event_log_writes_json_lines(tmp_path):
    path = tmp_path / "events.jsonl"
    log = EventLog(path, wall=lambda: 12.5)
    log.log("start", id="i000", n=1)
    log.log("end")
    log.close()
    log.close()
    rows = [json.loads(line) for line in path.read_text().splitlines()]
    assert rows == [
        {"t": 12.5, "event": "start", "id": "i000", "n": 1},
        {"t": 12.5, "event": "end"},
    ]


def test_max_seconds_ends_the_run():
    w = World()
    orch, _ = make(w, FakeLauncher(w), steps=(1,), settle=10**6)
    orch.ramp = RampConfig(steps=(1,), settle_s=10**6, tick_s=1.0, max_seconds=10.0)
    assert orch.run()["done"] == "max-seconds"


# -- the real thing: subprocess launcher, JSON-lines handle, /proc ops ---------


def fake_bot_argv(inst_id, index):
    code = (
        "import json,os,sys,time\n"
        "print(json.dumps({'event':'ready','pids':{'bot':os.getpid(),'zero':0}}),flush=True)\n"
        "t=time.time()\n"
        "for k in range(3):\n"
        "    print(json.dumps({'event':'tick','wall':t+k,'tick':100*k}),flush=True)\n"
        "print('not json',flush=True)\n"
        "time.sleep(60)\n"
    )
    return [sys.executable, "-c", code]


def wait_for(cond, timeout=10.0):
    end = time.monotonic() + timeout
    while time.monotonic() < end:
        if cond():
            return True
        time.sleep(0.05)
    return False


def test_subprocess_launcher_handle_and_real_ops(tmp_path):
    launcher = SubprocessLauncher(fake_bot_argv, tmp_path / "logs")
    h = launcher.start("i000", 0)
    ops = RealOps()
    try:
        assert wait_for(h.ready)
        assert h.reported_pids() == {"bot": h.leader_pid}
        assert wait_for(lambda: h.ups() is not None)
        assert h.ups() == pytest.approx(100.0)
        assert h.poll() is None
        st = ops.starttime(h.leader_pid)
        assert st is not None
        assert ops.sample(h.leader_pid).pss_kb > 0
        assert ops.read_sys().mem_available_kb > 0
        assert ops.descendants(h.leader_pid) == []
        assert signal_ref(ops, ProcRef(h.leader_pid, st + 1, "x"), signal.SIGTERM) is False
        assert h.poll() is None
        assert signal_ref(ops, ProcRef(h.leader_pid, st, "leader"), signal.SIGTERM) is True
        assert wait_for(lambda: h.poll() is not None)
        assert h.poll() == -signal.SIGTERM
        assert "not json" in h.hint()
    finally:
        if h.poll() is None:
            h.proc.kill()
            h.proc.wait()


def test_handle_without_log_or_partial_lines(tmp_path):
    proc = subprocess.Popen([sys.executable, "-c", "pass"])
    proc.wait()
    h = SubprocessHandle(proc, tmp_path / "missing.jsonl")
    assert h.ready() is False
    assert h.ups() is None
    assert h.hint() == ""
    path = tmp_path / "partial.jsonl"
    path.write_bytes(b'{"event":"ready","pids":{"a":')
    h2 = SubprocessHandle(proc, path)
    assert h2.ready() is False
    with path.open("ab") as fh:
        fh.write(
            b'7}}\n{"event":"tick","wall":1,"autosaves":1}\n{"event":"tick","wall":61,"autosaves":2}\n'
        )
    assert h2.ready() is True
    assert h2.reported_pids() == {"a": 7}
    assert h2.ups() == pytest.approx(3600 / 60)
    path.write_bytes(path.read_bytes() + b'[1,2]\n{"event":"tick","wall":62}\n')
    assert h2.ups() == pytest.approx(60.0)


def test_launcher_gets_session_and_log_files(tmp_path):
    seen = {}

    def fake_popen(argv, **kw):
        seen.update(kw, argv=argv)
        return subprocess.Popen(
            [sys.executable, "-c", "pass"], **{k: kw[k] for k in ("stdin", "stdout", "stderr")}
        )

    launcher = SubprocessLauncher(
        lambda i, n: ["x", i, str(n)], tmp_path, env={"A": "1"}, popen=fake_popen
    )
    h = launcher.start("i007", 7)
    h.proc.wait()
    assert seen["argv"] == ["x", "i007", "7"]
    assert seen["start_new_session"] is True
    assert seen["env"] == {"A": "1"}
    assert (tmp_path / "i007.jsonl").exists()
    assert (tmp_path / "i007.err").exists()


def test_real_ops_send_reaches_a_real_child():
    p = subprocess.Popen(["sleep", "30"])
    try:
        RealOps().send(p.pid, signal.SIGTERM)
        assert p.wait(timeout=10) == -signal.SIGTERM
    finally:
        if p.poll() is None:
            p.kill()
    assert os.getpid() != p.pid


def test_drain_timeout_kills_what_is_left():
    w = World()
    orch, _ = make(w, FakeLauncher(w, term_after=500.0), steps=(2,), settle=1000.0)
    orch.on_step = None
    orch.ramp = RampConfig(steps=(2,), settle_s=1000.0, tick_s=1.0, drain_timeout_s=3.0)
    for _ in range(6):
        orch.tick()
        w.advance(1.0)
    victims = [p for p in w.procs if w.alive(p)]
    assert victims
    orch.drain()
    assert not any(w.alive(p) for p in victims)
    assert any(e["event"] == "kill" and e["reason"] == "drain-timeout" for e in orch.events.events)
    assert orch.instances == {}


def test_actions_for_unknown_instances_are_ignored():
    from live.scale.policy import Close, Kill

    w = World()
    orch, _ = make(w, FakeLauncher(w))
    orch._apply(Close("ghost", "x"), 0.0)
    orch._apply(Kill("ghost", "x"), 0.0)
    assert orch.events.events == []


def test_a_step_without_a_callback_is_still_logged():
    w = World()
    orch, _ = make(w, FakeLauncher(w), steps=(1,))
    orch.on_step = None
    assert orch.run()["done"] == "ramp-complete"
    assert "step" in kinds(orch)


def test_on_tick_sees_fresh_samples():
    w = World()
    seen = []
    orch, _ = make(w, FakeLauncher(w), steps=(1,), settle=1000.0)
    orch.on_tick = lambda o: seen.append([len(i.samples) for i in o.instances.values()])
    for _ in range(5):
        orch.tick()
        w.advance(1.0)
    assert seen[0] == [0]
    assert seen[-1] == [2]


def test_probe_close_times_one_close_alone_before_the_drain():
    w = World()
    orch, _ = make(w, FakeLauncher(w, term_after=2.0), steps=(2,))
    orch.ramp = RampConfig(steps=(2,), settle_s=5.0, tick_s=1.0, probe_close=True)
    orch.run()
    closed = [e for e in orch.events.events if e["event"] == "closed"]
    assert closed[0]["reason"] == "probe"
    assert closed[0]["id"] == "i001"
    assert closed[0]["returned_kb"] > 0
    assert closed[0]["close_s"] >= 2.0
    assert [e["reason"] for e in closed[1:]] == ["stop-file"]


def test_probe_close_escalates_and_tolerates_an_empty_ramp():
    w = World()
    orch, _ = make(w, FakeLauncher(w, obeys_term=False), steps=(1,))
    orch.ramp = RampConfig(steps=(1,), settle_s=5.0, tick_s=1.0, probe_close=True)
    orch.cfg = Config(kill_after_s=3.0, close_interval_s=1.0, add_interval_s=0.0)
    orch.run()
    assert any(e["event"] == "kill" and e["reason"] == "close-timeout" for e in orch.events.events)
    w2 = World()
    empty, _ = make(w2, FakeLauncher(w2))
    empty.probe_close()
    assert empty.events.events == []


def test_gui_ups_comes_from_autosave_log_gaps(tmp_path):
    proc = subprocess.Popen([sys.executable, "-c", "pass"])
    proc.wait()
    path = tmp_path / "x11.jsonl"
    tick = {"event": "tick", "wall": 1.0, "tick": None, "ticks_per_autosave": 3600}
    lines = [
        {**tick, "autosave_s": [76.2], "log_s": 80.0},  # one autosave: no estimate yet
        {**tick, "autosave_s": [76.2, 136.4], "log_s": 140.0},  # 3600 ticks in 60.2 s
    ]
    path.write_text("".join(json.dumps(x) + "\n" for x in lines[:1]))
    h = SubprocessHandle(proc, path)
    assert h.ups() is None
    with path.open("a") as fh:
        fh.write(json.dumps(lines[1]) + "\n")
    assert h.ups() == pytest.approx(3600 / 60.2)
    # the game stalled: 120 s since the last autosave caps the estimate at 30 UPS
    with path.open("a") as fh:
        fh.write(json.dumps({**lines[1], "log_s": 256.4}) + "\n")
    assert h.ups() == pytest.approx(30.0)
    assert (
        SubprocessHandle._ups_from_autosaves({"autosave_s": [1, 1], "ticks_per_autosave": 5})
        is None
    )
    assert SubprocessHandle._ups_from_autosaves({"autosave_s": [1.0, 2.0]}) is None
    no_log = {"autosave_s": [0.0, 60.0], "ticks_per_autosave": 3600}
    assert SubprocessHandle._ups_from_autosaves(no_log) == pytest.approx(60.0)


def test_cgroup_headroom_is_a_second_guard():
    w = World()  # 44 GB free system wide
    orch, _ = make(w, FakeLauncher(w, pss=2 * GB_KB), steps=(2, 4, 8))
    room = {"kb": 40 * GB_KB}
    orch.headroom = lambda: (
        room["kb"] - len([p for p in w.procs.values() if p["code"] is None]) * GB_KB
    )
    assert orch._mem().avail_kb == w.avail_kb()  # plenty of room: the system figure rules
    room["kb"] = 6 * GB_KB
    assert orch._mem().avail_kb == orch.cfg.close_floor_kb + 6 * GB_KB - GB_KB
    orch.headroom = lambda: None
    assert orch._mem().avail_kb == w.avail_kb()
    summary = orch.run()
    assert summary["done"] in ("ramp-complete", "add-floor")
