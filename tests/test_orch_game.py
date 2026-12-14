"""The orchestrator on the real game, headless (``-m game``; minutes).

Every job here plays the same compiled M1+M2 mission (63 steps, ~40k ticks) on
seed 424242, so any two finished jobs must be identical (live/orch/verify.py):
same final tick, entities, inventory, and every step's verdict and game ticks.
What differs is what happened to them on the way:

- a straight run (the reference);
- a run pre-empted and resumed again and again at random ticks, by a
  higher-priority job taking its only slot and by pause/resume;
- four runs in four slots, one of which a high-priority arrival pre-empts;
- runs whose daemon and workers are killed with -9 mid-flight and recovered by a
  new daemon from their newest checkpoint;
- a run checkpointed by the daemon's SIGTERM drain and finished by the next one.
"""

from __future__ import annotations

import json
import os
import random
import signal
import subprocess
import sys
import time
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from live import headless_server as hs  # noqa: E402
from live import oracle, speedrun  # noqa: E402
from live.orch import ckpt, db, verify  # noqa: E402
from live.orch import spec as S  # noqa: E402
from live.orch.daemon import Daemon  # noqa: E402
from live.orch.runner import ProcessRunner, owned, pid_alive  # noqa: E402
from live.orch.worker import ORACLE_RADIUS, ORACLE_WATER_CAP  # noqa: E402

pytestmark = [pytest.mark.game, pytest.mark.slow]

TIMEOUT = 900.0


@pytest.fixture(scope="module")
def root(tmp_path_factory) -> Path:
    return tmp_path_factory.mktemp("orch-root").resolve()


@pytest.fixture(scope="module")
def mission(root) -> Path:
    """M1+M2 compiled against the real seed-424242 map (dumped from the template)."""
    save = hs.ensure_base_save(root)
    dump = oracle.dump_map(
        save, root / "base" / "oracle-work", radius=ORACLE_RADIUS, water_cap=ORACLE_WATER_CAP
    )
    map_path = root / "map.json"
    map_path.write_text(json.dumps(dump))
    out = root / "m2.json"
    assert (
        speedrun.main(["compile", "--through", "M2", "--oracle", str(map_path), "--out", str(out)])
        == 0
    )
    return out


def submit(state: db.DB, root: Path, spec: dict, name: str) -> int:
    spec = S.validate({**spec, "name": name})
    return state.submit(
        name, spec["kind"], spec, spec["priority"], spec["max_preemptions"], root / "jobs"
    )


def mission_job(mission: Path, priority: int = 5, **extra) -> dict:
    return {"kind": "mission", "mission": str(mission), "priority": priority, **extra}


def config(slots: int, **extra) -> S.Config:
    base = dict(
        slots=slots,
        checkpoint_every_ticks=0,
        keep_checkpoints=100,
        min_run_seconds=0.0,
        aging_seconds=0.0,
        poll_seconds=0.2,
    )
    base.update(extra)
    return S.Config(**base)


class Loop:
    """An in-process daemon with real worker processes, stepped by the test."""

    def __init__(self, root: Path, cfg: S.Config):
        self.state = db.open_db(root)
        self.daemon = Daemon(root, cfg, ProcessRunner(), log=lambda *_: None)
        self.daemon.recover()
        self.max_active = 0

    def until(self, pred, timeout: float = TIMEOUT, on_step=None) -> None:
        deadline = time.monotonic() + timeout
        while not pred():
            if time.monotonic() > deadline:
                raise AssertionError(f"timed out; jobs: {self.table()}")
            self.daemon.step()
            running = len(self.state.runs(state=db.RUN_RUNNING))
            self.max_active = max(self.max_active, running)
            if on_step is not None:
                on_step()
            time.sleep(0.1)

    def job(self, job_id: int) -> db.Job:
        return self.state.job(job_id)

    def done(self, *ids: int) -> bool:
        return all(self.job(i).state in db.TERMINAL for i in ids)

    def table(self) -> list:
        return [(j.id, j.name, j.state, j.tick, j.error) for j in self.state.jobs()]

    def close(self) -> None:
        # nothing may be left running: stop what is, by the PIDs we recorded
        self.daemon.request_drain()
        try:
            self.until(lambda: self.daemon.active_count() == 0, timeout=120)
        finally:
            self.state.close()
            self.daemon.db.close()


@pytest.fixture(scope="module")
def reference(root, mission) -> Path:
    """The straight run every other job is compared with."""
    loop = Loop(root, config(slots=1))
    try:
        ref = submit(loop.state, root, mission_job(mission), "reference")
        loop.until(lambda: loop.done(ref))
        job = loop.job(ref)
        assert job.state == db.DONE and job.result["ok"], loop.table()
        assert job.result["steps"] == {"verified": 63}
        return Path(job.job_dir)
    finally:
        loop.close()


def assert_identical(reference: Path, job: db.Job) -> None:
    diffs = verify.compare(reference, Path(job.job_dir))
    assert diffs == [], "\n".join(diffs[:30])


def test_random_preemptions_and_pauses_leave_the_game_identical(root, mission, reference):
    """N cycles at random ticks; odd ones by a higher-priority job taking the
    only slot (a real preemption), even ones by pause + resume."""
    rng = random.Random(20261214)
    final_tick = json.loads((reference / "final.json").read_text())["tick"]
    targets = sorted(rng.sample(range(2_000, final_tick - 2_000), 6))
    loop = Loop(root, config(slots=1))
    try:
        victim = submit(loop.state, root, mission_job(mission, priority=3), "victim")
        cycles = {"n": 0, "phase": "run", "bumper": None}

        def drive() -> None:
            job = loop.job(victim)
            n = cycles["n"]
            if cycles["phase"] == "run" and n < len(targets):
                if job.state == db.RUNNING and (job.tick or 0) >= targets[n]:
                    if n % 2 == 0:
                        cycles["bumper"] = submit(
                            loop.state,
                            root,
                            {
                                "kind": "rollout",
                                "entry": "live.orch.rollouts:idle",
                                "args": {"ticks": 120},
                                "priority": 9,
                            },
                            f"bumper-{n}",
                        )
                        cycles["phase"] = "bumped"
                    else:
                        loop.state.request(victim, "pause")
                        cycles["phase"] = "pausing"
            elif (
                cycles["phase"] == "bumped"
                and job.state == db.RUNNING
                and loop.done(cycles["bumper"])
            ):
                cycles["n"] += 1
                cycles["phase"] = "run"
            elif cycles["phase"] == "pausing" and job.state == db.PAUSED:
                loop.state.request(victim, "resume")
                cycles["phase"] = "resumed"
            elif cycles["phase"] == "resumed" and job.state == db.RUNNING:
                cycles["n"] += 1
                cycles["phase"] = "run"

        loop.until(lambda: loop.done(victim), on_step=drive)
        job = loop.job(victim)
        assert job.state == db.DONE, loop.table()
        assert cycles["n"] == len(targets), f"only {cycles['n']} cycles ran"
        runs = loop.state.runs(job_id=victim)
        assert len(runs) == len(targets) + 1
        assert all(r.from_checkpoint is not None for r in runs[1:])
        assert [r.outcome for r in runs] == ["preempted"] * len(targets) + ["done"]
        stops = [loop.state.checkpoint(r.from_checkpoint).reason for r in runs[1:]]
        assert set(stops) <= {"preempt", "milestone"}  # a stop on a milestone boundary is its
        assert job.preemptions == len(targets) // 2  # pauses are not preemptions
        assert loop.max_active <= 1
        assert_identical(reference, job)
    finally:
        loop.close()


def test_four_slots_and_a_high_priority_arrival_preempt_exactly_one(root, mission, reference):
    loop = Loop(root, config(slots=4))
    try:
        low = [
            submit(loop.state, root, mission_job(mission, priority=2), f"low-{i}") for i in range(4)
        ]
        loop.until(
            lambda: all(
                loop.job(i).state == db.RUNNING and (loop.job(i).tick or 0) > 5_000 for i in low
            )
        )
        high = submit(loop.state, root, mission_job(mission, priority=8, through="M1"), "high")
        loop.until(lambda: loop.job(high).state in (db.RUNNING, *db.TERMINAL))
        preempted = [i for i in low if loop.job(i).preemptions]
        assert len(preempted) == 1
        loop.until(lambda: loop.done(high, *low))
        assert loop.max_active <= 4
        for i in low:
            job = loop.job(i)
            assert job.state == db.DONE, loop.table()
            assert_identical(reference, job)
        assert loop.job(high).state == db.DONE and loop.job(high).result["milestones"] == ["M1"]
        victim = loop.job(preempted[0])
        assert len(loop.state.runs(job_id=victim.id)) == 2
        events = [e["kind"] for e in loop.state.events(victim.id)]
        assert "preempt" in events and "preempted" in events
    finally:
        loop.close()


def test_a_trace_is_the_same_row_for_row_after_a_pause(root, mission):
    """The per-tick trace lives in the save until drained, so a paused and resumed
    trace job writes exactly the rows an uninterrupted one does."""
    loop = Loop(root, config(slots=2))
    try:
        spec = mission_job(mission, through="M1")
        spec["kind"] = "trace"
        straight = submit(loop.state, root, spec, "trace-straight")
        cut = submit(loop.state, root, spec, "trace-cut")
        loop.until(lambda: loop.job(cut).state == db.RUNNING and (loop.job(cut).tick or 0) > 2500)
        loop.state.request(cut, "pause")
        loop.until(lambda: loop.job(cut).state == db.PAUSED)
        loop.state.request(cut, "resume")
        loop.until(lambda: loop.done(straight, cut))
        a, b = loop.job(straight), loop.job(cut)
        assert a.state == b.state == db.DONE and len(loop.state.runs(job_id=cut)) == 2
        rows_a = (Path(a.job_dir) / "trace.jsonl").read_text().splitlines()
        rows_b = (Path(b.job_dir) / "trace.jsonl").read_text().splitlines()
        assert rows_a == rows_b
        ticks = sorted({json.loads(r)[0] for r in rows_a})
        assert ticks == list(range(ticks[0], ticks[0] + len(ticks)))  # no tick missing
        assert len(ticks) >= a.result["game_ticks"]
        assert verify.compare(Path(a.job_dir), Path(b.job_dir)) == []
    finally:
        loop.close()


# -- the daemon as a process: kill -9, SIGTERM ---------------------------------


def start_daemon(root: Path, log: Path) -> subprocess.Popen:
    env = dict(os.environ, PYTHONPATH=str(ROOT))
    return subprocess.Popen(
        [sys.executable, "-m", "live.orch", "--root", str(root), "daemon"],
        cwd=str(ROOT),
        env=env,
        stdout=log.open("ab"),
        stderr=subprocess.STDOUT,
    )


def wait(pred, timeout: float = TIMEOUT, what: str = "") -> None:
    deadline = time.monotonic() + timeout
    while not pred():
        if time.monotonic() > deadline:
            raise AssertionError(f"timed out waiting for {what}")
        time.sleep(0.2)


@pytest.fixture
def proc_root(root, tmp_path) -> Path:
    """A fresh orchestrator root sharing the module's template save."""
    r = (root / "procs" / tmp_path.name).resolve()
    (r / "base").mkdir(parents=True)
    for f in (root / "base").glob("bench-*.zip"):
        (r / "base" / f.name).write_bytes(f.read_bytes())
    (r / "config.json").write_text(
        json.dumps(
            {
                "slots": 2,
                "checkpoint_every_ticks": 3000,
                "keep_checkpoints": 3,
                "min_run_seconds": 0.0,
                "poll_seconds": 0.2,
            }
        )
    )
    return r


def kill_everything_of(root: Path, state: db.DB, daemon: subprocess.Popen) -> None:
    for run in state.runs(state=db.RUN_RUNNING):
        for pid in (run.pid, run.server_pid):
            if owned(pid, run.run_dir):
                os.kill(pid, signal.SIGKILL)
    if daemon.poll() is None:
        daemon.kill()
        daemon.wait(timeout=30)


def test_kill_9_of_daemon_and_workers_loses_nothing_beyond_the_last_checkpoint(
    proc_root, mission, reference
):
    state = db.open_db(proc_root)
    daemon = start_daemon(proc_root, proc_root / "daemon-1.log")
    try:
        jobs = [submit(state, proc_root, mission_job(mission), f"crash-{i}") for i in range(2)]

        def checkpointed_and_beyond() -> bool:
            for i in jobs:
                cps = state.checkpoints(i)
                job = state.job(i)
                if not cps or job.state != db.RUNNING or (job.tick or 0) < cps[-1].tick + 1500:
                    return False
            return True

        wait(checkpointed_and_beyond, what="a periodic checkpoint and work past it")
        before = {i: state.checkpoints(i)[-1].tick for i in jobs}
        doomed = [r for r in state.runs(state=db.RUN_RUNNING)]
        servers = [(r.server_pid, r.run_dir) for r in doomed]
        assert all(pid for pid, _ in servers)
        # kill -9 the daemon first, then its workers; the game servers die with
        # their workers (PR_SET_PDEATHSIG), no one signals them
        daemon.kill()
        daemon.wait(timeout=30)
        for r in doomed:
            assert owned(r.pid, r.run_dir)
            os.kill(r.pid, signal.SIGKILL)
        wait(lambda: not any(pid_alive(pid) for pid, _ in servers), 30, "the servers to die")

        daemon = start_daemon(proc_root, proc_root / "daemon-2.log")
        wait(lambda: all(state.job(i).state == db.DONE for i in jobs), what="recovery")
        for i in jobs:
            job = state.job(i)
            assert job.recoveries == 1
            runs = state.runs(job_id=i)
            assert len(runs) == 2 and runs[0].state == db.RUN_LOST
            resumed_from = state.checkpoint(runs[1].from_checkpoint)
            assert resumed_from.tick >= before[i]
            assert_identical(reference, job)
            kept = state.checkpoints(i)
            assert len([c for c in kept if c.reason != "milestone"]) <= 3  # rotation
            assert all(Path(c.path).exists() for c in kept)
            gone = [c for c in state.checkpoints(i, include_deleted=True) if c.deleted]
            assert gone and not any(Path(c.path).exists() for c in gone)
        events = [e["kind"] for e in state.events()]
        assert "recovered" in events

        # SIGTERM = drain: the running job is checkpointed and stopped, not lost
        drained = submit(state, proc_root, mission_job(mission), "drained")
        wait(
            lambda: (
                state.job(drained).state == db.RUNNING and (state.job(drained).tick or 0) > 4_000
            ),
            what="the drained job to run",
        )
        daemon.send_signal(signal.SIGTERM)
        assert daemon.wait(timeout=120) == 0
        job = state.job(drained)
        assert job.state == db.PREEMPTED and job.preemptions == 0
        assert state.checkpoints(drained)[-1].reason == "preempt"
        assert not state.runs(state=db.RUN_RUNNING)
        daemon = start_daemon(proc_root, proc_root / "daemon-3.log")
        wait(lambda: state.job(drained).state == db.DONE, what="the drained job to finish")
        assert_identical(reference, state.job(drained))
        daemon.send_signal(signal.SIGTERM)
        assert daemon.wait(timeout=120) == 0
    finally:
        kill_everything_of(proc_root, state, daemon)
        state.close()


def test_checkpoints_on_disk_verify(root):
    """Every surviving checkpoint of this module's jobs passes its manifest hashes."""
    seen = 0
    for job_dir in (root / "jobs").iterdir():
        for manifest in ckpt.scan(job_dir):
            ckpt.load(Path(manifest["path"]))
            seen += 1
    assert seen > 0
