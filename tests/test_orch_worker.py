"""The orchestrator's worker on a fake game: checkpoints, exact resume, budgets, kinds.

The fake game keeps (tick, inventory) and saves them into a real zip, so the
checkpoint files, manifests and the resume path are the real ones; only the
Factorio server is replaced. The real-game version of these properties is
tests/test_orch_game.py (-m game).
"""

from __future__ import annotations

import json
import os
import re
import signal
import sys
import zipfile
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from live import mission as m  # noqa: E402
from live.engine import Engine  # noqa: E402
from live.orch import ckpt, verify  # noqa: E402
from live.orch import protocol as P  # noqa: E402
from live.orch import worker as W  # noqa: E402

START = 600
REAL_BASE_SAVE = W.Worker.base_save


@pytest.fixture(autouse=True)
def no_real_template(monkeypatch):
    """The fake game boots from nothing: never --create a real template here."""
    monkeypatch.setattr(W.Worker, "base_save", lambda self: self.root / "base" / "bench.zip")


class FakeConsole:
    def __init__(self, game: FakeGame, tick: int):
        self.game = game
        self.tick = tick
        self.pid = 4321

    def run_ticks(self, n: int) -> int:
        for _ in range(int(n)):
            self.tick += 1
            if self.game.tracing:
                self.game.rows.append([self.tick, sum(self.game.inv.values())])
        return int(n)

    def save_game(self, name: str) -> Path:
        path = self.game.run_dir / "saves" / f"{name}.zip"
        path.parent.mkdir(parents=True, exist_ok=True)
        with zipfile.ZipFile(path, "w") as zf:
            zf.writestr(
                "level.json",
                json.dumps({"tick": self.tick, "inv": self.game.inv, "tracing": self.game.tracing}),
            )
        return path


class FakeGame:
    """Engine backend: craft steps take `secs` game seconds and add items."""

    exact_resume = True

    def __init__(self, run_dir: Path, tick: int, inv: dict, start_tick: int, hooks: dict):
        self.run_dir = run_dir
        self.inv = dict(inv)
        self.start_tick = start_tick
        self.console = FakeConsole(self, tick)
        self.hooks = hooks
        self.tracing = False
        self.rows: list[list] = []
        self.closed = False

    def engine(self, journal=None, log=None) -> Engine:
        return Engine(
            self,
            journal=journal,
            log=log or (lambda *_: None),
            clock=lambda: self.console.tick / 60,
            sleep=lambda s: self.console.run_ticks(max(1, round(s * 60))),
        )

    def observe(self) -> m.WorldView:
        return m.WorldView(tick=self.console.tick, inventory=dict(self.inv))

    def do_craft(self, step: m.Step) -> str:
        hook = self.hooks.get(step.id)
        if hook:
            hook(step)
        if step.params.get("boom"):
            raise RuntimeError("the game fell over")
        self.console.run_ticks(int(60 * step.params.get("secs", 1)))
        item = step.params["item"]
        self.inv[item] = self.inv.get(item, 0) + int(step.params["count"])
        return "crafted"

    def state(self) -> dict:
        return {"tick": self.console.tick, "start_tick": self.start_tick}

    def trace_on(self) -> None:
        self.tracing = True

    def trace_drain(self) -> list[list]:
        rows, self.rows = self.rows, []
        return rows

    def close(self) -> None:
        self.closed = True


def make_boot(run_dir: Path, hooks: dict, games: list):
    def boot(save: Path, state: dict | None):
        if state is None:
            game = FakeGame(run_dir, START, {"wood": 1}, START, hooks)
        else:
            with zipfile.ZipFile(save) as zf:
                level = json.loads(zf.read("level.json"))
            assert level["tick"] == state["tick"]
            game = FakeGame(run_dir, level["tick"], level["inv"], state["start_tick"], hooks)
            game.tracing = level["tracing"]
        games.append(game)
        return game

    return boot


def craft(sid: str, milestone: str, secs: float = 1, **extra) -> m.Step:
    return m.Step(
        id=sid,
        kind="craft",
        params={"item": "gear", "count": 1, "secs": secs, **extra},
        expect=[m.item_delta("gear", at_least=1)],
        milestone=milestone,
    )


def mission_file(tmp_path: Path, steps=None) -> Path:
    steps = steps or [
        craft("a1", "M1", 2),
        craft("a2", "M1", 3),
        craft("b1", "M2", 5),
        craft("b2", "M2", 7),
        craft("c1", "M3", 11),
        craft("c2", "M3", 13),
    ]
    path = tmp_path / "mission.json"
    m.Mission(name="fake", steps=steps).save(path)
    return path


class Job:
    """One job's directory and the attempts played on it."""

    def __init__(self, tmp_path: Path, name: str, spec: dict, config: dict | None = None):
        self.root = tmp_path / "root"
        self.job_dir = self.root / "jobs" / name
        self.spec = spec
        self.config = config if config is not None else {"checkpoint_every_ticks": 0}
        self.n = 0
        self.job_id = sum(ord(ch) * 31**i for i, ch in enumerate(name))  # distinct per name
        self.games: list[FakeGame] = []
        self.hooks: dict = {}
        self.workers: list[W.Worker] = []
        self.stops: list[str] = []

    def attempt(self, resume: str | None = None) -> tuple[W.Worker, dict]:
        self.n += 1
        run_dir = self.job_dir / "runs" / f"{self.n:03d}"
        run_dir.mkdir(parents=True)
        run = {
            "job_id": self.job_id,
            "run_id": self.n,
            "attempt": self.n,
            "kind": self.spec["kind"],
            "spec": self.spec,
            "job_dir": str(self.job_dir),
            "run_dir": str(run_dir),
            "resume": resume,
            "config": self.config,
            "headless_root": str(self.root),
        }
        worker = W.Worker(run, log=lambda *_: None, boot=make_boot(run_dir, self.hooks, self.games))
        self.workers.append(worker)
        worker.main()
        return worker, json.loads((run_dir / P.EXIT).read_text())

    def events(self, n: int | None = None) -> list[dict]:
        run_dir = self.job_dir / "runs" / f"{(n or self.n):03d}"
        return P.EventReader(run_dir / P.EVENTS).read()


def mission_spec(path: Path, kind: str = "mission", **extra) -> dict:
    return {"kind": kind, "mission": str(path), "seed": 1, "budget": {}, **extra}


def preempt_at(job: Job, step_id: str) -> None:
    """Ask the running worker to stop while `step_id` plays (as SIGUSR1 would): it
    stops at the next boundary, before the step after it."""

    def hook(step):
        job.workers[-1].stop_request = "preempt"
        del job.hooks[step_id]

    job.hooks[step_id] = hook


# -- straight runs ------------------------------------------------------------


def test_a_mission_runs_to_the_end_with_milestone_and_final_checkpoints(tmp_path):
    job = Job(tmp_path, "a", mission_spec(mission_file(tmp_path)))
    worker, ex = job.attempt()
    assert ex["outcome"] == "done" and ex["error"] is None
    res = ex["result"]
    assert res["ok"] and res["steps"] == {"verified": 6} and res["milestones"] == ["M1", "M2", "M3"]
    assert res["tick"] == START + 60 * (2 + 3 + 5 + 7 + 11 + 13) + 6 * 0  # no settle in the fake
    assert res["game_ticks"] == res["tick"] - START
    assert res["provenance"]["git_commit"]
    cps = ckpt.scan(job.job_dir)
    assert [c["reason"] for c in cps] == ["milestone", "milestone", "final"]
    assert [c["next_step"] for c in cps] == ["b1", "c1", None]
    assert cps[0]["milestone"] == "M1" and cps[0]["steps_verified"] == ["a1", "a2"]
    final = json.loads((job.job_dir / "final.json").read_text())
    assert final["inventory"] == {"wood": 1, "gear": 6}
    kinds = [e["ev"] for e in job.events()]
    assert (
        kinds[0] == "started" and kinds.count("milestone") == 3 and kinds.count("checkpoint") == 3
    )
    started = job.events()[0]
    assert started["server_pid"] == 4321 and started["pid"] == os.getpid()
    assert job.games[-1].closed


def test_the_mission_is_frozen_into_the_job_and_sliced(tmp_path):
    job = Job(tmp_path, "s", mission_spec(mission_file(tmp_path), through="M2"))
    _, ex = job.attempt()
    assert ex["result"]["milestones"] == ["M1", "M2"] and ex["result"]["steps_total"] == 4
    frozen = m.Mission.load(job.job_dir / "mission.json")
    assert frozen.name == "fake:M1+M2" and [s.id for s in frozen.steps] == ["a1", "a2", "b1", "b2"]
    job2 = Job(tmp_path, "s2", mission_spec(mission_file(tmp_path), milestones=["M3"]))
    _, ex2 = job2.attempt()
    assert ex2["result"]["steps_total"] == 2


@pytest.mark.parametrize(
    "extra, message",
    [({"through": "M9"}, "not a milestone"), ({"milestones": ["M9"]}, "no steps")],
)
def test_a_bad_slice_fails_the_job(tmp_path, extra, message):
    job = Job(tmp_path, "bad", mission_spec(mission_file(tmp_path), **extra))
    _, ex = job.attempt()
    assert ex["outcome"] == "failed" and message in ex["error"]


def test_periodic_checkpoints_follow_the_game_clock(tmp_path):
    job = Job(
        tmp_path,
        "p",
        mission_spec(mission_file(tmp_path)),
        config={"checkpoint_every_ticks": 600, "checkpoint_milestones": False},
    )
    job.attempt()
    reasons = [c["reason"] for c in ckpt.scan(job.job_dir)]
    assert reasons.count("periodic") >= 2 and reasons[-1] == "final"
    assert "milestone" not in reasons


def test_a_failing_step_fails_the_step_not_the_worker(tmp_path):
    steps = [craft("a1", "M1"), craft("a2", "M1", boom=True), craft("a3", "M1")]
    job = Job(tmp_path, "f", mission_spec(mission_file(tmp_path, steps)))
    _, ex = job.attempt()
    assert ex["outcome"] == "done"
    assert not ex["result"]["ok"] and ex["result"]["aborted_at"] == "a2"


def test_an_exception_outside_the_engine_fails_the_job_with_the_error(tmp_path):
    job = Job(tmp_path, "y", mission_spec(mission_file(tmp_path)))
    run_dir = job.job_dir / "runs" / "001"
    run_dir.mkdir(parents=True)
    run = {
        "job_id": 2,
        "run_id": 1,
        "kind": "mission",
        "spec": job.spec,
        "job_dir": str(job.job_dir),
        "run_dir": str(run_dir),
        "resume": None,
        "config": {},
        "headless_root": str(job.root),
    }

    def boot(save, state):
        raise OSError("no game binary")

    w = W.Worker(run, log=lambda *_: None, boot=boot)
    assert w.main() == 1
    ex = json.loads((run_dir / P.EXIT).read_text())
    assert ex["outcome"] == "failed" and ex["error"] == "OSError: no game binary"
    assert ex["tick"] is None


# -- preemption and exact resume -------------------------------------------------


def run_with_preemptions(tmp_path: Path, name: str, spec: dict, stops: list[str]) -> Job:
    job = Job(tmp_path, name, spec)
    resume = None
    for sid in stops:
        preempt_at(job, sid)
        _, ex = job.attempt(resume)
        assert ex["outcome"] == "preempted", ex
        resume = ex["checkpoint"]
        # a stop at a milestone boundary is that milestone's checkpoint
        assert re.search(rf"-(preempt|milestone)-r{job.n}$", Path(resume).name)
        job.stops.append(resume)
    _, ex = job.attempt(resume)
    assert ex["outcome"] == "done", ex
    return job


def test_preempted_and_resumed_runs_end_identical_to_a_straight_run(tmp_path):
    path = mission_file(tmp_path)
    straight = Job(tmp_path, "straight", mission_spec(path))
    straight.attempt()
    cut = run_with_preemptions(tmp_path, "cut", mission_spec(path), ["a1", "b1", "b2", "c1"])
    assert verify.compare(straight.job_dir, cut.job_dir) == []
    # each resume started exactly at the step the preemption stopped before
    cps = [ckpt.load(Path(p)) for p in cut.stops]
    assert [c["next_step"] for c in cps] == ["a2", "b2", "c1", "c2"]
    assert [c["reason"] for c in cps] == ["preempt", "preempt", "milestone", "preempt"]
    starts = [cut.events(n)[0]["tick"] for n in range(1, 6)]
    assert starts == [START] + [c["tick"] for c in cps]


def test_a_resume_refuses_a_checkpoint_of_another_plan(tmp_path):
    job = Job(tmp_path, "h", mission_spec(mission_file(tmp_path)))
    preempt_at(job, "b1")
    _, ex = job.attempt()
    (job.job_dir / "mission.json").write_text(
        m.Mission(name="other", steps=[craft("z", "M1")]).to_json()
    )
    _, ex2 = job.attempt(ex["checkpoint"])
    assert ex2["outcome"] == "failed" and "refusing to resume a different plan" in ex2["error"]


def test_a_crash_after_a_checkpoint_resumes_from_it_and_forgets_the_rest(tmp_path):
    """Steps journaled after the newest checkpoint (by a run that then died) are
    rolled back with the save: the journal is the checkpoint's again."""
    path = mission_file(tmp_path)
    straight = Job(tmp_path, "s", mission_spec(path))
    straight.attempt()
    job = Job(tmp_path, "c", mission_spec(path))
    job.attempt()  # leaves milestone checkpoints before b1 and c1, and a full journal
    cp = next(c for c in ckpt.scan(job.job_dir) if c["next_step"] == "b1")
    for c in ckpt.scan(job.job_dir):
        if c["path"] != cp["path"]:
            ckpt.delete(Path(c["path"]))
    _, ex = job.attempt(cp["path"])
    assert ex["outcome"] == "done"
    assert verify.compare(straight.job_dir, job.job_dir) == []
    assert job.games[-1].console.tick == straight.games[-1].console.tick


def test_cancel_stops_without_a_checkpoint(tmp_path):
    job = Job(tmp_path, "k", mission_spec(mission_file(tmp_path)), config={})

    def cancel(step):
        job.workers[-1].stop_request = "cancel"

    job.hooks["a2"] = cancel
    _, ex = job.attempt()
    assert ex["outcome"] == "cancelled" and ex["checkpoint"] is None
    assert ckpt.scan(job.job_dir) == []


# -- budgets ---------------------------------------------------------------------


def test_a_tick_budget_ends_the_job_at_a_step_boundary(tmp_path):
    spec = mission_spec(mission_file(tmp_path), budget={"ticks": 60 * 6})
    job = Job(tmp_path, "b", spec)
    _, ex = job.attempt()
    res = ex["result"]
    assert ex["outcome"] == "done" and res["budget_exhausted"] and not res["ok"]
    assert res["steps"] == {"verified": 3}  # 2+3+5 s: the budget ran out inside b1
    assert ckpt.scan(job.job_dir)[-1]["reason"] == "final"


def test_the_tick_budget_spans_preemptions(tmp_path):
    spec = mission_spec(mission_file(tmp_path), budget={"ticks": 60 * 6})
    job = Job(tmp_path, "bp", spec)
    preempt_at(job, "a2")
    _, ex = job.attempt()
    _, ex2 = job.attempt(ex["checkpoint"])
    assert ex2["result"]["budget_exhausted"] and ex2["result"]["steps"] == {"verified": 3}


def test_a_wall_budget_counts_earlier_attempts(tmp_path):
    clock = iter(range(0, 10_000, 5))
    spec = mission_spec(mission_file(tmp_path), budget={"wall": 12})
    job = Job(tmp_path, "w", spec)
    run_dir = job.job_dir / "runs" / "001"
    run_dir.mkdir(parents=True)
    run = {
        "job_id": 1,
        "run_id": 1,
        "kind": "mission",
        "spec": spec,
        "job_dir": str(job.job_dir),
        "run_dir": str(run_dir),
        "resume": None,
        "config": {},
        "headless_root": str(job.root),
    }
    w = W.Worker(
        run, log=lambda *_: None, clock=lambda: next(clock), boot=make_boot(run_dir, {}, [])
    )
    w.main()
    res = json.loads((run_dir / P.EXIT).read_text())["result"]
    assert res["budget_exhausted"] and res["steps"]["verified"] < 6


# -- trace -------------------------------------------------------------------------


def test_a_trace_job_records_every_tick_once_across_preemptions(tmp_path):
    path = mission_file(tmp_path)
    straight = Job(tmp_path, "ts", mission_spec(path, kind="trace"))
    straight.attempt()
    cut = run_with_preemptions(tmp_path, "tc", mission_spec(path, kind="trace"), ["a1", "b2"])
    rows_a = (straight.job_dir / "trace.jsonl").read_text().splitlines()
    rows_b = (cut.job_dir / "trace.jsonl").read_text().splitlines()
    assert rows_a == rows_b
    ticks = [json.loads(r)[0] for r in rows_a]
    assert ticks == list(range(START + 1, START + 1 + len(ticks)))
    assert len(ticks) == 60 * (2 + 3 + 5 + 7 + 11 + 13)


def test_a_crashed_trace_is_cut_back_to_its_checkpoint(tmp_path):
    path = mission_file(tmp_path)
    straight = Job(tmp_path, "ts", mission_spec(path, kind="trace"))
    straight.attempt()
    job = Job(tmp_path, "tk", mission_spec(path, kind="trace"))
    job.attempt()
    cp = next(c for c in ckpt.scan(job.job_dir) if c["next_step"] == "c1")
    assert cp["trace_offset"] < (job.job_dir / "trace.jsonl").stat().st_size
    job.attempt(cp["path"])
    assert (job.job_dir / "trace.jsonl").read_text() == (
        straight.job_dir / "trace.jsonl"
    ).read_text()


# -- rollouts ----------------------------------------------------------------------


def counting_rollout(backend, budget) -> dict:
    budget.state.setdefault("looks", 0)
    while budget.state.get("ticks", 0) < budget.args["ticks"]:
        budget.point()
        backend.console.run_ticks(100)
        budget.state["ticks"] = budget.state.get("ticks", 0) + 100
        budget.state["looks"] += 1
    return {"looks": budget.state["looks"], "tick": backend.console.tick}


def rollout_spec(entry: str = f"{__name__}:counting_rollout", **extra) -> dict:
    return {
        "kind": "rollout",
        "entry": entry,
        "args": {"ticks": 1000},
        "seed": 1,
        "budget": {},
        **extra,
    }


def test_a_rollout_gets_the_backend_and_a_budget_and_keeps_its_state_over_a_preemption(
    tmp_path, monkeypatch
):
    monkeypatch.syspath_prepend(str(Path(__file__).parent))
    job = Job(tmp_path, "r", rollout_spec())
    calls = {"n": 0}
    real_point = W.Budget.point

    def point(self):
        calls["n"] += 1
        if calls["n"] == 4:
            job.workers[-1].stop_request = "preempt"
        real_point(self)

    monkeypatch.setattr(W.Budget, "point", point)
    _, ex = job.attempt()
    assert ex["outcome"] == "preempted"
    state = json.loads((Path(ex["checkpoint"]) / ckpt.BACKEND).read_text())
    assert state["rollout"] == {"looks": 3, "ticks": 300}
    _, ex2 = job.attempt(ex["checkpoint"])
    assert ex2["outcome"] == "done"
    assert ex2["result"]["rollout"] == {"looks": 10, "tick": START + 1000}


def test_a_rollout_stops_at_its_tick_budget(tmp_path):
    job = Job(
        tmp_path,
        "rb",
        rollout_spec("live.orch.rollouts:idle", budget={"ticks": 1500}, args={"chunk": 400}),
    )
    _, ex = job.attempt()
    res = ex["result"]
    assert ex["outcome"] == "done" and res["rollout"]["ticks"] == 1500
    assert res["rollout"]["stepping_s"] >= 0
    assert job.games[-1].console.tick == START + 1500


def test_budget_run_ticks_chunks_and_stops_at_the_budget(tmp_path):
    def stepper(backend, budget):
        return budget.run_ticks(10_000, chunk=250)

    import types

    mod = types.ModuleType("orch_test_stepper")
    mod.stepper = stepper
    sys.modules["orch_test_stepper"] = mod
    job = Job(tmp_path, "rt", rollout_spec("orch_test_stepper:stepper", budget={"ticks": 900}))
    _, ex = job.attempt()
    assert ex["result"]["budget_exhausted"] and job.games[-1].console.tick == START + 900


def test_observe_every_samples_the_world(tmp_path):
    job = Job(
        tmp_path,
        "ob",
        rollout_spec("live.orch.rollouts:observe_every", args={"ticks": 1200, "every": 400}),
    )
    _, ex = job.attempt()
    assert ex["result"]["rollout"] == {"ticks": 1200, "looks": 3}


def test_idle_needs_a_length(tmp_path):
    job = Job(tmp_path, "in", rollout_spec("live.orch.rollouts:idle", args={}))
    _, ex = job.attempt()
    assert ex["outcome"] == "failed" and "needs args.ticks" in ex["error"]


def test_a_new_job_can_start_from_another_jobs_checkpoint(tmp_path):
    first = Job(tmp_path, "m", mission_spec(mission_file(tmp_path)))
    first.attempt()
    final = ckpt.scan(first.job_dir)[-1]["path"]
    bench = Job(
        tmp_path,
        "bench",
        rollout_spec("live.orch.rollouts:idle", args={"ticks": 600}, start_from=final),
    )
    _, ex = bench.attempt()
    assert ex["outcome"] == "done"
    g = bench.games[-1]
    assert g.inv == {"wood": 1, "gear": 6}  # the other job's factory
    assert ex["result"]["game_ticks"] == 600


def test_a_mission_job_started_from_its_own_plans_checkpoint_continues_it(tmp_path):
    path = mission_file(tmp_path)
    first = Job(tmp_path, "m", mission_spec(path))
    first.attempt()
    cp = next(c for c in ckpt.scan(first.job_dir) if c["next_step"] == "c1")
    again = Job(tmp_path, "m2", mission_spec(path, start_from=cp["path"]))
    _, ex = again.attempt()
    assert ex["outcome"] == "done" and ex["result"]["ok"]
    assert again.games[-1].inv == {"wood": 1, "gear": 6}


# -- process plumbing ----------------------------------------------------------------


def test_signals_ask_for_a_checkpoint_stop_or_a_cancel(tmp_path):
    job = Job(tmp_path, "sig", mission_spec(mission_file(tmp_path)))
    run = {
        "run_dir": str(tmp_path),
        "job_dir": str(job.job_dir),
        "spec": job.spec,
        "kind": "mission",
    }
    w = W.Worker(run, log=lambda *_: None)
    old = {s: signal.getsignal(s) for s in (signal.SIGUSR1, signal.SIGTERM, signal.SIGINT)}
    try:
        w.install_signals()
        os.kill(os.getpid(), signal.SIGTERM)
        assert w.stop_request == "preempt"
        os.kill(os.getpid(), signal.SIGINT)
        assert w.stop_request == "cancel"
        os.kill(os.getpid(), signal.SIGUSR1)
        assert w.stop_request == "cancel"  # a cancel is never downgraded
    finally:
        for s, h in old.items():
            signal.signal(s, h)


def test_main_reads_run_json_and_rejects_bad_usage(tmp_path, monkeypatch, capsys):
    assert W.main([]) == 2
    seen = {}

    class Dummy:
        def __init__(self, run):
            seen["run"] = run

        def install_signals(self):
            seen["signals"] = True

        def main(self):
            return 0

    monkeypatch.setattr(W, "Worker", Dummy)
    (tmp_path / P.RUN_JSON).write_text(json.dumps({"x": 1}))
    assert W.main([str(tmp_path)]) == 0
    assert seen == {"run": {"x": 1}, "signals": True}


def test_compile_runs_speedrun_compile_with_the_spec_flags(tmp_path, monkeypatch):
    from live import speedrun

    path = mission_file(tmp_path)
    got = {}

    def fake_main(argv):
        got["argv"] = argv
        out = argv[argv.index("--out") + 1]
        Path(out).write_text(path.read_text())
        return 0

    monkeypatch.setattr(speedrun, "main", fake_main)
    spec = {
        "kind": "mission",
        "compile": {
            "through": "M2",
            "oracle": "/x/map.json",
            "labs": 4,
            "verbose": True,
            "skip": False,
        },
        "seed": 1,
        "budget": {},
    }
    job = Job(tmp_path, "comp", spec)
    _, ex = job.attempt()
    assert ex["outcome"] == "done"
    argv = got["argv"]
    assert argv[:1] == ["compile"] and "--through" in argv and "M2" in argv
    assert "--verbose" in argv and "--skip" not in argv and "--labs" in argv
    manifest = ckpt.scan(job.job_dir)[-1]
    assert manifest["compile"]["through"] == "M2"

    monkeypatch.setattr(speedrun, "main", lambda argv: 1)
    _, ex = Job(tmp_path, "comp2", spec).attempt()
    assert ex["outcome"] == "failed" and "compile failed" in ex["error"]


def test_compile_with_an_automatic_oracle_dumps_the_map_once(tmp_path, monkeypatch):
    from live import headless_server as hs
    from live import oracle, speedrun

    path = mission_file(tmp_path)
    dumps = []
    monkeypatch.setattr(hs, "ensure_base_save", lambda root, seed: tmp_path / "base.zip")
    monkeypatch.setattr(
        oracle, "dump_map", lambda save, work, radius, water_cap: dumps.append(radius) or {"ok": 1}
    )

    def fake_main(argv):
        assert json.loads(Path(argv[argv.index("--oracle") + 1]).read_text()) == {"ok": 1}
        Path(argv[argv.index("--out") + 1]).write_text(path.read_text())
        return 0

    monkeypatch.setattr(speedrun, "main", fake_main)
    spec = {
        "kind": "mission",
        "compile": {"through": "M1", "oracle": "auto"},
        "seed": 7,
        "budget": {},
    }
    Job(tmp_path, "o1", spec).attempt()
    Job(tmp_path, "o2", spec).attempt()
    assert dumps == [W.ORACLE_RADIUS]
    assert (tmp_path / "root" / "base" / "map-7.json").exists()


def test_the_default_boot_and_base_save_use_the_headless_backend(tmp_path, monkeypatch):
    from live import headless_backend as hb
    from live import headless_server as hs

    calls = {}
    monkeypatch.setattr(
        hs,
        "ensure_base_save",
        lambda root, seed: calls.setdefault("base", (root, seed)) and tmp_path / "base.zip",
    )
    monkeypatch.setattr(
        hb.HeadlessBackend,
        "boot",
        classmethod(
            lambda cls, run_dir, save, root, log, state: calls.setdefault(
                "boot", (run_dir, save, root, state)
            )
        ),
    )
    run = {
        "run_dir": str(tmp_path / "r"),
        "job_dir": str(tmp_path / "j"),
        "spec": {"seed": 9},
        "kind": "rollout",
        "headless_root": str(tmp_path),
    }
    w = W.Worker(run, log=lambda *_: None)
    assert REAL_BASE_SAVE(w) == tmp_path / "base.zip" and calls["base"] == (tmp_path, 9)
    w.boot(tmp_path / "s.zip", {"tick": 1})
    assert calls["boot"] == (tmp_path / "r" / "game", tmp_path / "s.zip", tmp_path, {"tick": 1})


def test_progress_events_are_rate_limited_and_carry_a_rate(tmp_path):
    t = iter([0.0, 0.0, 0.5, 2.0, 2.5, 4.0, 10.0, 11.0, 12.0, 13.0, 14.0, 15.0, 16.0] + [20.0] * 50)
    job = Job(tmp_path, "pr", mission_spec(mission_file(tmp_path)))
    run_dir = job.job_dir / "runs" / "001"
    run_dir.mkdir(parents=True)
    run = {
        "job_id": 1,
        "run_id": 1,
        "kind": "mission",
        "spec": job.spec,
        "job_dir": str(job.job_dir),
        "run_dir": str(run_dir),
        "resume": None,
        "config": {"progress_seconds": 1.0},
        "headless_root": str(job.root),
    }
    w = W.Worker(run, log=lambda *_: None, clock=lambda: next(t), boot=make_boot(run_dir, {}, []))
    w.main()
    prog = [e for e in P.EventReader(run_dir / P.EVENTS).read() if e["ev"] == "progress"]
    assert 2 <= len(prog) < 8
    assert any(p["ticks_per_s"] > 0 for p in prog)


def test_journal_outcome_keeps_the_last_entry_and_skips_torn_lines(tmp_path):
    j = tmp_path / "j.jsonl"
    assert W.journal_outcome(j) == {}
    j.write_text('{"step": "a", "status": "failed"}\n{"step": "a", "status": "verified"}\n{"st')
    assert W.journal_outcome(j) == {"a": {"step": "a", "status": "verified"}}


def test_budget_ticks_left_is_none_without_a_tick_budget_and_a_zero_chunk_stops(tmp_path):
    def stepper(backend, budget):
        assert budget.ticks_left is None
        budget._worker.spec["budget"] = {"ticks": 1}
        backend.console.run_ticks(1)
        return budget.run_ticks(10)

    import types

    mod = types.ModuleType("orch_test_zero")
    mod.stepper = stepper
    sys.modules["orch_test_zero"] = mod
    job = Job(tmp_path, "z", rollout_spec("orch_test_zero:stepper"))
    _, ex = job.attempt()
    assert ex["outcome"] == "done" and ex["result"]["budget_exhausted"]


def test_idle_stops_when_the_budget_is_spent_between_chunks(tmp_path):
    job = Job(
        tmp_path, "ib", rollout_spec("live.orch.rollouts:idle", args={"ticks": 5000, "chunk": 700})
    )
    job.spec["budget"] = {"ticks": 1000}
    _, ex = job.attempt()
    assert ex["result"]["budget_exhausted"] or ex["result"]["rollout"]["ticks"] == 1000


def test_start_from_passed_as_resume_by_the_daemon_is_still_another_jobs_game(tmp_path):
    """The daemon hands a first run its spec.start_from as `resume`; the manifest's
    job id, not the field it came in, decides whose checkpoint it is."""
    first = Job(tmp_path, "m", mission_spec(mission_file(tmp_path)))
    first.attempt()
    final = ckpt.scan(first.job_dir)[-1]["path"]
    bench = Job(
        tmp_path,
        "bench",
        rollout_spec("live.orch.rollouts:idle", args={"ticks": 600}, start_from=final),
    )
    _, ex = bench.attempt(resume=final)
    assert ex["outcome"] == "done" and ex["result"]["game_ticks"] == 600


def test_a_manifest_without_a_job_dir_is_matched_by_job_id(tmp_path):
    job = Job(tmp_path, "old", mission_spec(mission_file(tmp_path)))
    preempt_at(job, "a1")
    _, ex = job.attempt()
    mpath = Path(ex["checkpoint"]) / ckpt.MANIFEST
    manifest = json.loads(mpath.read_text())
    del manifest["job_dir"]
    mpath.write_text(json.dumps(manifest))
    _, ex2 = job.attempt(ex["checkpoint"])
    assert ex2["outcome"] == "done" and ex2["result"]["ok"]


# -- review findings ------------------------------------------------------------------


def test_a_second_worker_on_a_job_backs_off_and_the_first_records_its_pid(tmp_path):
    job = Job(tmp_path, "lock", mission_spec(mission_file(tmp_path)))
    seen = {}

    def second_worker(step):
        run_dir = job.job_dir / "runs" / "999"
        run_dir.mkdir(parents=True)
        run = {
            "job_id": job.job_id,
            "run_id": 999,
            "kind": "mission",
            "spec": job.spec,
            "job_dir": str(job.job_dir),
            "run_dir": str(run_dir),
            "resume": None,
            "config": {},
            "headless_root": str(job.root),
        }
        rival = W.Worker(run, log=lambda *_: None, boot=make_boot(run_dir, {}, []))
        seen["code"] = rival.main()
        seen["exit"] = json.loads((run_dir / P.EXIT).read_text())
        del job.hooks["a2"]

    job.hooks["a2"] = second_worker
    _, ex = job.attempt()
    assert ex["outcome"] == "done"  # the first worker was not disturbed
    assert seen["code"] == 0 and seen["exit"]["outcome"] == "preempted"
    assert seen["exit"]["error"] == "another worker holds this job"
    assert (job.job_dir / "runs" / "001" / "worker.pid").read_text() == str(os.getpid())
    # the lock is free again once the worker is done
    _, again = job.attempt()
    assert again["outcome"] == "done"


def test_a_rollout_with_only_a_tick_budget_does_all_of_it_across_a_preemption(
    tmp_path, monkeypatch
):
    job = Job(
        tmp_path,
        "rb2",
        rollout_spec("live.orch.rollouts:idle", budget={"ticks": 3000}, args={"chunk": 500}),
    )
    calls = {"n": 0}
    real_point = W.Budget.point

    def point(self):
        calls["n"] += 1
        if calls["n"] == 3:
            job.workers[-1].stop_request = "preempt"
        real_point(self)

    monkeypatch.setattr(W.Budget, "point", point)
    _, ex = job.attempt()
    assert ex["outcome"] == "preempted"
    _, ex2 = job.attempt(ex["checkpoint"])
    assert ex2["result"]["rollout"]["ticks"] == 3000
    assert job.games[-1].console.tick == START + 3000


def test_a_resume_from_the_jobs_own_final_checkpoint_plays_nothing(tmp_path):
    """A worker killed after its final checkpoint but before exit.json: the next
    attempt resumes from the final checkpoint and must just report the result."""
    job = Job(tmp_path, "fin", mission_spec(mission_file(tmp_path)))
    _, ex = job.attempt()
    final = ex["checkpoint"]
    assert ckpt.load(Path(final))["result"]["steps"] == {"verified": 6}
    _, ex2 = job.attempt(final)
    assert ex2["outcome"] == "done" and ex2["result"] == ex["result"]
    assert job.games[-1].console.tick == ex["result"]["tick"]  # not one more tick played
    assert [c["reason"] for c in ckpt.scan(job.job_dir)].count("final") == 1
