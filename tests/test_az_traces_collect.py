"""az/traces/collect.py end to end against the stand-in game of tests/test_az_real_env.py."""

from __future__ import annotations

import json

import pytest

from az import world as world_mod
from az.traces import collect, hook, record
from az.traces import format as fmt
from tests.test_az_real_env import FakeRig  # the SimWorld stand-in for the real rig


def sim_readers(backend) -> record.Readers:
    """Readers over the stand-in's SimWorld (what readers_for gives for a live backend)."""
    return record.Readers(
        tick=lambda: int(backend.time * 60),
        position=lambda: (backend.x, backend.y),
        inventory=lambda: {k: v for k, v in backend.inventory.items() if v},
        entities=lambda x, y, r: [],
    )


def args_for(tmp_path, kind, **over):
    ns = collect.argparse.Namespace(
        kind=kind,
        seed=424242,
        root=tmp_path / "lan",
        workdir=tmp_path / "job",
        trace_dir=tmp_path / "trace",
        trace_id="t-test",
        port=1,
        oracle_port=2,
        through="M3",
        perturb_seed=3,
        role="feasibility",
        epoch=None,
        max_game_s=3600.0,
        checkpoints=None,
        code_note="test",
    )
    for k, v in over.items():
        setattr(ns, k, v)
    return ns


@pytest.fixture
def fake_game(monkeypatch, tmp_path):
    from az.real import rig
    from live import lan
    from live.simworld import SimMap

    monkeypatch.setattr(lan, "oracle_map", lambda root, seed, say: {})
    monkeypatch.setattr(
        SimMap, "from_oracle", classmethod(lambda cls, db: world_mod.real_map(True))
    )
    monkeypatch.setattr(rig, "GameRig", FakeRig)
    monkeypatch.setattr(collect, "readers_for", sim_readers)
    monkeypatch.setattr(collect, "SCRATCH_ROOT", str(tmp_path))
    return tmp_path


@pytest.mark.parametrize("kind", ["scripted", "perturbed"])
def test_macro_plans_are_recorded_with_their_macro_vectors(fake_game, kind):
    tmp = fake_game
    args = args_for(tmp, kind)
    result = collect.run_macro(args, lambda m: None)
    assert result["recorded"]
    assert result["recorder_failed"] is None
    assert result["ok"] or kind == "perturbed"  # an edited plan may fail: that is data
    t = fmt.Trace.open(tmp / "trace")
    assert t.plan_kind == kind
    assert t.seed == 424242
    assert t.header["role"] == "feasibility"
    assert t.macro is not None
    assert t.macro["features"].shape[1] == 172
    n_macro = len(t.macro["action"])
    assert n_macro >= 5
    assert t.macro["ok"].sum() >= 1
    assert t.steps
    assert all(s["macro"] is not None for s in t.steps)
    assert {s["macro"]["index"] for s in t.steps} <= set(range(n_macro))
    assert t.header["plan"]["macro_actions"]
    assert (kind == "perturbed") == bool(t.header["plan"]["perturbation"])
    assert t.final["kind"] == kind
    assert "macro_trace" in t.final
    assert t.header["plan"]["through"] == "goal"
    assert bool(t.milestones) == bool(result["ok"])  # the goal tick is the milestone
    assert fmt.validate(tmp / "trace") == []


def test_macro_failure_still_leaves_a_trace(fake_game, monkeypatch):
    from az.real import episode

    def boom(*a, **kw):
        raise RuntimeError("the world ended")

    monkeypatch.setattr(episode, "run_episode", boom)
    result = collect.run_macro(args_for(fake_game, "scripted"), lambda m: None)
    assert result["ok"] is False
    assert "the world ended" in result["failure"]


_REAL_ENGINE = __import__("live.engine", fromlist=["Engine"]).Engine


def test_compiler_run_is_recorded_around_lan_main(fake_game, monkeypatch):
    from live import engine as engine_mod
    from live import lan
    from live.mission import Step, WorldView, has_item

    class Backend:
        t = 0

        def observe(self):
            Backend.t += 30
            return WorldView(tick=Backend.t)

        def do_walk(self, step):
            return "ok"

    seen = {}

    def fake_main(argv, observer=None):
        seen["argv"] = argv
        seen["observer"] = observer
        workdir = fake_game / "job" / "run"
        workdir.mkdir(parents=True, exist_ok=True)
        (workdir / "mission.json").write_text(
            json.dumps({"name": "speedrun-m3", "steps": [{}, {}]})
        )
        observer.on_session_event("ready", {"backend": Backend(), "session": "sess"})
        observer.on_tick(7, 123)
        eng = engine_mod.Engine(Backend(), observer=observer)  # the real, unpatched class
        assert engine_mod.Engine is _REAL_ENGINE
        for i in range(2):
            eng.run_step(
                Step(f"s{i}", "walk", {"x": i}, expect=[has_item("wood", 0)], milestone="M1")
            )
        (workdir / "report.json").write_text(
            json.dumps(
                {
                    "complete": True,
                    "milestone_ticks": {"M1": 200},
                    "milestones_reached": ["M1"],
                    "steps": [1, 2, 3],
                    "workdir": str(workdir),
                    "pristine": True,
                }
            )
        )
        return 0

    monkeypatch.setattr(lan, "main", fake_main)
    monkeypatch.setattr(collect, "readers_for", lambda backend: sim_readers_const())
    result = collect.run_compiler(args_for(fake_game, "compiler", through="M1"), lambda m: None)
    assert result["ok"]
    assert result["goal_time_s"] == pytest.approx(200 / 60)
    assert result["recorded"]
    assert seen["argv"][seen["argv"].index("--through") + 1] == "M1"
    assert "--fresh" in seen["argv"]
    assert seen["argv"][0] == "run"
    t = fmt.Trace.open(fake_game / "trace")
    assert t.header["plan"]["n_steps"] == 2
    assert t.header["plan"]["kind"] == "compiler"
    assert [s["step"] for s in t.steps] == ["s0", "s1"]
    assert t.milestones == {"M1": 200}
    assert t.ticks["crc_tick"].tolist() == [7]  # the CRC arrived before the recorder existed
    assert t.header.get("crc_supported", True)
    assert "steps" not in t.final["report"]
    assert "workdir" not in t.final["report"]
    assert fmt.validate(fake_game / "trace") == []


def sim_readers_const() -> record.Readers:
    class B:
        time = 1.0
        x = y = 0.0
        inventory = {"wood": 1}

    return sim_readers(B())


def test_header_and_helpers(tmp_path, monkeypatch):
    args = args_for(tmp_path, "compiler", role="heldout", epoch=2)
    h = collect.make_header(args, {"id": "p", "kind": "compiler"}, True, None, False)
    assert h["pristine"] is True
    assert h["speed"] == 1.0
    assert h["role"] == "heldout"
    assert h["epoch"] == 2
    assert h["recorder"]["capabilities"]["crc"] is False
    assert h["code"]["base"] == "test"
    assert h["game"]["version"] == "2.0.77"
    info = collect.code_info()
    assert set(info) == {"git_sha", "dirty"}
    assert collect.count_factorio() >= 0
    assert collect.sanitised_report({"steps": [1], "workdir": "/x", "a": 1}) == {"a": 1}
    assert collect.plans_kinds() == fmt.PLAN_KINDS


def test_code_info_without_git(monkeypatch):
    def nope(*a, **kw):
        raise OSError("no git")

    monkeypatch.setattr(collect.subprocess, "run", nope)
    assert collect.code_info() == {"git_sha": None, "dirty": False}


def test_main_writes_result_and_exit_codes(fake_game, monkeypatch):
    base = [
        "--kind",
        "scripted",
        "--seed",
        "1",
        "--root",
        str(fake_game / "lan"),
        "--workdir",
        str(fake_game / "j"),
        "--trace-dir",
        str(fake_game / "t"),
        "--trace-id",
        "x",
        "--port",
        "1",
        "--oracle-port",
        "2",
    ]

    def fake_macro(args, log):
        w = fmt.TraceWriter(
            args.trace_dir,
            collect.make_header(args, {"id": "p", "kind": "scripted"}, True, None, False),
        )
        w.close({"outcome": "complete"})
        return {"ok": True, "recorded": True}

    monkeypatch.setattr(collect, "run_macro", fake_macro)
    assert collect.main(base) == 0
    res = json.loads((fake_game / "j" / "result.json").read_text())
    assert res["ok"]
    assert res["trace_id"] == "x"
    assert res["bytes"] > 0
    assert res["validation"] == []

    monkeypatch.setattr(collect, "run_macro", lambda a, log: {"ok": False, "recorded": False})
    assert collect.main([*base[:-4], "--port", "3", "--oracle-port", "4"]) == 1

    def interrupted(a, log):
        raise KeyboardInterrupt

    monkeypatch.setattr(collect, "run_macro", interrupted)
    assert collect.main(base) == 130

    def crash(a, log):
        raise ValueError("bad")

    monkeypatch.setattr(collect, "run_macro", crash)
    assert collect.main(base) == 1
    assert "ValueError" in (fake_game / "j" / "error.json").read_text()


def _collect_argv(tmp, port: int = 1) -> list[str]:
    return [
        "--kind",
        "scripted",
        "--seed",
        "424242",
        "--root",
        str(tmp / "lan"),
        "--workdir",
        str(tmp / "j"),
        "--trace-dir",
        str(tmp / "t"),
        "--trace-id",
        "x",
        "--port",
        str(port),
        "--oracle-port",
        "2",
    ]


def test_a_job_run_again_after_an_interruption_records_a_fresh_trace(fake_game, monkeypatch):
    """The pool replays a job that was interrupted: the same command, the same directories."""
    tmp = fake_game

    class KilledTap(hook.Tap):
        """The process dies with the episode played and the trace never closed."""

        def finish(self, final):
            if self.sampler is not None:
                self.sampler.stop()
            raise KeyboardInterrupt

    monkeypatch.setattr(collect, "Tap", KilledTap)
    assert collect.main(_collect_argv(tmp)) == 130
    left = fmt.Trace.open(tmp / "t")
    n_first = len(left.steps)
    assert n_first > 0
    assert not left.closed
    (tmp / "j" / "result.json").write_text(json.dumps({"ok": True, "stale": True}))
    (tmp / "j" / "error.json").write_text("{}")

    monkeypatch.setattr(collect, "Tap", hook.Tap)
    assert collect.main(_collect_argv(tmp)) == 0
    t = fmt.Trace.open(tmp / "t")
    assert [s["i"] for s in t.steps] == list(range(len(t.steps)))
    assert len(t.steps) == n_first  # the same plan once, not the old attempt and then this one
    assert [k["k"] for k in t.snapshots] == list(range(len(t.snapshots)))
    assert t.closed
    assert fmt.validate(tmp / "t") == []
    res = json.loads((tmp / "j" / "result.json").read_text())
    assert res["validation"] == []
    assert "stale" not in res
    assert not (tmp / "j" / "error.json").exists()
    assert "removed an earlier attempt's trace" in (tmp / "j" / "collect.log").read_text()


def test_a_second_attempt_that_records_nothing_does_not_pass_off_the_old_trace(
    fake_game, monkeypatch
):
    tmp = fake_game
    assert collect.main(_collect_argv(tmp)) == 0
    assert (tmp / "t" / fmt.HEADER).exists()
    monkeypatch.setattr(collect, "run_macro", lambda a, log: {"ok": False, "recorded": False})
    assert collect.main(_collect_argv(tmp)) == 1
    res = json.loads((tmp / "j" / "result.json").read_text())
    assert res["validation"] == ["no trace"]
    assert res["bytes"] == 0
    assert not (tmp / "t" / fmt.STEPS).exists()


def test_main_dispatches_compiler(fake_game, monkeypatch):
    called = []
    monkeypatch.setattr(
        collect,
        "run_compiler",
        lambda a, log: called.append(a.kind) or {"ok": False, "recorded": False},
    )
    rc = collect.main(
        [
            "--kind",
            "compiler",
            "--seed",
            "1",
            "--root",
            str(fake_game / "lan"),
            "--workdir",
            str(fake_game / "j"),
            "--trace-dir",
            str(fake_game / "t"),
            "--trace-id",
            "x",
            "--port",
            "1",
            "--oracle-port",
            "2",
        ]
    )
    assert called == ["compiler"]
    assert rc == 1
    assert not hook.Tap(lambda b: None).crc_supported
