"""az/real/loop.py with a stand-in `play` (episodes run in-process on the SimWorld stand-in).

The stand-in only exercises the loop's bookkeeping: staging, restart from the ledger,
promotion, the curve. Its numbers are never reported.
"""

from __future__ import annotations

import csv
import json
from pathlib import Path

import pytest

from az import sites
from az import world as world_mod
from az.real import episode, jobs
from az.real.agent import SearchAgent, SearchSettings
from az.real.surrogate import Residual
from live.azinfer import Net
from tests.test_az_real_env import make_env

# numpy is already loaded by the imports above: torch finds libstdc++ through it
pytest.importorskip("torch")
loop = pytest.importorskip("az.real.loop")

PLAN = None


def plan():
    global PLAN
    if PLAN is None:
        PLAN = sites.plan_sites(world_mod.real_map(True))
    return PLAN


def stand_in_play(lp):
    def play(specs):
        for spec in specs:
            if spec.id in lp.ledger.done_ids():
                continue
            env = make_env(Path(lp.root) / "episodes" / spec.id, plan())
            if spec.agent == "reference":
                agent = episode.PlanAgent(episode.guide.reference_actions())
            elif spec.agent == "plan":
                agent = episode.PlanAgent(json.loads(Path(spec.plan_file).read_text())["actions"])
            else:
                res = Residual.load(spec.residual) if spec.residual else Residual()
                agent = SearchAgent(
                    plan(),
                    Net.from_npz(spec.net).evaluator,
                    res,
                    SearchSettings(sims=spec.sims, noise=spec.noise),
                    seed=spec.seed,
                )
            result = episode.run_episode(
                env, agent, log=lambda m: None, shard_dir=Path(lp.root) / "replay", name=spec.id
            )
            lp.ledger.append(
                {
                    "id": spec.id,
                    "status": "ok" if result["ok"] else "failed",
                    "result": result,
                    "meta": spec.meta(),
                }
            )

    return play


@pytest.fixture(autouse=True)
def _cwd_is_tmp(tmp_path, monkeypatch):
    """Run roots must lie in the cwd, the checkout or the scratch tree (safepath)."""
    monkeypatch.chdir(tmp_path)


def tiny_cfg(tmp_path, **kw):
    base = dict(
        root=str(tmp_path / "run"),
        lan_root=str(tmp_path / "lan"),
        iterations=1,
        ref_episodes=1,
        collect=2,
        eval_pairs=2,
        sims=4,
        steps=15,
        bc_episodes=3,
        bc_steps=15,
        width=32,
        blocks=1,
        device="cpu",
    )
    base.update(kw)
    return loop.LoopConfig(**base)


def test_game_speed_property():
    assert loop.LoopConfig().game_speed is None
    assert loop.LoopConfig(speed=8.0).game_speed == 8.0


def test_bootstrap_iteration_and_restart(tmp_path):
    lp = loop.Loop(tiny_cfg(tmp_path), log=lambda m: None)
    lp.play = stand_in_play(lp)
    lp.run()
    root = Path(lp.root)
    state = json.loads((root / "state.json").read_text())
    assert state["iteration"] == 1 and Path(state["incumbent"]).exists()
    assert Path(state["residual"]).exists()
    rows = list(csv.DictReader((root / "curve.csv").open()))
    assert len(rows) == 1 and int(rows[0]["n_pairs"]) == 2
    assert float(rows[0]["real_episodes"]) == len(lp._finals())
    ids = set(lp._finals())
    assert {"boot-ref00", "it001-col00", "it001-eval00-cand", "it001-eval01-inc"} <= ids
    metas = {r["id"]: r["meta"] for r in lp.ledger.records() if "meta" in r}
    assert (
        metas["it001-eval00-cand"]["role"] == "cand" and metas["boot-ref00"]["stage"] == "bootstrap"
    )
    # a second run changes nothing: the iteration is done, the ledger has every episode
    n = len(lp.ledger.records())
    lp2 = loop.Loop(tiny_cfg(tmp_path), log=lambda m: None)
    lp2.play = stand_in_play(lp2)
    lp2.run()
    assert len(lp2.ledger.records()) == n


def test_stop_file_and_time_limit_end_the_loop_before_an_iteration(tmp_path):
    lp = loop.Loop(tiny_cfg(tmp_path, iterations=3), log=lambda m: None)
    lp.play = stand_in_play(lp)
    lp.bootstrap()
    (Path(lp.root) / "STOP").write_text("")
    lp.run()
    assert lp.state["iteration"] == 0
    (Path(lp.root) / "STOP").unlink()
    ticks = iter([0.0, 7300.0, 7300.0, 7300.0])
    lp2 = loop.Loop(tiny_cfg(tmp_path, iterations=3, stop_after_h=1.0), now=lambda: next(ticks))
    lp2.play = stand_in_play(lp2)
    lp2.run()
    assert lp2.state["iteration"] == 0


def test_pool_play_builds_pool_jobs(tmp_path, monkeypatch):
    lp = loop.Loop(tiny_cfg(tmp_path), log=lambda m: None)
    seen = {}

    class FakePool:
        def __init__(self, job_list, ledger, cfg, stop, log=print):
            seen.update(jobs=job_list, workers=cfg.max_workers, stop=stop)

        def run(self):
            seen["ran"] = True

    monkeypatch.setattr(loop.pool, "Pool", FakePool)
    lp._pool_play([jobs.Spec("x", "reference")])
    assert seen["ran"] and seen["workers"] == 4 and seen["jobs"][0].id == "x"
    assert seen["stop"] == Path(lp.root) / "STOP"


def test_pool_play_sends_every_episode_to_the_loops_backend(tmp_path, monkeypatch):
    lp = loop.Loop(tiny_cfg(tmp_path, backend="headless"), log=lambda m: None)
    seen = {}

    class FakePool:
        def __init__(self, job_list, ledger, cfg, stop, log=print):
            seen.update(jobs=job_list)

        def run(self):
            pass

    monkeypatch.setattr(loop.pool, "Pool", FakePool)
    lp._pool_play([jobs.Spec("x", "reference"), jobs.Spec("y", "reference", backend="gui")])
    for job in seen["jobs"]:
        assert job.argv[job.argv.index("--backend") + 1] == "headless"
        assert job.meta["backend"] == "headless" and job.meta["pristine"] is False


def test_main_requires_roots(tmp_path):
    with pytest.raises(SystemExit):
        loop.main([])


def test_an_incomplete_evaluation_ends_the_loop_and_a_restart_finishes_it(tmp_path):
    lp = loop.Loop(tiny_cfg(tmp_path), log=lambda m: None)
    play = stand_in_play(lp)
    lp.play = play
    lp.bootstrap()

    def cut_short(specs):  # the stop file arrived: the last evaluation episode never ran
        play([s for s in specs if not s.id.endswith("eval01-inc")])

    lp.play = cut_short
    lp.run()
    assert lp.state["iteration"] == 0 and "it001-eval01-inc" not in lp._finals()
    cand = Path(lp.root) / "ckpt" / "it001-cand.npz"
    stamp = cand.stat().st_mtime_ns
    lp2 = loop.Loop(tiny_cfg(tmp_path), log=lambda m: None)
    lp2.play = stand_in_play(lp2)
    lp2.run()
    assert lp2.state["iteration"] == 1 and cand.stat().st_mtime_ns == stamp  # not retrained


def test_pristine_confirmation_pairs_the_incumbent_with_the_reference(tmp_path):
    lp = loop.Loop(tiny_cfg(tmp_path, iterations=0, confirm_pairs=2, speed=4.0), log=lambda m: None)
    lp.play = stand_in_play(lp)
    lp.run()
    got = json.loads((Path(lp.root) / "confirm.json").read_text())
    assert got["pristine"] is True and len(got["incumbent_s"]) == 2 == len(got["reference_s"])
    metas = {r["id"]: r["meta"] for r in lp.ledger.records() if "meta" in r}
    assert metas["confirm00-inc"]["pristine"] is True and metas["confirm00-ref"]["role"] == "ref"
    assert metas["boot-ref00"]["pristine"] is False  # the loop itself ran at speed 4
    assert loop.Loop(tiny_cfg(tmp_path / "other"), log=lambda m: None).confirm() is None


def test_external_episodes_seed_the_ledger_and_only_pristine_traces_fit_the_surrogate(tmp_path):
    lp = loop.Loop(tiny_cfg(tmp_path, speed=4.0), log=lambda m: None)
    ext = tmp_path / "ext"
    env = make_env(ext / "ref1", plan())
    ref = episode.PlanAgent(episode.guide.reference_actions())
    res = episode.run_episode(env, ref, log=lambda m: None, shard_dir=ext / "shards", name="ref1")
    res["pristine"] = True
    (ext / "ref1" / "result.json").write_text(json.dumps(res))
    fast = dict(res, pristine=False)
    (ext / "ref2").mkdir()
    (ext / "ref2" / "result.json").write_text(json.dumps(fast))
    dirs = [ext / "ref1", ext / "ref2", ext / "missing"]
    assert lp.seed_external(dirs, ext / "shards") == 2
    assert lp.seed_external(dirs, ext / "shards") == 0  # idempotent
    assert (Path(lp.root) / "replay" / "ext-ref1.npz").exists()
    finals = lp._finals()
    assert finals["ext-ref1"]["meta"]["pristine"] is True
    assert finals["ext-ref2"]["meta"]["pristine"] is False
    assert len(lp._traces()) == len(res["trace"])  # the fast one is left out
    lp.cfg.fit_fast = True
    assert len(lp._traces()) == 2 * len(res["trace"])


def test_collection_runs_fast_with_a_time_scale_and_evaluation_runs_pristine(tmp_path):
    lp = loop.Loop(tiny_cfg(tmp_path, speed=4.0, time_scale=0.85), log=lambda m: None)
    col = lp._spec("c", "search", net="n.npz")
    ev = lp._spec("e", "search", evaluation=True, net="n.npz")
    assert (col.speed, col.time_scale) == (4.0, 0.85)
    assert (ev.speed, ev.time_scale) == (None, 1.0)
    pristine = loop.Loop(tiny_cfg(tmp_path / "p", time_scale=0.85), log=lambda m: None)
    assert pristine._spec("c", "search", net="n").time_scale == 1.0  # nothing to calibrate
    assert loop.LoopConfig(eval_speed=2.0).eval_game_speed == 2.0


def test_main_adopts_external_episodes(tmp_path, monkeypatch):
    seen = {}

    class FakeLoop:
        def __init__(self, cfg):
            seen["cfg"] = cfg

        def seed_external(self, dirs, shards):
            seen["dirs"], seen["shards"] = dirs, shards

        def run(self):
            seen["ran"] = True

    monkeypatch.setattr(loop, "Loop", FakeLoop)
    d = tmp_path / "e1"
    d.mkdir()
    rc = loop.main(
        ["--root", str(tmp_path / "r"), "--lan-root", str(tmp_path / "lan")]
        + ["--seed-external", str(d), "--seed-shards", str(tmp_path / "shards")]
    )
    assert rc == 0 and seen["ran"] and seen["dirs"][0].name == "e1"
    assert seen["cfg"].eval_speed == 0.0


def test_a_stop_during_collection_trains_nothing(tmp_path):
    lp = loop.Loop(tiny_cfg(tmp_path), log=lambda m: None)
    play = stand_in_play(lp)
    lp.play = play
    lp.bootstrap()

    def stop_while_collecting(specs):  # the pool was told to stop: nothing finished
        (Path(lp.root) / "STOP").write_text("")

    lp.play = stop_while_collecting
    assert lp.iterate(1) == {}
    assert not (Path(lp.root) / "ckpt" / "it001-cand.npz").exists()
    assert lp.state["iteration"] == 0


def proposals():
    ref = episode.guide.reference_actions()
    wait = loop.planner.macro.action_id("wait", "", 240)
    return [(1300.0, ref), (1310.0, [*ref[:-4], wait, wait, wait, wait])]


def plan_cfg(tmp_path, **kw):
    base = dict(
        iterations=0,
        plan_rounds=1,
        plan_k=2,
        plan_min_gain_s=-1e9,  # accept any proposal: the stand-in's own numbers mean nothing
        plan_pairs=2,
        plan_episodes=1,
        plan_workers=1,
        min_gain_s=-1e9,
    )
    base.update(kw)
    return tiny_cfg(tmp_path, **base)


def test_a_plan_round_searches_in_the_surrogate_and_verifies_for_real(tmp_path, monkeypatch):
    monkeypatch.setattr(loop.planner, "search_plans", lambda r, n, c: proposals())
    lp = loop.Loop(plan_cfg(tmp_path), log=lambda m: None)
    lp.play = stand_in_play(lp)
    lp.run()
    rec = json.loads((Path(lp.root) / "plans.jsonl").read_text().splitlines()[0])
    assert rec["round"] == 1 and len(rec["candidates"]) == 2, rec
    ids = {c["id"] for c in rec["candidates"]}
    assert ids <= set(lp._finals()) and "plan001-ref" in lp._finals()
    assert rec["best"]["real_s"] == min(c["real_s"] for c in rec["candidates"])
    assert rec["confirmed"] is not None and rec["confirmed"]["n"] == 2
    assert len(lp.state["tried"]) == 2
    n = len(lp.ledger.records())
    lp2 = loop.Loop(plan_cfg(tmp_path), log=lambda m: None)
    lp2.play = stand_in_play(lp2)
    lp2.run()  # restart: the round is recorded, nothing is played again
    assert len(lp2.ledger.records()) == n


def test_a_plan_round_with_nothing_new_is_recorded(tmp_path, monkeypatch):
    monkeypatch.setattr(loop.planner, "search_plans", lambda r, n, c: proposals())
    lp = loop.Loop(plan_cfg(tmp_path, plan_min_gain_s=1e9), log=lambda m: None)
    lp.play = stand_in_play(lp)
    lp.run()
    rec = json.loads((Path(lp.root) / "plans.jsonl").read_text().splitlines()[0])
    assert rec["note"] == "no new plan" and rec["candidates"] == []


def test_a_stop_during_plan_screening_records_nothing(tmp_path, monkeypatch):
    monkeypatch.setattr(loop.planner, "search_plans", lambda r, n, c: proposals())
    lp = loop.Loop(plan_cfg(tmp_path), log=lambda m: None)
    play = stand_in_play(lp)
    lp.play = play
    lp.bootstrap()

    def stop(specs):
        (Path(lp.root) / "STOP").write_text("")

    lp.play = stop
    assert lp.plan_round(1) == {}
    (Path(lp.root) / "STOP").unlink()
    lp.play = lambda specs: play([s for s in specs if not s.id.endswith("c01")])  # one missing
    assert lp.plan_round(1) == {}
    assert not (Path(lp.root) / "plans.jsonl").exists()


def test_a_restarted_round_plays_the_picks_it_saved_and_does_not_search_again(
    tmp_path, monkeypatch
):
    monkeypatch.setattr(loop.planner, "search_plans", lambda r, n, c: proposals())
    lp = loop.Loop(plan_cfg(tmp_path), log=lambda m: None)
    lp.play = stand_in_play(lp)
    lp.bootstrap()
    saved = json.loads(lp.plan_round(1) and (Path(lp.root) / "plans" / "round001.json").read_text())
    assert len(saved["picks"]) == 2

    def boom(*a):
        raise AssertionError("searched again")

    monkeypatch.setattr(loop.planner, "search_plans", boom)
    (Path(lp.root) / "plans.jsonl").unlink()  # the round's record was lost, its picks were not
    again = lp.plan_round(1)
    assert [c["plan"] for c in again["candidates"]] == [
        loop.planner.plan_hash(acts) for _t, acts in saved["picks"]
    ]


def test_a_stop_during_confirmation_leaves_the_round_unrecorded(tmp_path, monkeypatch):
    monkeypatch.setattr(loop.planner, "search_plans", lambda r, n, c: proposals())
    lp = loop.Loop(plan_cfg(tmp_path), log=lambda m: None)
    play = stand_in_play(lp)
    lp.play = play
    lp.bootstrap()

    def stop_at_confirmation(specs):
        if any("conf" in s.id for s in specs):
            (Path(lp.root) / "STOP").write_text("")
            return
        play(specs)

    lp.play = stop_at_confirmation
    assert lp.plan_round(1) == {}
    assert not (Path(lp.root) / "plans.jsonl").exists()


def test_the_control_of_a_round_is_the_best_confirmed_plan_so_far(tmp_path):
    lp = loop.Loop(plan_cfg(tmp_path), log=lambda m: None)
    actions, name = lp.base_plan()
    assert name == "reference" and actions == episode.guide.reference_actions()
    spec = lp._base_spec("c0", (("role", "ref"),))
    assert spec.agent == "reference" and spec.plan_file is None
    lp.state["best_plan"] = {"actions": [3, 4, 5], "hash": "abc", "round": 1}
    actions, name = lp.base_plan()
    assert actions == [3, 4, 5] and name == "plan abc"
    spec = lp._base_spec("c1", (("role", "ref"),))
    assert spec.agent == "plan" and json.loads(Path(spec.plan_file).read_text())["actions"] == [
        3,
        4,
        5,
    ]
