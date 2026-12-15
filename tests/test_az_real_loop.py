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
