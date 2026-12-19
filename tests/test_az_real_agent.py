"""az/real/agent.py: search in the corrected surrogate, plus an episode on the stand-in game."""

from __future__ import annotations

import numpy as np
import pytest

from az import macro, sites
from az import world as world_mod
from az.real import agent, episode
from az.real.surrogate import Residual
from live import azinfer
from tests.test_az_real_env import FakeRig, make_env


@pytest.fixture(autouse=True)
def _cwd_is_tmp(tmp_path, monkeypatch):
    """Paths must lie in the cwd, the checkout or the scratch tree (safepath); CI's tmp dir is
    none of them. The cwd is tmp_path's parent: a root may not equal the cwd itself."""
    monkeypatch.chdir(tmp_path.parent)


@pytest.fixture(scope="module")
def plan():
    return sites.plan_sites(world_mod.real_map(True))


def random_net(seed=0):
    cfg = azinfer.NetConfig(n_in=macro.N_FEATURES, n_actions=macro.N_ACTIONS, width=32, n_blocks=1)
    rng = np.random.default_rng(seed)
    w = {n: rng.normal(0, 0.1, s).astype(np.float32) for n, s in azinfer.weight_shapes(cfg).items()}
    return azinfer.Net(cfg, w)


def test_settings_build_the_mcts_config():
    cfg = agent.SearchSettings(sims=7, c_puct=2.0, temp_moves=3).mcts()
    assert (cfg.n_sims, cfg.c_puct, cfg.temp_moves, cfg.temp_low) == (7, 2.0, 3, 0.0)


def test_search_agent_plays_legal_moves_and_records_samples(tmp_path, plan):
    env = make_env(tmp_path, plan)
    ag = agent.SearchAgent(
        plan, random_net().evaluator, Residual(), agent.SearchSettings(sims=8), seed=1
    )
    out = env.reset()
    for _ in range(6):
        a = ag.act(out, env)
        assert out.mask[a]
        out = env.step(a)
        if out.done:
            break
    assert len(ag.samples) == 6
    s = ag.samples[0]
    assert s.features.shape == (macro.N_FEATURES,) and s.pi.sum() == pytest.approx(1.0, abs=1e-5)
    env.close()


def test_search_agent_stops_when_nothing_is_legal(plan):
    ag = agent.SearchAgent(plan, random_net().evaluator)
    out = type("O", (), {"mask": np.zeros(macro.N_ACTIONS, dtype=bool)})()
    assert ag.act(out, None) is None


def test_search_agent_falls_back_when_the_real_mask_refuses_the_search_choice(plan):
    ag = agent.SearchAgent(plan, random_net().evaluator, settings=agent.SearchSettings(sims=8))
    env = type("E", (), {"macro": macro.initial_state()})()
    feats = macro.features(env.macro, np.zeros(macro.N_ACTIONS, dtype=bool))
    only = macro.action_id("wait", "", 5)
    mask = np.zeros(macro.N_ACTIONS, dtype=bool)
    mask[only] = True  # the search will prefer some other (mine) action: the env refuses it
    out = type("O", (), {"mask": mask, "features": feats})()
    assert ag.act(out, env) == only and ag.refused_choices == 1


def test_real_returns_are_minus_the_remaining_real_time():
    trace = [{"dt_real": 36.0}, {"dt_real": 72.0}]
    got = agent.real_returns(trace, True)
    assert got[1] == pytest.approx(-72 / macro.T_SCALE)
    assert got[0] == pytest.approx(-108 / macro.T_SCALE)
    cut = agent.real_returns(trace, False)
    assert cut[1] == -1.0 and cut[0] == -1.0  # penalty clips to the floor
    assert len(agent.real_returns([], True)) == 0


def test_samples_arrays_trims_to_the_shorter_side():
    s = agent.Sample(
        np.ones(macro.N_FEATURES, dtype=np.float32), np.ones(macro.N_ACTIONS) / 108, 3, 0.0
    )
    f, p, v = agent.samples_arrays([s, s, s], np.array([-0.1, -0.2]))
    assert f.shape == (2, macro.N_FEATURES) and p.shape == (2, macro.N_ACTIONS) and len(v) == 2


def test_a_full_search_episode_on_the_stand_in_writes_a_shard(tmp_path, plan):
    env = make_env(tmp_path, plan)
    ag = agent.SearchAgent(
        plan, random_net(3).evaluator, Residual(), agent.SearchSettings(sims=8), seed=2
    )
    res = episode.run_episode(env, ag, log=lambda m: None, shard_dir=tmp_path / "shards")
    assert res["moves"] == len(ag.samples) == len(res["trace"])
    assert res["shard"] and res["shard"].endswith(".npz")
    with np.load(res["shard"]) as z:
        assert z["feats"].shape[0] == res["moves"] and z["value"].max() <= 0.0
    assert FakeRig  # the stand-in rig from test_az_real_env


def save_net(path, seed=0):
    net = random_net(seed)
    arrays = {n: np.asarray(a) for n, a in net._w.items()}
    np.savez(path, config=np.array(net.cfg.to_json()), **arrays)


def test_cli_plays_the_reference_plan_and_writes_the_result(tmp_path):
    work = tmp_path / "w"
    rc = episode.main(
        ["--workdir", str(work), "--root", str(tmp_path), "--port", "1", "--oracle-port", "2"]
        + ["--reference"],
        rig_factory=FakeRig,
    )
    assert rc == 0
    import json

    res = json.loads((work / "result.json").read_text())
    assert res["ok"] and res["goal_time_s"] == pytest.approx(1394.2, abs=2.0)
    assert (work / "episode.log").exists()


def test_cli_search_agent_with_net_residual_and_shard(tmp_path):
    import json

    save_net(tmp_path / "net.npz")
    Residual().save(tmp_path / "res.json")
    work = tmp_path / "w2"
    rc = episode.main(
        ["--workdir", str(work), "--root", str(tmp_path), "--port", "1", "--oracle-port", "2"]
        + ["--net", str(tmp_path / "net.npz"), "--residual", str(tmp_path / "res.json")]
        + ["--sims", "4", "--noise", "--shard-dir", str(tmp_path / "sh"), "--name", "e1"],
        rig_factory=FakeRig,
    )
    res = json.loads((work / "result.json").read_text())
    assert rc in (0, 1) and res["shard"].endswith("e1.npz")


def test_cli_plan_file_and_argument_errors(tmp_path):
    import json

    (tmp_path / "plan.json").write_text(json.dumps({"actions": [0]}))
    base = ["--workdir", str(tmp_path / "w3"), "--root", str(tmp_path), "--port", "1"]
    base += ["--oracle-port", "2"]
    rc = episode.main([*base, "--plan-file", str(tmp_path / "plan.json")], rig_factory=FakeRig)
    assert rc == 1  # one action never reaches the goal
    with pytest.raises(SystemExit):
        episode.main(base)


def test_cli_records_a_crash_and_an_interrupt(tmp_path):
    class Boom(FakeRig):
        def start(self):
            raise RuntimeError("no server")

    class Stop(FakeRig):
        def start(self):
            raise KeyboardInterrupt

    base = ["--root", str(tmp_path), "--port", "1", "--oracle-port", "2", "--reference"]
    assert episode.main(["--workdir", str(tmp_path / "a"), *base], rig_factory=Boom) == 1
    assert "no server" in (tmp_path / "a" / "error.json").read_text()
    assert episode.main(["--workdir", str(tmp_path / "b"), *base], rig_factory=Stop) == 130


def test_plan_agent_samples_stay_aligned_with_executed_moves(tmp_path, plan):
    env = make_env(tmp_path, plan)
    from az import guide

    ag = episode.PlanAgent(guide.reference_actions())
    res = episode.run_episode(env, ag, log=lambda m: None, shard_dir=tmp_path / "sh", name="ref")
    assert len(ag.samples) == res["moves"]
    with np.load(res["shard"]) as z:
        assert len(z["feats"]) == res["moves"]
        assert z["pi"][0].argmax() == guide.reference_actions()[0]


def test_transport_failures_are_told_apart_from_plan_failures():
    assert episode.is_infra_failure(
        "m0-0003-walk walk(): failed (RuntimeError: the walk's ticks never arrived)"
    )
    assert episode.is_infra_failure("JoinError: could not join again: connection denied, status 14")
    assert episode.is_infra_failure("error: unpack requires a buffer of 8 bytes")
    assert not episode.is_infra_failure("m0-0010-insert insert(): failed (item missing)")
    assert not episode.is_infra_failure(None)


def test_cli_plays_an_episode_again_after_a_transport_failure(tmp_path):
    import json

    calls = []

    class Flaky(FakeRig):
        def start(self):
            calls.append(1)
            super().start()
            if len(calls) == 1:  # the first server's walk fails on the link
                real = self.sim.do_walk

                def broken(step):
                    raise RuntimeError("the walk's ticks never arrived")

                self.sim.do_walk = broken
                self._real = real
            return self

    work = tmp_path / "w"
    rc = episode.main(
        ["--workdir", str(work), "--root", str(tmp_path), "--port", "1", "--oracle-port", "2"]
        + ["--reference"],
        rig_factory=Flaky,
    )
    res = json.loads((work / "result.json").read_text())
    assert rc == 0 and res["ok"] and res["attempts"] == 2
    assert "ticks never arrived" in res["infra_failures"][0]


def test_guide_bonus_pulls_the_search_toward_the_reference_plan(tmp_path, plan):
    from az import guide

    first = guide.reference_actions()[0]
    env = make_env(tmp_path, plan)
    out = env.reset()
    shares = []
    for bonus in (0.0, 0.9):
        settings = agent.SearchSettings(sims=48, noise=False, guide_bonus=bonus)
        ag = agent.SearchAgent(plan, random_net(4).evaluator, Residual(), settings, seed=0)
        ag.act(out, env)
        shares.append(float(ag.samples[0].pi[first]))
        assert (ag.guide is not None) == (bonus > 0)
    assert shares[1] > shares[0]
    env.close()


def test_cli_passes_the_exploration_settings(tmp_path):
    import json

    save_net(tmp_path / "net.npz")
    work = tmp_path / "wg"
    rc = episode.main(
        ["--workdir", str(work), "--root", str(tmp_path), "--port", "1", "--oracle-port", "2"]
        + ["--net", str(tmp_path / "net.npz"), "--sims", "4", "--noise", "--guide-bonus", "0.5"]
        + ["--temp-moves", "3", "--temp-high", "0.5", "--dirichlet-frac", "0.1"]
        + ["--max-game-s", "200"],
        rig_factory=FakeRig,
    )
    res = json.loads((work / "result.json").read_text())
    assert rc == 1 and not res["ok"]  # cut off at 200 game seconds, no failure
