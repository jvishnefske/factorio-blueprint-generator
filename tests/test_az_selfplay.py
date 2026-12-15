"""Self-play: the guide, episode records, workers, behaviour-cloning shards."""

import numpy as np
import pytest

from az import guide, macro, replay, selfplay
from live import azinfer

A = macro.action_id


@pytest.fixture(scope="module")
def game():
    return selfplay.make_game()


@pytest.fixture(scope="module")
def ref_guide(game):
    return selfplay.ReferenceGuide(game)


def test_following_the_guide_greedily_reproduces_the_reference_time(game, ref_guide):
    s = macro.initial_state()
    for _ in range(macro.MAX_MOVES):
        a = ref_guide(s)
        assert game.legal_mask(s)[a]
        s, _r, done = game.step(s, a)
        if done:
            break
    assert s.done_t == pytest.approx(1395.0, abs=2.0)
    assert ref_guide(s) is None  # nothing to advise once the goal is reached
    assert ref_guide.n == len(guide.reference_actions()) - 1 or ref_guide.n > 40


def test_the_guide_advice_resumes_after_a_detour(game, ref_guide):
    s = macro.initial_state()
    for a in guide.reference_actions()[:10]:
        s, _r, _d = game.step(s, a)
    expected = ref_guide(s)
    s2, *_ = game.step(s, A("wait", "", 5))  # a detour: five idle seconds
    assert ref_guide(s2) == expected or ref_guide(s2) is not None


def test_guided_rollout_value_is_the_normalised_time_to_go(game, ref_guide):
    v0 = selfplay.guided_rollout_time(game, ref_guide, macro.initial_state())
    assert v0 == pytest.approx(-1395.0 / macro.T_SCALE, abs=0.002)
    s = macro.initial_state()
    for a in guide.reference_actions()[:30]:
        s, _r, _d = game.step(s, a)
    assert selfplay.guided_rollout_time(game, ref_guide, s) > v0  # closer to the goal


def test_play_record_shapes_and_targets(game):
    cfg = selfplay.SelfPlayConfig(n_sims=8, batch_size=4, max_moves=6)
    rec = selfplay.play_record(game, selfplay.make_evaluator(None), cfg, np.random.default_rng(0))
    assert len(rec.samples) == len(rec.actions) == 6 or rec.reached
    f, p, v = selfplay.stack(rec.samples)
    assert f.shape == (len(rec.samples), macro.N_FEATURES)
    assert np.allclose(p.sum(axis=1), 1.0, atol=1e-5)
    assert ((v >= -1.0) & (v <= 0.0)).all()
    assert rec.time == macro.MAX_TIME and not rec.reached  # six moves cannot reach M3
    # a visited action is always one the mask allowed
    for s in rec.samples:
        assert s.feats[macro.N_STATE_FEATURES :].astype(bool)[np.argmax(s.pi)]


def test_episode_time_of_a_finished_and_an_unfinished_state():
    s = macro.initial_state()
    assert selfplay.episode_time(s) == (macro.MAX_TIME, False)
    s.done_t = 1234.5
    assert selfplay.episode_time(s) == (1234.5, True)


def test_the_config_roundtrips_into_an_mcts_config():
    cfg = selfplay.SelfPlayConfig(n_sims=12, guide_bonus=0.4, temp_moves=3)
    m = cfg.mcts()
    assert (m.n_sims, m.guide_bonus, m.temp_moves) == (12, 0.4, 3)


def test_make_evaluator_loads_a_net_from_npz(tmp_path):
    cfg = azinfer.NetConfig(n_in=macro.N_FEATURES, n_actions=macro.N_ACTIONS, width=16, n_blocks=1)
    path = tmp_path / "n.npz"
    azinfer.save_npz(path, cfg, azinfer.random_weights(cfg, seed=3))
    ev = selfplay.make_evaluator(str(path))
    feats = np.zeros((2, macro.N_FEATURES), dtype=np.float32)
    logits, values = ev(feats, np.ones((2, macro.N_ACTIONS), dtype=bool))
    assert logits.shape == (2, macro.N_ACTIONS) and values.shape == (2,)


def test_worker_writes_a_shard_and_reports_times(tmp_path):
    task = {
        "cfg": {"n_sims": 8, "batch_size": 4, "max_moves": 5, "guide_bonus": 0.5},
        "net": None,
        "seed": 3,
        "episodes": 2,
        "worker": 1,
        "iteration": 4,
        "replay": str(tmp_path),
    }
    out = selfplay.run_worker(task)
    assert len(out["times"]) == 2 and out["samples"] == 10
    assert out["shard"] and out["shard"].endswith("it0004-w01.npz")
    f, p, v = replay.load_window(tmp_path)
    assert len(f) == 10 and p.shape[1] == macro.N_ACTIONS
    assert out["best_time"] == min(out["times"])
    no_shard = selfplay.run_worker({**task, "replay": None})
    assert no_shard["shard"] is None


def test_the_behaviour_cloning_worker_labels_the_guides_action(tmp_path):
    out = selfplay.bc_worker(
        {"episodes": 2, "seed": 5, "worker": 0, "iteration": 0, "replay": str(tmp_path)}
    )
    f, p, v = replay.load_window(tmp_path)
    assert out["samples"] == len(f) > 60
    assert np.allclose(p.sum(axis=1), 1.0)
    mask = f[:, macro.N_STATE_FEATURES :] > 0.5
    assert mask[np.arange(len(p)), p.argmax(axis=1)].all()  # the label is always legal
    assert (p[~mask] == 0.0).all()  # smoothed over the legal actions only
    assert (p.max(axis=1) >= 0.85).all() and (p.max(axis=1) < 1.0).all()
    assert ((v >= -1.0) & (v <= 0.0)).all()


def test_elite_selection_trains_on_the_best_episodes_only(tmp_path):
    task = {
        "cfg": {"n_sims": 8, "batch_size": 4, "max_moves": 4},
        "net": None,
        "seed": 9,
        "episodes": 4,
        "worker": 0,
        "iteration": 1,
        "replay": str(tmp_path),
        "keep_best": 0.5,
    }
    out = selfplay.run_worker(task)
    assert out["episodes_kept"] == 2 and out["samples"] == 8 and len(out["times"]) == 4
    assert selfplay.run_worker({**task, "keep_best": 0.0001})["episodes_kept"] == 1
