"""az/real/planner.py: ranking, selection and a small search in the corrected surrogate."""

from __future__ import annotations

import pytest

from az import guide, macro, sites
from az import world as world_mod
from az.real import planner
from az.real.surrogate import CorrectedGame, Residual


@pytest.fixture(scope="module")
def game():
    return CorrectedGame(sites.plan_sites(world_mod.real_map(True)), Residual())


def test_predict_matches_the_macro_world_and_rejects_bad_plans(game):
    ref = guide.reference_actions()
    t = planner.predict(game, ref)
    assert t == pytest.approx(1395.1, abs=2.0)
    assert planner.predict(game, ref[:10]) is None  # never reaches the goal
    assert planner.predict(game, [macro.action_id("build_power")]) is None  # illegal
    assert planner.predict(game, ref + ref) is not None  # actions after the goal are ignored


def test_plan_hash_and_edit_distance():
    first, again = planner.plan_hash([1, 2, 3]), planner.plan_hash([1, 2, 3])
    assert first == again
    assert planner.plan_hash([1, 2, 3]) != planner.plan_hash([1, 3, 2])
    assert planner.edit_distance([1, 2, 3], [1, 2, 3]) == 0
    assert planner.edit_distance([1, 2, 3], [1, 3]) == 1
    assert planner.edit_distance([], [1, 2]) == 2
    assert planner.edit_distance([1, 2, 3], [4, 5, 6]) == 3


def test_rank_keeps_the_best_time_of_duplicates_and_sorts():
    got = planner.rank_plans([(10.0, [1, 2]), (9.0, [3]), (8.0, [1, 2]), (9.0, [4, 5])])
    assert got == [(8.0, [1, 2]), (9.0, [3]), (9.0, [4, 5])]


def test_pick_candidates_filters_by_gain_history_and_diversity():
    ranked = [
        (90.0, [1, 2, 3, 4]),
        (91.0, [1, 2, 3, 5]),
        (92.0, [9, 8, 7, 6]),
        (99.0, [5]),
        (101.0, [6]),
    ]
    seen = {planner.plan_hash([5])}
    got = planner.pick_candidates(ranked, reference_s=100.0, tried=seen, k=3, min_gain_s=2.0)
    assert [a for _t, a in got] == [
        [1, 2, 3, 4],
        [9, 8, 7, 6],
    ]  # [1,2,3,5] too close, rest too slow
    assert planner.pick_candidates(ranked, 100.0, set(), 1) == [ranked[0]]
    assert planner.pick_candidates(ranked, 50.0, set(), 3) == []


def test_search_plans_in_the_corrected_surrogate_with_two_workers():
    cfg = planner.PlanSearch(episodes=2, workers=2, sims=8, guide_bonus=0.9, seed=3)
    res = Residual()
    ranked = planner.search_plans(res, None, cfg)
    assert all(t > 0 for t, _a in ranked)
    times = [t for t, _a in ranked]
    assert times == sorted(times)
    for t, actions in ranked:
        game = CorrectedGame(sites.plan_sites(world_mod.real_map(True)), res)
        assert planner.predict(game, actions) == pytest.approx(t)


def test_config_dict_is_plain_data():
    d = planner.search_config_dict(planner.PlanSearch())
    assert d["episodes"] == 64 and d["guide_bonus"] == 0.3


def test_worker_task_in_process():
    task = {
        "residual": {"alpha": [0.0] * 13, "beta": [0.0] * 13, "n_samples": 0},
        "net": None,
        "cfg": {"sims": 8, "guide_bonus": 0.9, "temp_moves": 2, "dirichlet_frac": 0.1},
        "episodes": 1,
        "seed": 1,
    }
    out = planner._worker(task)
    assert all(isinstance(t, float) and isinstance(a, list) for t, a in out)


def test_guide_actions_reach_the_worker_and_point_the_prior_at_that_plan(monkeypatch):
    ref = guide.reference_actions()
    assert planner.PlanSearch(guide_actions=tuple(ref)).guide_actions == tuple(ref)
    seen = []
    real = planner.selfplay.ReferenceGuide

    def spy(game, actions=None):
        seen.append(actions)
        return real(game, actions)

    monkeypatch.setattr(planner.selfplay, "ReferenceGuide", spy)
    task = {
        "residual": {"alpha": [0.0] * 13, "beta": [0.0] * 13, "n_samples": 0},
        "net": None,
        "cfg": {
            "sims": 4,
            "guide_bonus": 0.9,
            "temp_moves": 1,
            "dirichlet_frac": 0.1,
            "guide_actions": ref,
        },
        "episodes": 0,
        "seed": 2,
    }
    planner._worker(task)
    task["cfg"]["guide_actions"] = []
    planner._worker(task)
    assert seen == [ref, None]


def test_mutations_stay_in_the_action_space_and_change_the_plan():
    import numpy as np

    rng = np.random.default_rng(0)
    base = guide.reference_actions()
    seen_len = set()
    for _ in range(200):
        out = planner.mutate(base, rng)
        assert all(0 <= a < macro.N_ACTIONS for a in out)
        seen_len.add(len(out) - len(base))
    assert seen_len == {-1, 0, 1}  # delete, swap/replace, insert
    assert all(1 <= len(planner.mutate([5], rng)) <= 2 for _ in range(50))  # never emptied


def test_local_search_improves_a_plan_with_a_pointless_wait(game):
    import numpy as np

    base = guide.reference_actions()
    padded = [*base[:20], macro.action_id("wait", "", 240), *base[20:]]
    t_padded = planner.predict(game, padded)
    t_ref = planner.predict(game, base)
    assert t_padded > t_ref
    found = planner.local_search(game, padded, 400, np.random.default_rng(1), temp_s=1.0)
    assert found and found[0][0] < t_padded
    assert all(planner.predict(game, a) == pytest.approx(t) for t, a in found)
    assert [t for t, _a in found] == sorted(t for t, _a in found)
    assert (
        planner.local_search(game, [macro.action_id("build_power")], 10, np.random.default_rng(0))
        == []
    )


def test_search_plans_adds_local_proposals_around_the_guide_plan():
    ref = tuple(guide.reference_actions())
    cfg = planner.PlanSearch(
        episodes=0, workers=1, sims=4, guide_bonus=0.0, local_iters=60, guide_actions=ref, seed=2
    )
    ranked = planner.search_plans(Residual(), None, cfg)
    assert all(planner.plan_hash(a) != planner.plan_hash(list(ref)) for _t, a in ranked)
