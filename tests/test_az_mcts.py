"""Tests for az.mcts: PUCT search on small deterministic single-agent games."""

import numpy as np
import pytest

from az.mcts import (
    MCTSConfig,
    play_episode,
    returns_to_go,
    search,
    select_action,
    temperature,
    uniform_evaluator,
)

# --------------------------------------------------------------------------------------
# Toy game: pick one of 4 doors, then walk a 3-step corridor choosing left/right each step.
# Door 2 pays nothing up front but leads to by far the best corridor, so greedy fails.
# --------------------------------------------------------------------------------------
FIRST = [5.0, 4.0, 0.0, 5.0]
CORRIDOR = [
    [[1, 0], [1, 0], [1, 0]],
    [[2, 0], [2, 0], [2, 0]],
    [[2, 4], [3, 6], [2, 9]],
    [[3, 1], [0, 1], [3, 0]],
]


class Doors:
    n_actions = 4

    def __init__(self, scale: float = 1.0) -> None:
        self.scale = scale

    def legal_mask(self, state):
        door, step = state
        if door < 0:
            return np.ones(4, dtype=bool)
        return np.array([step < 4, step < 4, False, False])

    def step(self, state, action):
        door, step = state
        if door < 0:
            return (action, 1), FIRST[action] * self.scale, False
        return (door, step + 1), CORRIDOR[door][step - 1][action] * self.scale, step + 1 == 4

    def features(self, state):
        return np.array(state, dtype=np.float32)


def best_return(game, state):
    """Exhaustive optimum return-to-go (gamma = 1) from ``state``."""
    best = -np.inf
    for a in np.flatnonzero(game.legal_mask(state)):
        nxt, r, done = game.step(state, int(a))
        best = max(best, r + (0.0 if done else best_return(game, nxt)))
    return best


class Counting:
    """Wraps an evaluator and records the batch size of every call."""

    def __init__(self, inner):
        self.inner = inner
        self.batches: list[int] = []

    def __call__(self, feats, masks):
        self.batches.append(len(feats))
        return self.inner(feats, masks)


START = (-1, 0)


def toy_search(cfg, seed=0, add_noise=False, evaluator=None, game=None, **kw):
    game = game or Doors()
    evaluator = evaluator or uniform_evaluator(game.n_actions)
    return search(
        game, START, evaluator, cfg, np.random.default_rng(seed), add_noise=add_noise, **kw
    )


def test_toy_optimum_is_door_two_and_greedy_fails():
    game = Doors()
    assert best_return(game, START) == 19.0
    first = [game.step(START, a)[1] for a in range(4)]
    assert int(np.argmax(first)) != 2  # greedy on the first reward picks the wrong door
    res = toy_search(MCTSConfig(n_sims=1000, batch_size=1))
    assert int(np.argmax(res.visits)) == 2
    assert res.visits[2] > 1.3 * max(res.visits[0], res.visits[1], res.visits[3])
    assert res.q[2] > 17.0  # mean return converges to 19 from below (early leaves valued 0)
    assert res.q[2] > np.nanmax(res.q[[0, 1, 3]]) + 5


def test_play_episode_reaches_optimal_return():
    cfg = MCTSConfig(n_sims=2000, batch_size=8, temp_moves=0)
    ep = play_episode(Doors(), START, uniform_evaluator(4), cfg, np.random.default_rng(1))
    assert ep.done
    assert ep.total_return == 19.0
    assert [m.action for m in ep.moves][0] == 2
    assert len(ep.moves) == 4
    assert ep.final_state == (2, 4)
    for m in ep.moves:
        assert m.pi.sum() == pytest.approx(1.0)
        assert m.mask[m.action]
        assert m.features.dtype == np.float32
    assert returns_to_go([m.reward for m in ep.moves])[0] == 19.0


def test_play_episode_max_moves_cutoff():
    cfg = MCTSConfig(n_sims=30, batch_size=4)
    ep = play_episode(
        Doors(), START, uniform_evaluator(4), cfg, np.random.default_rng(0), max_moves=2
    )
    assert not ep.done
    assert len(ep.moves) == 2
    assert ep.final_state[1] == 2


def oracle_evaluator(game):
    """Exact V* from the features (door, step); uniform policy."""

    def evaluate(feats, masks):
        values = np.array([best_return(game, (int(f[0]), int(f[1]))) for f in feats])
        return np.zeros(masks.shape, dtype=np.float32), values.astype(np.float32)

    return evaluate


def test_evaluator_values_are_used_and_first_visit_q_is_exact_with_oracle():
    game = Doors()
    ev = oracle_evaluator(game)
    # One visit per door: each edge return is r + V*(child) = Q*(s, a) exactly.
    res = toy_search(MCTSConfig(n_sims=4, batch_size=4), evaluator=ev)
    assert res.visits.tolist() == [1, 1, 1, 1]
    for a in range(4):
        nxt, r, _ = game.step(START, a)
        assert res.q[a] == pytest.approx(r + best_return(game, nxt))
    assert res.q[2] == pytest.approx(19.0)
    # With exact values a handful of simulations already prefers the optimal door.
    short = toy_search(MCTSConfig(n_sims=12, batch_size=1), evaluator=ev)
    assert int(np.argmax(short.visits)) == 2


# --------------------------------------------------------------------------------------
# Legality
# --------------------------------------------------------------------------------------
class Shifting:
    """Legal actions change with the state; step() asserts legality of every expansion."""

    n_actions = 6
    depth = 5

    def __init__(self):
        self.steps = 0

    def legal_mask(self, state):
        return np.array([(a + state) % 3 != 0 for a in range(6)])

    def step(self, state, action):
        assert self.legal_mask(state)[action], f"illegal action {action} in state {state}"
        self.steps += 1
        return state + 1 + action % 2, float(action), state + 1 >= self.depth

    def features(self, state):
        return np.array([state], dtype=np.float32)


def test_illegal_actions_never_visited_even_with_adversarial_evaluator():
    game = Shifting()

    def evil(feats, masks):
        logits = np.where(masks, 0.0, 1e9).astype(np.float32)  # huge logits on illegal moves
        logits[:, 0] = np.nan if masks.shape[1] else 0
        return logits, np.zeros(len(feats), dtype=np.float32)

    cfg = MCTSConfig(n_sims=300, batch_size=4, dirichlet_frac=0.5)
    for state in (0, 1, 2):
        res = search(game, state, evil, cfg, np.random.default_rng(state))
        legal = game.legal_mask(state)
        assert res.visits[~legal].sum() == 0
        assert (res.prior[~legal] == 0).all()
        assert res.prior.sum() == pytest.approx(1.0)
        assert res.visits.sum() == 300
        assert np.isnan(res.q[~legal]).all()
    assert game.steps > 0  # step() asserted legality of every expanded edge


def test_nonfinite_logits_on_legal_actions_count_as_minimum_logit():
    def odd(feats, masks):
        logits = np.tile(np.array([1.0, np.nan, -np.inf, 3.0], dtype=np.float32), (len(feats), 1))
        return logits, np.zeros(len(feats), dtype=np.float32)

    res = toy_search(MCTSConfig(n_sims=4, batch_size=1), evaluator=odd)
    e = np.exp([1.0, 1.0, 1.0, 3.0])
    # nan and -inf are replaced by the smallest finite legal logit (1.0)
    assert res.prior == pytest.approx(e / e.sum())

    def all_bad(feats, masks):
        return np.full(masks.shape, np.nan, dtype=np.float32), np.zeros(len(feats), np.float32)

    res = toy_search(MCTSConfig(n_sims=4, batch_size=1), evaluator=all_bad)
    assert res.prior == pytest.approx(np.full(4, 0.25))


def test_root_noise_only_on_legal_actions_and_is_a_distribution():
    cfg = MCTSConfig(n_sims=8, batch_size=2, dirichlet_frac=0.25)
    clean = toy_search(cfg, add_noise=False).prior
    noisy = toy_search(cfg, add_noise=True).prior
    assert clean == pytest.approx(np.full(4, 0.25))
    assert noisy.sum() == pytest.approx(1.0)
    assert not np.allclose(noisy, clean)
    # the corridor root: actions 2 and 3 illegal, noise must not leak onto them
    game = Shifting()
    res = search(game, 0, uniform_evaluator(6), cfg, np.random.default_rng(3))
    assert (res.prior[~game.legal_mask(0)] == 0).all()
    no_noise_cfg = MCTSConfig(n_sims=8, dirichlet_frac=0.0)
    a = toy_search(no_noise_cfg, add_noise=True).prior
    assert a == pytest.approx(clean)  # frac 0 means no noise, no rng use


# --------------------------------------------------------------------------------------
# Determinism, batching, virtual loss
# --------------------------------------------------------------------------------------
def test_same_seed_gives_identical_results():
    cfg = MCTSConfig(n_sims=100, batch_size=8)
    a = toy_search(cfg, seed=7, add_noise=True)
    b = toy_search(cfg, seed=7, add_noise=True)
    assert np.array_equal(a.visits, b.visits)
    assert np.array_equal(a.q, b.q, equal_nan=True)
    assert np.array_equal(a.prior, b.prior)
    assert (a.value, a.n_nodes, a.n_evals, a.max_depth) == (
        b.value,
        b.n_nodes,
        b.n_evals,
        b.max_depth,
    )
    c = toy_search(cfg, seed=8, add_noise=True)
    assert not np.array_equal(a.prior, c.prior)  # noise really comes from the rng
    ep1 = play_episode(Doors(), START, uniform_evaluator(4), cfg, np.random.default_rng(5))
    ep2 = play_episode(Doors(), START, uniform_evaluator(4), cfg, np.random.default_rng(5))
    assert [m.action for m in ep1.moves] == [m.action for m in ep2.moves]


def test_batched_and_unbatched_both_find_optimum_with_fewer_calls():
    calls = {}
    for bs in (1, 8):
        ev = Counting(uniform_evaluator(4))
        res = toy_search(MCTSConfig(n_sims=1000, batch_size=bs), evaluator=ev)
        assert int(np.argmax(res.visits)) == 2
        assert max(ev.batches) <= bs
        assert res.n_evals == len(ev.batches)
        calls[bs] = len(ev.batches)
    assert ev.batches[0] == 1  # root expansion is its own call
    assert max(ev.batches[1:]) > 1
    assert calls[8] < calls[1] / 2


@pytest.mark.parametrize("batch_size", [1, 3, 8, 64])
@pytest.mark.parametrize("n_sims", [1, 7, 64])
def test_exactly_n_sims_simulations_with_virtual_loss(batch_size, n_sims):
    res = toy_search(MCTSConfig(n_sims=n_sims, batch_size=batch_size))
    assert res.visits.sum() == n_sims
    assert res.n_nodes <= n_sims + 1  # at most one new node per simulation, plus the root
    assert 1 <= res.max_depth <= 4


def test_virtual_loss_spreads_a_batch_over_distinct_leaves():
    ev = Counting(uniform_evaluator(4))
    toy_search(MCTSConfig(n_sims=4, batch_size=4, virtual_loss=1.0), evaluator=ev)
    assert ev.batches == [1, 4]  # four distinct root children in one call
    # Without virtual loss the same leaf is selected over and over, so collisions flush early.
    ev0 = Counting(uniform_evaluator(4))
    toy_search(MCTSConfig(n_sims=4, batch_size=4, virtual_loss=0.0), evaluator=ev0)
    assert sum(ev0.batches[1:]) == 4


class Forced:
    """A single legal action per step: virtual loss cannot divert, so leaves collide."""

    n_actions = 2

    def legal_mask(self, state):
        return np.array([True, False])

    def step(self, state, action):
        return state + 1, float(state + 1), state + 1 == 3

    def features(self, state):
        return np.array([state], dtype=np.float32)


def test_collisions_on_a_forced_line_flush_the_batch_and_keep_sim_count():
    ev = Counting(uniform_evaluator(2))
    res = search(
        Forced(), 0, ev, MCTSConfig(n_sims=10, batch_size=8), np.random.default_rng(0), None, False
    )
    assert res.visits.tolist() == [10, 0]
    assert ev.batches == [1, 1, 1]  # root, then one pending leaf at a time; 3rd step terminal
    assert res.n_nodes == 4
    assert res.max_depth == 3
    assert res.q[0] == pytest.approx((1 + 3 + 6 * 8) / 10)


# --------------------------------------------------------------------------------------
# Guide
# --------------------------------------------------------------------------------------
def test_guide_concentrates_visits_only_with_bonus():
    def guide(state):
        return 0 if state[0] < 0 else None

    base = dict(n_sims=8, batch_size=1, dirichlet_frac=0.0)
    strong = toy_search(MCTSConfig(guide_bonus=0.95, **base), guide=guide)
    assert strong.prior[0] == pytest.approx(0.95 + 0.05 / 4)
    assert strong.visits[0] >= 6
    weak = toy_search(MCTSConfig(guide_bonus=0.0, **base), guide=guide)
    assert weak.visits[0] <= 3
    assert weak.prior == pytest.approx(np.full(4, 0.25))


def test_guide_not_called_without_bonus_and_illegal_guides_ignored():
    calls = []

    def spy(state):
        calls.append(state)
        return 0

    cfg0 = MCTSConfig(n_sims=8, guide_bonus=0.0)
    toy_search(cfg0, guide=spy)
    assert calls == []

    cfg = MCTSConfig(n_sims=40, batch_size=1, guide_bonus=0.9)
    plain = toy_search(MCTSConfig(n_sims=40, batch_size=1, guide_bonus=0.0))
    # action 3 is illegal in every corridor state and -1 / 99 are out of range at the root
    ignored = toy_search(cfg, guide=lambda s: 3 if s[0] >= 0 else None)
    assert np.array_equal(ignored.visits, plain.visits)  # root has no guide, corridor guide illegal
    assert np.array_equal(toy_search(cfg, guide=lambda s: None).visits, plain.visits)
    assert np.array_equal(toy_search(cfg, guide=lambda s: 99).visits, plain.visits)
    assert np.array_equal(toy_search(cfg, guide=lambda s: -1).visits, plain.visits)


def test_guide_applies_at_inner_nodes_too():
    seen = []

    def guide(state):
        seen.append(state)
        return 1 if state[0] >= 0 else None

    toy_search(MCTSConfig(n_sims=30, batch_size=1, guide_bonus=0.5), guide=guide)
    assert START in seen
    assert any(s[0] >= 0 for s in seen)


# --------------------------------------------------------------------------------------
# Errors, helpers
# --------------------------------------------------------------------------------------
def test_terminal_or_dead_root_raises():
    with pytest.raises(ValueError, match="terminal"):
        search(Doors(), (2, 4), uniform_evaluator(4), MCTSConfig(), np.random.default_rng(0))


class DeadEnd:
    """Action 0 pays 10 and lands in a non-terminal state with no legal action."""

    n_actions = 2

    def legal_mask(self, state):
        return np.array([True, True]) if state == "root" else np.array([False, False])

    def step(self, state, action):
        return ("dead", 10.0, False) if action == 0 else ("end", 0.0, True)

    def features(self, state):
        return np.zeros(1, dtype=np.float32)


def test_dead_end_state_is_terminal_with_zero_value_and_not_evaluated():
    ev = Counting(uniform_evaluator(2))
    res = search(
        DeadEnd(), "root", ev, MCTSConfig(n_sims=6, batch_size=4), np.random.default_rng(0)
    )
    assert ev.batches == [1]
    assert res.visits.sum() == 6
    assert res.q[0] == pytest.approx(10.0)
    assert int(np.argmax(res.visits)) == 0
    with pytest.raises(ValueError):
        search(DeadEnd(), "dead", ev, MCTSConfig(), np.random.default_rng(0))


@pytest.mark.parametrize(
    "kw",
    [
        {"n_sims": 0},
        {"batch_size": 0},
        {"q_init": "bogus"},
        {"guide_bonus": 1.5},
        {"dirichlet_frac": -0.1},
    ],
)
def test_config_validation(kw):
    with pytest.raises(ValueError):
        MCTSConfig(**kw)


def test_select_action_edge_cases():
    rng = np.random.default_rng(0)
    assert select_action(np.array([3, 5, 5, 0]), 0.0, rng) == 1  # tie -> lowest index
    assert select_action(np.array([0, 0, 2]), 1e-9, rng) == 2
    with pytest.raises(ValueError, match="no action"):
        select_action(np.zeros(4), 1.0, rng)
    with pytest.raises(ValueError):
        select_action(np.zeros(4), 0.0, rng)
    picks = {select_action(np.array([5, 0, 5, 1, 0]), 1.0, rng) for _ in range(300)}
    assert picks == {0, 2, 3}  # support is exactly the visited actions
    sharp = [select_action(np.array([100, 50]), 0.1, rng) for _ in range(100)]
    assert sharp.count(0) > 95  # low temperature sharpens towards argmax
    assert select_action(np.array([4000000, 1]), 1e-3, rng) == 0  # no overflow at tiny T


def test_temperature_schedule():
    cfg = MCTSConfig(temp_high=1.0, temp_low=0.0, temp_moves=3)
    assert [temperature(i, cfg) for i in range(5)] == [1.0, 1.0, 1.0, 0.0, 0.0]
    cfg2 = MCTSConfig(temp_high=0.7, temp_low=0.1, temp_moves=0)
    assert temperature(0, cfg2) == 0.1


def test_returns_to_go():
    assert returns_to_go([1, 2, 3]).tolist() == [6, 5, 3]
    assert returns_to_go([1, 2, 3], 0.5) == pytest.approx([2.75, 3.5, 3.0])
    assert returns_to_go([]).tolist() == []
    assert returns_to_go(np.array([0.0, 4.0]), 1.0).tolist() == [4.0, 4.0]


def test_uniform_evaluator_shapes():
    logits, values = uniform_evaluator(5)(np.zeros((3, 2), np.float32), np.ones((3, 5), bool))
    assert logits.shape == (3, 5) and values.shape == (3,)
    assert not logits.any() and not values.any()


# --------------------------------------------------------------------------------------
# Discounting, normalisation, q_init
# --------------------------------------------------------------------------------------
class Delay:
    """Action 0 pays 1 now; action 1 pays 1.5 one step later."""

    n_actions = 2

    def legal_mask(self, state):
        return np.ones(2, dtype=bool) if state == "s" else np.array([True, False])

    def step(self, state, action):
        if state == "s":
            return ("b", 0.0, False) if action == 1 else ("end", 1.0, True)
        return "end", 1.5, True

    def features(self, state):
        return np.zeros(1, dtype=np.float32)


@pytest.mark.parametrize(("gamma", "best"), [(1.0, 1), (0.5, 0)])
def test_gamma_discounts_delayed_reward(gamma, best):
    cfg = MCTSConfig(n_sims=40, batch_size=1, gamma=gamma)
    res = search(Delay(), "s", uniform_evaluator(2), cfg, np.random.default_rng(0), None, False)
    assert int(np.argmax(res.visits)) == best
    assert res.q[0] == pytest.approx(1.0)
    assert res.q[1] < 1.5 * gamma + 1e-9  # first visit backs up the unseen leaf value of 0


def test_reward_scale_invariance_of_min_max_normalisation():
    for bs in (1, 8):
        cfg = MCTSConfig(n_sims=1000, batch_size=bs)
        small = toy_search(cfg)
        big = toy_search(cfg, game=Doors(scale=1000.0))
        assert int(np.argmax(big.visits)) == int(np.argmax(small.visits)) == 2
        assert np.array_equal(small.visits, big.visits)
        assert big.q[2] == pytest.approx(small.q[2] * 1000.0)
        assert big.value == pytest.approx(small.value * 1000.0)


@pytest.mark.parametrize("q_init", ["parent", "zero"])
def test_q_init_variants_find_the_optimum(q_init):
    res = toy_search(MCTSConfig(n_sims=1000, batch_size=4, q_init=q_init))
    assert int(np.argmax(res.visits)) == 2


def test_negative_rewards_work_with_zero_q_init_and_clipping():
    class Costs(Doors):
        def step(self, state, action):
            nxt, r, done = super().step(state, action)
            return nxt, r - 20.0, done

    res = toy_search(MCTSConfig(n_sims=300, batch_size=4, q_init="zero"), game=Costs())
    assert res.visits.sum() == 300
    assert np.isfinite(res.value)
