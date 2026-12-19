"""az/real/stats.py: noise summaries and the paired promotion test."""

from __future__ import annotations

import math

import pytest

from az.real import stats


def test_summarize_basic():
    s = stats.summarize([1.0, 2.0, 3.0, 4.0])
    assert s["n"] == 4 and s["mean"] == 2.5 and s["min"] == 1.0 and s["max"] == 4.0
    assert s["range"] == 3.0
    assert s["std"] == pytest.approx(math.sqrt(5 / 3))
    assert s["sem"] == pytest.approx(s["std"] / 2)


def test_summarize_single_and_empty():
    assert stats.summarize([5.0])["std"] == 0.0
    with pytest.raises(ValueError):
        stats.summarize([])


def test_all_identical():
    assert stats.all_identical([3, 3, 3])
    assert stats.all_identical([])
    assert not stats.all_identical([3, 3, 4])


def test_paired_diffs_sign_and_length_check():
    assert stats.paired_diffs([1.0, 2.0], [3.0, 1.0]) == [2.0, -1.0]
    with pytest.raises(ValueError):
        stats.paired_diffs([1.0], [1.0, 2.0])


def test_sign_flip_exact_known_values():
    # one pair, positive: P(sign pattern as extreme) = 1/2
    assert stats.sign_flip_p([1.0]) == 0.5
    # n=3 all positive: only the all-plus pattern reaches the observed sum -> 1/8
    assert stats.sign_flip_p([1.0, 2.0, 3.0]) == pytest.approx(1 / 8)
    # all negative: every pattern is at least as extreme as -6 -> p = 1
    assert stats.sign_flip_p([-1.0, -2.0, -3.0]) == 1.0
    # two-sided doubles it for a symmetric case
    assert stats.sign_flip_p([1.0, 2.0, 3.0], alternative="two-sided") == pytest.approx(2 / 8)


def test_sign_flip_zero_diffs_is_not_significant():
    assert stats.sign_flip_p([0.0, 0.0, 0.0, 0.0]) == 1.0


def test_sign_flip_monte_carlo_agrees_with_the_obvious_cases():
    strong = stats.sign_flip_p([5.0 + i * 0.1 for i in range(20)], seed=1)
    assert strong < 0.001
    none = stats.sign_flip_p([(-1.0) ** i * (1 + i * 0.01) for i in range(20)], seed=1)
    assert none > 0.3
    # seeded: same answer twice
    data = [1.0] * 10 + [-0.5] * 10
    first, again = stats.sign_flip_p(data, seed=3), stats.sign_flip_p(list(data), seed=3)
    assert first == again


def test_sign_flip_rejects_bad_input():
    with pytest.raises(ValueError):
        stats.sign_flip_p([])
    with pytest.raises(ValueError):
        stats.sign_flip_p([1.0], alternative="less")


def test_bootstrap_ci_contains_the_mean_and_is_seeded():
    diffs = [4.0, 5.0, 6.0, 5.5, 4.5, 5.2, 4.8, 5.1]
    lo, hi = stats.bootstrap_ci(diffs, seed=7)
    assert lo < sum(diffs) / len(diffs) < hi
    assert (lo, hi) == stats.bootstrap_ci(diffs, seed=7)
    with pytest.raises(ValueError):
        stats.bootstrap_ci([])


def test_effect_size_dz():
    assert stats.effect_size_dz([1.0, 3.0]) == pytest.approx(2.0 / math.sqrt(2.0))
    assert stats.effect_size_dz([0.0, 0.0]) == 0.0
    assert stats.effect_size_dz([2.0, 2.0]) == math.inf
    assert stats.effect_size_dz([-2.0, -2.0]) == -math.inf


def test_paired_decision_promotes_a_clear_win():
    inc = [100.0, 110.0, 95.0, 105.0, 98.0, 102.0, 99.0, 107.0]
    cand = [x - 10.0 - i for i, x in enumerate(inc)]
    r = stats.paired_decision(cand, inc, alpha=0.05)
    assert r.significant and r.wins == 8 and r.n == 8
    assert r.p_value == pytest.approx(1 / 256)
    assert r.ci_low > 0 and r.mean_gain > 10
    assert "sign-flip" in r.method and r.as_dict()["significant"] is True


def test_paired_decision_rejects_noise_and_losses():
    inc = [100.0, 110.0, 95.0, 105.0, 98.0, 102.0]
    noise = [101.0, 108.0, 97.0, 106.0, 96.0, 103.0]
    assert not stats.paired_decision(noise, inc).significant
    worse = [x + 5 for x in inc]
    assert not stats.paired_decision(worse, inc).significant


def test_paired_decision_min_gain_is_a_practical_threshold():
    inc = [100.0] * 8
    cand = [99.0 - 0.01 * i for i in range(8)]  # about 1 s better, consistently
    assert stats.paired_decision(cand, inc).significant
    assert not stats.paired_decision(cand, inc, min_gain=5.0).significant


def test_paired_decision_monte_carlo_branch():
    inc = [100.0 + i for i in range(20)]
    cand = [x - 8.0 - (i % 3) for i, x in enumerate(inc)]
    r = stats.paired_decision(cand, inc)
    assert r.significant and "20000 flips" in r.method


def test_pairs_needed_scales_with_noise_over_gain():
    n_small = stats.pairs_needed(10.0, 10.0)
    assert n_small == math.ceil(((1.6449 + 0.8416) * 1.0) ** 2) or n_small >= 2
    assert stats.pairs_needed(20.0, 10.0) > n_small
    assert stats.pairs_needed(0.0, 10.0) == 2
    with pytest.raises(ValueError):
        stats.pairs_needed(1.0, 0.0)
