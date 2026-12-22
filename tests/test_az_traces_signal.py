"""az/traces/signal.py: does any (label family, extractor) pair carry a learnable signal on
held-out seeds, against null baselines? It must say SIGNAL for a planted one and NO-SIGNAL for
noise, never invent a result for a degenerate family, and refuse to run on a leaky split."""

from __future__ import annotations

import json

import numpy as np
import pytest

from az.traces import labels as L
from az.traces import signal as S
from factorio_bot.safepath import UnsafePathError
from tests.traces_fixtures import make_corpus

TRAIN = tuple(range(100, 108))
HELD = tuple(range(200, 204))


@pytest.fixture(scope="module")
def planted_coal(tmp_path_factory):
    return make_corpus(tmp_path_factory.mktemp("sig-coal"), TRAIN, HELD, plant="coal-fail")


@pytest.fixture(scope="module")
def noise(tmp_path_factory):
    return make_corpus(
        tmp_path_factory.mktemp("sig-noise"), TRAIN, HELD, plant="none", success="random"
    )


@pytest.fixture(scope="module")
def noise_all_success(tmp_path_factory):
    return make_corpus(tmp_path_factory.mktemp("sig-ok"), TRAIN, HELD, plant="none")


def one(table, family, extractor="raw-counts-v1"):
    (r,) = [r for r in table if r.family == family and r.extractor == extractor]
    return r


# -- (a) a planted signal is found, and goes away with the dependence -----------------------------


def test_planted_state_signal_is_found(planted_coal):
    train, held = planted_coal
    tab = S.signal_table(train, held, ["L4_step_recovered"], ["raw-counts-v1"], seed=1)
    r = one(tab, "L4_step_recovered")
    assert r.verdict == "SIGNAL", r.reason
    assert r.skill_best_null > 0.2
    assert r.boot_lower > 0
    assert r.loss_probe < r.shuffle_p5 < r.shuffle_p50 < r.shuffle_p95
    assert r.loss_probe < min(r.loss_const, r.loss_step)
    assert r.n_train_seeds == len(TRAIN)
    assert r.n_test_seeds == len(HELD)
    assert r.n_train_rows == len(TRAIN) * 2 * 60
    assert r.n_test_rows == len(HELD) * 2 * 60
    assert S.passing(tab) == [("L4_step_recovered", "raw-counts-v1")]


def test_the_same_family_without_the_dependence_has_no_signal(noise):
    train, held = noise
    r = one(
        S.signal_table(train, held, ["L4_step_recovered"], ["raw-counts-v1"], seed=1),
        "L4_step_recovered",
    )
    assert r.verdict == "NO-SIGNAL"
    assert (
        r.skill_best_null <= S.DEFAULT_MARGIN or r.boot_lower <= 0 or r.loss_probe >= r.shuffle_p5
    )
    assert "margin" in r.reason or "bootstrap" in r.reason or "shuffle" in r.reason


def test_planted_regression_signal(tmp_path):
    train, held = make_corpus(tmp_path, TRAIN, HELD, plant="iron-ticks")
    tab = S.signal_table(train, held, ["L5_step_ticks"], ["raw-counts-v1"], seed=2)
    r = one(tab, "L5_step_ticks")
    assert r.verdict == "SIGNAL", r.reason
    assert r.skill_const > 0.3
    assert r.model in ("linear", "mlp")


# -- (b) pure noise: nothing passes ----------------------------------------------------------------


def test_pure_noise_gives_no_signal_anywhere(noise):
    train, held = noise
    tab = S.signal_table(train, held, seed=3)
    assert len(tab) == len(L.FAMILIES) * 2
    for r in tab:
        assert r.verdict in ("NO-SIGNAL", "DEGENERATE"), (
            r.family,
            r.extractor,
            r.verdict,
            r.reason,
        )
    degenerate = {r.family for r in tab if r.verdict == "DEGENERATE"}
    assert degenerate == {"L1_macro"}
    assert S.passing(tab) == []


def test_a_single_class_family_is_degenerate_not_faked(noise_all_success):
    train, held = noise_all_success
    tab = S.signal_table(train, held, ["L2_success", "L1_macro"], ["raw-counts-v1"], seed=3)
    for r in tab:
        assert r.verdict == "DEGENERATE"
        assert r.reason
        assert np.isnan(r.skill_best_null)
        assert r.n_train_rows in (0, len(TRAIN) * 2 * 60)
    assert S.passing(tab) == []


# -- (c) explained by the step index: the null wins ------------------------------------------------


def test_a_label_explained_by_progress_has_no_signal(tmp_path):
    train, held = make_corpus(tmp_path, TRAIN, HELD, plant="progress-only")
    tab = S.signal_table(train, held, ["L2_to_end"], ["raw-counts-v1"], seed=4)
    r = one(tab, "L2_to_end")
    assert r.skill_const > 0.7, "the probe does fit it well"
    assert r.verdict == "NO-SIGNAL"
    assert r.loss_step < 0.1 * r.loss_const, "the step-index null explains it"
    assert r.skill_step <= S.DEFAULT_MARGIN
    assert r.skill_best_null <= S.DEFAULT_MARGIN
    assert "step-index null" in r.reason


# -- (d)(e) the split is checked -------------------------------------------------------------------


def test_overlapping_seeds_raise(tmp_path):
    train, held = make_corpus(tmp_path, (1, 2, 3), (4, 5, 6), per_seed=1, n_steps=20)
    with pytest.raises(ValueError, match="seed"):
        S.signal_table(train, [*held, train[0]])
    with pytest.raises(ValueError, match="seed"):
        S.check_split(train, [train[1]])


def test_fewer_than_three_heldout_seeds_is_insufficient(tmp_path):
    train, held = make_corpus(tmp_path, TRAIN, (200, 201), plant="coal-fail")
    tab = S.signal_table(train, held, ["L4_step_recovered", "L5_step_ticks"], ["raw-counts-v1"])
    assert [r.verdict for r in tab] == ["INSUFFICIENT"] * 2
    assert "held-out seeds" in tab[0].reason
    assert "2" in tab[0].reason
    assert S.passing(tab) == []


def test_too_few_rows_or_train_seeds_is_insufficient(tmp_path):
    train, held = make_corpus(tmp_path, TRAIN, HELD, per_seed=1, n_steps=20, plant="coal-fail")
    r = one(
        S.signal_table(train, held, ["L4_step_recovered"], ["raw-counts-v1"]), "L4_step_recovered"
    )
    assert r.verdict == "INSUFFICIENT"
    assert "rows" in r.reason
    train, held = make_corpus(tmp_path / "b", (1,), HELD, n_steps=100)
    r = one(
        S.signal_table(train, held, ["L4_step_recovered"], ["raw-counts-v1"]), "L4_step_recovered"
    )
    assert r.verdict == "INSUFFICIENT"
    assert "train seeds" in r.reason


# -- determinism, the table, the report ------------------------------------------------------------


def test_deterministic_and_seeded(planted_coal):
    train, held = planted_coal
    args = (train, held, ["L4_step_recovered"], ["raw-counts-v1"])
    a = S.signal_table(*args, seed=7, n_shuffle=6, n_boot=200)
    b = S.signal_table(*args, seed=7, n_shuffle=6, n_boot=200)
    c = S.signal_table(*args, seed=8, n_shuffle=6, n_boot=200)
    assert a[0].as_dict() == b[0].as_dict()
    assert a[0].as_dict() != c[0].as_dict()


def test_format_table_and_json(planted_coal):
    train, held = planted_coal
    tab = S.signal_table(
        train, held, ["L4_step_recovered", "L2_success"], ["raw-counts-v1"], seed=1
    )
    text = S.format_table(tab)
    lines = text.splitlines()
    assert lines[0].split()[:2] == ["family", "extractor"]
    assert any("L4_step_recovered" in ln and "SIGNAL" in ln for ln in lines)
    assert len({len(ln) for ln in lines if ln and not ln.startswith(("-", "#"))}) <= 2
    json.dumps([r.as_dict() for r in tab])  # JSON-clean (NaN as null)
    assert S.format_table([]).startswith("family")


def test_a_full_table_is_cheap(noise):
    import time

    train, held = noise
    t0 = time.time()
    tab = S.signal_table(train, held, seed=5)
    assert len(tab) == 22
    assert time.time() - t0 < 120  # the budget for ~24 traces; the real ~60 is about a minute


def test_shuffle_modes(tmp_path):
    train, held = make_corpus(tmp_path, TRAIN, HELD, plant="coal-fail", per_seed=1)
    a = S.signal_table(train, held, ["L4_step_recovered"], ["raw-counts-v1"], n_shuffle=5)
    b = S.signal_table(
        train, held, ["L4_step_recovered"], ["raw-counts-v1"], n_shuffle=5, shuffle="within"
    )
    # the strict control keeps the trace-level association, so its bar is lower (easier to beat
    # is NOT the point: it must be a different control)
    assert a[0].shuffle_p50 != b[0].shuffle_p50
    assert b[0].shuffle_p50 < a[0].shuffle_p50
    with pytest.raises(ValueError, match="shuffle"):
        S.signal_table(train, held, shuffle="rows")
    pool = S._Pool(
        np.zeros((7, 1)),
        np.zeros((7, 1)),
        np.arange(7),
        np.ones(7, bool),
        np.zeros(7, int),
        np.array([0, 0, 0, 1, 1, 2, 2]),
    )
    within = S._shuffle_perm(pool, np.random.default_rng(0), "within")
    assert (pool.block[within] == pool.block).all()
    assert sorted(within) == list(range(7))
    across = S._shuffle_perm(pool, np.random.default_rng(0), "traces")
    assert across.min() >= 0
    assert across.max() < 7


# -- the probes ------------------------------------------------------------------------------------


def test_probes_fit_linear_and_nonlinear_targets():
    rng = np.random.default_rng(0)
    x = rng.normal(size=(600, 5))
    seeds = np.repeat(np.arange(12), 50)
    lin = (x @ np.array([1.0, -2.0, 0, 0, 0.5]))[:, None] + 0.1 * rng.normal(size=(600, 1))
    spec = S.select_probe(
        x, lin, np.ones_like(lin, bool), seeds, "regress", np.random.default_rng(1)
    )
    pred = S.fit_probe(x, lin, np.ones_like(lin, bool), "regress", spec, np.random.default_rng(2))
    assert np.mean((pred.predict(x) - lin) ** 2) < 0.05
    xor = (np.sign(x[:, 0] * x[:, 1]))[:, None] + 0.05 * rng.normal(size=(600, 1))
    spec = S.select_probe(
        x, xor, np.ones_like(xor, bool), seeds, "regress", np.random.default_rng(1)
    )
    assert spec.name == "mlp"
    pred = S.fit_probe(x, xor, np.ones_like(xor, bool), "regress", spec, np.random.default_rng(2))
    assert np.mean((pred.predict(x) - xor) ** 2) < 0.5 * float(xor.var())


def test_class_probe_separates_classes_and_gives_probabilities():
    rng = np.random.default_rng(0)
    y = rng.integers(0, 3, size=450)
    x = rng.normal(size=(450, 4)) + 3.0 * np.eye(3, 4)[y]
    seeds = np.repeat(np.arange(9), 50)
    m = np.ones(450, bool)
    spec = S.select_probe(x, y, m, seeds, "class", np.random.default_rng(1), n_classes=3)
    pred = S.fit_probe(x, y, m, "class", spec, np.random.default_rng(2), n_classes=3)
    p = pred.predict(x)
    assert p.shape == (450, 3)
    assert np.allclose(p.sum(1), 1.0)
    assert (p.argmax(1) == y).mean() > 0.9


def test_absent_classes_get_a_small_floor_probability():
    rng = np.random.default_rng(0)
    x = rng.normal(size=(100, 2))
    y = (x[:, 0] > 0).astype(int)  # only classes 0 and 1 of 4 present
    spec = S.PROBE_SPECS[0]
    pred = S.fit_probe(
        x, y, np.ones(100, bool), "class", spec, np.random.default_rng(0), n_classes=4
    )
    p = pred.predict(x)
    assert p.shape == (100, 4)
    assert (p[:, 2:] > 0).all()
    assert np.allclose(p.sum(1), 1.0)
    assert p[:, 2:].max() < 1e-2


# -- the CLI ---------------------------------------------------------------------------------------


def test_load_traces_and_cli(tmp_path, capsys, monkeypatch):
    monkeypatch.chdir(tmp_path)  # paths must lie in the cwd, the checkout or the scratch tree
    train, held = make_corpus(tmp_path / "tr", TRAIN, HELD, plant="coal-fail")
    got = S.load_traces(tmp_path / "tr")
    assert len(got) == len(train) + len(held)
    out = tmp_path / "table.json"
    rc = S.main(
        [
            "--train",
            str(tmp_path / "tr"),
            "--heldout",
            str(tmp_path / "tr"),
            "--out",
            str(out),
        ]
    )
    assert rc == 2  # the same seeds on both sides is refused
    # now two disjoint directories
    from shutil import move

    for t in held:
        (tmp_path / "held").mkdir(exist_ok=True)
        move(str(t.dir), str(tmp_path / "held" / t.dir.name))
    rc = S.main(
        [
            "--train",
            str(tmp_path / "tr"),
            "--heldout",
            str(tmp_path / "held"),
            "--families",
            "L4_step_recovered",
            "--extractors",
            "raw-counts-v1",
            "--out",
            str(out),
            "--seed",
            "1",
        ]
    )
    text = capsys.readouterr().out
    assert rc == 0
    assert "SIGNAL" in text
    data = json.loads(out.read_text())
    assert data[0]["family"] == "L4_step_recovered"
    assert data[0]["verdict"] == "SIGNAL"
    rc = S.main(
        [
            "--train",
            str(tmp_path / "tr"),
            "--heldout",
            str(tmp_path / "held"),
            "--families",
            "L2_success",
            "--extractors",
            "raw-counts-v1",
        ]
    )
    assert rc == 1  # nothing passes: the epoch must not train


def test_cli_refuses_paths_outside_the_allowed_roots():
    with pytest.raises(UnsafePathError):
        S.main(["--train", "/etc", "--heldout", "/etc"])
