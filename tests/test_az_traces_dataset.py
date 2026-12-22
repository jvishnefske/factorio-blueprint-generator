"""az/traces/dataset.py: heads, targets and the file round trip, on synthetic traces."""

from __future__ import annotations

import numpy as np
import pytest

from az import macro
from az.traces import dataset as ds_mod
from tests.traces_fixtures import make_corpus


@pytest.fixture(scope="module")
def corpus(tmp_path_factory):
    root = tmp_path_factory.mktemp("c")
    return make_corpus(
        root, [1, 2], [8, 9], per_seed=2, n_steps=40, plant="coal-fail", success="random"
    )


PASSING = [
    ("L2_to_end", "az172-v1"),
    ("L4_step_recovered", "az172-v1"),
    ("L3_next_inventory", "raw-counts-v1"),  # not readable by the net: no head
]


def test_value_target_scales_and_penalises_failures():
    v = ds_mod.value_target(np.log1p(np.array([0.0, 1800.0, 7200.0])), True)
    assert v.tolist() == [-0.0, -0.5, -1.0] or np.allclose(v, [0.0, -0.5, -1.0])
    w = ds_mod.value_target(np.log1p(np.array([0.0, 1800.0])), False)
    assert np.allclose(w, [-1.0, -1.0])  # the truncation penalty, clipped


def test_build_makes_heads_only_for_az172_pairs(corpus):
    train, held = corpus
    ds = ds_mod.build(train, held, PASSING)
    meta, a = ds["meta"], ds["arrays"]
    assert set(meta["heads"]) == {"value", "aux:L4_step_recovered"}
    assert meta["heads"]["value"]["kind"] == "value"
    assert (
        meta["heads"]["aux:L4_step_recovered"]["classes"] == ["accepted", "failed"]
        or meta["heads"]["aux:L4_step_recovered"]["kind"] == "class"
    )
    assert meta["train_seeds"] == [1, 2]
    assert meta["heldout_seeds"] == [8, 9]
    assert set(meta["train_seeds"]).isdisjoint(meta["heldout_seeds"])
    for split in ("train", "heldout"):
        x = a[f"{split}.value.x"]
        assert x.shape[1] == macro.N_FEATURES  # the 172, without the extractor's two flags
        assert len(x) == len(a[f"{split}.value.y"]) == len(a[f"{split}.value.seed"])
    assert set(np.unique(a["train.value.seed"])) == {1, 2}
    assert set(np.unique(a["heldout.value.seed"])) == {8, 9}
    assert ((a["train.value.y"] <= 0) & (a["train.value.y"] >= -1)).all()
    assert ds_mod.n_rows(ds, "train", "value") > 0
    assert ds_mod.n_rows(ds, "train", "nope") == 0


def test_dataset_round_trip(corpus, tmp_path):
    train, held = corpus
    ds = ds_mod.build(train, held, PASSING)
    path = ds_mod.save(ds, tmp_path / "x" / "d.npz")
    back = ds_mod.load(path)
    assert back["meta"] == ds["meta"]
    assert set(back["arrays"]) == set(ds["arrays"])
    assert np.array_equal(back["arrays"]["train.value.x"], ds["arrays"]["train.value.x"])


def test_no_passing_pair_gives_no_heads(corpus):
    train, held = corpus
    assert ds_mod.build(train, held, [])["meta"]["heads"] == {}
    assert ds_mod.build(train, held, [("L2_to_end", "raw-counts-v1")])["meta"]["heads"] == {}


def test_standardiser_ignores_masked_entries():
    y = np.array([[1.0, 5.0], [3.0, 100.0], [5.0, 7.0]])
    m = np.array([[True, True], [True, False], [True, True]])
    mu, sd = ds_mod.standardiser(y, m)
    assert mu.tolist() == [3.0, 6.0]
    assert sd[0] == pytest.approx(np.std([1, 3, 5]), rel=1e-5)
    mu0, sd0 = ds_mod.standardiser(np.zeros((2, 1)), np.zeros((2, 1), dtype=bool))
    assert mu0.tolist() == [0.0]
    assert sd0.tolist() == [1.0]
    assert ds_mod.finite(float("nan")) is None
    assert ds_mod.finite(1.5) == 1.5
