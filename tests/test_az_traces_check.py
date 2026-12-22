"""az/traces/check.py: agreement and outcome-to-go against recorded held-out traces."""

from __future__ import annotations

import json

import numpy as np
import pytest

from az import macro
from az.traces import check
from live import azinfer
from tests.traces_fixtures import make_trace


def write_net(path, rng, *, aux_actions=False, act="relu", trace_meta=None):
    cfg = azinfer.NetConfig(
        n_in=macro.N_FEATURES, n_actions=macro.N_ACTIONS, width=16, n_blocks=2, act=act
    )
    w = {
        k: rng.normal(size=s).astype(np.float32) * 0.3
        for k, s in azinfer.weight_shapes(cfg).items()
    }
    extra = {}
    if aux_actions:
        extra["aux.aux__L1_action.w"] = rng.normal(size=(16, 15)).astype(np.float32)
        extra["aux.aux__L1_action.b"] = np.zeros(15, dtype=np.float32)
    if trace_meta is not None:
        extra["trace_meta"] = np.array(json.dumps(trace_meta))
    with open(path, "wb") as fh:
        np.savez(fh, config=np.array(cfg.to_json()), **w, **extra)
    return cfg


@pytest.mark.parametrize("act", ["relu", "silu"])
def test_numpy_trunk_matches_the_runtime_net(tmp_path, act):
    rng = np.random.default_rng(0)
    write_net(tmp_path / "n.npz", rng, act=act)
    w = check.Weights.load(tmp_path / "n.npz")
    net = azinfer.Net.from_npz(tmp_path / "n.npz")
    x = rng.normal(size=(5, macro.N_FEATURES)).astype(np.float32)
    mask = rng.random((5, macro.N_ACTIONS)) > 0.3
    logits, value = net.forward(x, mask)
    assert np.allclose(w.policy_logits(x, mask), logits, atol=1e-4)
    assert np.allclose(w.value(x), value, atol=1e-4)
    assert w.aux("aux:L1_action", x) is None


def test_spearman():
    a = np.arange(10.0)
    assert check.spearman(a, a * 2) == pytest.approx(1.0)
    assert check.spearman(a, -a) == pytest.approx(-1.0)
    assert np.isnan(check.spearman(a, np.ones(10)))
    assert np.isnan(check.spearman(a[:2], a[:2]))
    assert check.spearman(np.array([1, 1, 2, 3.0]), np.array([1, 2, 3, 4.0])) > 0.9  # ties


def all_legal(trace):
    """The fixture's macro mask is all False; give the trace a mask where everything is legal."""
    m = trace.macro
    trace._cache["macro"] = {**m, "mask": np.ones_like(m["mask"])}
    return trace


def test_agreement_and_outcome_on_macro_and_compiler_traces(tmp_path):
    rng = np.random.default_rng(1)
    write_net(
        tmp_path / "n.npz",
        rng,
        aux_actions=True,
        trace_meta={"epoch": 3, "seed": 5, "families": ["x"]},
    )
    macro_t = make_trace(
        tmp_path / "c", 70, 0, n_steps=30, macro=True, rng_seed=1, role="heldout", entities="random"
    )
    comp_t = make_trace(
        tmp_path / "c", 71, 0, n_steps=40, rng_seed=1, role="heldout", entities="random"
    )
    train_t = make_trace(
        tmp_path / "c", 5, 0, n_steps=30, macro=True, rng_seed=1, entities="random"
    )
    all_legal(macro_t)
    out = check.check(tmp_path / "n.npz", [train_t], [macro_t, comp_t])
    assert out["epoch"] == 3
    assert out["heldout_seeds"] == [70, 71]
    ag = out["macro_agreement"]
    assert ag["n"] > 0
    assert 0 <= ag["top1"] <= ag["top3"] <= 1
    assert ag["mean_rank"] >= 1
    assert ag["mean_logp_uniform"] <= 0
    assert ag["mean_logp_train_prior"] <= 0
    assert out["primitive_agreement"]["available"]
    assert out["primitive_agreement"]["n"] > 0
    o = out["outcome_to_go"]
    assert o["n_traces"] == 2
    assert o["mae_net_s"] >= 0
    assert o["mae_step_index_s"] >= 0
    assert {p["kind"] for p in o["per_trace"]} == {"scripted", "compiler"}
    json.dumps(out)  # the report is plain JSON data (nan aside)


def test_missing_pieces_are_reported_not_invented(tmp_path):
    rng = np.random.default_rng(2)
    write_net(tmp_path / "n.npz", rng)  # no auxiliary heads, no metadata
    comp = make_trace(tmp_path / "c", 80, 0, n_steps=30, rng_seed=2, entities="random")
    out = check.check(tmp_path / "n.npz", [], [comp])
    assert out["macro_agreement"] == {"n": 0}
    assert out["primitive_agreement"]["available"] is False
    assert out["epoch"] is None
    empty = make_trace(tmp_path / "c", 81, 0, n_steps=30, closed=False, entities="random")
    assert check.check(tmp_path / "n.npz", [], [empty])["outcome_to_go"] == {"n_traces": 0}
    macro_only = make_trace(tmp_path / "c", 82, 0, n_steps=30, macro=True, entities="random")
    assert "why" in check.check(tmp_path / "n.npz", [], [macro_only])["primitive_agreement"]


def test_action_prior_counts_train_macro_actions(tmp_path):
    t = make_trace(tmp_path, 90, 0, n_steps=30, macro=True, entities="random")
    prior = check.action_prior([t])
    assert prior.shape == (macro.N_ACTIONS,)
    assert prior.sum() == pytest.approx(1.0)
    assert prior.max() > 1.0 / macro.N_ACTIONS
    assert np.allclose(check.action_prior([]), 1.0 / macro.N_ACTIONS)
