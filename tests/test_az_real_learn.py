"""az/real/learn.py (torch, CPU): the residual fit and warm-started training."""

from __future__ import annotations

import numpy as np
import pytest

from az import macro
from az.real import surrogate as su

pytest.importorskip("torch")
train = pytest.importorskip("az.train")
learn = pytest.importorskip("az.real.learn")


def synth(n=40, seed=0):
    rng = np.random.default_rng(seed)
    out = []
    for _ in range(n):
        m = float(rng.uniform(5, 120))
        out.append(("mine", m, 1.3 * m + 4.0 + float(rng.normal(0, 0.5))))
        out.append(("craft", m / 10, m / 10 + 1.0 + float(rng.normal(0, 0.1))))
    return out


def test_fit_residual_recovers_a_planted_correction():
    res = learn.fit_residual(synth(), steps=1500, l2=1e-4)
    i = su.KIND_INDEX["mine"]
    assert res.alpha[i] == pytest.approx(0.3, abs=0.06)
    assert res.beta[i] == pytest.approx(4.0, abs=2.0)
    assert res.alpha[su.KIND_INDEX["take"]] == 0.0 and res.n_samples == 80
    err = learn.residual_error(res, synth(seed=9))
    assert err["rms_after_s"] < 0.35 * err["rms_before_s"]


def test_fit_residual_with_few_samples_stays_small_and_zero_for_rare_kinds():
    res = learn.fit_residual([("mine", 10.0, 12.0), ("load", 5.0, 9.0)], min_per_kind=2)
    assert all(a == 0.0 for a in res.alpha) and all(b == 0.0 for b in res.beta)
    assert learn.fit_residual([]).n_samples == 0
    one = learn.fit_residual([("mine", 10.0, 12.0)] * 3, steps=300, l2=1.0)
    assert abs(one.beta[su.KIND_INDEX["mine"]]) < 2.5  # pulled toward zero


def test_residual_error_empty():
    assert learn.residual_error(su.Residual(), [])["n"] == 0


def test_bc_samples_come_from_the_corrected_surrogate():
    f, p, v = learn.bc_samples(su.Residual(), episodes=2, seed=1)
    assert f.shape[1] == macro.N_FEATURES and p.shape[1] == macro.N_ACTIONS
    assert v.min() >= -1.0 and v.max() <= 0.0 and np.allclose(p.sum(axis=1), 1.0, atol=1e-5)


def test_train_net_from_scratch_then_warm_start(tmp_path):
    f, p, v = learn.bc_samples(su.Residual(), episodes=3, seed=2)
    cfg = train.TrainConfig(steps=30, batch=64, warmup=3)
    first, m1 = learn.train_net(
        f, p, v, tmp_path, "net0", cfg=cfg, device="cpu", width=32, blocks=1
    )
    assert first.exists() and (tmp_path / "net0.pt").exists() and m1["device"] == "cpu"
    second, m2 = learn.train_net(f, p, v, tmp_path, "net1", start=first, cfg=cfg, device="cpu")
    assert second.exists() and m2["policy_loss"] <= m1["policy_loss"] + 0.5
    from live.azinfer import Net

    assert Net.from_npz(second).cfg.width == 32  # the warm start kept the architecture
