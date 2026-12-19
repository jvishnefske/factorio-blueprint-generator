"""Torch parity and checkpoint tests for az/model.py (skipped when torch is absent)."""

import importlib

import numpy as np
import pytest

from az import bench_infer
from live.azinfer import Net, NetConfig, flops, param_count, random_weights

torch = pytest.importorskip("torch")
azmodel = importlib.import_module("az.model")
AZNet = azmodel.AZNet

TINY = {"n_in": 12, "n_actions": 7, "width": 16, "n_blocks": 2}


def random_model(act, seed=0):
    """A tiny model with random NON-ZERO weights in every layer (zero-init hides bugs)."""
    cfg = NetConfig(**TINY, act=act)
    model = AZNet(cfg)
    model.load_numpy_weights(random_weights(cfg, seed))
    return model.eval()


@pytest.mark.parametrize("act", ["relu", "silu"])
def test_numpy_net_matches_torch(act, tmp_path):
    model = random_model(act)
    path = tmp_path / "net.npz"
    azmodel.export_npz(model, path)
    net = Net.from_npz(path)
    assert net.cfg == model.cfg
    rng = np.random.default_rng(1)
    xs = rng.standard_normal((9, TINY["n_in"])).astype(np.float32)
    mask = rng.random((9, TINY["n_actions"])) < 0.5
    mask[:, 0] = True
    for m in (None, mask):
        with torch.no_grad():
            tl, tv = model(torch.from_numpy(xs), None if m is None else torch.from_numpy(m))
        nl, nv = net.forward(xs, m)
        np.testing.assert_allclose(nl, tl.numpy(), atol=1e-4)
        np.testing.assert_allclose(nv, tv.numpy(), atol=1e-4)
        for i in (0, 4, 8):  # single-state path
            with torch.no_grad():
                sl, sv = model(
                    torch.from_numpy(xs[i]), None if m is None else torch.from_numpy(m[i])
                )
            l1, v1 = net.forward(xs[i], None if m is None else m[i])
            np.testing.assert_allclose(l1, sl.numpy(), atol=1e-4)
            assert v1 == pytest.approx(float(sv), abs=1e-4)


def test_default_init_is_near_identity_blocks():
    model = AZNet(NetConfig(**TINY))
    h = model.inp(torch.randn(3, TINY["n_in"]))
    for block in model.blocks:
        assert torch.equal(block(h), h)


def test_param_count_and_flops_match_torch():
    for cfg in (NetConfig(**TINY), NetConfig()):
        model = AZNet(cfg)
        assert sum(p.numel() for p in model.parameters()) == param_count(cfg)
    assert azmodel.param_count is param_count and azmodel.flops is flops


def test_default_config():
    assert AZNet().cfg == NetConfig()


def test_npz_roundtrip_through_torch(tmp_path):
    model = random_model("silu", seed=3)
    path = tmp_path / "net.npz"
    azmodel.export_npz(model, path)
    clone = azmodel.from_npz(path)
    other = AZNet(model.cfg)
    azmodel.load_npz_into(other, path)
    x = torch.randn(4, TINY["n_in"])
    with torch.no_grad():
        ref = model(x)
        for m in (clone, other):
            out = m(x)
            assert torch.allclose(out[0], ref[0]) and torch.allclose(out[1], ref[1])
    assert azmodel.from_npz(path, device="cpu").cfg == model.cfg


def test_load_npz_into_rejects_config_mismatch(tmp_path):
    path = tmp_path / "net.npz"
    azmodel.export_npz(random_model("relu"), path)
    with pytest.raises(ValueError, match="config"):
        azmodel.load_npz_into(AZNet(NetConfig(**TINY, act="silu")), path)


def test_load_numpy_weights_rejects_bad_shape():
    model = random_model("relu")
    w = random_weights(model.cfg)
    w["pol.w"] = w["pol.w"].T.copy()
    with pytest.raises(ValueError, match="pol.w"):
        model.load_numpy_weights(w)


def test_checkpoint_roundtrip_with_optimizer(tmp_path):
    model = random_model("relu", seed=4)
    opt = torch.optim.SGD(model.parameters(), lr=0.1, momentum=0.9)
    x = torch.randn(5, TINY["n_in"])
    logits, value = model(x)
    (logits.square().mean() + value.square().mean()).backward()
    opt.step()
    path = tmp_path / "ck.pt"
    azmodel.save_checkpoint(path, model, opt, extra={"step": 7, "tag": "x"})

    loaded, extra = azmodel.load_checkpoint(path)  # builds from the stored config
    assert extra == {"step": 7, "tag": "x"} and loaded.cfg == model.cfg
    with torch.no_grad():
        assert torch.allclose(loaded(x)[0], model(x)[0])

    fresh = AZNet(model.cfg)
    fresh_opt = torch.optim.SGD(fresh.parameters(), lr=0.1, momentum=0.9)
    into, _ = azmodel.load_checkpoint(path, model=fresh, optimizer=fresh_opt)
    assert into is fresh
    assert len(fresh_opt.state_dict()["state"]) == len(opt.state_dict()["state"]) > 0

    with pytest.raises(ValueError, match="config"):
        azmodel.load_checkpoint(path, model=AZNet(NetConfig(**{**TINY, "width": 8})))


def test_checkpoint_without_optimizer(tmp_path):
    model = random_model("silu")
    path = tmp_path / "ck.pt"
    azmodel.save_checkpoint(path, model)
    opt = torch.optim.SGD(model.parameters(), lr=0.1)
    loaded, extra = azmodel.load_checkpoint(path, optimizer=opt, device="cpu")
    assert extra == {} and loaded.cfg == model.cfg


@pytest.mark.parametrize("transfer", [None, True])
def test_bench_torch_cpu(monkeypatch, transfer):
    monkeypatch.setattr(torch.cuda, "synchronize", lambda *a: None)  # no GPU in CPU wheels
    cfg = NetConfig(**TINY)
    for batch in (1, 4):
        row = bench_infer.bench_torch(
            torch, cfg, random_weights(cfg), "cpu", batch, 10, 2, transfer=transfer
        )
        assert row["name"] == "torch-cpu" and row["batch"] == batch and row["n"] == 10


def test_torch_rows_with_real_torch():
    cfg = NetConfig(**TINY)
    rows, skipped = bench_infer.torch_rows(cfg, random_weights(cfg), 10, 2)
    assert [r["name"] for r in rows][:2] == ["torch-cpu", "torch-cpu"]
    assert bool(skipped) == (not torch.cuda.is_available())
