"""Numpy-only tests for live/azinfer.py and az/bench_infer.py (no torch needed)."""

import argparse
import ast
import importlib
import json
import runpy
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest

from az import bench_infer
from live import azinfer
from live.azinfer import (
    Net,
    NetConfig,
    flops,
    masked_softmax,
    param_count,
    random_weights,
    save_npz,
    weight_shapes,
)

ROOT = Path(__file__).resolve().parent.parent
TINY = {"n_in": 12, "n_actions": 7, "width": 16, "n_blocks": 2}


def tiny(act="relu", **kw):
    return NetConfig(**{**TINY, **kw}, act=act)


def reference(cfg, w, x, mask=None):
    """Independent float64 forward: plain numpy, no buffers."""
    x = np.asarray(x, dtype=np.float64)
    w = {k: np.asarray(v, dtype=np.float64) for k, v in w.items()}

    def act(v):
        return np.maximum(v, 0) if cfg.act == "relu" else v / (1 + np.exp(-v))

    h = x @ w["in.w"] + w["in.b"]
    for i in range(cfg.n_blocks):
        t = act(h) @ w[f"b{i}.w1"] + w[f"b{i}.b1"]
        h = h + act(t) @ w[f"b{i}.w2"] + w[f"b{i}.b2"]
    logits = h @ w["pol.w"] + w["pol.b"]
    if mask is not None:
        logits = np.where(mask, logits, -1e9)
    return logits, np.tanh(h @ w["val.w"] + w["val.b"])[..., 0]


# --- config, counts ------------------------------------------------------------------


def test_defaults_and_json_roundtrip():
    cfg = NetConfig()
    assert (cfg.n_in, cfg.n_actions, cfg.width, cfg.n_blocks, cfg.act) == (128, 192, 256, 3, "relu")
    assert NetConfig.from_json(cfg.to_json()) == cfg


@pytest.mark.parametrize(
    "kw", [{"n_in": 0}, {"n_actions": 0}, {"width": 0}, {"n_blocks": -1}, {"act": "gelu"}]
)
def test_config_validation(kw):
    with pytest.raises(ValueError):
        NetConfig(**kw)


def test_param_count_and_flops_hand_computed():
    cfg = NetConfig(n_in=4, n_actions=3, width=5, n_blocks=2)
    # in 4*5+5, two blocks of 2*(5*5+5), pol 5*3+3, val 5+1
    assert param_count(cfg) == 25 + 2 * 60 + 18 + 6
    assert flops(cfg) == 2 * (20 + 2 * 50 + 15 + 5)
    assert param_count(NetConfig()) == 477_377
    assert flops(NetConfig()) == 950_784


def test_random_weights_are_nonzero_float32_and_seeded():
    cfg = tiny()
    a, b = random_weights(cfg, 3), random_weights(cfg, 3)
    assert set(a) == set(weight_shapes(cfg))
    for name, shape in weight_shapes(cfg).items():
        assert a[name].dtype == np.float32
        assert a[name].shape == shape
        assert np.abs(a[name]).min() > 0 or a[name].size > 1
        np.testing.assert_array_equal(a[name], b[name])


# --- forward -------------------------------------------------------------------------


@pytest.mark.parametrize("act", ["relu", "silu"])
@pytest.mark.parametrize("n_blocks", [0, 2])
def test_forward_matches_reference(act, n_blocks):
    cfg = tiny(act, n_blocks=n_blocks)
    w = random_weights(cfg, 1)
    net = Net.from_arrays(cfg, w)
    rng = np.random.default_rng(0)
    xs = rng.standard_normal((5, cfg.n_in)).astype(np.float32)
    mask = rng.random((5, cfg.n_actions)) < 0.5
    mask[:, 0] = True

    for m in (None, mask):
        rl, rv = reference(cfg, w, xs, m)
        logits, value = net.forward(xs, m)
        assert logits.dtype == np.float32 and logits.shape == (5, cfg.n_actions)
        assert value.dtype == np.float32 and value.shape == (5,)
        np.testing.assert_allclose(logits, rl, rtol=1e-4, atol=1e-4)
        np.testing.assert_allclose(value, rv, atol=1e-5)
        for i in range(5):  # the single-state fast path agrees with the batch row
            l1, v1 = net.forward(xs[i], None if m is None else m[i])
            assert isinstance(v1, float)
            assert l1.shape == (cfg.n_actions,)
            np.testing.assert_allclose(l1, logits[i], rtol=1e-4, atol=1e-4)
            assert v1 == pytest.approx(float(value[i]), abs=1e-5)


def test_masked_logits_use_minus_1e9():
    cfg = tiny()
    net = Net(cfg, random_weights(cfg))
    mask = np.zeros(cfg.n_actions, bool)
    mask[2] = True
    logits, _ = net.forward(np.ones(cfg.n_in), mask)
    assert logits[2] != np.float32(-1e9)
    others = np.delete(logits, 2)
    assert np.all(others == np.float32(-1e9))


def test_forward_returns_fresh_arrays_not_work_buffers():
    cfg = tiny()
    net = Net(cfg, random_weights(cfg))
    rng = np.random.default_rng(2)
    a = rng.standard_normal(cfg.n_in).astype(np.float32)
    b = rng.standard_normal(cfg.n_in).astype(np.float32)
    la, _ = net.forward(a)
    saved = la.copy()
    net.forward(b)
    np.testing.assert_array_equal(la, saved)
    xs = np.stack([a, b])
    lb, vb = net.forward(xs)
    saved_l, saved_v = lb.copy(), vb.copy()
    net.forward(xs[::-1])
    np.testing.assert_array_equal(lb, saved_l)
    np.testing.assert_array_equal(vb, saved_v)


def test_accepts_float64_and_noncontiguous_input():
    cfg = tiny()
    net = Net(cfg, random_weights(cfg))
    x = np.random.default_rng(0).standard_normal((cfg.n_in, 3))
    la, va = net.forward(x[:, 0])  # strided float64
    lb, vb = net.forward(np.ascontiguousarray(x[:, 0], dtype=np.float32))
    np.testing.assert_array_equal(la, lb)
    assert va == vb


def test_silu_extreme_inputs_do_not_overflow():
    cfg = tiny("silu")
    net = Net(cfg, random_weights(cfg))
    with np.errstate(all="raise"):
        logits, value = net.forward(np.full(cfg.n_in, 1e4, np.float32))
    assert np.isfinite(logits).all() and np.isfinite(value)


def test_buffer_cache_is_bounded_and_reused():
    cfg = tiny()
    net = Net(cfg, random_weights(cfg))
    first = net._buffers(3)
    assert net._buffers(3) is first
    for b in range(1, 12):
        net.forward(np.zeros((b, cfg.n_in), np.float32))
    assert len(net._bufs) <= 8


@pytest.mark.parametrize("shape", [(11,), (2, 11), (2, 3, 12), ()])
def test_forward_rejects_bad_input_shapes(shape):
    cfg = tiny()
    net = Net(cfg, random_weights(cfg))
    with pytest.raises(ValueError, match="expected x"):
        net.forward(np.zeros(shape, np.float32))


def test_forward_rejects_bad_mask_shape():
    cfg = tiny()
    net = Net(cfg, random_weights(cfg))
    with pytest.raises(ValueError, match="mask shape"):
        net.forward(np.zeros(cfg.n_in, np.float32), np.ones(cfg.n_actions + 1, bool))


# --- softmax / policy / evaluator ----------------------------------------------------


def test_masked_softmax_properties():
    logits = np.array([[1.0, 2.0, 3.0, 4.0], [0.0, 0.0, 0.0, 0.0], [5.0, 1.0, 1.0, 1.0]])
    mask = np.array([[1, 1, 0, 1], [0, 0, 0, 0], [1, 0, 0, 0]], bool)
    p = masked_softmax(logits, mask)
    assert p.dtype == np.float32
    assert np.all(p[~mask] == 0)
    np.testing.assert_allclose(p[0].sum(), 1, rtol=1e-6)
    assert p[1].sum() == 0  # no legal action: zeros, not NaN
    assert p[2, 0] == pytest.approx(1.0)
    q = masked_softmax(logits)  # unmasked
    np.testing.assert_allclose(q.sum(axis=-1), 1, rtol=1e-6)
    np.testing.assert_allclose(q[0], np.exp(logits[0]) / np.exp(logits[0]).sum(), rtol=1e-5)


def test_policy_returns_probabilities():
    cfg = tiny()
    net = Net(cfg, random_weights(cfg))
    mask = np.arange(cfg.n_actions) % 2 == 0
    probs, value = net.policy(np.ones(cfg.n_in, np.float32), mask)
    assert probs.sum() == pytest.approx(1.0, rel=1e-5)
    assert np.all(probs[~mask] == 0)
    assert -1 <= value <= 1


def test_evaluator_protocol():
    cfg = tiny()
    net = Net(cfg, random_weights(cfg))
    rng = np.random.default_rng(4)
    feats = rng.standard_normal((6, cfg.n_in)).astype(np.float32)
    masks = rng.random((6, cfg.n_actions)) < 0.6
    masks[:, 1] = True
    logits, values = net.evaluator(feats, masks)
    assert logits.shape == (6, cfg.n_actions) and logits.dtype == np.float32
    assert values.shape == (6,) and values.dtype == np.float32
    assert np.all(logits[~masks] == np.float32(-1e9))
    assert net.evaluator(feats[:1], masks[:1])[0].shape == (1, cfg.n_actions)
    with pytest.raises(ValueError, match="shape"):
        net.evaluator(feats[0], masks[0])


# --- weights and npz -----------------------------------------------------------------


def test_from_arrays_validates():
    cfg = tiny()
    w = random_weights(cfg)
    bad = dict(w)
    del bad["pol.b"]
    with pytest.raises(ValueError, match="missing weight 'pol.b'"):
        Net.from_arrays(cfg, bad)
    bad = dict(w, **{"in.w": w["in.w"].T.copy()})
    with pytest.raises(ValueError, match="shape"):
        Net.from_arrays(cfg, bad)


def test_npz_roundtrip_and_format(tmp_path):
    cfg = tiny("silu")
    w = random_weights(cfg, 5)
    path = tmp_path / "net.npz"
    save_npz(path, cfg, w)
    assert path.exists()  # written exactly where asked (no suffix games)
    with np.load(path, allow_pickle=False) as z:
        assert set(z.files) == set(weight_shapes(cfg)) | {"config"}
        assert z["config"].ndim == 0 and z["config"].dtype.kind == "U"
        assert NetConfig.from_json(str(z["config"])) == cfg
        for name in weight_shapes(cfg):
            assert z[name].dtype == np.float32
    net = Net.from_npz(path)
    assert net.cfg == cfg
    x = np.random.default_rng(0).standard_normal(cfg.n_in).astype(np.float32)
    np.testing.assert_array_equal(net.forward(x)[0], Net.from_arrays(cfg, w).forward(x)[0])


def test_save_npz_converts_dtype(tmp_path):
    cfg = tiny()
    w64 = {k: v.astype(np.float64) for k, v in random_weights(cfg).items()}
    save_npz(tmp_path / "n.npz", cfg, w64)
    with np.load(tmp_path / "n.npz", allow_pickle=False) as z:
        assert z["in.w"].dtype == np.float32


# --- the numpy-only standing rule ----------------------------------------------------

BLOCKER = """
import sys
class Block:
    def find_spec(self, name, path=None, target=None):
        if name.split(".")[0] == "torch":
            raise ImportError("torch must not be imported by live.azinfer")
sys.meta_path.insert(0, Block())
sys.path.insert(0, {root!r})
import live.azinfer
assert "torch" not in sys.modules, "torch was loaded"
"""


def test_azinfer_never_imports_torch_in_fresh_interpreter():
    code = BLOCKER.format(root=str(ROOT))
    r = subprocess.run([sys.executable, "-I", "-c", code], capture_output=True, text=True)
    assert r.returncode == 0, r.stderr


def test_azinfer_source_imports_only_stdlib_and_numpy():
    tree = ast.parse((ROOT / "live" / "azinfer.py").read_text())
    mods = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            mods |= {a.name.split(".")[0] for a in node.names}
        elif isinstance(node, ast.ImportFrom):
            assert node.level == 0, "relative import"
            mods.add((node.module or "").split(".")[0])
    assert "torch" not in mods
    assert mods <= set(sys.stdlib_module_names) | {"numpy"}, mods


# --- az/bench_infer.py ---------------------------------------------------------------


def test_percentile():
    v = [1.0, 2.0, 3.0, 4.0, 5.0]
    assert bench_infer.percentile(v, 0) == 1.0
    assert bench_infer.percentile(v, 50) == 3.0
    assert bench_infer.percentile(v, 100) == 5.0
    assert bench_infer.percentile(v, 25) == 2.0
    assert bench_infer.percentile(v, 90) == pytest.approx(4.6)
    assert bench_infer.percentile([7.0], 99) == 7.0
    with pytest.raises(ValueError):
        bench_infer.percentile([], 50)


def test_time_calls_counts_and_warmup():
    n = [0]

    def fn():
        n[0] += 1

    samples = bench_infer.time_calls(fn, 30, 5)
    assert len(samples) == 30 and n[0] == 35
    assert all(isinstance(s, int) and s >= 0 for s in samples)


def test_summarize_and_format_table():
    s = bench_infer.summarize([1_000_000, 2_000_000, 3_000_000], batch=2)
    assert s["n"] == 3
    assert s["p50_ms"] == pytest.approx(2.0)
    assert s["mean_ms"] == pytest.approx(2.0)
    assert s["us_per_state"] == pytest.approx(1000.0)
    row = {"name": "numpy", "batch": 2, **s}
    table = bench_infer.format_table([row])
    lines = table.splitlines()
    assert len(lines) == 3
    for col in ("path", "p50 ms", "p90 ms", "p99 ms", "mean ms", "us/state"):
        assert col in lines[0]
    assert lines[2].startswith("numpy") and "2.0000" in lines[2]


def test_bench_numpy_tiny_net():
    cfg = tiny()
    net = Net(cfg, random_weights(cfg))
    for batch in (1, 4):
        row = bench_infer.bench_numpy(net, batch, 20, 3, "n")
        assert row["batch"] == batch and row["n"] == 20
        assert 0 < row["p50_ms"] <= row["p90_ms"] <= row["p99_ms"]


@pytest.mark.parametrize("cls", [bench_infer.FP16Net, bench_infer.Int8Net])
def test_variant_nets_track_fp32(cls):
    cfg = tiny()
    w = random_weights(cfg, 2)
    ref, var = Net(cfg, w), cls(cfg, w)
    acc = bench_infer.accuracy(ref, var, n=32)
    assert acc["max_dlogit"] > 0  # the quantisation is real
    assert acc["max_dlogit"] < 1.0
    assert acc["max_dvalue"] < 0.5
    assert 0.5 <= acc["top1_agree"] <= 1.0
    logits, value = var.forward(np.ones(cfg.n_in, np.float32))
    assert logits.shape == (cfg.n_actions,) and isinstance(value, float)


def test_bench_variants_rows():
    cfg = tiny()
    rows = bench_infer.bench_variants(cfg, random_weights(cfg), 10, 2)
    assert [(r["name"], r["batch"]) for r in rows] == [
        ("fp16-weights", 1),
        ("fp16-weights", 64),
        ("int8-weights", 1),
        ("int8-weights", 64),
    ]
    assert all("max_dlogit" in r for r in rows)


def test_missing_torch_is_skipped_gracefully(monkeypatch):
    def no_torch(name, *a, **k):
        raise ImportError(name)

    monkeypatch.setattr(importlib, "import_module", no_torch)
    assert bench_infer.import_torch() is None
    cfg = tiny()
    rows, skipped = bench_infer.torch_rows(cfg, random_weights(cfg), 10, 2)
    assert rows == [] and "torch not importable" in skipped[0]


def test_torch_without_gpu_skips_gpu(monkeypatch):
    class Cuda:
        @staticmethod
        def is_available():
            return False

    class FakeTorch:
        cuda = Cuda

    calls = []

    def fake_bench(torch, cfg, weights, device, batch, n, warmup):
        calls.append((device, batch))
        return {"name": f"torch-{device}", "batch": batch}

    monkeypatch.setattr(bench_infer, "import_torch", lambda: FakeTorch)
    monkeypatch.setattr(bench_infer, "bench_torch", fake_bench)
    cfg = tiny()
    rows, skipped = bench_infer.torch_rows(cfg, random_weights(cfg), 10, 2)
    assert calls == [("cpu", 1), ("cpu", 64)] and len(rows) == 2
    assert "cuda not available" in skipped[0]

    Cuda.is_available = staticmethod(lambda: True)
    calls.clear()
    rows, skipped = bench_infer.torch_rows(cfg, random_weights(cfg), 10, 2)
    assert calls == [("cpu", 1), ("cpu", 64), ("cuda", 1), ("cuda", 256)]
    assert skipped == []


def test_parse_args_enforces_minimums_and_defaults():
    a = bench_infer.parse_args([])
    assert (a.width, a.blocks, a.n_in, a.n_actions) == (256, 3, 128, 192)
    assert (a.calls, a.warmup, a.json, a.variants) == (2000, 200, None, False)
    with pytest.raises(SystemExit):
        bench_infer.parse_args(["--calls", "100"])
    with pytest.raises(SystemExit):
        bench_infer.parse_args(["--warmup", "10"])


def test_run_reports_counts_and_rows(monkeypatch):
    monkeypatch.setattr(bench_infer, "import_torch", lambda: None)
    args = argparse.Namespace(
        width=16, blocks=2, n_in=12, n_actions=7, calls=10, warmup=2, variants=True
    )
    res = bench_infer.run(args)
    cfg = tiny()
    assert res["params"] == param_count(cfg) and res["flops_per_state"] == flops(cfg)
    assert [r["name"] for r in res["rows"]][:2] == ["numpy", "numpy"]
    assert len(res["rows"]) == 6
    assert res["skipped"]


def test_main_prints_table_and_writes_json(monkeypatch, tmp_path, capsys):
    monkeypatch.setattr(bench_infer, "import_torch", lambda: None)
    out = tmp_path / "bench.json"
    argv = ["--width", "16", "--blocks", "1", "--n-in", "12", "--n-actions", "7"]
    argv += ["--variants", "--json", str(out)]
    assert bench_infer.main(argv) == 0
    text = capsys.readouterr().out
    assert "params=" in text and "flops/state=" in text and "p99 ms" in text
    assert "int8-weights B=64: max|dlogit|" in text
    assert "skipped: torch not importable" in text
    data = json.loads(out.read_text())
    assert data["config"]["width"] == 16 and data["rows"][0]["name"] == "numpy"


def test_python_dash_m_entry_point(monkeypatch, capsys):
    def no_torch(name, *args):
        raise ImportError(name)

    monkeypatch.setattr(importlib, "import_module", no_torch)
    argv = ["bench_infer", "--width", "16", "--blocks", "1", "--n-in", "12", "--n-actions", "7"]
    monkeypatch.setattr(sys, "argv", argv)
    monkeypatch.delitem(sys.modules, "az.bench_infer")
    with pytest.raises(SystemExit) as exc:
        runpy.run_module("az.bench_infer", run_name="__main__")
    assert exc.value.code == 0
    assert "params=" in capsys.readouterr().out


def test_module_public_names():
    assert np.float32(-1e9) == azinfer.MASK_FILL
    assert azinfer.ACTIVATIONS == ("relu", "silu")
