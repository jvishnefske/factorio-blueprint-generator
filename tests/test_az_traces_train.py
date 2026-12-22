"""az/traces/train.py: the multi-head trainer on a synthetic dataset (torch; offline only)."""

from __future__ import annotations

import importlib
import json

import numpy as np
import pytest

from az import macro
from az.traces import dataset as ds_mod
from live.azinfer import Net

torch = pytest.importorskip("torch")  # the CPU wheel is in CI's az-torch job, not the fast one
T = importlib.import_module("az.traces.train")

N_IN, N_ACT = macro.N_FEATURES, macro.N_ACTIONS


def make_x(rng, n, legal=None):
    x = rng.normal(size=(n, N_IN)).astype(np.float32)
    mask = np.zeros((n, N_ACT), dtype=np.float32)
    mask[:, :6] = 1.0 if legal is None else legal
    x[:, -N_ACT:] = mask
    return x


def head(kind, family, dim, classes=(), targets=()):
    return {
        "kind": kind,
        "family": family,
        "classes": list(classes),
        "dim": dim,
        "targets": list(targets),
    }


def make_ds(seed=0, learnable=True, with_aux=True):
    rng = np.random.default_rng(seed)
    w = rng.normal(size=N_IN - N_ACT).astype(np.float32)
    arrays, heads = {}, {}

    def split(name, n, y_of):
        x = make_x(rng, n)
        arrays[f"train.{name}.x"] = x
        arrays[f"train.{name}.y"] = y_of(x)
        arrays[f"train.{name}.mask"] = np.ones(arrays[f"train.{name}.y"].shape, dtype=bool)
        xt = make_x(rng, n // 2)
        arrays[f"heldout.{name}.x"] = xt
        arrays[f"heldout.{name}.y"] = y_of(xt)
        arrays[f"heldout.{name}.mask"] = np.ones(arrays[f"heldout.{name}.y"].shape, dtype=bool)

    def value(x):
        s = x[:, : N_IN - N_ACT] @ w if learnable else rng.normal(size=len(x)) * 10
        return np.clip(-0.5 + 0.1 * np.tanh(s), -1, 0).astype(np.float32)

    split("value", 400, value)
    heads["value"] = {
        "kind": "value",
        "family": "L2_to_end",
        "classes": [],
        "dim": 1,
        "targets": [],
    }

    def policy(x):
        return (np.argmax(x[:, :6], axis=1) if learnable else rng.integers(0, 6, len(x))).astype(
            np.int64
        )

    split("policy", 400, policy)
    heads["policy"] = {
        "kind": "policy",
        "family": "L1_macro",
        "classes": [],
        "dim": N_ACT,
        "targets": [],
    }
    if with_aux:
        split(
            "aux:L3_next_inventory",
            300,
            lambda x: np.stack([x[:, 7] * 3 + 2, x[:, 8]], 1).astype(np.float32),
        )
        heads["aux:L3_next_inventory"] = head("regress", "L3_next_inventory", 2, targets=["a", "b"])
        split("aux:L4_step_recovered", 300, lambda x: (x[:, 9] > 0).astype(np.int64))
        heads["aux:L4_step_recovered"] = head("class", "L4_step_recovered", 1, ["no", "yes"])
    meta = {
        "extractor": "az172-v1",
        "n_in": N_IN,
        "n_actions": N_ACT,
        "heads": heads,
        "train_seeds": [1, 2],
        "heldout_seeds": [9],
        "train_traces": ["a", "b"],
        "heldout_traces": ["h"],
    }
    return {"meta": meta, "arrays": arrays}


SMALL = T.Settings(steps=150, batch=64, lr=2e-3, width=32, blocks=1)


def test_lr_schedule_warms_up_then_decays():
    assert T.lr_at(0, 100, 1.0, 10) == pytest.approx(0.1)
    assert T.lr_at(9, 100, 1.0, 10) == pytest.approx(1.0)
    assert T.lr_at(99, 100, 1.0, 10) < 0.2
    assert T.pick_device("cpu").type == "cpu"
    assert T.pick_device("auto").type in ("cpu", "cuda")


def test_training_learns_every_head_and_beats_the_constant():
    ds = make_ds()
    model, metrics = T.train_epoch(ds, SMALL, device="cpu", log=lambda m: None)
    heads = metrics["heads"]
    assert set(heads) == {"value", "policy", "aux:L3_next_inventory", "aux:L4_step_recovered"}
    for name, h in heads.items():
        assert h["beats_const"], (name, h)
        assert h["heldout_loss"] < h["prev_heldout_loss"]  # better than the fresh net
        assert h["n_train"] > 0
        assert h["n_heldout"] > 0
    assert heads["policy"]["heldout_acc"] > 0.4
    assert heads["aux:L4_step_recovered"]["heldout_acc"] > 0.7
    assert metrics["settings"]["steps"] == 150
    assert metrics["device"] == "cpu"


def test_noise_labels_do_not_beat_the_constant():
    ds = make_ds(learnable=False, with_aux=False)
    _, metrics = T.train_epoch(
        ds,
        T.Settings(steps=100, batch=64, lr=2e-3, width=32, blocks=1),
        device="cpu",
        log=lambda m: None,
    )
    assert not metrics["heads"]["policy"]["beats_const"]


def test_export_loads_in_the_runtime_net_and_matches_torch(tmp_path):
    ds = make_ds()
    model, metrics = T.train_epoch(ds, SMALL, device="cpu", log=lambda m: None)
    path = tmp_path / "e.npz"
    T.export(model, path, {"epoch": 1}, metrics["stats"])
    net = Net.from_npz(path)  # the numpy runtime ignores the auxiliary arrays
    x = ds["arrays"]["heldout.policy.x"][:5]
    mask = x[:, -N_ACT:] > 0.5
    with torch.no_grad():
        logits, value = model(torch.as_tensor(x), torch.as_tensor(mask))
    for i in range(5):
        _, v = net.forward(x[i], mask[i])
        assert float(v) == pytest.approx(float(value[i]), abs=1e-4)
    with np.load(path, allow_pickle=False) as z:
        assert "aux.aux__L4_step_recovered.w" in z.files
        assert "aux.aux__L3_next_inventory.mu" in z.files
        assert json.loads(str(z["trace_meta"]))["epoch"] == 1


def test_warm_start_continues_from_the_previous_weights(tmp_path):
    ds = make_ds()
    m1, met1 = T.train_epoch(ds, SMALL, device="cpu", log=lambda m: None)
    prev = tmp_path / "prev.npz"
    T.export(m1, prev, {}, met1["stats"])
    m2, met2 = T.train_epoch(
        ds,
        T.Settings(steps=5, batch=64, lr=1e-6, width=32, blocks=1),
        init=prev,
        device="cpu",
        log=lambda m: None,
    )
    assert met2["warm_start"]
    a, b = m1.numpy_weights(), m2.numpy_weights()
    assert all(np.allclose(a[k], b[k], atol=1e-3) for k in a)  # a tiny lr barely moves them
    # a net warm-started from the old weights starts where the old net ended
    h = met2["heads"]["value"]
    assert h["prev_heldout_loss"] == pytest.approx(met1["heads"]["value"]["heldout_loss"], rel=0.05)


def test_a_dataset_without_rows_is_refused():
    ds = make_ds()
    ds["arrays"] = {}
    ds["meta"]["heads"] = {}
    with pytest.raises(ValueError, match="no trainable head"):
        T.train_epoch(ds, SMALL, device="cpu", log=lambda m: None)


def test_main_writes_checkpoint_npz_and_metrics(tmp_path, monkeypatch):
    from factorio_bot import safepath

    monkeypatch.setattr(T, "SCRATCH_ROOT", str(tmp_path))
    monkeypatch.setattr(safepath, "SCRATCH_ROOT", str(tmp_path))
    ds_path = ds_mod.save(make_ds(), tmp_path / "ds" / "d.npz")
    out = tmp_path / "out"
    common = ["--dataset", str(ds_path), "--out", str(out), "--device", "cpu"]
    rc = T.main(
        [*common, "--name", "epoch-01", "--steps", "20", "--epoch", "1", "--data-seed", "77"]
    )
    assert rc == 0
    files = {p.name for p in out.iterdir()}
    assert files == {"epoch-01.npz", "epoch-01.pt", "epoch-01.metrics.json"}
    metrics = json.loads((out / "epoch-01.metrics.json").read_text())
    assert metrics["meta"]["epoch"] == 1
    assert metrics["meta"]["seed"] == 77
    init = str(out / "epoch-01.npz")
    rc = T.main([*common, "--name", "epoch-02", "--steps", "10", "--init", init])
    assert rc == 0
    assert json.loads((out / "epoch-02.metrics.json").read_text())["warm_start"]


def test_main_rejects_a_checkpoint_name_that_escapes_the_out_directory(tmp_path, monkeypatch):
    from az.traces import format as fmt
    from factorio_bot import safepath

    monkeypatch.setattr(T, "SCRATCH_ROOT", str(tmp_path))
    monkeypatch.setattr(safepath, "SCRATCH_ROOT", str(tmp_path))
    ds_path = ds_mod.save(make_ds(), tmp_path / "ds" / "d.npz")
    argv = ["--dataset", str(ds_path), "--out", str(tmp_path / "out"), "--device", "cpu"]
    with pytest.raises(fmt.TraceError):
        T.main([*argv, "--name", "../evil"])
    assert not (tmp_path / "evil.npz").exists()


def _drop_head(ds: dict, name: str) -> dict:
    return {
        "meta": {
            **ds["meta"],
            "heads": {k: v for k, v in ds["meta"]["heads"].items() if k != name},
        },
        "arrays": {
            k: v
            for k, v in ds["arrays"].items()
            if not k.endswith(f".{name}.x")
            and not k.endswith(f".{name}.y")
            and not k.endswith(f".{name}.mask")
        },
    }


def _value_mse(model, ds: dict) -> float:
    x = torch.as_tensor(ds["arrays"]["heldout.value.x"])
    y = torch.as_tensor(ds["arrays"]["heldout.value.y"])
    model.eval()
    with torch.no_grad():
        pred = torch.tanh(model.val(model.trunk(x))).squeeze(-1)
    return float(((pred - y) ** 2).mean())


def test_init_has_value_checks_trace_meta(tmp_path):
    assert not T._init_has_value(None)
    assert not T._init_has_value(tmp_path / "missing.npz")
    bare = tmp_path / "bare.npz"
    np.savez(bare, a=np.array([1.0]))
    assert not T._init_has_value(bare)
    no_val = tmp_path / "no_val.npz"
    np.savez(no_val, trace_meta=np.array(json.dumps({"heads": {"policy": {}}})))
    assert not T._init_has_value(no_val)
    with_val = tmp_path / "with_val.npz"
    np.savez(with_val, trace_meta=np.array(json.dumps({"heads": {"value": {}}})))
    assert T._init_has_value(with_val)
    preserved = tmp_path / "preserved.npz"
    np.savez(preserved, trace_meta=np.array(json.dumps({"preserved_heads": ["value"]})))
    assert T._init_has_value(preserved)


def test_value_head_preserved_when_value_drops_out(tmp_path):
    ds = make_ds(seed=3)
    # Epoch 1: train value + aux (policy absent, mirroring docs/AZ-TRACES.md epoch 2)
    ds_ep1 = _drop_head(ds, "policy")
    m1, met1 = T.train_epoch(ds_ep1, SMALL, device="cpu", log=lambda m: None)
    assert not met1["value_preserved"]
    ep1_mse = _value_mse(m1, ds)
    prev = tmp_path / "ep1.npz"
    T.export(m1, prev, {"heads": ds_ep1["meta"]["heads"]}, met1["stats"])

    # Epoch 2: value drops out, policy + aux train on the shared trunk
    ds_ep2 = _drop_head(ds, "value")
    unprotected_cfg = T.Settings(
        steps=250, batch=64, lr=3e-3, width=32, blocks=1, value_preserve_weight=0.0
    )
    m_drift, met_drift = T.train_epoch(
        ds_ep2, unprotected_cfg, init=prev, device="cpu", log=lambda m: None
    )
    assert not met_drift["value_preserved"]
    drift_mse = _value_mse(m_drift, ds)

    preserved_cfg = T.Settings(
        steps=250, batch=64, lr=3e-3, width=32, blocks=1, value_preserve_weight=5.0
    )
    m_keep, met_keep = T.train_epoch(
        ds_ep2, preserved_cfg, init=prev, device="cpu", log=lambda m: None
    )
    assert met_keep["value_preserved"]
    assert met_keep["value_preserve_mse"] < 0.01
    keep_mse = _value_mse(m_keep, ds)
    # Unprotected shared trunk drifts; LwF keeps value intact while policy learns
    assert keep_mse < drift_mse * 0.25
    assert keep_mse < ep1_mse * 2.0
    assert met_keep["heads"]["policy"]["beats_const"]
    assert met_keep["heads"]["policy"]["heldout_acc"] > 0.4


def test_value_preservation_chains_across_consecutive_no_value_epochs(tmp_path, monkeypatch):
    from factorio_bot import safepath

    monkeypatch.setattr(T, "SCRATCH_ROOT", str(tmp_path))
    monkeypatch.setattr(safepath, "SCRATCH_ROOT", str(tmp_path))
    ds = make_ds(seed=4)
    p1 = ds_mod.save(ds, tmp_path / "ds" / "ep1.npz")
    p2 = ds_mod.save(_drop_head(ds, "value"), tmp_path / "ds" / "ep2.npz")
    out = tmp_path / "out"
    base = ["--out", str(out), "--device", "cpu", "--steps", "10"]

    assert T.main(["--dataset", str(p1), *base, "--name", "epoch-01", "--epoch", "1"]) == 0
    m1 = json.loads((out / "epoch-01.metrics.json").read_text())
    assert not m1["value_preserved"] and m1["meta"]["preserved_heads"] == []

    assert (
        T.main(
            [
                "--dataset",
                str(p2),
                *base,
                "--name",
                "epoch-02",
                "--epoch",
                "2",
                "--init",
                str(out / "epoch-01.npz"),
            ]
        )
        == 0
    )
    m2 = json.loads((out / "epoch-02.metrics.json").read_text())
    assert m2["value_preserved"] and m2["meta"]["preserved_heads"] == ["value"]

    assert (
        T.main(
            [
                "--dataset",
                str(p2),
                *base,
                "--name",
                "epoch-03",
                "--epoch",
                "3",
                "--init",
                str(out / "epoch-02.npz"),
            ]
        )
        == 0
    )
    m3 = json.loads((out / "epoch-03.metrics.json").read_text())
    assert m3["value_preserved"] and m3["meta"]["preserved_heads"] == ["value"]
