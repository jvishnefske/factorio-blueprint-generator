"""Training on replay shards with torch (CPU in CI; the Vega through ROCm when present)."""

import numpy as np
import pytest

from az import macro, replay
from live import azinfer

torch = pytest.importorskip("torch")
train = pytest.importorskip("az.train")
AZNet = pytest.importorskip("az.model").AZNet

N_IN, N_ACT = 20, 6


def synthetic(n=400, seed=0):
    """Features whose last N_ACT columns are the mask; the best action is a function of x."""
    rng = np.random.default_rng(seed)
    x = rng.normal(size=(n, N_IN)).astype(np.float32)
    mask = rng.random((n, N_ACT)) < 0.8
    mask[:, 0] = True
    x[:, -N_ACT:] = mask
    score = x[:, :N_ACT] + np.where(mask, 0.0, -9.0)
    pi = np.zeros((n, N_ACT), dtype=np.float32)
    pi[np.arange(n), score.argmax(axis=1)] = 1.0
    value = (-np.abs(x[:, 0]) / 3).clip(-1, 0).astype(np.float32)
    return x, pi, value


def tiny_model():
    return AZNet(azinfer.NetConfig(n_in=N_IN, n_actions=N_ACT, width=32, n_blocks=2))


def test_training_lowers_both_losses_and_learns_the_policy():
    x, pi, v = synthetic()
    torch.manual_seed(0)
    model = tiny_model()
    dev = train.pick_device("cpu")
    before = train.train(model, x, pi, v, train.TrainConfig(steps=1, warmup=0), dev)
    after = train.train(model, x, pi, v, train.TrainConfig(steps=300, lr=3e-3), dev)
    assert after["policy_loss"] < before["policy_loss"] * 0.6
    assert after["value_loss"] < before["value_loss"]
    assert after["agree"] > 0.8 and after["val_agree"] > 0.7
    assert after["n_val"] == 20 and after["n_train"] == 380


def test_the_masked_policy_never_puts_probability_on_an_illegal_action():
    x, pi, v = synthetic(64)
    model = tiny_model()
    xt = torch.as_tensor(x)
    mask = xt[:, -N_ACT:] > 0.5
    logits, _ = model(xt, mask)
    probs = torch.softmax(logits, -1)
    assert float(probs[~mask].max().detach()) < 1e-6


def test_split_and_device_choice():
    tr, va = train.split(100, 0.1, seed=1)
    assert len(tr) == 90 and len(va) == 10 and not set(tr) & set(va)
    tr, va = train.split(10, 0.5, seed=1)
    assert len(tr) == 10 and len(va) == 0  # too few samples to hold any out
    assert train.pick_device("cpu").type == "cpu"
    assert train.pick_device("auto").type in ("cpu", "cuda")


def test_training_writes_the_csv_log_and_save_exports_a_matching_npz(tmp_path):
    x, pi, v = synthetic(120)
    model = tiny_model()
    log = replay.CsvLog(tmp_path / "t.csv", train.TRAIN_FIELDS)
    train.train(model, x, pi, v, train.TrainConfig(steps=60, val_frac=0.0), "cpu", log, tag="t")
    lines = (tmp_path / "t.csv").read_text().splitlines()
    assert lines[0].startswith("tag,step") and len(lines) >= 3
    npz = train.save(model, tmp_path / "ck", "net", {"iteration": 3})
    assert npz.exists() and (tmp_path / "ck" / "net.pt").exists()
    net = azinfer.Net.from_npz(npz)
    model.eval()
    with torch.no_grad():
        want_logits, want_value = model(torch.as_tensor(x[:5]))
    got_logits, got_value = net.forward(x[:5])
    assert np.allclose(got_logits, want_logits.numpy(), atol=1e-4)
    assert np.allclose(got_value, want_value.numpy(), atol=1e-4)


def test_the_macro_feature_layout_matches_the_masks_the_trainer_slices():
    cfg = azinfer.NetConfig(n_in=macro.N_FEATURES, n_actions=macro.N_ACTIONS, width=16, n_blocks=1)
    assert cfg.n_in - cfg.n_actions == macro.N_STATE_FEATURES
