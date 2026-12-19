"""The whole loop, tiny: behaviour cloning, self-play, training, evaluation, promotion."""

import csv
import json

import pytest

from az import macro
from live import azinfer

pytest.importorskip("torch")
loop = pytest.importorskip("az.loop")


def tiny(root):
    return loop.LoopConfig(
        root=str(root),
        iterations=1,
        workers=2,
        episodes=2,
        bc_episodes=2,
        sims=8,
        eval_sims=8,
        eval_seeds=2,
        width=16,
        blocks=1,
        bc_steps=40,
        steps=20,
        device="cpu",
    )


@pytest.mark.slow
def test_a_tiny_loop_runs_end_to_end_and_leaves_its_artifacts(tmp_path, capsys):
    assert loop.run(tiny(tmp_path)) == 0
    out = capsys.readouterr().out
    assert "iteration 1:" in out and "best macro-world plan" in out
    rows = list(csv.DictReader((tmp_path / "loop.csv").open()))
    assert [r["iteration"] for r in rows] == ["0", "1"]
    assert rows[0]["promoted"] == "1"
    assert (tmp_path / "train.csv").exists() and (tmp_path / "config.json").exists()
    npz = tmp_path / "ckpt" / "net0.npz"
    net = azinfer.Net.from_npz(npz)
    assert net.cfg.n_in == macro.N_FEATURES and net.cfg.n_actions == macro.N_ACTIONS
    assert json.loads((tmp_path / "config.json").read_text())["workers"] == 2
    assert list((tmp_path / "replay").glob("*.npz"))


def test_the_loop_refuses_to_start_on_a_nearly_full_disk(tmp_path, monkeypatch, capsys):
    monkeypatch.setattr(loop.replay, "disk_ok", lambda *_a, **_k: False)
    assert loop.run(tiny(tmp_path)) == 2
    assert "6 GiB" in capsys.readouterr().err


def test_split_tasks_gives_every_worker_a_distinct_seed():
    tasks = loop.split_tasks({"x": 1}, 4, 10, seed=3)
    assert [t["worker"] for t in tasks] == [0, 1, 2, 3]
    assert len({t["seed"] for t in tasks}) == 4 and all(t["episodes"] == 2 for t in tasks)


def test_main_parses_every_config_field(tmp_path, monkeypatch):
    seen = {}
    monkeypatch.setattr(loop, "run", lambda cfg: seen.setdefault("cfg", cfg) and 0)
    assert loop.main(["--root", str(tmp_path), "--workers", "3", "--margin", "0.05"]) == 0
    assert seen["cfg"].workers == 3 and seen["cfg"].margin == 0.05
