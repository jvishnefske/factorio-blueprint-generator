"""az/traces/run.py: the ledger report and the CLI dispatch."""

from __future__ import annotations

import json

import pytest

from az.traces import epochs, run


def ledger_with_two_epochs(path):
    led = epochs.EpochLedger(path)
    led.append("seed-chosen", 1, 11, draws=[])
    led.append("collect-done", 1, 11, traces=[], added=6, complete=4)
    led.append(
        "signal",
        1,
        11,
        verdicts={"a|b": "NO-SIGNAL"},
        skill_vs_best_null={},
        passing=[],
        n_train_seeds=1,
    )
    led.append("no-signal", 1, 11, reason="nothing passed", verdicts={}, skill_vs_best_null={})
    led.append("epoch-done", 1, 11, trained=False, wall_s=3.0)
    led.append("seed-chosen", 2, 22, draws=[])
    led.append("collect-done", 2, 22, traces=[], added=5, complete=5)
    led.append(
        "signal",
        2,
        22,
        verdicts={"L4|az172-v1": "SIGNAL"},
        skill_vs_best_null={},
        passing=[["L4_step_recovered", "az172-v1"]],
        n_train_seeds=2,
    )
    head = {"heldout_loss": 0.5, "prev_heldout_loss": 0.7, "const_heldout_loss": 0.69}
    head.update(improved_vs_prev=True, beats_const=True)
    led.append("train", 2, 22, metrics={"aux:L4": head})
    led.append("epoch-done", 2, 22, trained=True, wall_s=9.0)
    return led


def test_report_rows_and_table(tmp_path):
    led = ledger_with_two_epochs(tmp_path / "e.jsonl")
    rows = run.report_rows(led.records())
    assert [r["seed"] for r in rows] == [11, 22]
    assert rows[0]["trained"] is False
    assert rows[0]["note"] == "nothing passed"
    assert rows[1]["trained"]
    assert rows[1]["heads"]["aux:L4"]["beats_const"]
    text = run.format_report(rows)
    assert "NO-SIGNAL" in text
    assert "L4_step_recovered|az172-v1" in text
    assert "aux:L4:0.500+" in text


def test_cli_report_and_dispatch(tmp_path, monkeypatch, capsys):
    from factorio_bot import safepath

    monkeypatch.setattr(run, "SCRATCH_ROOT", str(tmp_path))
    monkeypatch.setattr(safepath, "SCRATCH_ROOT", str(tmp_path))
    root = tmp_path / "r"
    ledger_with_two_epochs(root / "epochs.jsonl")
    assert run.main(["report", "--root", str(root)]) == 0
    assert "NO-SIGNAL" in capsys.readouterr().out
    called = {}
    monkeypatch.setattr(run.epochs, "run_epochs", lambda cfg, n: called.update(n=n, w=cfg.workers))
    lan = tmp_path / "lan"
    code = str(tmp_path / "c")
    argv = ["epochs", "--root", str(root), "--lan-root", str(lan), "--code", code]
    assert run.main([*argv, "--epochs", "3", "--workers", "2"]) == 0
    assert called == {"n": 3, "w": 2}
    monkeypatch.setattr(run.epochs, "default_screen", lambda cfg: lambda s: (True, "ok"))
    capsys.readouterr()
    assert (
        run.main(["next-seed", "--root", str(root), "--lan-root", str(lan), "--code", str(lan)])
        == 0
    )
    chosen = json.loads(capsys.readouterr().out)
    assert chosen["seed"] not in (11, 22)
    assert chosen["draws"][-1]["accepted"]
    with pytest.raises(SystemExit) as exc:
        run.main(["epochs", "--root", str(root)])
    assert exc.value.code == 2


def test_cli_check_scores_a_net_on_the_held_out_traces(tmp_path, monkeypatch, capsys):
    import numpy as np

    from az import macro
    from az.traces import jobs
    from factorio_bot import safepath
    from live import azinfer
    from tests.traces_fixtures import make_trace

    monkeypatch.setattr(run, "SCRATCH_ROOT", str(tmp_path))
    monkeypatch.setattr(safepath, "SCRATCH_ROOT", str(tmp_path))
    root = tmp_path / "r"
    seed = 424242
    held = (seed,)
    monkeypatch.setattr(run.epochs.seeds, "HELD_OUT", held)
    make_trace(root / "corpus", seed, 0, n_steps=30, role="heldout", entities="random")
    jobs.rebuild_index(root / "corpus", root / "corpus-index.jsonl")
    cfg = azinfer.NetConfig(n_in=macro.N_FEATURES, n_actions=macro.N_ACTIONS, width=8, n_blocks=1)
    rng = np.random.default_rng(0)
    weights = {
        k: rng.normal(size=s).astype(np.float32) for k, s in azinfer.weight_shapes(cfg).items()
    }
    azinfer.save_npz(tmp_path / "n.npz", cfg, weights)
    with pytest.raises(SystemExit):
        run.main(["check", "--root", str(root)])
    assert run.main(["check", "--root", str(root), "--npz", str(tmp_path / "n.npz")]) == 0
    out = json.loads(capsys.readouterr().out)
    assert out["heldout_seeds"] == [seed]
    assert out["outcome_to_go"]["n_traces"] == 1
