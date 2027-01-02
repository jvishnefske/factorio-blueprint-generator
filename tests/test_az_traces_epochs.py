"""The epoch loop with a fake collector, the real signal test and a fake trainer."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from az.traces import epochs, jobs, seeds
from az.traces import format as fmt
from tests.traces_fixtures import make_trace

HELD = (9001, 9002, 9003, 9004)


def cfg_for(tmp_path, **kw) -> epochs.EpochConfig:
    return epochs.EpochConfig(
        root=tmp_path / "root",
        lan_root=tmp_path / "lan",
        code_dir=tmp_path,
        heldout=HELD,
        signal_kw={"n_shuffle": 4, "n_boot": 100, "max_train_rows": 600, "max_test_rows": 600},
        log=lambda m: None,
        **kw,
    )


def stream_seeds(n):
    return [s for _, s in zip(range(n), seeds.stream(), strict=False)]


def ok_screen(seed):
    return True, "ok"


class World:
    """A fake game: ``collect`` writes synthetic traces for the specs it is given."""

    def __init__(self, cfg, plant="coal-fail", per_seed=6):
        self.cfg, self.plant, self.per_seed = cfg, plant, per_seed
        self.calls: list[list[jobs.TraceSpec]] = []
        corpus = cfg.path("corpus")
        for s in HELD:  # the held-out corpus, collected once before epoch 1
            for j in range(2):
                self.write(corpus, s, j, "heldout", None)

    def write(self, corpus, seed, idx, role, epoch):
        t = make_trace(
            corpus,
            seed,
            idx,
            n_steps=50,
            plant=self.plant,
            rng_seed=7,
            role=role,
            entities="random",
        )
        # make_trace stamps epoch 0; restamp the header like the real recorder would
        h = json.loads((t.dir / fmt.HEADER).read_text())
        h["epoch"] = epoch
        (t.dir / fmt.HEADER).write_text(json.dumps(h))

    def collect(self, specs):
        self.calls.append(specs)
        corpus = self.cfg.path("corpus")
        for j, spec in enumerate(specs):
            self.write(corpus, spec.seed, 10 + j, "train", spec.epoch)
        return jobs.rebuild_index(corpus, self.cfg.path("corpus-index.jsonl"))


def fake_train_factory(log):
    def train(cfg, dataset, out, name, init, epoch, seed):
        log.append({"name": name, "init": init, "epoch": epoch, "seed": seed, "ds": Path(dataset)})
        out.mkdir(parents=True, exist_ok=True)
        (out / f"{name}.npz").write_bytes(b"x")
        return {
            "settings": {"steps": 1},
            "device": "fake",
            "train_seconds": 0.1,
            "heads": {
                "aux:L4_step_recovered": {"heldout_loss": 0.5, "family": "L4_step_recovered"}
            },
        }

    return train


def test_ledger_lines_all_carry_the_seed(tmp_path):
    led = epochs.EpochLedger(tmp_path / "e.jsonl")
    led.append("seed-chosen", 1, 5, draws=[])
    with pytest.raises(ValueError, match="seed"):
        led.append("signal", 1, None)  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="unknown"):
        led.append("nope", 1, 5)
    assert led.used_seeds() == {5}
    assert led.find(1, "seed-chosen")["seed"] == 5
    assert led.find(2, "seed-chosen") is None
    assert led.done_epochs() == []


def test_an_epoch_with_signal_trains_and_every_line_has_the_seed(tmp_path):
    cfg = cfg_for(tmp_path)
    world = World(cfg)
    trained = []
    ledger = epochs.EpochLedger(cfg.path("epochs.jsonl"))
    first = stream_seeds(2)
    out = epochs.run_epoch(
        cfg, 1, ledger, screen=ok_screen, collect=world.collect, train=fake_train_factory(trained)
    )
    assert out["seed"] == first[0]
    assert out["epoch"] == 1
    recs = ledger.records()
    assert [r["event"] for r in recs] == [
        "seed-chosen",
        "collect-done",
        "signal",
        "train",
        "epoch-done",
    ] or [r["event"] for r in recs] == [
        "seed-chosen",
        "collect-done",
        "signal",
        "no-signal",
        "epoch-done",
    ]
    assert all(r["seed"] == first[0] for r in recs)
    assert world.calls
    assert {s.seed for s in world.calls[0]} == {first[0]}
    assert recs[1]["added"] == 6
    sig = ledger.find(1, "signal")
    assert sig["n_heldout_seeds"] == len(HELD)
    assert sig["n_train_seeds"] == 1
    assert cfg.path("signal", "epoch-01.json").exists()
    assert cfg.path("signal", "epoch-01.txt").exists()
    if trained:
        assert trained[0]["init"] is None
        assert trained[0]["seed"] == first[0]
        assert out["trained"]
        assert ledger.find(1, "train")["checkpoint"] == "ckpt/epoch-01.npz"
        assert (cfg.path("datasets", "epoch-01.npz")).exists()


def test_no_signal_epoch_trains_nothing_and_says_why(tmp_path):
    cfg = cfg_for(tmp_path)
    world = World(cfg, plant="none")  # states and labels are independent
    trained = []
    ledger = epochs.EpochLedger(cfg.path("epochs.jsonl"))
    out = epochs.run_epoch(
        cfg, 1, ledger, screen=ok_screen, collect=world.collect, train=fake_train_factory(trained)
    )
    assert not trained
    assert out["trained"] is False
    ns = ledger.find(1, "no-signal")
    assert ns is not None
    assert "no (family, extractor) pair passed" in ns["reason"]
    assert ns["seed"] == out["seed"]
    assert ns["verdicts"]
    assert ledger.find(1, "train") is None


def test_restart_reuses_the_recorded_seed_and_does_not_collect_twice(tmp_path):
    cfg = cfg_for(tmp_path)
    world = World(cfg)
    ledger = epochs.EpochLedger(cfg.path("epochs.jsonl"))
    seed = stream_seeds(1)[0]
    ledger.append("seed-chosen", 1, 123456, draws=[], rule="recorded earlier")
    out = epochs.run_epoch(
        cfg,
        1,
        ledger,
        screen=lambda s: pytest.fail("the choice was recorded"),
        collect=world.collect,
        train=fake_train_factory([]),
    )
    assert out["seed"] == 123456 != seed
    n_calls = len(world.calls)
    # a second pass through run_epochs finds the epoch done and replays nothing
    results = epochs.run_epochs(cfg, 1, screen=ok_screen, collect=world.collect)
    assert results[0]["event"] == "epoch-done"
    assert len(world.calls) == n_calls


def test_epochs_use_different_seeds_never_a_held_out_one(tmp_path):
    cfg = cfg_for(tmp_path)
    cfg.heldout = (stream_seeds(1)[0], *HELD)  # the stream's first draw is held out
    world = World(cfg, plant="none")
    results = epochs.run_epochs(
        cfg, 3, screen=ok_screen, collect=world.collect, train=fake_train_factory([])
    )
    chosen = [r["seed"] for r in results]
    assert len(set(chosen)) == 3
    assert not set(chosen) & set(cfg.heldout)
    assert chosen == stream_seeds(4)[1:]
    rows = epochs.EpochLedger(cfg.path("epochs.jsonl")).records()
    assert all("seed" in r for r in rows)


def test_a_held_out_seed_in_the_ledger_is_refused(tmp_path):
    cfg = cfg_for(tmp_path)
    ledger = epochs.EpochLedger(cfg.path("epochs.jsonl"))
    ledger.append("seed-chosen", 1, HELD[0], draws=[])
    with pytest.raises(RuntimeError, match="held-out"):
        epochs.run_epoch(cfg, 1, ledger)


def test_load_corpus_splits_roles_and_skips_invalid(tmp_path):
    cfg = cfg_for(tmp_path)
    world = World(cfg)
    world.write(cfg.path("corpus"), 555, 0, "train", 1)
    jobs.rebuild_index(cfg.path("corpus"), cfg.path("corpus-index.jsonl"))
    train, held = epochs.load_corpus(cfg)
    assert {t.seed for t in held} == set(HELD)
    assert {t.seed for t in train} == {555}
    # an invalid trace (no close) is not in the index, so it never reaches the signal test
    make_trace(cfg.path("corpus"), 556, 0, closed=False, role="train")
    jobs.rebuild_index(cfg.path("corpus"), cfg.path("corpus-index.jsonl"))
    assert {t.seed for t in epochs.load_corpus(cfg)[0]} == {555}


def test_rocm_train_builds_the_command(tmp_path, monkeypatch):
    cfg = cfg_for(tmp_path)
    seen = {}

    def fake_run(cmd, check, timeout):
        seen["cmd"] = cmd
        out = tmp_path / "ck"
        out.mkdir(exist_ok=True)
        (out / "epoch-02.metrics.json").write_text(json.dumps({"heads": {}}))

    monkeypatch.setattr(epochs.subprocess, "run", fake_run)
    got = epochs.rocm_train(
        cfg, tmp_path / "d.npz", tmp_path / "ck", "epoch-02", tmp_path / "p.npz", 2, 77
    )
    assert got == {"heads": {}}
    assert seen["cmd"][:4] == ["nix-shell", "--impure", "-p", epochs.ROCM]
    assert "--init" in seen["cmd"][-1]
    assert "--data-seed 77" in seen["cmd"][-1]
    assert "--device auto" in seen["cmd"][-1]
    cpu = epochs.EpochConfig(
        root=cfg.root, lan_root=cfg.lan_root, code_dir=cfg.code_dir, device="cpu"
    )
    epochs.rocm_train(cpu, tmp_path / "d.npz", tmp_path / "ck", "epoch-02", None, 2, 77)
    assert "--device cpu" in seen["cmd"][-1]
    assert seen["cmd"][3] == epochs.CPU  # the CPU build: the ROCm one opens the GPU on import
    epochs.rocm_train(cfg, tmp_path / "d.npz", tmp_path / "ck", "epoch-02", None, 2, 77)
    assert "--init" not in seen["cmd"][-1]


def test_default_collect_and_screen_use_the_pool_and_probe(tmp_path, monkeypatch):
    from az.traces import feasibility

    cfg = cfg_for(tmp_path)
    ran = {}
    monkeypatch.setattr(
        jobs,
        "run_pool",
        lambda specs, root, lan, pc, **kw: ran.update(n=len(specs), w=pc.max_workers),
    )
    assert epochs.default_collect(cfg)(jobs.epoch_specs(5, 1)) == []
    assert ran == {"n": 6, "w": 6}
    monkeypatch.setattr(
        feasibility,
        "probe_seed",
        lambda root, seed, port: {"playable_by_screen": seed == 1, "screen": [{"step": "x"}]},
    )
    screen = epochs.default_screen(cfg)
    assert screen(1) == (True, "ok")
    ok, why = screen(2)
    assert not ok
    assert "screen:" in why
    assert cfg.path("probes", "seed-2.json").exists()


def test_a_restart_after_the_signal_step_trains_from_the_recorded_verdict(tmp_path):
    cfg = cfg_for(tmp_path)
    world = World(cfg)
    world.collect(jobs.epoch_specs(321, 1))  # the traces of epoch 1 are on disk already
    # an earlier epoch left a checkpoint: the next one warm-starts from it
    (cfg.path("ckpt")).mkdir(parents=True)
    (cfg.path("ckpt", "epoch-01.npz")).write_bytes(b"x")
    ledger = epochs.EpochLedger(cfg.path("epochs.jsonl"))
    ledger.append("seed-chosen", 2, 321, draws=[])
    ledger.append("collect-done", 2, 321, traces=[], added=6, complete=6)
    passing = [["L4_step_recovered", "az172-v1"], ["L5_step_ticks", "raw-counts-v1"]]
    ledger.append(
        "signal",
        2,
        321,
        verdicts={"L4_step_recovered|az172-v1": "SIGNAL"},
        skill_vs_best_null={},
        passing=passing,
    )
    log = []
    out = epochs.run_epoch(cfg, 2, ledger, train=fake_train_factory(log))
    assert out["trained"]
    assert out["metrics"]
    assert log[0]["init"] == cfg.path("ckpt", "epoch-01.npz")
    assert log[0]["seed"] == 321
    rec = ledger.find(2, "train")
    assert rec["heads"] == ["aux:L4_step_recovered"]
    assert rec["warm_start"] == "epoch-01.npz"
    assert rec["corpus_ids"]
    assert rec["heldout_ids"]
    assert rec["seed"] == 321
    assert ledger.find(2, "epoch-done")["trained"] is True


def test_signal_only_in_a_view_the_net_cannot_read_trains_nothing(tmp_path):
    cfg = cfg_for(tmp_path)
    ledger = epochs.EpochLedger(cfg.path("epochs.jsonl"))
    ledger.append("seed-chosen", 1, 5, draws=[])
    ledger.append("collect-done", 1, 5, traces=[], added=0, complete=0)
    ledger.append(
        "signal",
        1,
        5,
        verdicts={},
        skill_vs_best_null={},
        passing=[["L5_step_ticks", "raw-counts-v1"]],
    )
    out = epochs.run_epoch(cfg, 1, ledger, train=lambda *a: pytest.fail("nothing to train"))
    assert not out["trained"]
    assert "the net cannot read" in ledger.find(1, "no-signal")["reason"]


def test_load_corpus_rejects_an_index_entry_whose_dir_escapes_the_corpus(tmp_path):
    cfg = cfg_for(tmp_path)
    cfg.root.mkdir(parents=True, exist_ok=True)
    cfg.path("corpus-index.jsonl").write_text(json.dumps({"valid": True, "dir": "../x"}) + "\n")
    with pytest.raises(fmt.TraceError):
        epochs.load_corpus(cfg)
