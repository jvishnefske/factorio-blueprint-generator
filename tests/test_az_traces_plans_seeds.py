"""az/traces/plans.py, seeds.py, feasibility.py (pure parts) and jobs.py."""

from __future__ import annotations

import gzip
import json
from dataclasses import dataclass, field
from pathlib import Path

import pytest

from az import guide, macro
from az import world as world_mod
from az.real.pool import GB_KB
from az.traces import feasibility, jobs, plans, seeds
from az.traces import format as fmt

# -- plans ---------------------------------------------------------------------------------


def test_perturb_is_seeded_and_lists_its_edits():
    base = guide.reference_actions()
    a1, e1 = plans.perturb(base, 5)
    a2, e2 = plans.perturb(base, 5)
    a3, _ = plans.perturb(base, 6)
    assert (a1, e1) == (a2, e2)
    assert a1 != a3
    assert e1
    assert {e["op"] for e in e1} <= {"insert", "drop", "resize"}
    assert all(0 <= a < macro.N_ACTIONS for a in a1)
    assert len(a1) == len(base) + sum(e["op"] == "insert" for e in e1) - sum(
        e["op"] == "drop" for e in e1
    )


def test_perturb_with_everything_off_changes_nothing():
    base = guide.reference_actions()
    assert plans.perturb(base, 1, p_resize=0, p_wait=0, p_drop=0) == (base, [])


def test_perturb_resizes_to_a_neighbouring_size():
    base = guide.reference_actions()
    out, edits = plans.perturb(base, 2, p_resize=1.0, p_wait=0, p_drop=0)
    resized = [e for e in edits if e["op"] == "resize"]
    assert resized
    assert len(out) == len(base)
    for e in resized:
        src = macro.ACTIONS[base[e["at"]]]
        dst = macro.ACTIONS[out[e["at"]]]
        sizes = plans._variants(src.kind, src.a)
        assert (src.kind, src.a) == (dst.kind, dst.a)
        assert abs(sizes.index(src.b) - sizes.index(dst.b)) == 1


# -- seeds ----------------------------------------------------------------------------------


def test_stream_is_deterministic_and_in_range():
    a = [s for _, s in zip(range(20), seeds.stream(), strict=False)]
    b = [s for _, s in zip(range(20), seeds.stream(), strict=False)]
    assert a == b
    assert all(1 <= s <= seeds.SEED_SPACE for s in a)
    assert a != [s for _, s in zip(range(20), seeds.stream("other"), strict=False)]


def test_choose_skips_held_out_used_and_screened_out():
    first = [s for _, s in zip(range(6), seeds.stream(), strict=False)]
    held = (first[0],)
    used = {first[1]}
    bad = {first[2]}

    def screen(seed):
        return (seed not in bad, "no" if seed in bad else "ok")

    seed, draws = seeds.choose(used, screen, held_out=held)
    assert seed == first[3]
    assert [d["reason"] for d in draws] == ["held out", "already used", "no", "ok"]
    assert [d["accepted"] for d in draws] == [False, False, False, True]
    # the same inputs give the same choice
    assert seeds.choose(used, screen, held_out=held) == (seed, draws)
    # a later epoch (the first choice now used) takes the next acceptable draw
    seed2, _ = seeds.choose(used | {seed}, screen, held_out=held)
    assert seed2 == first[4]


def test_choose_never_returns_a_held_out_seed_and_gives_up():
    held = tuple(s for _, s in zip(range(3), seeds.stream(), strict=False))
    seed, _ = seeds.choose(set(), lambda s: (True, "ok"), held_out=held)
    assert seed not in held
    with pytest.raises(RuntimeError, match="no acceptable seed"):
        seeds.choose(set(), lambda s: (False, "no"), max_draws=5)


def test_heldout_from_stream_and_frozen_list():
    out, draws = seeds.heldout_from_stream(3, lambda s: (s % 2 == 0, "even"))
    assert len(out) == 3
    assert all(s % 2 == 0 for s in out)
    assert [d["seed"] for d in draws if d["accepted"]] == out
    with pytest.raises(RuntimeError):
        seeds.heldout_from_stream(2, lambda s: (False, "no"), max_draws=4)
    assert len(seeds.HELD_OUT) == 6
    assert len(set(seeds.HELD_OUT)) == 6
    assert seeds.disjoint([1, 2], seeds.HELD_OUT)
    assert not seeds.disjoint([seeds.HELD_OUT[0]], seeds.HELD_OUT)
    # the frozen list is what the held-out stream's screened draws give for these seeds
    assert set(seeds.HELD_OUT).isdisjoint(
        s for _, s in zip(range(50), seeds.stream(), strict=False)
    )


# -- feasibility -----------------------------------------------------------------------------


@dataclass
class Cond:
    kind: str
    args: dict = field(default_factory=dict)


@dataclass
class FakeStep:
    id: str
    kind: str
    params: dict
    expect: list


def chop(x, y, tol=0.45, name="tree-01", gain=True):
    expect = [Cond("no_entity_at", {"name": name})]
    if gain:
        expect.append(Cond("item_delta", {"item": "wood"}))
    return FakeStep("chop", "mine", {"x": x, "y": y, "tol": tol}, expect)


def test_screen_flags_a_chop_whose_tree_is_too_far_from_the_aim_point():
    db = {"trees": [{"x": -51.06, "y": -17.81}], "rocks": [{"x": 10.0, "y": 10.0}]}
    bad = feasibility.screen_mission([chop(-51.5, -17.5)], db)
    assert bad == [{"step": "chop", "nearest": 0.538, "tol": 0.45}]
    assert feasibility.screen_mission([chop(-51.2, -17.8)], db) == []
    assert feasibility.screen_mission([chop(10.0, 10.1, name="big-rock")], db) == []


def test_screen_ignores_steps_that_need_no_yield_or_no_natural_target():
    db = {"trees": [], "rocks": []}
    steps = [
        chop(0, 0, gain=False),  # a clearing step is accepted once the thing is gone
        chop(0, 0, name="wooden-chest"),  # reclaiming a chest
        FakeStep("w", "walk", {"x": 1, "y": 1}, []),
        FakeStep("m", "mine", {}, [Cond("no_entity_at", {"name": "tree-01"})]),
    ]
    assert feasibility.screen_mission(steps, db) == []
    assert feasibility.screen_mission([chop(0, 0)], db)[0]["nearest"] == float("inf")


def oracle_db() -> dict:
    raw = json.loads(gzip.decompress(world_mod.FIXTURE.read_bytes()))
    ore = json.loads(gzip.decompress(world_mod.ORE_FIXTURE.read_bytes()))
    amounts = {(x, y): a for _n, x, y, a in ore["amounts"]}
    return {
        "resources": [
            {"name": n, "x": x + 0.5, "y": y + 0.5, "amount": amounts.get((x, y), 100)}
            for n, x, y in raw["resources"]
        ],
        "trees": [{"x": x + 0.5, "y": y + 0.5} for x, y in raw["trees"]],
        "rocks": [{"name": n, "x": x + 0.5, "y": y + 0.5} for n, x, y in raw["rocks"]],
        "water": [{"x": x, "y": y} for x, y in raw["water"]],
    }


def test_probe_seed_compiles_and_screens(tmp_path, monkeypatch):
    from live import lan

    db = oracle_db()
    monkeypatch.setattr(lan, "oracle_map", lambda root, seed, say: db)
    rec = feasibility.probe_seed(tmp_path, 424242, 38390)
    assert rec["compiled"]
    assert rec["compiled_through"] == "M3"
    assert rec["steps"] > 100
    assert rec["map_cached"] is False
    assert rec["n_resources"] == len(db["resources"])
    assert isinstance(rec["playable_by_screen"], bool)
    assert "screen" in rec
    out = tmp_path / "p" / "probe.json"
    feasibility.write_probe(out, rec)
    assert json.loads(out.read_text())["seed"] == 424242


def test_probe_seed_reports_a_map_the_compiler_cannot_plan(tmp_path, monkeypatch):
    from live import lan

    monkeypatch.setattr(lan, "oracle_map", lambda root, seed, say: {"resources": [], "trees": []})
    rec = feasibility.probe_seed(tmp_path, 1, 38390)
    assert rec["compiled"] is False
    assert rec["why"]


# -- jobs ----------------------------------------------------------------------------------------


def test_spec_ids_and_job_arguments(tmp_path):
    s = jobs.TraceSpec(77, "perturbed", 2, "train", 3)
    assert s.id == "e03-s77-perturbed2"
    assert jobs.TraceSpec(5, "compiler", 0, "heldout").id == "h-s5-compiler0"
    job = jobs.trace_job(s, tmp_path, tmp_path / "lan", python="py")
    argv = job.argv
    assert argv[:3] == ["py", "-m", "az.traces.collect"]
    assert argv[argv.index("--kind") + 1] == "perturbed"
    assert "--epoch" in argv
    assert argv[argv.index("--perturb-seed") + 1] == "772"
    assert "{port}" in argv
    assert "{oracle_port}" in argv
    assert job.workdir == tmp_path / "jobs" / s.id
    assert job.meta["seed"] == 77
    assert job.command(1, {"port": 5, "oracle_port": 6})[argv.index("{port}")] == "5"
    assert "--epoch" not in jobs.trace_job(jobs.TraceSpec(5, "compiler"), tmp_path, tmp_path).argv


def test_epoch_and_heldout_specs():
    e = jobs.epoch_specs(9, 2)
    assert [(s.kind, s.n) for s in e] == [
        ("compiler", 0),
        ("compiler", 1),
        ("scripted", 0),
        ("perturbed", 0),
        ("perturbed", 1),
        ("perturbed", 2),
    ]
    assert {s.seed for s in e} == {9}
    assert {s.role for s in e} == {"train"}
    h = jobs.heldout_specs((1, 2))
    assert [(s.seed, s.kind, s.role) for s in h] == [
        (1, "compiler", "heldout"),
        (1, "scripted", "heldout"),
        (2, "compiler", "heldout"),
        (2, "scripted", "heldout"),
    ]
    assert len({s.id for s in e + h}) == len(e + h)


def test_pool_config_ranges():
    cfg = jobs.TracePoolConfig()
    assert cfg.ports(0)["port"] == 38120
    assert cfg.ports(5)["rcon_port"] == 38325
    with pytest.raises(ValueError):
        jobs.TracePoolConfig(max_workers=7)
    with pytest.raises(ValueError):
        jobs.TracePoolConfig(port_base=36000)
    with pytest.raises(ValueError):
        jobs.TracePoolConfig(port_base=38300)
    with pytest.raises(ValueError):
        jobs.TracePoolConfig(start_floor_kb=1, close_floor_kb=2)


def write_trace(directory: Path, seed=1, kind="compiler", complete=True) -> None:
    w = fmt.TraceWriter(
        directory,
        {
            "trace_id": directory.name,
            "seed": seed,
            "map_gen": {},
            "game": {},
            "pristine": True,
            "speed": 1.0,
            "plan": {"id": f"{kind}-{seed}", "kind": kind, "n_steps": 1},
            "code": {},
            "host": {},
            "recorder": {},
            "role": "train",
            "epoch": 1,
        },
    )
    w.add_snapshot({"tick": 1})
    w.add_step({"step": "a", "kind": "walk", "outcome": "accepted", "snap_before": 0})
    w.close(
        {
            "outcome": "complete" if complete else "incomplete",
            "complete": complete,
            "milestone_ticks": {"M1": 5},
            "goal_time_s": 2.0,
        }
    )


def test_corpus_index(tmp_path):
    corpus = tmp_path / "corpus"
    write_trace(corpus / "a", seed=1)
    write_trace(corpus / "b", seed=2, kind="scripted", complete=False)
    (corpus / "partial").mkdir()  # an unfinished recording is not indexed
    entries = jobs.rebuild_index(corpus, tmp_path / "idx.jsonl")
    assert [e["trace_id"] for e in entries] == ["a", "b"]
    first = entries[0]
    assert first["seed"] == 1
    assert first["complete"]
    assert first["milestones"] == ["M1"]
    assert first["valid"]
    assert first["bytes"] > 0
    assert first["steps"] == 1
    assert not entries[1]["complete"]
    assert jobs.load_index(tmp_path / "idx.jsonl") == entries
    assert jobs.load_index(tmp_path / "none.jsonl") == []


class Handle:
    def __init__(self, pid):
        self.pid = pid

    def poll(self):
        return 0


def test_run_pool_runs_every_spec_once_and_restarts_cleanly(tmp_path):
    started = []

    def spawn(argv, cwd, log):
        i = argv.index("--workdir") + 1
        wd = Path(argv[i])
        wd.mkdir(parents=True, exist_ok=True)
        (wd / "result.json").write_text(json.dumps({"ok": True}))
        started.append(argv)
        return Handle(1000 + len(started))

    specs = jobs.epoch_specs(3, 1)[:3]
    cfg = jobs.TracePoolConfig(max_workers=2, start_gap_s=0.0, poll_s=0.0)
    kw = {
        "spawn": spawn,
        "meminfo": lambda: f"MemAvailable: {40 * GB_KB} kB\n",
        "sleep": lambda s: None,
    }
    ledger = jobs.run_pool(specs, tmp_path, tmp_path / "lan", cfg, **kw)
    assert len(started) == 3
    assert ledger.done_ids() == {s.id for s in specs}
    jobs.run_pool(specs, tmp_path, tmp_path / "lan", cfg, **kw)  # nothing is played twice
    assert len(started) == 3


def test_jobs_main(tmp_path, monkeypatch):
    from factorio_bot import safepath

    monkeypatch.setattr(safepath, "SCRATCH_ROOT", str(tmp_path))
    seen = []
    monkeypatch.setattr(
        jobs, "run_pool", lambda specs, root, lan, cfg, **kw: seen.append((specs, cfg))
    )
    root = tmp_path / "r"
    root.mkdir()
    assert (
        jobs.main(
            [
                "heldout",
                "--root",
                str(root),
                "--lan-root",
                str(root),
                "--kinds",
                "scripted",
                "--workers",
                "2",
            ]
        )
        == 0
    )
    specs, cfg = seen[-1]
    assert len(specs) == len(seeds.HELD_OUT)
    assert {s.kind for s in specs} == {"scripted"}
    assert cfg.max_workers == 2
    assert (
        jobs.main(
            ["epoch", "--root", str(root), "--lan-root", str(root), "--seed", "9", "--epoch", "4"]
        )
        == 0
    )
    assert len(seen[-1][0]) == 6
    with pytest.raises(SystemExit):
        jobs.main(["epoch", "--root", str(root), "--lan-root", str(root)])
