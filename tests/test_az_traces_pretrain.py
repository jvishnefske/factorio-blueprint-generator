"""The primitive -> macro mapping and the pretraining dataset, on synthetic traces."""

from __future__ import annotations

import json

import numpy as np
import pytest

from az import macro
from az.traces import dataset as ds_mod
from az.traces import format as fmt
from az.traces import gui, macromap, pretrain, signal
from az.traces import labels as L
from tests.traces_fixtures import make_trace

# -- the mapping ------------------------------------------------------------------------------


def step(kind, status="verified", tick0=0, tick1=60, **params) -> dict:
    return {"kind": kind, "params": params, "status": status, "tick0": tick0, "tick1": tick1}


def label(action: int | None) -> str | None:
    return None if action is None else macro.ACTIONS[action].label()


def test_the_four_primitives_that_are_a_macro_action_on_their_own():
    assert label(macromap.macro_action(step("mine_resource", resource="coal", count=6))) == (
        "mine(coal,5)"
    )
    assert label(macromap.macro_action(step("mine_resource", resource="iron-ore", count=13))) == (
        "mine(iron-ore,15)"
    )
    assert label(macromap.macro_action(step("craft", item="stone-furnace", count=4))) == (
        "craft(stone-furnace,4)"
    )
    assert label(macromap.macro_action(step("craft", item="lab", count=7))) == "craft(lab,2)"
    assert label(macromap.macro_action(step("research", tech="automation"))) == "queue(automation)"
    assert label(macromap.macro_action(step("wait", tick0=100, tick1=100 + 60 * 27))) == "wait(,30)"
    assert label(macromap.macro_action(step("wait", tick0=0, tick1=0))) == "wait(,5)"


def test_a_tie_goes_to_the_smaller_option_and_odd_steps_get_no_label():
    assert macromap.nearest((3, 5, 8), 4) == 3
    assert macromap.nearest((3, 5, 8), 100) == 8
    none = [
        step("walk", x=1.0, y=2.0),
        step("place", entity="lab"),
        step("mine_resource", resource="uranium-ore", count=5),
        step("mine_resource", resource="coal", count=0),
        step("mine_resource", resource="coal"),
        step("craft", item="iron-gear-wheel", count=2),  # not an item the macro world crafts
        step("craft", item="lab", count="many"),
        step("research", tech="logistics"),
        step("wait", tick0=0, tick1=60 * 1000),  # far longer than any macro wait
        step("wait", tick0=None, tick1=5),
        {"kind": "craft"},
    ]
    assert [macromap.macro_action(s) for s in none] == [None] * len(none)


def test_the_mask_is_exactly_the_actions_the_mapping_can_produce():
    kinds = {a.kind for a, m in zip(macro.ACTIONS, macromap.MAPPABLE, strict=True) if m}
    assert kinds == {"mine", "craft", "queue", "wait"}
    assert macromap.MAPPABLE.shape == (macro.N_ACTIONS,)
    for s in (
        step("mine_resource", resource="stone", count=60),
        step("research", tech="automation"),
    ):
        assert macromap.MAPPABLE[macromap.macro_action(s)]


# -- traces -----------------------------------------------------------------------------------

PLAN = [
    ("M1", "walk", {"x": 1.0, "y": 1.0}),
    ("M1", "mine_resource", {"resource": "coal", "count": 6, "x": 2.0, "y": 2.0}),
    ("M1", "craft", {"item": "stone-furnace", "count": 1}),
    ("M2", "place", {"entity": "stone-furnace", "x": 3.0, "y": 3.0}),
    ("M2", "wait", {"poll": 5.0}),
    ("M3", "craft", {"item": "lab", "count": 1}),
    ("M3", "research", {"tech": "automation"}),
    ("", "checkpoint", {"name": "m3"}),
    ("M5", "walk", {"x": 9.0, "y": 9.0}),
    ("M5", "mine_resource", {"resource": "iron-ore", "count": 20, "x": 2.0, "y": 2.0}),
]


def write_trace(
    root,
    name,
    seed,
    *,
    backend="gui",
    reached=("M1", "M2", "M3"),
    step_ticks=600,
    fail_at=None,
    role="train",
    plan=PLAN,
):
    header = gui.make_header(
        trace_id=name,
        seed=seed,
        speed=1.0,
        pristine=True,
        mission_name="speedrun-m5",
        n_steps=len(plan),
        through="M5",
        radius=24.0,
        video=False,
        role=role,
        code={},
        host={},
    )
    if backend != "gui":
        header.pop("backend")
    w = fmt.TraceWriter(root / name, header)
    rng = np.random.default_rng(seed)
    tick = 100
    inv = {"coal": 0, "iron-plate": 0}

    def snap(after):
        w.add_snapshot(
            {
                "tick": tick,
                "after_step": after,
                "pos": [0.0, 0.0],
                "inventory": dict(inv),
                "entities": [],
                "research": {"researched": [], "queue": []},
            }
        )

    snap(-1)
    ms_ticks = {}
    for i, (tag, kind, params) in enumerate(plan):
        t0 = tick
        tick += step_ticks
        inv["coal"] += int(rng.integers(0, 5))
        failed = fail_at == i
        w.add_step(
            {
                "step": f"s{i}",
                "kind": kind,
                "params": params,
                "milestone": tag,
                "status": "failed" if failed else "verified",
                "outcome": "failed" if failed else "accepted",
                "attempts": 1,
                "tick0": t0,
                "tick1": tick,
                "snap_before": i,
                "snap_after": i + 1,
            }
        )
        snap(i)
        if tag in reached:
            ms_ticks[tag] = tick
    w.close({"complete": False, "milestone_ticks": ms_ticks})
    return fmt.Trace.open(root / name)


def test_a_view_ends_at_the_goal_milestone_and_is_complete_when_the_run_got_there(tmp_path):
    t = write_trace(tmp_path, "run-a", 5)
    v = pretrain.through_view(t)
    assert [s["step"] for s in v.steps] == [f"s{i}" for i in range(8)]  # the untagged step too
    assert v.header["plan"]["through"] == "M3" and v.header["plan"]["n_steps"] == 8
    assert v.header["view"] == {"through": "M3", "of": "run-a", "steps": 8}
    assert v.milestones == {"M1": 1900, "M2": 3100, "M3": 4300}
    assert L.is_success(v) and v.closed and v.macro is None
    assert (v.id, v.seed, v.plan_kind) == ("run-a", 5, "compiler")
    assert v.dir == t.dir / "@M3" and pretrain.is_gui(v)
    assert pretrain.duration_s(v) == 80.0
    # the untouched trace still runs to M5
    assert len(t.steps) == 10 and t.header["plan"]["through"] == "M5"
    # time to the end of the view is time to the goal
    to_end = L.compute("L2_to_end", v)
    assert np.isclose(np.expm1(to_end.y[0, 0]), 80.0) and len(to_end.rows) == 8


def test_a_run_that_stopped_before_the_goal_is_an_incomplete_view(tmp_path):
    short = write_trace(tmp_path, "run-b", 5, reached=("M1",), plan=PLAN[:5], fail_at=4)
    v = pretrain.through_view(short)
    assert len(v.steps) == 5 and not L.is_success(v) and v.final["outcome"] == "incomplete"
    only_m5 = write_trace(tmp_path, "run-c", 5, plan=PLAN[8:])
    assert pretrain.through_view(only_m5) is None
    views, skipped = pretrain.gui_views([short, only_m5])
    assert [x.id for x in views] == ["run-b"]
    assert skipped == [{"trace": "run-c", "why": "no step before or in M3"}]
    empty = fmt.TraceWriter(tmp_path / "run-d", short.header)
    empty.close({})
    assert pretrain.duration_s(fmt.Trace.open(tmp_path / "run-d")) is None


def test_the_mapped_family_labels_the_verified_mappable_steps_only(tmp_path):
    t = write_trace(tmp_path, "run-a", 5, fail_at=2)
    v = pretrain.through_view(t)
    ls = L.compute(macromap.FAMILY, v)
    assert [macro.ACTIONS[a].label() for a in ls.y] == [
        "mine(coal,5)",
        "wait(,10)",
        "craft(lab,1)",
        "queue(automation)",
    ]
    assert ls.rows.tolist() == [1, 4, 5, 6] and ls.family == "L1_macro_mapped"
    assert macromap.coverage(v) == {
        "steps": 8,
        "verified": 7,
        "mapped": 4,
        "mapped_by_kind": {"craft": 1, "mine_resource": 1, "research": 1, "wait": 1},
    }
    assert "L1_macro_mapped" not in L.FAMILIES  # the epoch loop's families are unchanged


def test_a_macro_trace_has_its_own_actions_and_gets_no_mapped_label(tmp_path):
    ls = L.compute(macromap.FAMILY, make_trace(tmp_path, 1, 0, n_steps=12, macro=True))
    assert len(ls.rows) == 0 and ls.degenerate and "L1_macro" in ls.reason


def test_time_scales_bring_a_gui_episode_to_the_lan_clock(tmp_path):
    lan_a = write_trace(tmp_path, "lan-a", 1, backend="lan", plan=PLAN[:8], step_ticks=300)
    lan_b = write_trace(tmp_path, "lan-b", 2, backend="lan", plan=PLAN[:8], step_ticks=600)
    lan_c = write_trace(tmp_path, "lan-c", 3, backend="lan", plan=PLAN[:8], step_ticks=900)
    failed = write_trace(tmp_path, "lan-d", 4, backend="lan", plan=PLAN[:8], reached=("M1",))
    for t in (lan_a, lan_b, lan_c, failed):
        t.header["plan"]["through"] = "M3"
    ref = pretrain.reference_seconds([lan_a, lan_b, lan_c, failed])
    assert ref == 80.0  # the median of 40, 80, 120 game seconds; the failed one does not count
    slow = pretrain.through_view(write_trace(tmp_path, "gui-a", 5, step_ticks=1200))
    never = pretrain.through_view(write_trace(tmp_path, "gui-b", 6, reached=("M1",)))
    scales = pretrain.time_scales([slow, never], ref)
    assert scales == {"gui-a": 0.5, "gui-b": 1.0}
    assert slow.header["value_time_scale"] == 0.5
    assert pretrain.time_scales([never], None) == {"gui-b": 1.0}  # nothing to compare with
    assert pretrain.reference_seconds([slow]) is None  # GUI traces are not the reference
    # the value target of the first state: 160 GUI seconds are 80 LAN seconds to the goal
    ds = ds_mod.build([slow], [], [("L2_to_end", "az172-v1")])
    assert np.isclose(ds["arrays"]["train.value.y"][0], -80.0 / macro.T_SCALE, atol=1e-6)
    assert np.allclose(ds_mod.value_target(np.log1p(np.array([7200.0])), True, 0.25), [-0.5])


def corpus_dirs(tmp_path):
    lan, guidir = tmp_path / "lan", tmp_path / "gui"
    for n, seed in enumerate((1, 2)):
        t = write_trace(lan, f"e01-s{seed}-compiler0", seed, backend="lan", plan=PLAN[:8])
        h = json.loads((t.dir / fmt.HEADER).read_text())
        h["plan"]["through"] = "M3"
        h["epoch"] = n + 1
        (t.dir / fmt.HEADER).write_text(json.dumps(h))
    for seed in (8, 9):
        write_trace(lan, f"h-s{seed}-compiler0", seed, backend="lan", plan=PLAN[:8], role="heldout")
    write_trace(guidir, "run-1", 5, step_ticks=1200)
    write_trace(guidir, "run-2", 6, step_ticks=1200, reached=("M1",))
    write_trace(guidir, "run-3", 8)  # a GUI run on a held-out seed: left out
    write_trace(guidir, "run-4", 7, plan=PLAN[8:])  # M5 only: nothing the net can read
    (guidir / "not-a-trace").mkdir()
    return lan, guidir


def test_the_corpus_is_lan_train_plus_gui_views_against_lan_heldout(tmp_path):
    lan, guidir = corpus_dirs(tmp_path)
    train, held, info = pretrain.corpus([guidir], [lan])
    assert sorted(t.id for t in train) == [
        "e01-s1-compiler0",
        "e01-s2-compiler0",
        "run-1",
        "run-2",
    ]
    assert sorted(t.id for t in held) == ["h-s8-compiler0", "h-s9-compiler0"]
    assert info["reference_m3_seconds"] == 80.0 and info["time_scales"]["run-1"] == 0.5
    assert {s["trace"]: s["why"] for s in info["skipped"]} == {
        "run-4": "no step before or in M3",
        "run-3": "seed 8 is held out",
    }
    assert info["gui_views"][0] == {"trace": "run-1", "seed": 5, "steps": 8, "complete": True}
    only, held2, info2 = pretrain.corpus([guidir], [lan], gui_only=True)
    assert sorted(t.id for t in only) == ["run-1", "run-2"] and len(held2) == 2
    assert info2["gui_only"] is True and info2["reference_m3_seconds"] == 80.0
    assert pretrain.load([tmp_path / "no-such-dir"]) == []
    signal.check_split(train, held)  # disjoint seeds: the signal test will accept the split


def test_build_puts_mapped_rows_on_the_policy_head_only_when_the_pair_passed(tmp_path):
    lan, guidir = corpus_dirs(tmp_path)
    train, held, _info = pretrain.corpus([guidir], [lan])
    passing = [("L2_to_end", "az172-v1"), ("L1_macro_mapped", "az172-v1")]
    ds = pretrain.build(train, held, passing)
    a, meta = ds["arrays"], ds["meta"]
    assert set(meta["heads"]) == {"value", "policy"}
    assert meta["heads"]["policy"]["kind"] == "policy"
    assert meta["heads"]["policy"]["dim"] == macro.N_ACTIONS
    # five mappable steps in the M1-M3 part of each of the four train and two held-out traces
    assert meta["pretrain"]["mapped_policy_rows"] == {"train": 20, "heldout": 10}
    x, y = a["train.policy.x"], a["train.policy.y"]
    assert x.shape == (20, macro.N_FEATURES) and x.dtype == np.float32
    assert (x[:, macro.N_STATE_FEATURES :] == macromap.MAPPABLE).all()
    assert all(macromap.MAPPABLE[int(v)] for v in y)
    assert a["train.policy.mask"].all() and set(a["train.policy.seed"]) == {1, 2, 5, 6}
    assert meta["pretrain"]["gui_traces"] == ["run-1", "run-2"]
    assert meta["pretrain"]["value_time_scale"] == {"run-1": 0.5, "run-2": 1.0}
    assert meta["pretrain"]["macro_coverage"]["run-1"]["mapped"] == 5
    assert [v["of"] for v in meta["pretrain"]["views"]] == ["run-1", "run-2"]
    # without the pair there is no policy head and no mapped row
    plain = pretrain.build(train, held, [("L2_to_end", "az172-v1")])
    assert set(plain["meta"]["heads"]) == {"value"}
    assert plain["meta"]["pretrain"]["mapped_policy_rows"] == {"train": 0, "heldout": 0}
    # nothing maps: no head either
    walks = [pretrain.through_view(write_trace(tmp_path / "w", "run-w", 3, plan=PLAN[:1]))]
    none = pretrain.build(walks, [], [("L1_macro_mapped", "az172-v1")])
    assert none["meta"]["heads"] == {} and "train.policy.x" not in none["arrays"]


def test_mapped_rows_join_the_rows_of_real_macro_traces(tmp_path):
    root = tmp_path / "m"
    train = [make_trace(root, s, 0, n_steps=24, macro=True) for s in (1, 2)]
    held = [make_trace(root, s, 0, n_steps=24, macro=True, role="heldout") for s in (8, 9)]
    view = pretrain.through_view(write_trace(tmp_path, "run-1", 5))
    passing = [("L1_macro", "az172-v1"), ("L1_macro_mapped", "az172-v1")]
    ds = pretrain.build([*train, view], held, passing)
    alone = ds_mod.build(train, held, [("L1_macro", "az172-v1")])
    n_macro = len(alone["arrays"]["train.policy.y"])
    assert len(ds["arrays"]["train.policy.y"]) == n_macro + 5
    assert len(ds["arrays"]["train.policy.x"]) == n_macro + 5
    assert ds["meta"]["pretrain"]["mapped_policy_rows"] == {"train": 5, "heldout": 0}


def test_the_signal_test_takes_the_unregistered_family(tmp_path):
    lan, guidir = corpus_dirs(tmp_path)
    train, held, _info = pretrain.corpus([guidir], [lan])
    assert pretrain.families()[-1] is macromap.FAMILY
    table = pretrain.signal_table(train, held, n_shuffle=2, n_boot=20)
    by = {(r.family, r.extractor): r for r in table}
    mapped = by[("L1_macro_mapped", "az172-v1")]
    assert mapped.n_train_rows == 20 and mapped.n_test_rows == 10
    assert mapped.verdict == "INSUFFICIENT"  # two held-out seeds, a handful of rows: no ruling
    assert len(table) == 2 * (len(L.FAMILIES) + 1)


def test_cli_writes_the_signal_table_and_the_dataset(tmp_path, monkeypatch, capsys):
    monkeypatch.chdir(tmp_path)  # CLI paths must lie in the cwd, repo, cache or scratch
    lan, guidir = corpus_dirs(tmp_path)
    sig = tmp_path / "out" / "signal.json"
    args = ["--gui", str(guidir), "--lan", str(lan)]
    assert pretrain.main(["signal", *args, "--out", str(sig)]) == 1  # nothing passes here
    table = json.loads(sig.read_text())
    assert {r["family"] for r in table} >= {"L1_macro_mapped", "L2_to_end"}
    assert "L1_macro_mapped" in capsys.readouterr().out
    for r in table:  # as if two pairs had passed
        if (r["family"], r["extractor"]) in {
            ("L2_to_end", "az172-v1"),
            ("L1_macro_mapped", "az172-v1"),
        }:
            r["verdict"] = "SIGNAL"
    sig.write_text(json.dumps(table))
    out = tmp_path / "out" / "ds.npz"
    assert pretrain.main(["dataset", *args, "--signal", str(sig), "--out", str(out)]) == 0
    ds = ds_mod.load(out)
    assert set(ds["meta"]["heads"]) == {"value", "policy"}
    assert ds["meta"]["pretrain"]["reference_m3_seconds"] == 80.0
    assert ds["meta"]["pretrain"]["gui_only"] is False
    said = json.loads(capsys.readouterr().out.strip().splitlines()[-1])
    assert said["train"] == 20 and said["heads_train_rows"]["policy"] == 20
    only = tmp_path / "out" / "gui-only.npz"
    assert (
        pretrain.main(["dataset", *args, "--gui-only", "--signal", str(sig), "--out", str(only)])
        == 0
    )
    assert ds_mod.load(only)["meta"]["train_seeds"] == [5, 6]
    with pytest.raises(SystemExit):
        pretrain.main(["dataset", *args, "--out", str(out)])


def test_pretrain_cli_refuses_paths_outside_the_allowed_roots(tmp_path, monkeypatch):
    from factorio_bot.safepath import UnsafePathError

    monkeypatch.chdir(tmp_path)
    ok_lan = str(tmp_path / "lan")
    ok_out = str(tmp_path / "out.json")
    for argv in (
        ["signal", "--lan", "/etc", "--out", ok_out],
        ["signal", "--gui", "/etc", "--lan", ok_lan, "--out", ok_out],
        ["signal", "--lan", ok_lan, "--out", "/etc/evil.json"],
        ["dataset", "--lan", ok_lan, "--signal", "/etc/evil.json", "--out", ok_out],
    ):
        with pytest.raises(UnsafePathError):
            pretrain.main(argv)
