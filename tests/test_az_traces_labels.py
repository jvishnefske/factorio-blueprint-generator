"""az/traces/labels.py: candidate label families derived offline from raw traces."""

from __future__ import annotations

import math
from types import SimpleNamespace

import numpy as np
import pytest

from az.traces import features as F
from az.traces import labels as L
from tests.traces_fixtures import make_trace

N = 60
FAMILY_NAMES = (
    "L1_action",
    "L1_macro",
    "L2_to_next_milestone",
    "L2_to_end",
    "L2_success",
    "L3_next_inventory",
    "L3_next_entities",
    "L3_next_power",
    "L4_step_recovered",
    "L5_wall_ratio",
    "L5_step_ticks",
)


@pytest.fixture(scope="module")
def tr(tmp_path_factory):
    return make_trace(tmp_path_factory.mktemp("lab"), seed=3, n_steps=N, plant="coal-fail")


@pytest.fixture(scope="module")
def tr_macro(tmp_path_factory):
    return make_trace(tmp_path_factory.mktemp("labm"), seed=4, n_steps=N, macro=True)


@pytest.fixture(scope="module")
def tr_open(tmp_path_factory):
    """A truncated recording: no final.json."""
    return make_trace(tmp_path_factory.mktemp("labo"), seed=5, n_steps=N, closed=False)


def tick_before(trace, i):
    return trace.snapshots[trace.steps[i]["snap_before"]]["tick"]


def fake(trace, **over):
    """A trace-shaped object with some parts replaced."""
    d = {
        "header": trace.header,
        "steps": trace.steps,
        "snapshots": trace.snapshots,
        "macro": trace.macro,
        "final": trace.final,
        "closed": trace.closed,
        "milestones": trace.milestones,
        "id": trace.id,
        "seed": trace.seed,
    }
    d.update(over)
    return SimpleNamespace(**d)


# -- registry --------------------------------------------------------------------------------------


def test_registry_names_versions_and_kinds():
    assert tuple(L.FAMILIES) == FAMILY_NAMES
    for name, fam in L.FAMILIES.items():
        assert fam.name == name
        assert fam.version >= 1
        assert fam.description
        assert fam.kind in ("class", "regress")
    assert L.FAMILIES["L1_action"].context_names == ()
    assert L.FAMILIES["L4_step_recovered"].context_names[: len(L.PRIMITIVES)] == tuple(
        f"kind:{k}" for k in L.PRIMITIVES
    )


def test_compute_by_name_and_unknown(tr):
    a = L.compute("L4_step_recovered", tr)
    b = L.compute(L.FAMILIES["L4_step_recovered"], tr)
    assert np.array_equal(a.y, b.y)
    with pytest.raises(KeyError):
        L.compute("L9_nothing", tr)
    allsets = L.compute_all(tr)
    assert tuple(allsets) == FAMILY_NAMES


def test_every_family_is_pure_and_well_formed(tr, tr_macro, tr_open):
    for trace in (tr, tr_macro, tr_open):
        for name in FAMILY_NAMES:
            a, b = L.compute(name, trace), L.compute(name, trace)
            n = len(a.rows)
            assert a.family == name
            assert a.version == L.FAMILIES[name].version
            assert a.trace_id == trace.id
            assert a.seed == trace.seed
            assert np.array_equal(a.rows, b.rows)
            assert np.array_equal(a.y, b.y)
            assert a.y.shape[0] == n == a.mask.shape[0] == len(a.step_index) == len(a.progress)
            assert a.y.shape == a.mask.shape
            assert len(a.tags) == n
            assert a.context.shape[0] == n
            assert a.context.shape[1] == len(a.context_names)
            assert np.isfinite(a.progress).all()
            assert np.isfinite(a.context).all()
            assert a.mask.all() if n else True
            if a.kind == "regress":
                assert np.isfinite(a.y).all()
                assert a.y.ndim == 2
                assert a.y.shape[1] == len(a.target_names)
            else:
                assert a.y.dtype.kind == "i"
                assert a.y.max(initial=0) < len(a.classes)
            if n == 0:
                assert a.degenerate
                assert a.reason


# -- L1 --------------------------------------------------------------------------------------------


def test_l1_action(tr):
    ls = L.compute("L1_action", tr)
    assert ls.kind == "class"
    assert ls.classes == (*L.PRIMITIVES, "other")
    assert len(ls.rows) == N
    assert ls.context.shape == (N, 0)
    assert list(ls.rows) == [s["snap_before"] for s in tr.steps]
    assert list(ls.step_index) == list(range(N))
    assert [ls.classes[c] for c in ls.y] == [s["kind"] for s in tr.steps]
    assert ls.progress[0] == 0.0
    assert ls.progress[-1] == pytest.approx((N - 1) / N)
    assert ls.tags[0] == "M1"
    assert ls.tags[-1] == "M3"
    assert not ls.degenerate
    assert sum(ls.balance.values()) == N


def test_l1_action_unknown_kind_is_other_and_missing_snapshot_skipped(tr):
    steps = [dict(s) for s in tr.steps]
    steps[2]["kind"] = "teleport"
    steps[3]["snap_before"] = None
    steps[4]["snap_before"] = 10**6
    ls = L.compute("L1_action", fake(tr, steps=steps))
    assert len(ls.rows) == N - 2
    assert 3 not in ls.step_index
    assert 4 not in ls.step_index
    assert ls.classes[ls.y[list(ls.step_index).index(2)]] == "other"


def test_l1_macro(tr_macro, tr):
    ls = L.compute("L1_macro", tr_macro)
    n_macro = len(tr_macro.macro["action"])
    assert ls.kind == "class"
    assert len(ls.classes) == 108
    assert len(ls.rows) == n_macro
    assert list(ls.y) == [int(a) for a in tr_macro.macro["action"]]
    first = [s for s in tr_macro.steps if s["i"] % 4 == 0]
    assert list(ls.rows) == [s["snap_before"] for s in first]
    none = L.compute("L1_macro", tr)
    assert len(none.rows) == 0
    assert none.degenerate
    assert "macro" in none.reason


# -- L2 --------------------------------------------------------------------------------------------


def test_l2_to_next_milestone(tr):
    ls = L.compute("L2_to_next_milestone", tr)
    assert ls.kind == "regress"
    assert ls.y.shape == (N, 1)
    assert "log1p" in ls.target_note
    k1 = N // 3  # first M2 step
    want0 = math.log1p((tick_before(tr, k1) - tick_before(tr, 0)) / 60.0)
    assert ls.y[0, 0] == pytest.approx(want0)
    # the last tag ends at the supervisor's milestone tick
    last = N - 1
    want_last = math.log1p((tr.milestones["M3"] - tick_before(tr, last)) / 60.0)
    assert ls.y[last, 0] == pytest.approx(want_last)
    assert (ls.y >= 0).all()


def test_l2_to_next_milestone_drops_the_unbounded_tail_when_truncated(tr_open):
    ls = L.compute("L2_to_next_milestone", tr_open)
    assert len(ls.rows) == 2 * N // 3
    assert set(ls.tags) == {"M1", "M2"}


def test_l2_to_end(tr, tr_open):
    ls = L.compute("L2_to_end", tr)
    end = tr.steps[-1]["tick1"]
    assert ls.y.shape == (N, 1)
    assert ls.y[5, 0] == pytest.approx(math.log1p((end - tick_before(tr, 5)) / 60.0))
    assert ls.y[-1, 0] == pytest.approx(
        math.log1p(tr.steps[-1]["tick1"] / 60.0 - tick_before(tr, N - 1) / 60.0)
    )
    assert (np.diff(ls.y[:, 0]) <= 0).all()
    cut = L.compute("L2_to_end", tr_open)
    assert len(cut.rows) == 0
    assert cut.degenerate
    assert "final" in cut.reason


def test_l2_success(tmp_path, tr, tr_open):
    ok = L.compute("L2_success", tr)
    assert ok.kind == "class"
    assert ok.classes == ("incomplete", "complete")
    assert set(ok.y) == {1}
    assert ok.degenerate
    assert "one class" in ok.reason
    fail = make_trace(tmp_path, seed=8, n_steps=N, success=False)
    bad = L.compute("L2_success", fail)
    assert set(bad.y) == {0}
    assert bad.degenerate
    assert len(L.compute("L2_success", tr_open).rows) == 0
    # a plan with no milestone target falls back to the supervisor's outcome
    h = dict(tr.header)
    h["plan"] = {**h["plan"], "through": ""}
    byout = L.compute("L2_success", fake(tr, header=h, final={"outcome": "ok"}, milestones={}))
    assert set(byout.y) == {1}
    byout = L.compute("L2_success", fake(tr, header=h, final={"outcome": "boom"}, milestones={}))
    assert set(byout.y) == {0}


def test_corpus_check(tmp_path, tr):
    fail = make_trace(tmp_path, seed=9, n_steps=N, success=False)
    one = [L.compute("L2_success", tr)]
    deg, why = L.corpus_check(one)
    assert deg
    assert "one class" in why
    mixed = [L.compute("L2_success", tr), L.compute("L2_success", fail)]
    assert L.corpus_check(mixed) == (False, "")
    assert L.corpus_check([])[0]
    # regression labels: a constant target is degenerate, a varying one is not
    ticks = L.compute("L5_step_ticks", tr)
    assert L.corpus_check([ticks]) == (False, "")
    flat = L.compute(
        "L5_step_ticks", fake(tr, steps=[{**s, "tick1": s["tick0"] + 60} for s in tr.steps])
    )
    deg, why = L.corpus_check([flat])
    assert deg
    assert "constant" in why


# -- L3 --------------------------------------------------------------------------------------------


def test_l3_next_inventory(tr):
    ls = L.compute("L3_next_inventory", tr)
    assert ls.kind == "regress"
    assert ls.y.shape == (N, len(L.KEY_ITEMS))
    assert ls.target_names == tuple(f"d:{i}" for i in L.KEY_ITEMS)
    a, b = tr.snapshots[tr.steps[7]["snap_before"]], tr.snapshots[tr.steps[7]["snap_after"]]
    for j, item in enumerate(L.KEY_ITEMS):
        assert ls.y[7, j] == b["inventory"].get(item, 0) - a["inventory"].get(item, 0)
    # context: the step's primitive one-hot first, then its parameters
    kinds = [s["kind"] for s in tr.steps]
    assert ls.context[7, L.PRIMITIVES.index(kinds[7])] == 1.0
    assert ls.context[7].sum() > 1.0
    assert ls.n_null_context == len(L.PRIMITIVES) + 1


def test_l3_unobserved_rows_are_dropped_or_masked(tr):
    snaps = [dict(s) for s in tr.snapshots]
    snaps[10]["inventory"] = None  # unreadable after step 9, before step 10
    ls = L.compute("L3_next_inventory", fake(tr, snapshots=snaps))
    assert 9 not in ls.step_index
    assert 10 not in ls.step_index
    steps = [dict(s) for s in tr.steps]
    steps[20]["snap_after"] = None
    steps[20]["delta"] = {"inventory": {"coal": 5}}
    ls = L.compute("L3_next_inventory", fake(tr, steps=steps))
    row = list(ls.step_index).index(20)
    assert ls.y[row, L.KEY_ITEMS.index("coal")] == 5  # the engine's own delta stands in
    steps[21]["snap_after"] = None
    steps[21]["delta"] = {}
    ls = L.compute("L3_next_inventory", fake(tr, steps=steps))
    assert 21 not in ls.step_index


def test_l3_next_entities(tr):
    ls = L.compute("L3_next_entities", tr)
    assert ls.y.shape == (N, len(F.ENTITY_VOCAB))
    assert ls.target_names[0] == f"d:{F.ENTITY_VOCAB[0]}"
    a, b = tr.snapshots[tr.steps[7]["snap_before"]], tr.snapshots[tr.steps[7]["snap_after"]]
    j = F.ENTITY_VOCAB.index("small-electric-pole")

    def count(s):
        return sum(e["name"] == "small-electric-pole" for e in s["entities"])

    assert ls.y[7, j] == count(b) - count(a) == 1
    snaps = [dict(s) for s in tr.snapshots]
    snaps[3]["entities"] = None
    assert 2 not in L.compute("L3_next_entities", fake(tr, snapshots=snaps)).step_index


def test_l3_next_power(tr):
    ls = L.compute("L3_next_power", tr)
    assert ls.y.shape == (N, 3)
    assert ls.target_names == ("d:powered_groups", "d:powered_consumers", "d:groups")
    pw = [F.power_summary(s["entities"]) for s in tr.snapshots]
    for i in (0, 9, 30):
        k0, k1 = tr.steps[i]["snap_before"], tr.steps[i]["snap_after"]
        assert ls.y[i, 0] == pw[k1]["powered_groups"] - pw[k0]["powered_groups"]
        assert ls.y[i, 1] == pw[k1]["powered_consumers"] - pw[k0]["powered_consumers"]
        assert ls.y[i, 2] == pw[k1]["groups"] - pw[k0]["groups"]
    assert (ls.y[:, 0] == 1).sum() == 1  # the engine appears once


# -- L4 / L5 ---------------------------------------------------------------------------------------


def test_l4_step_recovered(tr, tmp_path):
    ls = L.compute("L4_step_recovered", tr)
    want = [int(s["outcome"] != "accepted") for s in tr.steps]
    assert list(ls.y) == want
    assert ls.classes == ("accepted", "needs-recovery")
    assert ls.balance == {"accepted": want.count(0), "needs-recovery": want.count(1)}
    assert not ls.degenerate
    steps = [{**s, "outcome": "accepted"} for s in tr.steps]
    clean = L.compute("L4_step_recovered", fake(tr, steps=steps))
    assert clean.degenerate
    assert "no positives" in clean.reason
    steps = [{**s, "outcome": "recovered"} for s in tr.steps]
    assert "no negatives" in L.compute("L4_step_recovered", fake(tr, steps=steps)).reason


def test_l5_labels(tr):
    ticks = L.compute("L5_step_ticks", tr)
    s = tr.steps[11]
    assert ticks.y[11, 0] == pytest.approx(math.log1p(s["tick1"] - s["tick0"]))
    assert ticks.target_names == ("log1p(ticks)",)
    ratio = L.compute("L5_wall_ratio", tr)
    assert ratio.y[11, 0] == pytest.approx(math.log(s["wall_s"] / ((s["tick1"] - s["tick0"]) / 60)))
    steps = [dict(x) for x in tr.steps]
    steps[0]["tick1"] = steps[0]["tick0"]  # zero game time: a ratio is undefined
    steps[1]["wall_s"] = None
    steps[2]["tick0"] = None
    r2 = L.compute("L5_wall_ratio", fake(tr, steps=steps))
    assert 0 not in r2.step_index
    assert 1 not in r2.step_index
    assert 2 not in r2.step_index
    t2 = L.compute("L5_step_ticks", fake(tr, steps=steps))
    assert 2 not in t2.step_index
    assert 1 in t2.step_index
    assert 0 in t2.step_index


def test_context_columns(tr):
    ls = L.compute("L5_step_ticks", tr)
    names = ls.context_names
    assert names == L.FAMILIES["L5_step_ticks"].context_names
    cnt = names.index("param:log1p_count")
    assert ls.context[4, cnt] == pytest.approx(math.log1p(tr.steps[4]["params"]["count"]))
    has = names.index("param:has_xy")
    dist = names.index("param:log1p_dist")
    assert ls.context[4, has] == 1.0
    pos = tr.snapshots[tr.steps[4]["snap_before"]]["pos"]
    assert ls.context[4, dist] == pytest.approx(math.log1p(math.hypot(5.0 - pos[0], 7.0 - pos[1])))
    steps = [{**s, "params": {}} for s in tr.steps]
    bare = L.compute("L5_step_ticks", fake(tr, steps=steps))
    assert not bare.context[:, len(L.PRIMITIVES) :].any()


def test_null_features(tr):
    ls = L.compute("L5_step_ticks", tr)
    nf = ls.null_features()
    assert nf.shape[0] == len(ls.rows)
    assert np.isfinite(nf).all()
    # progress terms first, then the milestone one-hot, then the primitive one-hot
    assert nf[5, 0] == pytest.approx(5 / N)
    assert nf[5, 1] == pytest.approx((5 / N) ** 2)
    n_tag = len(L.TAGS) + 1
    assert nf[0, L.N_PROGRESS_TERMS + L.TAGS.index("M1")] == 1.0
    assert nf.shape[1] == L.N_PROGRESS_TERMS + n_tag + ls.n_null_context
    assert nf[5, L.N_PROGRESS_TERMS + n_tag + L.PRIMITIVES.index(tr.steps[5]["kind"])] == 1.0
    # a family without a step context gets progress and tag only
    l1 = L.compute("L1_action", tr)
    assert l1.null_features().shape[1] == L.N_PROGRESS_TERMS + n_tag


def test_n_steps_falls_back_to_the_recorded_steps(tr):
    h = dict(tr.header)
    h["plan"] = {k: v for k, v in h["plan"].items() if k != "n_steps"}
    ls = L.compute("L1_action", fake(tr, header=h))
    assert ls.progress[10] == pytest.approx(10 / N)


def test_tolerates_an_empty_trace():
    t = SimpleNamespace(
        header={"plan": {}},
        steps=[],
        snapshots=[],
        macro=None,
        final={},
        closed=False,
        milestones={},
        id="x",
        seed=1,
    )
    for name in FAMILY_NAMES:
        ls = L.compute(name, t)
        assert len(ls.rows) == 0
        assert ls.degenerate
