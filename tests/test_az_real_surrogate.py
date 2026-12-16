"""az/real/surrogate.py: the correction and its use inside the surrogate's step."""

from __future__ import annotations

import pytest

from az import macro, sites
from az import world as world_mod
from az.real import surrogate as su


@pytest.fixture(scope="module")
def plan():
    return sites.plan_sites(world_mod.real_map(True))


def test_extra_is_affine_per_kind_and_waits_are_exact():
    r = su.Residual()
    r.alpha[su.KIND_INDEX["mine"]] = 0.5
    r.beta[su.KIND_INDEX["mine"]] = 2.0
    assert r.extra("mine", 10.0) == 7.0
    assert r.extra("craft", 10.0) == 0.0
    r.alpha[su.KIND_INDEX["wait"]] = 3.0
    assert r.extra("wait", 60.0) == 0.0


def test_extra_never_removes_more_than_the_floor_allows():
    r = su.Residual()
    r.beta[su.KIND_INDEX["take"]] = -100.0
    assert r.extra("take", 10.0) == pytest.approx(-(1 - su.MIN_FRACTION) * 10.0)


def test_save_load_round_trip_and_kind_check(tmp_path):
    r = su.Residual([0.1] * len(su.KINDS), [1.0] * len(su.KINDS), 12)
    r.save(tmp_path / "r.json")
    back = su.Residual.load(tmp_path / "r.json")
    assert back == r
    bad = r.as_dict()
    bad["kinds"] = ["x"]
    (tmp_path / "bad.json").write_text(__import__("json").dumps(bad))
    with pytest.raises(ValueError):
        su.Residual.load(tmp_path / "bad.json")


def test_every_macro_kind_has_a_residual_slot():
    assert {a.kind for a in macro.ACTIONS} == set(su.KINDS)


def test_corrected_game_with_zero_residual_equals_the_macro_game(plan):
    base, cg = macro.MacroGame(plan), su.CorrectedGame(plan)
    s1 = s2 = macro.initial_state()
    from az import guide

    for a in guide.reference_actions():
        s1, r1, d1 = base.step(s1, a)
        s2, r2, d2 = cg.step(s2, a)
        assert (r1, d1) == (r2, d2)
        if d1:
            break
    assert s1.done_t == s2.done_t


def test_corrected_game_slows_actions_and_the_machines_keep_running(plan):
    r = su.Residual()
    r.beta[su.KIND_INDEX["mine"]] = 10.0
    cg = su.CorrectedGame(plan, r)
    base = macro.MacroGame(plan)
    a = macro.action_id("mine", "coal", 20)
    s0 = macro.initial_state()
    s_b, rb, _ = base.step(s0, a)
    s_c, rc, _ = cg.step(s0, a)
    assert s_c.t == pytest.approx(s_b.t + 10.0)
    assert rc == pytest.approx(rb - 10.0 / macro.T_SCALE)


def test_corrected_game_faster_than_model_shortens_the_clock(plan):
    r = su.Residual()
    r.alpha[su.KIND_INDEX["mine"]] = -0.5
    cg, base = su.CorrectedGame(plan, r), macro.MacroGame(plan)
    a = macro.action_id("mine", "coal", 20)
    s0 = macro.initial_state()
    assert cg.step(s0, a)[0].t == pytest.approx(base.step(s0, a)[0].t * 0.5)


def test_corrected_game_truncation_and_goal_paths(plan):
    cg = su.CorrectedGame(plan, su.Residual())
    s = macro.initial_state()
    s.moves = macro.MAX_MOVES - 1
    out, r, done = cg.step(s, macro.action_id("mine", "coal", 5))
    assert done and r < -macro.TRUNCATION_PENALTY / 2


def test_design_rows_and_trace_samples():
    row = su.design("craft", 4.0)
    assert row[su.KIND_INDEX["craft"]] == 4.0 and row[len(su.KINDS) + su.KIND_INDEX["craft"]] == 1.0
    trace = [
        {"ok": True, "goal": False, "label": "mine(coal,20)", "model_dt": 30.0, "dt_real": 35.0},
        {"ok": True, "goal": False, "label": "wait(,60)", "model_dt": 60.0, "dt_real": 60.0},
        {"ok": False, "goal": False, "label": "craft(lab,1)", "model_dt": 4.0, "dt_real": 9.0},
        {"ok": True, "goal": True, "label": "wait(,240)", "model_dt": 240.0, "dt_real": 100.0},
        {"ok": True, "goal": False, "label": "take(pair:iron)", "model_dt": None, "dt_real": 3.0},
    ]
    assert su.samples_from_trace(trace) == [("mine", 30.0, 35.0)]


def test_fuel_that_would_overflow_a_slot_is_masked(plan):
    cg = su.CorrectedGame(plan)
    base = macro.MacroGame(plan)
    s = macro.initial_state()
    s.inv[macro.IDX["coal"]] = 200.0
    s.inv[macro.IDX["burner-mining-drill"]] = 1.0
    s.inv[macro.IDX["stone-furnace"]] = 1.0
    s = base.step(s, macro.action_id("build_pair", "iron"))[0]
    s.inv[macro.IDX["coal"]] = 200.0
    f20 = macro.action_id("fuel_pairs", "iron", 20)
    f5 = macro.action_id("fuel_pairs", "iron", 5)
    assert cg.legal_mask(s)[f20] and base.legal_mask(s)[f20]
    s = cg.step(s, f20)[0]
    s = cg.step(s, f20)[0]  # 40 coal in each slot now
    s.inv[macro.IDX["coal"]] = 200.0
    assert base.legal_mask(s)[f20] and not cg.legal_mask(s)[f20]  # 60 > 50
    assert cg.legal_mask(s)[f5] or cg.legal_mask(s)[macro.action_id("fuel_pairs", "iron", 8)]
    boiler = macro.action_id("fuel_boiler", "", 40)
    s.power = True
    s.boiler_j = 20 * macro.consts().coal_j
    assert base.legal_mask(s)[boiler] and not cg.legal_mask(s)[boiler]
