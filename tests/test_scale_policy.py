"""The orchestrator's pure decision function (live/scale/policy.py)."""

from __future__ import annotations

import pytest

from live.scale.policy import (
    CLOSING,
    GB_KB,
    RUNNING,
    STARTING,
    Close,
    Config,
    Inst,
    Kill,
    Memory,
    Start,
    State,
    decide,
    estimate_new_pss,
    pick_victim,
)

CFG = Config(add_floor_kb=14 * GB_KB, close_floor_kb=10 * GB_KB, resume_margin_kb=2 * GB_KB)


def inst(i, started, pss=500_000, state=RUNNING, closing_since=None):
    return Inst(f"i{i}", float(started), pss, state, closing_since)


def acts(d):
    return list(d.actions)


def test_config_rejects_inverted_floors():
    with pytest.raises(ValueError, match="must not exceed"):
        Config(add_floor_kb=5 * GB_KB, close_floor_kb=6 * GB_KB)


def test_config_rejects_unknown_victim():
    with pytest.raises(ValueError, match="unknown victim"):
        Config(victim="oldest")


def test_pick_victim_newest_and_highest_pss():
    a, b, c = inst(1, 1, pss=900), inst(2, 2, pss=100), inst(3, 3, pss=500)
    assert pick_victim([a, b, c], "newest") is c
    assert pick_victim([a, b, c], "highest_pss") is a
    tie = [inst(1, 1, pss=5), inst(2, 2, pss=5)]
    assert pick_victim(tie, "highest_pss").id == "i2"


def test_estimate_uses_mean_of_running_else_default():
    insts = [inst(1, 1, pss=400), inst(2, 2, pss=600), inst(3, 3, pss=0), inst(4, 4, 9, STARTING)]
    assert estimate_new_pss(insts, CFG) == 500
    assert estimate_new_pss([], CFG) == CFG.est_new_pss_kb
    assert estimate_new_pss([inst(1, 1, pss=0)], CFG) == CFG.est_new_pss_kb


def test_starts_when_target_wants_more_and_memory_allows():
    d = decide(0.0, Memory(30 * GB_KB), [], 3, CFG, State())
    assert acts(d) == [Start()]
    assert d.state.last_add == 0.0


def test_start_blocked_when_projected_below_add_floor():
    # 14.5 GB free, a new instance is priced at 1 GB -> 13.5 < 14: wait
    d = decide(0.0, Memory(int(14.5 * GB_KB)), [], 3, CFG, State())
    assert acts(d) == []
    assert "add-blocked" in d.notes[0]
    assert d.state.blocked
    d = decide(1.0, Memory(30 * GB_KB), [], 3, CFG, d.state)
    assert acts(d) == [Start()]
    assert not d.state.blocked


def test_start_spacing_and_max_starting():
    st = State(last_add=0.0)
    assert acts(decide(1.0, Memory(30 * GB_KB), [], 3, CFG, st)) == []
    assert acts(decide(2.0, Memory(30 * GB_KB), [], 3, CFG, st)) == [Start()]
    starting = [inst(1, 0, state=STARTING)]
    assert acts(decide(5.0, Memory(30 * GB_KB), starting, 3, CFG, State())) == []


def test_no_start_at_target_or_max_instances():
    assert acts(decide(0.0, Memory(30 * GB_KB), [inst(1, 0)], 1, CFG, State())) == []
    cfg = Config(max_instances=1)
    assert acts(decide(0.0, Memory(30 * GB_KB), [inst(1, 0)], 5, cfg, State())) == []


def test_ram_pressure_closes_newest_one_per_interval():
    insts = [inst(1, 1), inst(2, 2), inst(3, 3)]
    d = decide(100.0, Memory(9 * GB_KB), insts, 3, CFG, State())
    assert acts(d) == [Close("i3", "guard-ram")]
    assert d.state.shedding
    assert d.state.tripped
    assert d.state.last_close == 100.0
    # inside the spacing window nothing more is closed
    d2 = decide(101.0, Memory(9 * GB_KB), [insts[0], insts[1]], 3, CFG, d.state)
    assert acts(d2) == []
    d3 = decide(106.0, Memory(9 * GB_KB), [insts[0], insts[1]], 3, CFG, d.state)
    assert acts(d3) == [Close("i2", "guard-ram")]


def test_pressure_highest_pss_victim():
    cfg = Config(victim="highest_pss")
    insts = [inst(1, 1, pss=900_000), inst(2, 2, pss=100_000)]
    d = decide(0.0, Memory(1 * GB_KB), insts, 2, cfg, State())
    assert acts(d) == [Close("i1", "guard-ram")]


def test_pending_close_memory_counts_as_available():
    # 9 GB free is below the 10 GB floor, but a closing instance returns 2 GB
    insts = [inst(1, 1), inst(2, 2, pss=2 * GB_KB, state=CLOSING, closing_since=99.0)]
    d = decide(100.0, Memory(9 * GB_KB), insts, 2, CFG, State(last_close=0.0))
    assert acts(d) == []
    assert d.state.shedding


def test_pressure_with_pending_close_that_is_not_enough_closes_another():
    insts = [inst(1, 1), inst(2, 2, pss=100_000, state=CLOSING, closing_since=99.0)]
    d = decide(100.0, Memory(5 * GB_KB), insts, 2, CFG, State(last_close=0.0))
    assert acts(d) == [Close("i1", "guard-ram")]


def test_kill_after_timeout_and_not_before():
    insts = [inst(1, 1, state=CLOSING, closing_since=0.0)]
    assert acts(decide(9.9, Memory(30 * GB_KB), insts, 0, CFG, State())) == []
    assert acts(decide(10.0, Memory(30 * GB_KB), insts, 0, CFG, State())) == [
        Kill("i1", "close-timeout")
    ]


def test_kill_and_close_in_the_same_tick():
    insts = [inst(1, 1, state=CLOSING, closing_since=0.0), inst(2, 2)]
    d = decide(20.0, Memory(1 * GB_KB), insts, 2, CFG, State())
    assert acts(d) == [Kill("i1", "close-timeout"), Close("i2", "guard-ram")]


def test_closing_without_timestamp_is_never_killed():
    insts = [inst(1, 1, state=CLOSING, closing_since=None)]
    assert acts(decide(1e9, Memory(30 * GB_KB), insts, 0, CFG, State())) == []


def test_hysteresis_no_restart_until_margin_above_add_floor():
    st = State(shedding=True, tripped=True)
    cfg = Config(retry_after_trip=True)
    insts = [inst(1, 1)]
    # above the add floor (14) but below floor + margin (16): still shedding
    d = decide(0.0, Memory(15 * GB_KB), insts, 3, cfg, st)
    assert acts(d) == []
    assert d.state.shedding
    d = decide(1.0, Memory(17 * GB_KB), insts, 3, cfg, d.state)
    assert not d.state.shedding
    assert acts(d) == [Start()]


def test_hysteresis_waits_for_closing_instances_to_finish():
    st = State(shedding=True, tripped=True)
    insts = [inst(1, 1, state=CLOSING, closing_since=0.0)]
    d = decide(1.0, Memory(30 * GB_KB), insts, 3, Config(retry_after_trip=True), st)
    assert d.state.shedding
    assert acts(d) == []


def test_tripped_ramp_does_not_restart_by_default():
    st = State(tripped=True)
    d = decide(0.0, Memory(40 * GB_KB), [], 3, CFG, st)
    assert acts(d) == []


def test_swap_growth_triggers_close_and_baseline_is_first_reading():
    insts = [inst(1, 1), inst(2, 2)]
    d = decide(0.0, Memory(40 * GB_KB, swap_used_kb=1000), insts, 2, CFG, State())
    assert d.state.swap_baseline_kb == 1000
    assert acts(d) == []
    grown = Memory(40 * GB_KB, swap_used_kb=1000 + CFG.swap_growth_kb)
    d2 = decide(10.0, grown, insts, 2, CFG, d.state)
    assert acts(d2) == [Close("i2", "guard-swap")]
    # a close is already in flight: swap alone does not order another
    d3 = decide(
        20.0, grown, [insts[0], inst(2, 2, state=CLOSING, closing_since=15.0)], 2, CFG, d2.state
    )
    assert acts(d3) == []


def test_swap_growth_with_low_ram_is_reported_as_ram():
    d = decide(
        0.0,
        Memory(1 * GB_KB, swap_used_kb=10**7),
        [inst(1, 1)],
        1,
        CFG,
        State(swap_baseline_kb=0),
    )
    assert acts(d) == [Close("i1", "guard-ram")]


def test_pressure_with_nothing_to_close():
    d = decide(0.0, Memory(1 * GB_KB), [], 3, CFG, State())
    assert acts(d) == []
    assert d.state.tripped


def test_pss_cap_closes_offenders_newest_first():
    cfg = Config(pss_cap_kb=1000)
    insts = [inst(1, 1, pss=2000), inst(2, 2, pss=500), inst(3, 3, pss=3000)]
    d = decide(0.0, Memory(40 * GB_KB), insts, 3, cfg, State())
    assert acts(d) == [Close("i3", "pss-cap"), Close("i1", "pss-cap")]
    # under pressure the cap closes already ordered are the shedding for this tick
    d2 = decide(0.0, Memory(1 * GB_KB), insts, 3, cfg, State())
    assert [a.reason for a in acts(d2)] == ["pss-cap", "pss-cap"]
    assert d2.state.shedding


def test_target_reduced_closes_surplus_with_spacing():
    insts = [inst(1, 1), inst(2, 2), inst(3, 3)]
    d = decide(100.0, Memory(40 * GB_KB), insts, 1, CFG, State())
    assert acts(d) == [Close("i3", "target-reduced")]
    d2 = decide(101.0, Memory(40 * GB_KB), insts[:2], 1, CFG, d.state)
    assert acts(d2) == []
    d3 = decide(106.0, Memory(40 * GB_KB), insts[:2], 1, CFG, d.state)
    assert acts(d3) == [Close("i2", "target-reduced")]


def test_stop_closes_everything_newest_first_and_starts_nothing():
    insts = [inst(1, 1), inst(2, 2), inst(3, 3, state=CLOSING, closing_since=5.0)]
    d = decide(6.0, Memory(40 * GB_KB), insts, 9, CFG, State(), stop=True)
    assert acts(d) == [Close("i2", "stop-file"), Close("i1", "stop-file")]
    assert d.state.last_close == 6.0


def test_stop_with_nothing_live_keeps_last_close():
    d = decide(6.0, Memory(40 * GB_KB), [], 9, CFG, State(last_close=1.0), stop=True)
    assert acts(d) == []
    assert d.state.last_close == 1.0
