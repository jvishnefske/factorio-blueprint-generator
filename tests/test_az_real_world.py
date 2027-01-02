"""az/real/world.py and az/real/obs.py with injected readers (no game)."""

from __future__ import annotations

import numpy as np
import pytest

from az import macro, sites, world
from az.real import obs as ob
from az.real.world import RealWorld, interpolate_finish


class Clock:
    def __init__(self):
        self.tick = 1000

    def __call__(self):
        return self.tick


class Reader:
    """A NetResearch look-alike: callable, with .progress."""

    def __init__(self):
        self.state = None
        self.progress = {}

    def __call__(self):
        return self.state

    def put(self, researched, current, ticks, progress=0.0):
        self.state = (frozenset(researched), current)
        self.progress = {"ticks": ticks, "progress": progress}


def make(**kw):
    clk, rd = Clock(), Reader()
    w = RealWorld(
        tick=clk,
        inventory=lambda: {"coal": 3},
        research=rd,
        entities_at=lambda x, y: {"iron-plate": 4} if (x, y) == (1.0, 2.0) else None,
        tick0=1000,
        sleep=lambda s: setattr(clk, "tick", clk.tick + 15),
        tech_seconds=lambda t: 100.0,
        **kw,
    )
    return w, clk, rd


def test_time_inventory_and_entities():
    w, clk, _ = make()
    clk.tick = 1000 + 120
    assert w.time == 2.0 and w.inventory == {"coal": 3}
    assert w.entity_at(1.0, 2.0).outputs == {"iron-plate": 4.0}
    assert w.entity_at(5.0, 5.0) is None


def test_advance_waits_game_time():
    w, clk, _ = make()
    w.advance(2.0)
    assert clk.tick >= 1000 + 120
    before = clk.tick
    w.advance(0)
    assert clk.tick == before


def test_a_stepped_game_is_asked_for_the_whole_wait_at_once():
    asked: list[float] = []
    clk = Clock()

    def run(seconds):  # a tick-stepped game: it runs exactly what it is asked, or stops early
        asked.append(seconds)
        clk.tick += round(min(seconds, 100.0) * 60)

    w = RealWorld(
        tick=clk,
        inventory=dict,
        research=Reader(),
        entities_at=lambda x, y: None,
        tick0=1000,
        sleep=run,
        stepped=True,
    )
    w.advance(180.0)
    assert asked == [180.0, 80.0] and w.time == 180.0  # one call, and the rest after a stop


def test_research_bracket_and_midpoint():
    w, clk, rd = make()
    w.poll_research()  # nothing read yet
    assert w.researched == set()
    rd.put([], "automation", 1000 + 600, 0.2)
    w.poll_research()
    rd.put(["automation"], None, 1000 + 1800)
    w.poll_research()
    assert w.researched == {"automation"}
    assert w.research_bracket["automation"] == (10.0, 30.0)
    # interpolation: at 10 s the tech was 20% done, 100 lab-s total -> 10 + 0.8*100 = 90: outside
    # the bracket, so the midpoint is used
    assert w.research_done_at["automation"] == 20.0


def test_research_interpolation_inside_the_bracket():
    w, clk, rd = make()
    rd.put([], "automation", 1000 + 600, 0.9)
    w.poll_research()
    rd.put(["automation"], None, 1000 + 1800)
    w.poll_research()
    assert w.research_done_at["automation"] == pytest.approx(10.0 + 0.1 * 100.0)


def test_same_reading_is_not_processed_twice():
    w, clk, rd = make()
    rd.put(["automation"], None, 1000 + 600)
    w.poll_research()
    w._researched.discard("automation")
    w.poll_research()  # same save tick: ignored
    assert "automation" not in w._researched


def test_exact_research_uses_the_poll_time():
    seen = {"automation": True}
    w, clk, rd = make(exact_research=lambda t: seen.get(t, False))
    clk.tick = 1000 + 300
    w.poll_research()
    assert w.research_done_at == {"automation": 5.0} and w.exact_calls == 1
    seen["electric-mining-drill"] = True
    clk.tick += 60
    w.poll_research()
    assert w.research_done_at["electric-mining-drill"] == 6.0
    assert w.research_bracket["electric-mining-drill"] == (5.0, 6.0)


def test_interpolate_finish_falls_back_outside_bracket():
    assert interpolate_finish(10.0, 0.5, 20.0, (10.0, 30.0)) == 20.0
    assert interpolate_finish(10.0, 0.0, 100.0, (10.0, 30.0)) == 20.0


# -- obs.py ------------------------------------------------------------------------------


@pytest.fixture(scope="module")
def plan():
    return sites.plan_sites(world.real_map(True))


def base_obs(**kw):
    d = dict(tick=600, pos=(0.0, 0.0), inventory={"coal": 7, "wood": 2})
    d.update(kw)
    return ob.RealObs(**d)


def test_reconcile_fuel_keeps_the_model_inside_the_band_and_snaps_outside():
    assert ob.reconcile_fuel(25.0, 1, 20.0) == 25.0  # band [20, 40]
    assert ob.reconcile_fuel(5.0, 1, 20.0) == 20.0
    assert ob.reconcile_fuel(90.0, 1, 20.0) == 40.0
    assert ob.reconcile_fuel(3.0, 0, 20.0) == 3.0


def test_nearest_anchor(plan):
    hub = plan.anchors[sites.HUB]
    assert ob.nearest_anchor((hub[0] + 1, hub[1]), plan, sites.SPAWN) == sites.HUB
    assert ob.nearest_anchor((1e4, 1e4), plan, sites.COAL) == sites.COAL


def test_research_bits():
    assert ob.research_bits(frozenset({"steam-power", "automation"})) == 1 | 8
    assert ob.research_bits(frozenset()) == 0


def test_correct_overwrites_what_the_server_shows(plan):
    game = macro.MacroGame(plan)
    s = macro.initial_state()
    for k, a, b in (("mine", "coal", 20), ("build_pair", "iron", 0), ("fuel_pairs", "iron", 5)):
        s, _r, _d = game.step(s, macro.action_id(k, a, b))
    c = macro.consts()
    o = base_obs(
        tick=3600,
        pos=plan.anchors[sites.HUB],
        inventory={"coal": 9, "wood": 1, "stone-furnace": 0},
        pairs=[(ob.MachineRead(fuel=1), ob.MachineRead(fuel=0, ore=3, plates=2))],
        researched=frozenset({"steam-power"}),
    )
    got = ob.correct(s, o, plan)
    assert got.t == 60.0 and got.loc == sites.HUB
    assert got.have("coal") == 9.0 and got.have("wood") == 1.0 and got.have("stone") == 0.0
    kind, loc, ds, fs, ore, plates, made = got.pairs[0]
    assert ds <= 2 * c.drill_s_per_coal and ds >= c.drill_s_per_coal
    assert (ore, plates) == (3.0, 2.0) and made >= 2.0
    assert fs <= c.furnace_s_per_coal
    assert got.researched & macro.B_STEAM
    assert s.t != got.t  # the prior is untouched (clone)


def test_correct_smelters_boiler_labs_and_queue(plan):
    game = macro.MacroGame(plan)
    s = macro.initial_state()
    s.inv[macro.IDX["stone-furnace"]] = 3
    s, _r, _d = game.step(s, macro.action_id("build_smelter", "iron"))
    s.power = True
    s.labs = 2
    s.boiler_j = 3.0 * macro.consts().coal_j
    o = base_obs(
        smelters=[ob.MachineRead(fuel=2, ore=10, plates=4)],
        boiler=ob.MachineRead(fuel=5),
        labs=[ob.MachineRead(packs=7), None],
        queue=("automation", "junk"),
    )
    got = ob.correct(s, o, plan)
    assert got.smelters[0][2:] == (10.0, 4.0)
    assert got.boiler_j >= 5 * macro.consts().coal_j
    assert got.lab_packs[0] == 7.0 and got.queue == ("automation",)


def test_feature_agreement_reports_differences(plan):
    game = macro.MacroGame(plan)
    s = macro.initial_state()
    f1 = game.features(s)
    s2 = s.clone()
    s2.inv[macro.IDX["coal"]] = 5.0
    f2 = game.features(s2)
    same = ob.feature_agreement(f1, f1)
    assert same["state_max_abs"] == 0.0 and same["mask_agree"] and same["differs"] == {}
    diff = ob.feature_agreement(f1, f2)
    assert 9 + macro.IDX["coal"] in diff["differs"]
    with pytest.raises(ValueError):
        ob.feature_agreement(f1, f1[:10])
    f3 = f1.copy()
    f3[macro.N_STATE_FEATURES] = 1 - f3[macro.N_STATE_FEATURES]
    assert not ob.feature_agreement(f1, f3)["mask_agree"]
    assert isinstance(f1, np.ndarray)


def test_correct_holds_back_a_goal_the_server_has_not_shown(plan):
    s = macro.initial_state()
    s.researched = macro.B_STEAM | macro.B_ELEC | macro.B_PACK | macro.B_AUTO | macro.B_EDRILL
    s.done_t = 100.0
    s.t = 100.0
    got = ob.correct(s, base_obs(tick=6000, researched=frozenset({"automation"})), plan)
    assert got.done_t is None and not got.done
    assert got.researched & macro.B_AUTO and not got.researched & macro.B_EDRILL
    assert got.queue == ("electric-mining-drill",) and got.units > 20
    done = ob.correct(s, base_obs(researched=frozenset(macro.TECHS)), plan)
    assert done.researched & macro.B_EDRILL and done.done_t == 100.0
