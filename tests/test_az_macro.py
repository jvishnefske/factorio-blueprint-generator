"""The macro-world: the action table, legality, machine physics, research and the reference plan."""

import math

import numpy as np
import pytest

from az import guide, macro, sites, world

A = macro.action_id


@pytest.fixture(scope="module")
def plan():
    return sites.plan_sites(world.real_map(True))


@pytest.fixture(scope="module")
def game(plan):
    return macro.MacroGame(plan)


def play(game, actions, s=None):
    s = s or macro.initial_state()
    for a in actions:
        assert game.legal_mask(s)[a], (macro.ACTIONS[a].label(), s.inv)
        s, _r, _d = game.step(s, a)
    return s


def test_action_table_is_in_the_target_size_range_and_unique():
    assert 64 <= macro.N_ACTIONS <= 512
    labels = [a.label() for a in macro.ACTIONS]
    assert len(set(labels)) == macro.N_ACTIONS
    assert macro.ACTIONS[A("mine", "coal", 20)].kind == "mine"
    assert macro.N_FEATURES == macro.N_STATE_FEATURES + macro.N_ACTIONS


def test_only_possible_actions_are_legal_at_the_start(game):
    s = macro.initial_state()
    mask = game.legal_mask(s)
    legal = {macro.ACTIONS[i].kind for i in np.flatnonzero(mask)}
    # the start kit: one drill, one furnace, a log; plates and coal are all still ore
    assert {"mine", "wait", "build_pair", "build_smelter"} <= legal
    assert not mask[A("build_power")] and not mask[A("build_lab")]
    assert not mask[A("craft", "lab", 1)] and not mask[A("craft", "boiler", 1)]
    assert not mask[A("fuel_pairs", "iron", 2)] and not mask[A("take", "pair:iron")]
    assert not mask[A("queue", "automation")] and not mask[A("insert_packs")]


def test_step_is_pure_and_clone_is_independent(game):
    s = macro.initial_state()
    before = (s.t, list(s.inv), s.pairs)
    n, r, done = game.step(s, A("mine", "coal", 10))
    assert (s.t, list(s.inv), s.pairs) == before
    assert n.t > 0 and n.have("coal") == 10 and r < 0 and not done
    c = n.clone()
    c.inv[0] = 99.0
    assert n.inv[0] != 99.0


def test_mining_walks_then_mines_at_hand_speed(game, plan):
    s, r, _ = game.step(macro.initial_state(), A("mine", "iron-ore", 10))
    walk = plan.dist(sites.SPAWN, sites.HUB) / macro.consts().walk_speed
    assert s.t == pytest.approx(walk + 10 * 2.0 + macro.FITTED_OVERHEAD.get("mine", 0.0))
    assert s.loc == sites.HUB
    assert r == pytest.approx(-s.t / macro.T_SCALE)


def test_a_fuelled_pair_makes_a_plate_every_four_seconds(game):
    s = play(game, [A("mine", "coal", 10), A("build_pair", "iron"), A("fuel_pairs", "iron", 5)])
    t0 = s.t
    s, _r, _d = game.step(s, A("wait", "", 60))
    assert s.t - t0 == pytest.approx(60 + macro.FITTED_OVERHEAD.get("wait", 0.0))
    kind, _loc, drill_s, furnace_s, _ore, plates, made = s.pairs[0]
    assert kind == "iron"
    assert plates == pytest.approx(0.25 * 60, abs=0.5)
    assert made == pytest.approx(plates)
    c = macro.consts()
    assert drill_s == pytest.approx(5 * c.drill_s_per_coal - 60, abs=1.5)
    assert furnace_s == pytest.approx(5 * c.furnace_s_per_coal - 60, abs=1.5)


def test_a_drill_without_fuel_makes_nothing_and_fuel_runs_out(game):
    c = macro.consts()
    s = play(game, [A("mine", "coal", 10), A("build_pair", "iron"), A("fuel_pairs", "iron", 2)])
    s, *_ = game.step(s, A("wait", "", 240))
    plates_after = s.pairs[0][5]
    drill_life = 2 * c.drill_s_per_coal  # the drill is the one that runs out first
    assert plates_after == pytest.approx(0.25 * drill_life, abs=1.0)
    s2, *_ = game.step(s, A("wait", "", 240))
    assert s2.pairs[0][5] == pytest.approx(plates_after)  # nothing more once both are dry


def test_ore_buffer_and_output_slot_are_capped():
    c = macro.consts()
    drill_s, furn_s, ore, plates = macro._run_furnace(1e4, 0.0, 0.0, 0.0, 1e3, True, c)
    assert (drill_s, ore, plates) == (pytest.approx(1e4 - 200), pytest.approx(50.0), 0.0)
    _, _, ore, plates = macro._run_furnace(0.0, 1e4, 500.0, 0.0, 1e3, False, c)
    assert plates == pytest.approx(macro.PLATE_CAP)  # an unemptied furnace stops at a stack
    assert ore == pytest.approx(500.0 - macro.PLATE_CAP)


def test_triggers_unlock_recipes_in_the_games_order(game):
    s = macro.initial_state()
    assert not game.legal_mask(s)[A("craft", "offshore-pump", 1)]
    s.made_iron = 50.0
    macro._grant_triggers(s)
    assert s.researched & macro.B_STEAM
    s.inv[macro.IDX["iron-plate"]] = 20.0
    assert game.legal_mask(s)[A("craft", "offshore-pump", 1)]
    s.made_copper = 10.0
    macro._grant_triggers(s)
    assert s.researched & macro.B_ELEC and not s.researched & macro.B_PACK
    s.lab_crafted = True
    macro._grant_triggers(s)
    assert s.researched & macro.B_PACK


def test_crafting_uses_a_spare_furnace_before_stone():
    need, sec, used = macro.craft_plan("boiler", 1, furnace_stock=1)
    assert used == 1 and need == {"iron-plate": 4}
    need2, sec2, used2 = macro.craft_plan("boiler", 1, furnace_stock=0)
    assert (
        used2 == 0 and need2 == {"iron-plate": 4, "stone": 5} and sec2 == pytest.approx(sec + 0.5)
    )
    # a burner drill: 3 gears + 3 plates + a furnace
    need3, _sec, used3 = macro.craft_plan("burner-mining-drill", 1, furnace_stock=1)
    assert used3 == 1 and need3 == {"iron-plate": 9}


def test_load_take_and_smelter_cycle(game):
    s = play(
        game,
        [
            A("mine", "iron-ore", 10),
            A("mine", "coal", 5),
            A("build_smelter", "iron"),
            A("load", "iron", 10),
        ],
    )
    assert s.have("iron-ore") == 0
    assert s.smelters[0][2] + s.smelters[0][3] == pytest.approx(10.0)  # loaded, smelting
    assert not game.legal_mask(s)[A("take", "smelter:iron")]
    s, *_ = game.step(s, A("wait", "", 60))
    assert game.legal_mask(s)[A("take", "smelter:iron")]
    s, *_ = game.step(s, A("take", "smelter:iron"))
    assert s.have("iron-plate") == 10 and s.smelters[0][3] == pytest.approx(0.0)
    assert s.made_iron == pytest.approx(10.0)


def test_reference_plan_reaches_the_goal_and_matches_the_replayed_time(game):
    s = macro.initial_state()
    for a in guide.reference_actions():
        assert game.legal_mask(s)[a], macro.ACTIONS[a].label()
        s, _r, done = game.step(s, a)
        if done:
            break
    assert done and s.done_t is not None
    # SimWorld replays this plan to the goal at 1394 s (tests/test_az_replay.py)
    assert s.done_t == pytest.approx(1394.0, rel=0.02)
    assert s.researched & macro.B_AUTO and s.researched & macro.B_EDRILL
    assert not game.legal_mask(s).any()  # terminal: nothing legal


def test_research_needs_packs_power_and_a_queue_and_wastes_a_hair():
    c = macro.consts()
    s = macro.initial_state()
    s.power, s.labs, s.boiler_j = True, 1, 1e8
    s.researched = macro.B_PACK
    s.queue = ("automation",)
    s.lab_packs = (10.0, 0.0)
    macro.advance(s, 200.0)
    assert not s.researched & macro.B_AUTO  # exactly the unit count is a hair short
    s.lab_packs = (10.2, 0.0)
    macro.advance(s, 200.0)
    assert s.researched & macro.B_AUTO and s.queue == ()
    assert s.units == 0.0 and c.units["automation"] == 10


def test_two_labs_halve_the_research_time():
    def goal_time(labs):
        s = macro.initial_state()
        s.power, s.labs, s.boiler_j = True, labs, 1e9
        s.researched = macro.B_PACK
        s.queue = ("automation", "electric-mining-drill")
        s.lab_packs = (40.0, 40.0)
        macro.advance(s, 2000.0)
        return s.done_t

    assert goal_time(1) == pytest.approx(350.1, abs=0.5)
    assert goal_time(2) == pytest.approx(175.05, abs=0.5)


def test_no_boiler_fuel_means_no_research():
    s = macro.initial_state()
    s.power, s.labs, s.boiler_j = True, 1, 0.0
    s.researched, s.queue, s.lab_packs = macro.B_PACK, ("automation",), (20.0, 0.0)
    macro.advance(s, 300.0)
    assert s.units == 0.0 and s.lab_packs[0] == 20.0


def test_truncation_penalises_an_episode_that_runs_out_of_moves(game):
    s = macro.initial_state()
    s.moves = macro.MAX_MOVES - 1
    n, r, done = game.step(s, A("wait", "", 5))
    assert done and not n.done
    assert r == pytest.approx(-(5 + macro.FITTED_OVERHEAD.get("wait", 0)) / macro.T_SCALE - 1.0)


def test_features_are_finite_fixed_size_and_end_with_the_mask(game):
    s = play(game, [A("mine", "coal", 10), A("build_pair", "iron")])
    f = game.features(s)
    assert f.shape == (macro.N_FEATURES,) and f.dtype == np.float32 and np.isfinite(f).all()
    assert np.array_equal(f[macro.N_STATE_FEATURES :] > 0.5, game.legal_mask(s))
    assert f[1 + s.loc] == 1.0


def test_value_target_is_normalised_time_to_go():
    assert macro.value_target(0.0) == 0.0
    assert macro.value_target(1800.0) == pytest.approx(-0.5)
    assert macro.value_target(1e6) == -1.0


def test_step_costs_microseconds_not_milliseconds(game):
    import time

    s = macro.initial_state()
    t0 = time.perf_counter()
    for _ in range(300):
        game.legal_mask(s)
        game.step(s, A("wait", "", 5))
    per = (time.perf_counter() - t0) / 300
    assert per < 2e-3  # SimWorld needs 20-30 ms per primitive; the budget here is generous
    assert math.isfinite(per)
