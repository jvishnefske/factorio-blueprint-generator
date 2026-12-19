"""Macro plans replayed in the real SimWorld, and how well the macro-world predicted them."""

import json

import numpy as np
import pytest

from az import calib, executor, guide, macro, sites, world

A = macro.action_id


@pytest.fixture(autouse=True)
def _cwd_is_tmp(tmp_path, monkeypatch):
    """Paths must lie in the cwd, the checkout or the scratch tree (safepath); CI's tmp dir is
    none of them."""
    monkeypatch.chdir(tmp_path)


@pytest.fixture(scope="module")
def plan():
    return sites.plan_sites(world.real_map(True))


def test_the_reference_plan_replays_in_simworld_and_reaches_m3(plan):
    res = executor.replay(plan, guide.reference_actions())
    assert res.ok, res.error
    # the compiler's own M1-M3 mission needs 1999.9 s on this map (tests/test_realmap.py's map)
    assert res.goal_time == pytest.approx(1394.2, abs=1.0)
    assert res.goal_time < world.COMPILER_M3_S
    assert len(res.traces) < len(guide.reference_actions()) + 1
    assert all(t.t1 >= t.t0 for t in res.traces)


def test_macro_world_predicts_the_replayed_plan_within_two_percent(plan):
    game = macro.MacroGame(plan)
    s = macro.initial_state()
    for a in guide.reference_actions():
        s, _r, done = game.step(s, a)
        if done:
            break
    replayed = executor.replay(plan, guide.reference_actions()).goal_time
    assert s.done_t == pytest.approx(replayed, rel=0.02)


def test_an_action_simworld_refuses_is_a_replay_error(plan):
    ex = executor.Executor(plan)
    with pytest.raises(executor.ReplayError):
        ex.run_action(macro.ACTIONS[A("build_pair", "copper")])  # a drill, but no furnace after...
        ex.run_action(macro.ACTIONS[A("build_pair", "copper")])
    res = executor.Executor(plan).run([A("build_lab")])  # no power, no lab
    assert not res.ok and res.error and res.goal_time is None


def test_a_plan_that_stops_short_reports_goal_not_reached(plan):
    res = executor.replay(plan, [A("mine", "coal", 5)])
    assert not res.ok and res.error == "goal not reached" and res.final_time > 0


def test_random_plans_replay_with_no_refusals_and_a_small_time_error(plan):
    game = macro.MacroGame(plan, overhead={})
    rng = np.random.default_rng(7)
    results = []
    for _ in range(3):
        actions, clock = calib.random_plan(game, rng, 14, guide.reference_actions()[:20])
        results.append(calib.compare(plan, actions, clock))
    summary = calib.summarise(results)
    assert summary["refused"] == 0 and summary["actions_run"] == summary["actions_offered"]
    assert abs(summary["plan_time_rel_error_mean"]) < 0.05
    fitted = calib.fit_overhead(summary)
    assert all(isinstance(v, float) for v in fitted.values())


def test_summarise_and_fit_on_synthetic_rows():
    results = [
        {
            "rows": [
                {"kind": "mine", "label": "m", "sim_dt": 10.0, "macro_dt": 9.0},
                {"kind": "wait", "label": "w", "sim_dt": 5.0, "macro_dt": 5.0},
            ],
            "refused": {"index": 2, "action": "take(pair:iron)", "error": "x"},
            "sim_t": 15.0,
            "macro_t": 14.0,
        }
    ]
    s = calib.summarise(results)
    assert s["refused"] == 1 and s["refused_by_kind"] == {"take": 1}
    assert s["actions_run"] == 2 and s["actions_offered"] == 3
    assert s["per_kind"]["mine"]["mean_extra_s"] == 1.0
    assert calib.fit_overhead(s) == {"mine": 1.0}
    assert s["plan_time_rel_error_mean"] == pytest.approx(1 / 15, abs=1e-4)


def test_calib_cli_writes_summary_and_overhead(tmp_path):
    out, fit = tmp_path / "s.json", tmp_path / "o.json"
    code = calib.main(
        ["--plans", "1", "--length", "6", "--seed", "1", "--out", str(out), "--fit", str(fit)]
    )
    assert code == 0 and out.exists() and fit.exists()
    again = calib.main(["--plans", "1", "--length", "4", "--seed", "2", "--overhead", str(fit)])
    assert again == 0
    reach = calib.main(["--plans", "1", "--length", "4", "--seed", "3", "--from-reference"])
    assert reach == 0


def test_validate_judges_a_plan_in_simworld_and_reports_the_baselines(tmp_path, capsys):
    from az import validate

    plan_file = tmp_path / "best_plan.json"
    plan_file.write_text(
        json.dumps({"actions": guide.reference_actions(), "where": "unit-test", "time": 1.0})
    )
    out = tmp_path / "report.json"
    assert validate.main([str(tmp_path), "--out", str(out)]) == 0
    report = json.loads(out.read_text())
    assert report["compiler_mission_s"] == validate.COMPILER_S
    assert report["found"]["verified"] and report["reference"]["verified"]
    assert report["found"]["simworld_s"] == pytest.approx(report["found"]["macro_s"], rel=0.02)
    assert "found_where" in capsys.readouterr().out


def test_validate_rejects_an_illegal_or_short_plan(tmp_path):
    from az import validate

    site_plan = sites.plan_sites(world.real_map(True))
    assert validate.macro_time(site_plan, [A("build_lab")]) is None  # illegal in the macro-world
    assert validate.macro_time(site_plan, [A("wait", "", 5)]) is None  # legal, no goal
    bad = tmp_path / "p.json"
    bad.write_text(json.dumps({"actions": [A("wait", "", 5)]}))
    assert validate.main(["--plan", str(bad)]) == 1
    with pytest.raises(SystemExit):
        validate.main([])


def test_the_compiler_baseline_constant_is_what_simworld_measures():
    from factorio_bot import gamedata
    from live import compiler as co
    from live.engine import Engine
    from live.simworld import SimWorld

    gd = gamedata.load()
    mission = co.Compiler(
        terrain=world.real_map(True), gd=gd, config=co.Config(start_inventory=dict(world.START))
    ).compile(through="M3")
    sim = SimWorld(gd=gd, sim_map=world.real_map(True), inventory=dict(world.START))
    engine = Engine(sim, log=lambda *_: None, clock=lambda: sim.time, sleep=sim.advance)
    assert engine.run(mission).ok
    done = max(sim.research_done_at[t] for t in macro.GOAL)
    assert done == pytest.approx(world.COMPILER_M3_S, abs=0.5)
