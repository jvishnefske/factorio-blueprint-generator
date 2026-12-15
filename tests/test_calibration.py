"""The simulator's calibration against live runs (live/calibrate.py, live/simworld.Calibration).

Unit tests for the pieces, plus the gate: the committed paired dataset and the
committed constants must keep the held-out error inside the tolerances stated
in live/data/sim-calibration.json. If the simulator's clock drifts (a change to
simworld timings, or a refit that only suits the training runs), these fail.
"""

import gzip
import json
import shutil
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from factorio_bot import gamedata  # noqa: E402
from live import calibrate as cb  # noqa: E402
from live.mission import Mission, Step, has_item, near  # noqa: E402
from live.simworld import (  # noqa: E402
    CALIBRATION_FILE,
    Calibration,
    SimMap,
    SimWorld,
    load_calibration,
)

GD = gamedata.load()
SPEED = GD.character.running_speed * 60  # tiles per second
DATASET = ROOT / "live" / "runs" / "calibration" / "dataset.json.gz"


# -- the SimWorld hook ---------------------------------------------------------


def walk(x, y, sid="w"):
    return Step(id=sid, kind="walk", params={"x": x, "y": y}, expect=[near(x, y, 1.0)])


def test_without_a_calibration_the_simulator_keeps_its_idealised_timings():
    world = SimWorld(gd=GD, sim_map=SimMap.nauvis_like())
    world.do_walk(walk(SPEED * 2, 0))
    assert world.time == pytest.approx(2.0, rel=1e-3)
    world.settle(walk(0, 0))
    assert world.time == pytest.approx(2.2, rel=1e-3)


def test_a_calibrated_walk_takes_the_detour_and_its_overhead_scales_with_speed():
    cal = Calibration(walk_detour=1.5, overhead_wall_s={"walk": 2.0})
    world = SimWorld(gd=GD, sim_map=SimMap.nauvis_like(), calibration=cal, speed=10.0)
    world.do_walk(walk(SPEED * 2, 0))
    assert world.time == pytest.approx(3.0, rel=1e-3)  # game time: speed-independent
    world.prepare(walk(0, 0))
    assert world.time == pytest.approx(3.0 + 20.0, rel=1e-3)  # 2 wall s at speed 10
    world.settle(walk(0, 0))
    assert world.time == pytest.approx(23.0, rel=1e-3)  # nothing after the action


def test_fast_mode_uses_its_own_terms_and_research_confirmation_costs_game_seconds():
    cal = Calibration.from_dict(
        {
            "overhead_wall_s": {"insert": 1.0},
            "fast": {
                "overhead_wall_s": {"insert": 3.0, "research": 5.0},
                "research_confirm_game_s": 60.0,
            },
        }
    )
    ins = Step(id="i", kind="insert", params={}, expect=[has_item("x", 0)])
    res = Step(id="r", kind="research", params={}, expect=[has_item("x", 0)])
    slow = SimWorld(gd=GD, calibration=cal, speed=1.0)
    slow.prepare(ins)
    assert slow.time == pytest.approx(1.0)
    fast = SimWorld(gd=GD, calibration=cal, speed=10.0)
    fast.prepare(ins)
    assert fast.time == pytest.approx(30.0)
    fast.prepare(res)
    fast.settle(res)
    assert fast.time == pytest.approx(30.0 + 50.0 + 60.0)
    plain = SimWorld(gd=GD)
    plain.prepare(ins)
    assert plain.time == 0.0
    assert Calibration(overhead_wall_s={"x": 2.0}).for_speed(10).overhead("x") == 2.0


def test_a_calibrated_craft_and_mine_are_scaled_by_their_factors():
    cal = Calibration(craft_factor=2.0, mine_factor=3.0)
    sim_map = SimMap.nauvis_like()
    tile = sim_map.nearest("stone", 0, 0)
    world = SimWorld(gd=GD, sim_map=sim_map, calibration=cal, start=(tile[0] + 0.5, tile[1] + 0.5))
    plain = SimWorld(gd=GD, sim_map=SimMap.nauvis_like(), start=(tile[0] + 0.5, tile[1] + 0.5))
    mine = Step(
        id="m",
        kind="mine_resource",
        params={"resource": "stone", "count": 5},
        expect=[has_item("stone", 5)],
    )
    world.do_mine_resource(mine)
    plain.do_mine_resource(mine)
    assert world.time == pytest.approx(3.0 * plain.time)
    craft = Step(id="c", kind="craft", params={"item": "stone-furnace", "count": 1}, expect=[])
    t0, p0 = world.time, plain.time
    world.do_craft(craft)
    plain.do_craft(craft)
    assert world.time - t0 == pytest.approx(2.0 * (plain.time - p0))


def test_a_finished_technology_shows_only_an_autosave_later():
    cal = Calibration(research_seen_after_game_s=60.0)
    world = SimWorld(gd=GD, calibration=cal)
    world.research_queue = ["automation"]
    world._finish_research()
    assert "automation" not in world.observe().researched
    world.time += 61.0
    assert "automation" in world.observe().researched
    assert "automation" in SimWorld(gd=GD).researched | {"automation"}


def test_calibration_round_trips_through_its_file_format(tmp_path):
    raw = {
        "params": {
            "walk_detour": 1.2,
            "overhead_wall_s": {"place": 1.5},
            "research_seen_after_game_s": 30,
        }
    }
    path = tmp_path / "cal.json"
    path.write_text(json.dumps(raw))
    cal = load_calibration(path)
    assert cal.walk_detour == 1.2 and cal.overhead("place") == 1.5
    assert cal.overhead("stamp") == 0.2  # no live data: the old default
    assert cal.research_seen_after_game_s == 30.0


# -- live data parsing ----------------------------------------------------------


LOG = """\
20:46:42 [progress] M1 10/211 steps verified (4.7%), 0 recoveries, tick 1000
20:47:28 [progress] M1 20/211 steps verified (9.5%), 0 recoveries, tick 2200
20:47:55 [progress] MILESTONE M1 REACHED (all its steps verified), tick 2500
20:47:55 [progress] M1 24/211 steps verified (11.4%), 0 recoveries, tick 2500
"""


def test_progress_lines_give_tick_anchors_and_milestone_lines_are_not_doubled():
    assert cb.parse_anchors(LOG) == [(10, 1000), (20, 2200), (24, 2500)]


def fake_run(entries, anchors=(), speed=1.0, has_ticks=False):
    return cb.LiveRun(
        run_id="run-x",
        path=Path("."),
        speed=speed,
        fast=None,
        commit=None,
        milestone_ticks={},
        entries=entries,
        anchors=list(anchors),
        start_inventory={},
        start_pose=(0.0, 0.0),
        has_ticks=has_ticks,
    )


def test_game_seconds_from_journal_ticks_run_to_the_next_steps_first_look():
    entries = [
        {"step": "a", "tick0": 600, "tick1": 1200, "duration": 9},
        {"step": "b", "tick0": 1260, "tick1": 1500, "duration": 4},
    ]
    game, start = cb.live_game_seconds(fake_run(entries, has_ticks=True))
    assert game == [11.0, 4.0] and start == 600


def test_game_seconds_without_ticks_share_each_block_by_wall_duration():
    entries = [{"step": f"s{i}", "status": "verified", "duration": 1.0} for i in range(4)]
    entries[3]["duration"] = 3.0
    # two steps per block: block 2 (steps 3-4, 4 wall s) took 480 ticks
    run = fake_run(entries, anchors=[(2, 240), (4, 720)])
    game, start = cb.live_game_seconds(run)
    assert game[2:] == pytest.approx([2.0, 6.0])  # 120 ticks/wall s
    assert game[:2] == pytest.approx([2.0, 2.0])  # head block: nearest rate
    assert start == pytest.approx(0.0)


def test_without_anchors_the_game_runs_at_the_runs_speed():
    entries = [{"step": "a", "status": "verified", "duration": 2.0}]
    game, start = cb.live_game_seconds(fake_run(entries, speed=10.0))
    assert game == [20.0] and start is None


# -- statistics and the fit ------------------------------------------------------


def test_spearman_is_one_for_monotone_pairs_and_handles_ties():
    assert cb.spearman([1, 2, 3, 4], [10, 20, 30, 400]) == pytest.approx(1.0)
    assert cb.spearman([1, 2, 3, 4], [4, 3, 2, 1]) == pytest.approx(-1.0)
    assert cb.spearman([1, 1, 2], [1, 2, 3]) == pytest.approx(0.866, abs=1e-3)
    assert cb.spearman([1, 2], [1, 2]) is None
    assert cb.spearman([1, 1, 1], [1, 2, 3]) is None


def test_stats_reports_bias_and_total_error():
    s = cb.stats([10.0, 20.0], [12.0, 24.0])
    assert s["bias_s"] == 3.0 and s["total_err_pct"] == 20.0 and s["mae_s"] == 3.0
    assert cb.stats([], []) == {"n": 0}


def row(kind, phys, live, speed=1.0, fast=0, split="train"):
    return {
        "kind": kind,
        "sim_phys_s": phys,
        "sim_game_s": phys + 0.2,
        "live_game_s": live,
        "speed": speed,
        "fast": fast,
        "split": split,
    }


def test_fit_recovers_a_detour_and_a_wall_overhead_that_scales_with_speed():
    # live = 1.3 * physics + speed * 2.0, at speeds 1 and 10
    rows = [row("walk", p, 1.3 * p + s * 2.0, speed=s) for p in (1, 5, 9, 20) for s in (1, 10)]
    params = cb.fit(rows)["params"]
    assert params["walk_detour"] == pytest.approx(1.3, abs=1e-3)
    assert params["overhead_wall_s"]["walk"] == pytest.approx(2.0, abs=1e-3)
    assert cb.predict(row("walk", 10, 0, speed=4.0), params) == pytest.approx(21.0, abs=1e-2)


def test_fit_separates_research_latency_from_its_gui_overhead_by_speed():
    rows = [
        row("research", 0.4, 0.4 + s * 6.0 + 70.0, speed=s, fast=int(s > 1)) for s in (1, 1, 9, 9)
    ]
    params = cb.fit(rows)["params"]
    for block in (params, params["fast"]):
        assert block["overhead_wall_s"]["research"] == pytest.approx(6.0, abs=1e-2)
        assert block["research_confirm_game_s"] == pytest.approx(70.0, abs=0.1)


def test_speed_one_and_fast_runs_are_fitted_apart():
    rows = [row("insert", 0.3, 0.3 + 2.5) for _ in range(3)]
    rows += [row("insert", 0.3, 0.3 + 9 * 4.0, speed=9, fast=1) for _ in range(3)]
    params = cb.fit(rows)["params"]
    assert params["overhead_wall_s"]["insert"] == pytest.approx(2.5, abs=1e-2)
    assert params["fast"]["overhead_wall_s"]["insert"] == pytest.approx(4.0, abs=1e-2)
    assert cb.predict(row("insert", 0.3, 0, speed=9, fast=1), params) == pytest.approx(36.3)
    assert cb.predict(row("insert", 0.3, 0), params) == pytest.approx(2.8, abs=1e-2)


def test_waits_are_endogenous_and_the_research_lag_is_the_mean_residual():
    wait = row("wait", 50.0, 90.0)
    assert cb.predict(wait, cb.fit([])["params"]) == wait["sim_game_s"]
    rows = [
        {"research_wait": True, "live_game_s": 100.0, "sim_cal_game_s": 40.0},
        {"research_wait": True, "live_game_s": 80.0, "sim_cal_game_s": 60.0},
        {"research_wait": False, "live_game_s": 999.0, "sim_cal_game_s": 0.0},
    ]
    assert cb.fit_research_lag(rows) == 40.0
    assert cb.fit_research_lag([]) == 0.0


def test_a_negative_fit_is_clamped_at_zero():
    rows = [row("place", 0.2, 0.0), row("place", 0.2, 0.0)]
    assert cb.fit(rows)["params"]["overhead_wall_s"]["place"] == 0.0


# -- pairing and replay -----------------------------------------------------------


def test_replay_times_the_physics_apart_from_the_overhead_and_pairs_by_step_id():
    cal = Calibration(overhead_wall_s={"walk": 1.0})
    mission = Mission(name="t", steps=[walk(SPEED, 0, "a"), walk(SPEED, SPEED, "b")])
    steps = cb.replay(mission, SimMap.nauvis_like(), {}, (0.0, 0.0), calibration=cal)
    assert [s.step for s in steps] == ["a", "b"]
    assert steps[0].phys_s == pytest.approx(1.0, rel=1e-3)
    assert steps[0].game_s == pytest.approx(2.0, rel=1e-3)
    run = fake_run(
        [
            {"step": "a", "status": "failed", "duration": 5.0, "attempts": 1},
            {"step": "a", "status": "verified", "duration": 3.0, "attempts": 2},
            {"step": "b", "status": "failed", "duration": 1.0},
        ]
    )
    run.game_s = [5.0, 3.0, 1.0]
    rows = cb.pair_run(run, steps, "train")
    assert len(rows) == 1  # b failed live
    assert rows[0]["live_game_s"] == 8.0 and rows[0]["live_wall_s"] == 8.0
    assert rows[0]["attempts"] == 2


def test_milestone_rows_are_mission_relative_and_none_when_the_sim_failed():
    step = walk(SPEED, 0, "a")
    mission = Mission(
        name="t",
        steps=[Step(id="a", kind="walk", params=step.params, expect=step.expect, milestone="M1")],
    )
    steps = cb.replay(mission, SimMap.nauvis_like(), {}, (0.0, 0.0))
    run = fake_run([])
    run.milestone_ticks = {"M1": 1060, "M2": 5000}
    run.start_tick = 1000.0
    out = cb.milestone_rows(run, steps, "sim")
    assert out == {"M1": {"live_game_s": 1.0, "sim": pytest.approx(1.2, abs=0.05)}}
    steps[0].status = "failed"
    assert cb.milestone_rows(run, steps, "sim")["M1"]["sim"] is None


# -- the gate: committed data, committed constants, stated tolerances ------------


def committed():
    data = json.loads(gzip.decompress(DATASET.read_bytes()))
    cal = json.loads(CALIBRATION_FILE.read_text())
    return data, cal


def test_the_committed_constants_have_provenance_and_tolerances():
    _, cal = committed()
    prov = cal["provenance"]
    assert prov["train_runs"] and prov["heldout_runs"]
    assert not set(prov["train_runs"]) & set(prov["heldout_runs"])
    tol = cal["tolerances"]
    assert {"milestone_err_pct", "step_total_err_pct", "kind_total_err_pct"} <= set(tol)


def test_no_held_out_run_was_used_to_fit():
    data, cal = committed()
    heldout = set(cal["provenance"]["heldout_runs"])
    assert {r["run"] for r in data["rows"] if r["split"] == "train"}.isdisjoint(heldout)


def test_held_out_milestones_are_within_tolerance_on_the_calibrated_sim():
    data, cal = committed()
    tol = cal["tolerances"]["milestone_err_pct"]
    checked = 0
    for run_id, info in data["milestones"].items():
        if info["split"] != "heldout":
            continue
        for ms, v in info["milestones"].items():
            if v.get("sim_cal_game_s") is None or ms not in tol:
                continue
            err = 100.0 * (v["sim_cal_game_s"] - v["live_game_s"]) / v["live_game_s"]
            assert abs(err) <= tol[ms], f"{run_id} {ms}: {err:+.1f}% outside +-{tol[ms]}%"
            checked += 1
    assert checked >= 3


def test_held_out_step_totals_are_within_tolerance_and_better_than_uncalibrated():
    data, cal = committed()
    tol = cal["tolerances"]
    held = [r for r in data["rows"] if r["split"] == "heldout" and r.get("sim_cal_game_s")]
    live = sum(r["live_game_s"] for r in held)
    tuned = sum(r["sim_cal_game_s"] for r in held)
    plain = sum(r["sim_game_s"] for r in held)
    assert abs(100 * (tuned - live) / live) <= tol["step_total_err_pct"]
    assert abs(tuned - live) < abs(plain - live)
    for kind, limit in tol["kind_total_err_pct"].items():
        sel = [r for r in held if r["kind"] == kind]
        if not sel:
            continue
        lt = sum(r["live_game_s"] for r in sel)
        # waits come out of the factory model: only the calibrated replay has them
        mt = sum(
            r["sim_cal_game_s"] if kind in cb.ENDOGENOUS else cb.predict(r, cal["params"])
            for r in sel
        )
        assert abs(100 * (mt - lt) / lt) <= limit, f"{kind}: {100 * (mt - lt) / lt:+.1f}%"


def test_the_linear_model_matches_what_the_calibrated_replay_did():
    """predict() (no re-run) and the calibrated simulator agree per step for the
    fitted kinds, so the table and the simulator describe the same model."""
    data, cal = committed()
    for r in data["rows"]:
        if r["kind"] in cb.ENDOGENOUS or r.get("sim_cal_game_s") is None:
            continue
        if r["kind"] in ("mine_resource",):
            continue  # a tile can run dry earlier or later in a re-timed run
        assert cb.predict(r, cal["params"]) == pytest.approx(r["sim_cal_game_s"], abs=0.6), r


def test_a_replay_leaves_the_map_it_was_given_untouched():
    sim_map = SimMap.nauvis_like()
    tile = next(iter(sim_map.trees))
    chop = Step(
        id="c",
        kind="mine",
        params={"x": tile[0] + 0.5, "y": tile[1] + 0.5},
        expect=[has_item("wood", 1)],
    )
    mission = Mission(name="t", steps=[chop])
    start = (tile[0] + 0.5, tile[1] + 1.5)
    for _ in range(2):
        assert cb.replay(mission, sim_map, {}, start)[0].status == "verified"
    assert tile in sim_map.trees


def test_a_fast_calibrated_read_back_sees_the_world_right_after_the_action():
    """The m1-0019 failure: overhead spent after an insert let a burner drill
    burn its coal before the check, at speed 10."""
    from live.engine import Engine

    cal = Calibration(overhead_wall_s={"insert": 6.0})
    sim_map = SimMap.nauvis_like()
    tile = sim_map.nearest("iron-ore", 0, 0)
    x, y = tile[0] + 1.0, tile[1] + 1.0
    world = SimWorld(
        gd=GD,
        sim_map=sim_map,
        calibration=cal,
        speed=10.0,
        start=(x + 2.5, y),
        inventory={"burner-mining-drill": 1, "coal": 3},
    )
    engine = Engine(world, clock=lambda: world.time, sleep=world.advance, log=lambda *_: None)
    from live.mission import entity_at, entity_contains

    place = Step(
        id="p",
        kind="place",
        params={"entity": "burner-mining-drill", "x": x, "y": y},
        expect=[entity_at("burner-mining-drill", x, y)],
    )
    feed = Step(
        id="f",
        kind="insert",
        params={"x": x, "y": y, "item": "coal", "count": 3},
        expect=[entity_contains(x, y, "coal", 1)],
        retries=0,
    )
    assert engine.run_step(place).status == "verified"
    assert engine.run_step(feed).status == "verified"


# -- the drift gate: replay the held-out missions through today's simulator -------

ARCHIVE_DIR = ROOT / "live" / "runs" / "calibration" / "live"
FRESH_RUN = "run-20261213-185048"  # the validation run on the calibration's own code


def heldout_cases():
    for run_id in sorted(k for k, v in cb.SPLIT.items() if v == "heldout"):
        marks = () if run_id == FRESH_RUN else (pytest.mark.slow,)
        yield pytest.param(ARCHIVE_DIR / f"{run_id}.json.gz", id=run_id, marks=marks)


@pytest.mark.parametrize("path", list(heldout_cases()))
def test_the_calibrated_simulator_still_reproduces_a_held_out_run(path):
    """Re-runs the simulator, so a change to simworld's clock (or to the
    constants) that moves a held-out milestone outside its tolerance fails here,
    not in a live evening."""
    d = cb.load_data(path)
    last = json.loads(gzip.decompress(path.read_bytes()))["last_step"]
    data, cal = committed()
    live = data["milestones"][d.run.run_id]["milestones"]
    steps = cb.replay(
        d.mission,
        d.sim_map,
        d.run.start_inventory,
        d.run.start_pose,
        calibration=load_calibration(),
        speed=d.run.speed,
        stop_after=last,
    )
    clock, ends = 0.0, {}
    for s in steps:
        assert s.status == "verified", f"{s.step} {s.status} in the calibrated replay"
        clock += s.game_s
        ends[s.milestone] = clock
    tol = cal["tolerances"]["milestone_err_pct"]
    checked = 0
    for ms, v in live.items():
        if ms not in tol or ms not in ends:
            continue
        err = 100.0 * (ends[ms] - v["live_game_s"]) / v["live_game_s"]
        assert abs(err) <= tol[ms], f"{d.run.run_id} {ms}: {err:+.1f}% outside +-{tol[ms]}%"
        checked += 1
    assert checked >= 1


def test_every_run_in_the_split_is_archived_and_matches_its_dataset_rows():
    """The dataset can be rebuilt from the repo alone (run dirs are scratch)."""
    data, _ = committed()
    for run_id in cb.SPLIT:
        path = ARCHIVE_DIR / f"{run_id}.json.gz"
        if run_id in cb.LOST:
            assert not path.exists()
            continue
        run = cb.load_run(path)
        info = data["milestones"][run_id]
        assert info["live_steps"] == len(run.entries)
        assert info["start_tick"] == (None if run.start_tick is None else round(run.start_tick))


# -- the whole pipeline on synthetic run directories -----------------------------


def tiny_world():
    """An oracle-format map with a stone patch, and a five-step M1 mission."""
    db = {
        "resources": [
            {"name": "stone", "x": x + 0.5, "y": y + 0.5, "amount": 500}
            for x in range(10, 14)
            for y in range(-2, 2)
        ],
        "water": [],
        "trees": [],
        "rocks": [],
    }
    steps = [
        Step(
            id="m1-1-walk",
            kind="walk",
            params={"x": 9.0, "y": 0.0},
            expect=[near(9, 0)],
            milestone="M1",
        ),
        Step(
            id="m1-2-mine",
            kind="mine_resource",
            params={"resource": "stone", "count": 10, "x": 10.5, "y": 0.5},
            expect=[has_item("stone", 10)],
            milestone="M1",
        ),
        Step(
            id="m1-3-craft",
            kind="craft",
            params={"item": "stone-furnace", "count": 2},
            expect=[has_item("stone-furnace", 2)],
            milestone="M1",
        ),
        Step(
            id="m1-4-walk",
            kind="walk",
            params={"x": -20.0, "y": 5.0},
            expect=[near(-20, 5)],
            milestone="M1",
        ),
        Step(
            id="m1-5-checkpoint",
            kind="checkpoint",
            params={"name": "m1"},
            expect=[has_item("stone-furnace", 2)],
            milestone="M1",
        ),
    ]
    return db, Mission(name="tiny", steps=steps)


def write_run(root, run_id, db, mission, speed=1.0, exact=True):
    """A run directory whose live times follow 1.25 x physics + speed x 1.5 s."""
    path = root / run_id
    path.mkdir(parents=True)
    (path / "map.json").write_text(json.dumps(db))
    (path / "mission.json").write_text(json.dumps(mission.as_dict()))
    sim = cb.replay(mission, SimMap.from_oracle(db), {}, (0.0, 0.0))
    tick, lines, log = 600, [], []
    for i, s in enumerate(sim):
        game = 1.25 * s.phys_s + speed * 1.5
        entry = {
            "step": s.step,
            "kind": s.kind,
            "status": "verified",
            "attempts": 1,
            "duration": round(game, 3),
            "milestone": "M1",
        }
        if exact:
            entry.update(tick0=tick, tick1=tick + int(game * 60))
        tick += int(game * 60)
        lines.append(json.dumps(entry))
        if i in (1, 3):
            log.append(
                f"00:00:0{i} [progress] M1 {i + 1}/5 steps verified (x%), 0 recoveries, tick {tick}"
            )
    log += [
        "00:00:00 [speedrun] starting inventory, from memory: {}",
        "00:00:00 [rig] pose from the character entity: (0.0, 0.0)",
    ]
    (path / "journal.jsonl").write_text("\n".join(lines) + "\n")
    (path / "run.log").write_text("\n".join(log) + "\n")
    report = {"milestone_ticks": {"M1": tick}, "git_commit": "abc"}
    if speed > 1:
        report.update(fast=10, fast_mode={"achieved_ups": 60 * speed})
    (path / "report.json").write_text(json.dumps(report))
    return path


def test_the_pipeline_fits_on_training_runs_and_reports_the_held_out_ones(tmp_path, monkeypatch):
    db, mission = tiny_world()
    runs = tmp_path / "runs"
    split = {"run-a": "train", "run-b": "train", "run-c": "train", "run-d": "heldout"}
    write_run(runs, "run-a", db, mission)
    write_run(runs, "run-b", db, mission, exact=False)
    write_run(runs, "run-c", db, mission, speed=9.0)
    write_run(runs, "run-d", db, mission)
    write_run(runs, "run-zz-unknown", db, mission)
    constants = tmp_path / "constants.json"
    md = tmp_path / "CAL.md"
    result = cb.run_pipeline(
        roots=[runs, tmp_path / "nowhere"],
        refit=True,
        out_dir=tmp_path / "out",
        calibration_file=constants,
        log=lambda *_: None,
        jobs=2,
        make_plots=False,
        markdown_path=md,
        split={**split, "run-missing": "heldout"},
    )
    prov = json.loads(constants.read_text())["provenance"]
    assert prov["train_runs"] == ["run-a", "run-b", "run-c"]  # never run-d
    assert prov["fit_counts"]["walk"] == 4  # two walks in each of the two speed-1 runs
    params = json.loads(constants.read_text())["params"]
    assert params["walk_detour"] == pytest.approx(1.25, abs=0.02)
    assert params["overhead_wall_s"]["walk"] == pytest.approx(1.5, abs=0.1)
    assert params["fast"]["overhead_wall_s"]["checkpoint"] == pytest.approx(1.5, abs=0.1)
    held = result["calibrated"]["heldout"]["kinds"]["ALL"]
    assert abs(held["total_err_pct"]) < 3.0
    assert abs(result["uncalibrated"]["heldout"]["kinds"]["ALL"]["total_err_pct"]) > 10.0
    assert result["runs_unknown"] == ["run-zz-unknown"]
    assert result["runs_missing"] == ["run-missing"]
    assert json.loads(constants.read_text())["tolerances"] == cb.DEFAULT_TOLERANCES
    archived = tmp_path / "out" / "live" / "run-d.json.gz"
    assert archived.exists()
    a, b = cb.load_run(archived), cb.load_run(runs / "run-d")
    assert (a.game_s, a.anchors, a.start_tick) == (b.game_s, b.anchors, b.start_tick)
    assert cb.load_data(archived).mission.as_dict() == mission.as_dict()
    assert cb.load_data(archived).sim_map.resources == cb.fixture_map().resources
    assert cb.TABLES_BEGIN in md.read_text()
    chk = result["block_check"]["run-a"]  # exact ticks: the block estimate is measured
    assert chk["steps"] == 5 and chk["mae_s"] < 1.0
    assert "run-b" not in result["block_check"]
    assert "Block estimate vs exact journal ticks (run-a" in md.read_text()
    # the blocks of the run without journal ticks still sum to the live total
    info = result["milestones"]["run-b"]
    assert info["exact_ticks"] is False and info["milestones"]["M1"]["live_game_s"] > 0
    # a second pass reuses the constants (no refit) and, from the archive alone
    # (no run dirs at all), gives the same table
    shutil.copytree(tmp_path / "out" / "live", tmp_path / "out2" / "live")
    # an archive replays on the seed-424242 map; these runs used the tiny one
    monkeypatch.setattr(cb, "fixture_map", lambda: SimMap.from_oracle(db))
    again = cb.run_pipeline(
        roots=[],
        out_dir=tmp_path / "out2",
        calibration_file=constants,
        log=lambda *_: None,
        jobs=1,
        make_plots=False,
        markdown_path=None,
        split=split,
    )
    assert again["calibrated"]["heldout"] == result["calibrated"]["heldout"]


def test_the_plots_are_written(tmp_path):
    pytest.importorskip("matplotlib")
    data, _ = committed()
    paths = cb.plots(data["rows"][:300], data["milestones"], tmp_path)
    assert [p.name for p in paths] == ["steps-by-kind.png", "milestones.png"]
    assert all(p.stat().st_size > 10_000 for p in paths)


def test_the_cli_recomputes_from_run_dirs(tmp_path, monkeypatch):
    db, mission = tiny_world()
    runs = tmp_path / "runs"
    write_run(runs, "run-a", db, mission)
    write_run(runs, "run-d", db, mission)
    monkeypatch.setattr(cb, "SPLIT", {"run-a": "train", "run-d": "heldout"})
    monkeypatch.chdir(tmp_path)  # CLI paths must lie in the checkout or the cwd
    constants = tmp_path / "c.json"
    argv = [
        "--runs",
        str(runs),
        "--fit",
        "--out",
        str(tmp_path / "o"),
        "--constants",
        str(constants),
        "--jobs",
        "1",
        "--no-plots",
        "--markdown",
        "",
        "--lp-report",
        f"none={tmp_path / 'missing.json'}",
    ]
    assert cb.main(argv) == 0
    assert json.loads((tmp_path / "o" / "report.json").read_text())["lp_forecast"] == {}
    lp = tmp_path / "lp.json"
    lp.write_text(json.dumps({"meta": {}, "report": {"steps": []}}))
    assert cb.main([*argv[:-1], f"lp={lp}"]) == 0
    assert (tmp_path / "o" / "lp-forecast.json").exists()
    assert cb.main(argv[:-2]) == 0  # no --lp-report: the kept table is reused
    report = json.loads((tmp_path / "o" / "report.json").read_text())
    assert report["lp_forecast"] == {"lp": {"plan_start_s": None, "goals": {}}}


# -- review fixes: supervisor repairs, accepted steps, block choice, retries ---------


def test_repair_steps_outside_the_mission_do_not_shift_the_anchors():
    entries = [
        {"step": "s0", "status": "verified", "duration": 1.0},
        {"step": "s1", "status": "verified", "duration": 1.0},
        {"step": "repair-1", "status": "verified", "duration": 2.0},
        {"step": "s2", "status": "verified", "duration": 1.0},
        {"step": "s3", "status": "verified", "duration": 1.0},
    ]
    run = fake_run(entries, anchors=[(2, 240), (4, 840)])
    run.mission_ids = frozenset({"s0", "s1", "s2", "s3"})
    game, _ = cb.live_game_seconds(run)
    # block 2 is repair + s2 + s3: 600 ticks over 4 wall s
    assert game[2:] == pytest.approx([5.0, 2.5, 2.5])
    run.game_s = game
    live = cb.last_entries(run)
    assert "repair-1" not in live
    assert live["s2"][1] == pytest.approx(7.5)  # the repair's time goes to the next step


def test_a_line_without_ticks_does_not_turn_off_exact_ticks_for_the_run():
    entries = [
        {"step": "a", "tick0": 600, "tick1": 1200, "duration": 9},
        {"step": "b", "duration": 0.0, "status": "verified"},  # accepted by the supervisor
        {"step": "c", "tick0": 1260, "tick1": 1500, "duration": 4},
    ]
    run = fake_run(entries, has_ticks=any("tick0" in e for e in entries))
    game, start = cb.live_game_seconds(run)
    assert game == pytest.approx([10.0, 1.0, 4.0]) and start == 600
    first_missing = [{"step": "x", "duration": 1}, *entries]
    game, start = cb.live_game_seconds(fake_run(first_missing, has_ticks=True))
    assert game[0] == 0.0 and start == 600


def test_a_fast_run_uses_the_fast_block_in_replay_and_predict_whatever_its_speed():
    cal = Calibration.from_dict(
        {"overhead_wall_s": {"walk": 1.0}, "fast": {"overhead_wall_s": {"walk": 5.0}}}
    )
    mission = Mission(name="t", steps=[walk(SPEED, 0, "a")])
    slow_host = cb.replay(
        mission, SimMap.nauvis_like(), {}, (0.0, 0.0), calibration=cal, speed=0.9, fast=True
    )
    assert slow_host[0].game_s - slow_host[0].phys_s == pytest.approx(4.5)
    params = {"overhead_wall_s": {"walk": 1.0}, "fast": {"overhead_wall_s": {"walk": 5.0}}}
    assert cb.predict(row("walk", 1.0, 0, speed=0.9, fast=1), params) == pytest.approx(5.5)
    default = cb.replay(
        mission, SimMap.nauvis_like(), {}, (0.0, 0.0), calibration=cal, speed=2.0, fast=False
    )
    assert default[0].game_s - default[0].phys_s == pytest.approx(2.0)


def test_a_retried_step_spends_its_overhead_once():
    cal = Calibration(overhead_wall_s={"insert": 3.0})
    world = SimWorld(gd=GD, calibration=cal)
    ins = Step(id="i", kind="insert", params={}, expect=[has_item("x", 0)])
    world.prepare(ins)
    world.prepare(ins)  # the engine's retry
    assert world.time == pytest.approx(3.0)
    world.prepare(Step(id="j", kind="insert", params={}, expect=[has_item("x", 0)]))
    assert world.time == pytest.approx(6.0)
