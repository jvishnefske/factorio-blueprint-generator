"""Unit tests for live/supervisor.py: recovery, repair, and honest reporting."""

import json
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from factorio_bot import gamedata  # noqa: E402
from live import compiler as co  # noqa: E402
from live import mission as m  # noqa: E402
from live import supervisor as sv  # noqa: E402
from live.engine import FAILED, VERIFIED, Engine, StepResult  # noqa: E402
from live.simworld import SimMap, SimWorld  # noqa: E402


def quiet(*_):
    return None


class World:
    """A tiny scripted backend: an inventory, entities, and faults to inject."""

    def __init__(self, inventory=None):
        self.inventory = dict(inventory or {})
        self.entities: list[m.EntitySpec] = []
        self.x = self.y = 0.0
        self.rockets = None
        self.misplace = 0  # how many placements land one tile east
        self.lose_item = 0  # how many placements eat the item and build nothing
        self.stale_views = 0  # how many observations hide the newest entity
        self.dead_places = 0  # how many placements do nothing at all
        self.recovered = []
        self.observe_error = False

    def observe(self) -> m.WorldView:
        if self.observe_error:
            raise RuntimeError("sensor gone")
        ents = list(self.entities)
        if self.stale_views > 0 and ents:
            self.stale_views -= 1
            ents = ents[:-1]
        return m.WorldView(
            x=self.x,
            y=self.y,
            tick=100,
            inventory=dict(self.inventory),
            entities=ents,
            rockets_launched=self.rockets,
        )

    def recover(self, step, attempt):
        self.recovered.append((step.id, attempt))

    def do_place(self, step):
        item = step.params["entity"]
        if self.dead_places > 0:
            self.dead_places -= 1
            return "nothing happened"
        if self.inventory.get(item, 0) < 1:
            return f"no {item} in the inventory"
        self.inventory[item] -= 1
        if self.lose_item > 0:
            self.lose_item -= 1
            return "item vanished"
        x = step.params["x"] + (1.0 if self.misplace > 0 else 0.0)
        self.misplace = max(0, self.misplace - 1)
        self.entities.append(m.EntitySpec(name=item, x=x, y=step.params["y"]))
        return "placed"

    def do_mine(self, step):
        x, y = step.params["x"], step.params["y"]
        for ent in list(self.entities):
            if abs(ent.x - x) < 0.5 and abs(ent.y - y) < 0.5:
                self.entities.remove(ent)
                self.inventory[ent.name] = self.inventory.get(ent.name, 0) + 1
        return "mined"

    def do_craft(self, step):
        item = step.params["item"]
        self.inventory[item] = self.inventory.get(item, 0) + step.params["count"]
        return "crafted"

    def do_checkpoint(self, step):
        return "checkpoint"


def place_step(sid="m1-0001-place", x=4.0, y=4.0, milestone="M1", retries=0):
    return m.Step(
        id=sid,
        kind="place",
        params={"entity": "stone-furnace", "x": x, "y": y},
        expect=[m.entity_at("stone-furnace", x, y), m.item_delta("stone-furnace", at_most=-1)],
        retries=retries,
        milestone=milestone,
    )


def checkpoint(sid, milestone, x=4.0, y=4.0):
    return m.Step(
        id=sid,
        kind="checkpoint",
        params={"name": sid},
        expect=[m.entity_at("stone-furnace", x, y)],
        retries=0,
        milestone=milestone,
    )


def supervise(world, steps, tmp_path, **kw):
    mission = m.Mission(name="t", steps=steps)
    engine = Engine(world, journal=tmp_path / "journal.jsonl", log=quiet, sleep=quiet)
    sup = sv.Supervisor(engine, mission, log=quiet, report_path=tmp_path / "report.json", **kw)
    return sup, sup.run()


# -- satisfied ------------------------------------------------------------------


def test_satisfied_when_the_building_is_already_there():
    view = m.WorldView(entities=[m.EntitySpec("stone-furnace", 4.0, 4.0)])
    assert sv.satisfied(place_step(), view) is True
    assert sv.satisfied(place_step(x=9.0), view) is False


def test_satisfied_never_trusts_a_step_that_only_has_deltas():
    step = m.Step(id="s", kind="insert", params={}, expect=[m.item_delta("coal", at_most=-1)])
    assert sv.satisfied(step, m.WorldView()) is False


def test_an_insert_is_not_done_because_the_machine_holds_old_stock():
    """run-20270101-190121, m5-0781: the furnace at (66, 28) still held plates
    of the ore before; the insert that never happened was accepted."""
    step = m.Step(
        id="m5-0781-insert",
        kind="insert",
        params={"x": 66.0, "y": 28.0, "item": "copper-ore", "count": 6},
        expect=[
            m.entity_contains(66.0, 28.0, "copper-ore", 1, product="copper-plate"),
            m.item_delta("copper-ore", at_most=-6),
        ],
    )
    furnace = m.EntitySpec("stone-furnace", 66.0, 28.0, contents={"copper-plate": 3})
    assert sv.satisfied(step, m.WorldView(entities=[furnace])) is False


def test_satisfied_refuses_kinds_whose_absolute_check_can_pass_on_old_stock():
    step = m.Step(
        id="s",
        kind="craft",
        params={"item": "iron-gear-wheel", "count": 1},
        expect=[m.has_item("iron-gear-wheel", 1)],
    )
    assert sv.satisfied(step, m.WorldView(inventory={"iron-gear-wheel": 5})) is False


# -- plan_repair ----------------------------------------------------------------


def failed(step, added=None):
    delta = {"entities": {"added": added}} if added else {}
    return StepResult(step_id=step.id, kind=step.kind, status=FAILED, delta=delta)


def test_repair_picks_a_misplaced_building_back_up():
    step = place_step()
    added = [{"name": "stone-furnace", "x": 5.0, "y": 4.0}]
    repairs = sv.plan_repair(step, failed(step, added), m.WorldView(), n=2)
    assert [r.kind for r in repairs] == ["mine"]
    assert (repairs[0].params["x"], repairs[0].params["y"]) == (5.0, 4.0)
    assert repairs[0].id == "m1-0001-place~r2-mine"
    assert repairs[0].expect[0].kind == "no_entity_at"


def test_repair_clears_whatever_stands_on_the_tile():
    step = place_step()
    view = m.WorldView(entities=[m.EntitySpec("tree-01", 4.2, 4.1)])
    repairs = sv.plan_repair(step, failed(step), view)
    assert [r.kind for r in repairs] == ["mine"]
    assert repairs[0].params["x"] == 4.2


def test_repair_does_not_try_to_mine_the_character():
    step = place_step()
    view = m.WorldView(
        inventory={"stone-furnace": 1}, entities=[m.EntitySpec("character", 4.0, 4.0)]
    )
    assert sv.plan_repair(step, failed(step), view) == []


def test_repair_crafts_a_missing_item_only_when_it_can():
    step = place_step()
    view = m.WorldView(inventory={"stone": 5})
    assert sv.plan_repair(step, failed(step), view, craftable=lambda i, inv: False) == []
    assert sv.plan_repair(step, failed(step), view) == []
    repairs = sv.plan_repair(step, failed(step), view, craftable=lambda i, inv: inv["stone"] >= 5)
    assert [r.kind for r in repairs] == ["craft"]
    assert repairs[0].params == {"item": "stone-furnace", "count": 1}


def test_repair_has_nothing_to_add_for_other_kinds():
    step = m.Step(id="s", kind="walk", params={"x": 1, "y": 1}, expect=[m.near(1, 1)])
    assert sv.plan_repair(step, failed(step), m.WorldView()) == []


# -- rollback_journal -----------------------------------------------------------


def test_rollback_unverifies_entries_after_the_autosave(tmp_path):
    journal = tmp_path / "journal.jsonl"
    lines = [
        {"t": 100.0, "step": "a", "status": VERIFIED, "detail": ""},
        {"t": 200.0, "step": "b", "status": VERIFIED, "detail": "placed"},
        {"t": 210.0, "step": "c", "status": FAILED, "detail": ""},
    ]
    journal.write_text("".join(json.dumps(x) + "\n" for x in lines) + "{half a li")
    assert sv.rollback_journal(journal, cutoff=150.0) == 1
    from live.engine import verified_steps

    assert verified_steps(journal) == {"a"}
    kept = [json.loads(x) for x in journal.read_text().splitlines()]
    assert [k["status"] for k in kept] == [VERIFIED, "rolled-back", FAILED]
    assert "rolled back" in kept[1]["detail"]


def test_rollback_of_a_missing_journal_is_a_no_op(tmp_path):
    assert sv.rollback_journal(tmp_path / "nope.jsonl", 0.0) == 0


# -- the supervised run ---------------------------------------------------------


def test_a_clean_run_is_complete_and_reports_its_milestone(tmp_path):
    world = World({"stone-furnace": 1})
    sup, out = supervise(world, [place_step(), checkpoint("m1-0002-checkpoint", "M1")], tmp_path)
    assert out.complete and out.stopped_at is None
    assert out.milestones_reached == ["M1"]
    assert out.recoveries == []
    report = json.loads((tmp_path / "report.json").read_text())
    assert report["verified_steps"] == 2 and report["furthest_milestone"] == "M1"
    assert report["rocket_launched"] is False


def test_a_misplaced_building_is_picked_up_and_placed_again(tmp_path):
    world = World({"stone-furnace": 1})
    world.misplace = 1
    sup, out = supervise(world, [place_step()], tmp_path)
    assert out.complete
    assert [(e.x, e.y) for e in world.entities] == [(4.0, 4.0)]
    assert len(out.recoveries) == 1
    assert out.recoveries[0].action.startswith("repair: ")
    assert world.recovered == [("m1-0001-place", 1 + sv.ESCALATION)]


def test_a_result_that_shows_up_late_is_accepted_not_redone(tmp_path):
    """The placement worked but the read-back raced it. Re-observing shows the
    furnace; placing a second one would be the actual bug."""
    world = World({"stone-furnace": 1})
    world.stale_views = 1
    sup, out = supervise(world, [place_step()], tmp_path)
    assert out.complete
    assert len(world.entities) == 1
    assert "accepted" in out.recoveries[0].action
    assert out.results["m1-0001-place"].detail.startswith("recovered:")
    journal = (tmp_path / "journal.jsonl").read_text().splitlines()
    assert json.loads(journal[-1])["detail"].startswith("recovered:")


def test_a_lost_item_is_crafted_again_when_possible(tmp_path):
    world = World({"stone-furnace": 1})
    world.lose_item = 1
    sup, out = supervise(world, [place_step()], tmp_path, craftable=lambda item, inv: True)
    assert out.complete
    assert "craft" in out.recoveries[0].action


def test_the_run_stops_and_says_where_when_recovery_runs_out(tmp_path):
    world = World({"stone-furnace": 1})
    world.dead_places = 99
    steps = [place_step(), checkpoint("m1-0002-checkpoint", "M1")]
    sup, out = supervise(world, steps, tmp_path, max_recoveries=2)
    assert not out.complete
    assert out.stopped_at == "m1-0001-place"
    assert "did not verify after 2 recoveries" in out.stop_reason
    assert out.milestones_reached == []
    assert len(out.recoveries) == 2
    report = json.loads((tmp_path / "report.json").read_text())
    assert report["complete"] is False and report["stopped_at"] == "m1-0001-place"
    assert "stopped at m1-0001-place" in out.summary()


def test_the_whole_run_has_a_recovery_budget(tmp_path):
    world = World({"stone-furnace": 1})
    world.dead_places = 99
    sup, out = supervise(world, [place_step()], tmp_path, max_total_recoveries=1)
    assert out.stop_reason == "recovery budget for the whole run is spent"


def test_a_milestone_needs_every_one_of_its_steps(tmp_path):
    world = World({"stone-furnace": 1})
    steps = [
        place_step(),
        checkpoint("m1-0002-checkpoint", "M1"),
        place_step("m2-0003-place", x=9.0, milestone="M2"),
        checkpoint("m2-0004-checkpoint", "M2", x=9.0),
    ]
    sup, out = supervise(world, steps, tmp_path, max_recoveries=1)
    assert out.milestones_reached == ["M1"]
    assert out.stopped_at == "m2-0003-place"
    assert out.as_dict()["furthest_milestone"] == "M1"


def test_a_resumed_run_counts_what_the_journal_already_verified(tmp_path):
    world = World({"stone-furnace": 2})
    steps = [
        place_step(),
        checkpoint("m1-0002-checkpoint", "M1"),
        place_step("m2-0003-place", x=9.0, milestone="M2"),
    ]
    supervise(world, steps[:2], tmp_path)
    sup, out = supervise(world, steps, tmp_path)
    assert out.complete
    assert out.verified == 3
    assert out.milestones_reached == ["M1", "M2"]
    assert len(world.entities) == 2  # the first furnace was not placed twice


def test_launch_is_reported_from_the_observed_count_only(tmp_path):
    world = World({"stone-furnace": 1})
    sup, out = supervise(world, [place_step()], tmp_path)
    assert out.launched is False and out.rockets_launched is None
    world2 = World({"stone-furnace": 1})
    world2.rockets = 1
    sup, out = supervise(world2, [place_step()], tmp_path / "b")
    assert out.launched is True
    assert "rocket launched: yes" in out.summary()


class FakeSuite:
    def __init__(self):
        self.ensured = 0
        self.released = 0
        self.relocks = 3
        self.tick = self
        self.now = 1000

    def read(self):
        self.now += 60
        return self.now

    def ensure(self):
        self.ensured += 1
        return True

    def release_keys(self):
        self.released += 1


def test_sensors_are_checked_before_a_recovery_and_periodically(tmp_path):
    world = World({"stone-furnace": 1})
    world.misplace = 1
    suite = FakeSuite()
    sup, out = supervise(
        world,
        [place_step(), checkpoint("m1-0002-checkpoint", "M1")],
        tmp_path,
        suite=suite,
        health_every=1,
    )
    assert out.complete
    assert suite.released == 1
    assert suite.ensured >= 3  # once in the recovery, once after each step
    report = json.loads((tmp_path / "report.json").read_text())
    assert report["sensor_relocks"] == 3
    assert report["game_ticks"] > 0


def test_a_blind_recovery_still_retries(tmp_path):
    world = World({"stone-furnace": 1})
    world.dead_places = 1
    mission = m.Mission(name="t", steps=[place_step()])
    engine = Engine(world, journal=tmp_path / "j.jsonl", log=quiet, sleep=quiet)
    sup = sv.Supervisor(engine, mission, log=quiet)
    sup._observe = lambda: None
    result = StepResult(step_id="m1-0001-place", kind="place", status=FAILED)
    assert sup.recover(mission.steps[0], result) is True
    assert sup.outcome.recoveries[0].action == "retry (blind)"


def test_observe_and_extra_failures_do_not_kill_the_report(tmp_path):
    world = World({"stone-furnace": 1})
    mission = m.Mission(name="t", steps=[place_step()])
    engine = Engine(world, journal=tmp_path / "j.jsonl", log=quiet, sleep=quiet)

    def boom():
        raise RuntimeError("no extras today")

    sup = sv.Supervisor(engine, mission, log=quiet, report_path=tmp_path / "r.json", extra=boom)
    sup.run()
    assert "extra_error" in json.loads((tmp_path / "r.json").read_text())
    world.observe_error = True
    assert sup._observe() is None


def test_an_interrupted_run_still_writes_a_truthful_report(tmp_path):
    world = World({"stone-furnace": 2})
    original = world.do_place

    def do_place(step):
        if step.id == "m1-0002-place":
            raise KeyboardInterrupt
        return original(step)

    world.do_place = do_place
    steps = [place_step(), place_step("m1-0002-place", x=9.0)]
    mission = m.Mission(name="t", steps=steps)
    engine = Engine(world, journal=tmp_path / "journal.jsonl", log=quiet, sleep=quiet)
    sup = sv.Supervisor(engine, mission, log=quiet, report_path=tmp_path / "report.json")
    with pytest.raises(KeyboardInterrupt):
        sup.run()
    report = json.loads((tmp_path / "report.json").read_text())
    assert report["complete"] is False
    assert report["verified_steps"] == 1
    assert report["stopped_at"] == "m1-0002-place"
    assert report["stop_reason"] == "interrupted by the operator"


# -- a game that dies -------------------------------------------------------------


class FakeRig:
    """A game process that is found dead once, and restarts into a new world."""

    def __init__(self, new_world, stamp, dead=1, fail=False):
        self.backend = new_world
        self.suite = FakeSuite()
        self.stamp = stamp
        self.dead = dead
        self.fail = fail
        self.restarts = 0

    def alive(self):
        if self.dead > 0:
            self.dead -= 1
            return False
        return True

    def restart_from_autosave(self):
        if self.fail:
            raise RuntimeError("Xvfb would not start")
        self.restarts += 1
        return self.stamp


def test_a_dead_game_restarts_from_the_autosave_and_redoes_what_it_lost(tmp_path, monkeypatch):
    """Two furnaces were verified, the autosave only has the first, and the
    game dies during the third step. The run must place the second again."""
    import time as real_time

    clock = {"t": 1000.0}
    monkeypatch.setattr(real_time, "time", lambda: clock["t"])
    old = World({"stone-furnace": 3})
    steps = [
        place_step("m1-0001-place", x=4.0),
        place_step("m1-0002-place", x=8.0),
        place_step("m1-0003-place", x=12.0),
    ]

    original = old.do_place

    def do_place(step):
        clock["t"] += 100.0
        if step.id == "m1-0003-place":
            return "the game is gone"
        return original(step)

    old.do_place = do_place
    # the world as the autosave (written at t=1150) has it: one furnace placed
    new = World({"stone-furnace": 2})
    new.entities.append(m.EntitySpec("stone-furnace", 4.0, 4.0))
    rig = FakeRig(new, stamp=1150.0)
    sup, out = supervise(old, steps, tmp_path, rig=rig)
    assert rig.restarts == 1
    assert out.complete, out.summary()
    assert sorted(e.x for e in new.entities) == [4.0, 8.0, 12.0]
    assert out.restarts == 1
    assert "rolled back" in out.recoveries[0].action
    assert sup.suite is rig.suite
    assert json.loads((tmp_path / "report.json").read_text())["game_restarts"] == 1


def test_a_game_that_dies_before_any_autosave_ends_the_run(tmp_path):
    world = World({"stone-furnace": 1})
    world.dead_places = 99
    sup, out = supervise(world, [place_step()], tmp_path, rig=FakeRig(world, stamp=None))
    assert out.stopped_at == "m1-0001-place"
    assert "before its first autosave" in out.stop_reason


def test_a_restart_that_fails_ends_the_run_with_the_reason(tmp_path):
    world = World({"stone-furnace": 1})
    world.dead_places = 99
    rig = FakeRig(world, stamp=1.0, fail=True)
    sup, out = supervise(world, [place_step()], tmp_path, rig=rig)
    assert "could not be restarted" in out.stop_reason


def test_restarts_are_bounded(tmp_path):
    world = World({"stone-furnace": 1})
    world.dead_places = 99
    rig = FakeRig(world, stamp=1.0, dead=99)
    sup, out = supervise(world, [place_step()], tmp_path, rig=rig, max_restarts=2)
    assert rig.restarts == 2
    assert "died 3 times" in out.stop_reason


# -- against the offline model --------------------------------------------------


def test_the_compiled_first_milestone_runs_supervised_in_the_simulator(tmp_path):
    terrain = SimMap.nauvis_like()
    mission = co.Compiler(terrain=terrain).compile(through="M1")
    world = SimWorld(gd=gamedata.load(), sim_map=SimMap.nauvis_like(), log=quiet)
    engine = Engine(
        world,
        journal=tmp_path / "journal.jsonl",
        log=quiet,
        clock=lambda: world.time,
        sleep=world.advance,
    )
    out = sv.Supervisor(engine, mission, log=quiet, report_path=tmp_path / "r.json").run()
    assert out.complete, out.summary()
    assert out.milestones_reached == ["M1"]
    assert out.recoveries == []


# -- onlookers: the video's status line, and the tick a milestone fell at ---------


class TickSuite(FakeSuite):
    """A sensor suite whose tick advances 600 per read (ten game seconds)."""

    class Tick:
        def __init__(self):
            self.now = 0

        def read(self):
            self.now += 600
            return self.now

    def __init__(self):
        super().__init__()
        self.tick = self.Tick()


def test_the_observer_sees_every_step_start_result_and_milestone(tmp_path):
    seen = []
    world = World({"stone-furnace": 1})
    steps = [place_step(), checkpoint("m1-0002-checkpoint", "M1")]
    _, out = supervise(
        world,
        steps,
        tmp_path,
        observer=lambda event, step, result=None: seen.append((event, step.id)),
    )
    assert out.complete
    assert seen == [
        ("step", "m1-0001-place"),
        ("result", "m1-0001-place"),
        ("step", "m1-0002-checkpoint"),
        ("result", "m1-0002-checkpoint"),
        ("milestone", "m1-0002-checkpoint"),
    ]


def test_an_observer_that_raises_never_stops_the_run(tmp_path):
    logs = []

    def broken(event, step, result=None):
        raise OSError("the video disk is full")

    world = World({"stone-furnace": 1})
    mission = m.Mission(name="t", steps=[place_step(), checkpoint("m1-0002-checkpoint", "M1")])
    engine = Engine(world, journal=tmp_path / "journal.jsonl", log=quiet, sleep=quiet)
    out = sv.Supervisor(engine, mission, observer=broken, log=logs.append).run()
    assert out.complete and out.milestones_reached == ["M1"]
    assert any("observer raised" in line for line in logs)


def test_the_report_carries_the_game_tick_of_each_milestone(tmp_path):
    world = World({"stone-furnace": 2})
    steps = [
        place_step(),
        checkpoint("m1-0002-checkpoint", "M1"),
        place_step("m2-0003-place", x=8.0, milestone="M2"),
    ]
    _, out = supervise(world, steps, tmp_path, suite=TickSuite())
    report = json.loads((tmp_path / "report.json").read_text())
    ticks = report["milestone_ticks"]
    assert list(ticks) == ["M1", "M2"]
    assert 0 < ticks["M1"] < ticks["M2"] <= out.last_tick


def test_a_milestone_adopted_from_the_journal_has_no_tick_to_claim(tmp_path):
    """Its last step verified in an earlier process: this one never saw the tick."""
    world = World({"stone-furnace": 1})
    steps = [place_step(), checkpoint("m1-0002-checkpoint", "M1")]
    supervise(world, steps, tmp_path, suite=TickSuite())
    _, again = supervise(world, steps, tmp_path, suite=TickSuite())
    assert again.milestones_reached == ["M1"]
    assert again.milestone_ticks == {}


def test_the_supervisor_asks_for_the_escalated_recovery_and_records_what_it_did(tmp_path):
    """The engine already retried in place; the supervisor's recoveries are the
    ones that go somewhere else (live/actions.py escalates from attempt 3)."""

    class Walker(World):
        def recover(self, step, attempt):
            super().recover(step, attempt)
            return f"world view, empty hand, re-approached (attempt {attempt})"

    world = Walker({"stone-furnace": 1})
    world.dead_places = 1
    _, out = supervise(world, [place_step()], tmp_path)
    assert out.complete
    assert world.recovered == [("m1-0001-place", 1 + sv.ESCALATION)]
    assert out.recoveries[0].action == (
        f"retry (world view, empty hand, re-approached (attempt {1 + sv.ESCALATION}))"
    )


def _noted_run(tmp_path, note):
    lines = []
    tmp_path.mkdir(parents=True, exist_ok=True)
    steps = [place_step("m1-0001-place", milestone="M1")]
    engine = Engine(
        World({"stone-furnace": 1}), journal=tmp_path / "j.jsonl", log=quiet, sleep=quiet
    )
    sup = sv.Supervisor(
        engine, m.Mission(name="t", steps=steps), log=lines.append, progress_note=note
    )
    sup.run(resume=False)
    return sup, lines


def test_progress_note_is_appended_to_the_progress_lines(tmp_path):
    _sup, lines = _noted_run(tmp_path / "a", lambda: "2 deviations")
    assert any(
        "[progress] MILESTONE M1 REACHED" in ln and ln.endswith(", 2 deviations") for ln in lines
    )


def test_a_progress_note_that_raises_or_is_empty_is_dropped(tmp_path):
    sup, lines = _noted_run(tmp_path / "b", lambda: 1 / 0)
    assert sup._note() == ""  # the run went on
    assert any("MILESTONE M1 REACHED" in ln for ln in lines)
    sup2, _ = _noted_run(tmp_path / "c", lambda: "")
    assert sup2._note() == ""


# -- a fatal error ends the run with its reason (card t_d60a8ff2) ----------------------


def test_a_dead_character_stops_the_run_with_the_reason_and_no_recovery(tmp_path):
    from live.engine import FatalError

    class Mortal(World):
        def do_place(self, step):
            if step.id == "m1-0002-place":
                raise FatalError("the character is dead near (-164.1, 137.0): no character")
            return super().do_place(step)

    world = Mortal(inventory={"stone-furnace": 3})
    steps = [
        place_step("m1-0001-place", x=4.0),
        place_step("m1-0002-place", x=8.0, retries=2),
        place_step("m1-0003-place", x=12.0),
    ]
    logs = []
    mission = m.Mission(name="t", steps=steps)
    engine = Engine(world, journal=tmp_path / "journal.jsonl", log=quiet, sleep=quiet)
    sup = sv.Supervisor(engine, mission, log=logs.append, report_path=tmp_path / "report.json")
    outcome = sup.run()
    assert outcome.fatal and outcome.stopped_at == "m1-0002-place"
    assert outcome.stop_reason.startswith("the character is dead near (-164.1, 137.0)")
    assert outcome.recoveries == [] and world.recovered == []
    assert outcome.verified == 1 and not outcome.complete
    report = json.loads((tmp_path / "report.json").read_text())
    assert report["fatal"] is True and report["stopped_at"] == "m1-0002-place"
    assert "character is dead" in report["stop_reason"]
    assert any("stopping at m1-0002-place: the character is dead" in line for line in logs)


def test_a_clean_run_is_not_fatal(tmp_path):
    world = World(inventory={"stone-furnace": 1})
    _, outcome = supervise(world, [place_step()], tmp_path)
    assert outcome.fatal is False and outcome.as_dict()["fatal"] is False
