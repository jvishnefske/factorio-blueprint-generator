"""Unit tests for the execution engine (live/engine.py) against a fake backend."""

import json
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from live import engine as eng  # noqa: E402
from live import mission as m  # noqa: E402


class FakeBackend:
    """A scriptable backend: each do_craft call applies a canned inventory change."""

    def __init__(self, inventory=None, script=None, entities=None):
        self.inventory = dict(inventory or {})
        self.entities = list(entities or [])
        self.script = list(script or [])  # per-call dicts of inventory changes
        self.calls: list[str] = []
        self.recovered: list[int] = []
        self.settled: list[str] = []
        self.researched: set[str] | None = None

    def observe(self) -> m.WorldView:
        return m.WorldView(
            inventory=dict(self.inventory),
            entities=[m.EntitySpec(**e) for e in self.entities],
            researched=frozenset(self.researched) if self.researched is not None else None,
        )

    def _apply(self) -> str:
        change = self.script.pop(0) if self.script else {}
        for item, delta in change.items():
            self.inventory[item] = self.inventory.get(item, 0) + delta
        return f"applied {change}"

    def do_craft(self, step):
        self.calls.append(step.id)
        return self._apply()

    def do_checkpoint(self, step):
        self.calls.append(step.id)
        return "checkpoint"

    def do_place(self, step):
        self.calls.append(step.id)
        self.entities.append(
            {"name": step.params["entity"], "x": step.params["x"], "y": step.params["y"]}
        )
        return "placed"

    def recover(self, step, attempt):
        self.recovered.append(attempt)

    def settle(self, step):
        self.settled.append(step.id)


def craft_step(sid="s1", **kw) -> m.Step:
    base = {
        "id": sid,
        "kind": "craft",
        "params": {"item": "stone-furnace", "count": 1},
        "expect": [m.has_item("stone-furnace", 1)],
    }
    base.update(kw)
    return m.Step(**base)


def test_verified_step_records_the_observed_delta():
    backend = FakeBackend(inventory={"stone": 5}, script=[{"stone": -5, "stone-furnace": 1}])
    engine = eng.Engine(backend, log=lambda *_: None)
    report = engine.run(m.Mission(name="t", steps=[craft_step()]))
    assert report.ok
    res = report.results[0]
    assert res.status == eng.VERIFIED and res.ok and res.attempts == 1
    assert res.delta["inventory"] == {"stone": -5, "stone-furnace": 1}
    assert backend.settled == ["s1"]
    assert report.counts[eng.VERIFIED] == 1
    assert "1 verified" in report.summary()


def test_failed_read_back_retries_then_fails():
    # Nothing ever changes, so the expectation can never be met.
    backend = FakeBackend(inventory={"stone": 5})
    engine = eng.Engine(backend, log=lambda *_: None)
    report = engine.run(m.Mission(name="t", steps=[craft_step(retries=2)]))
    assert not report.ok
    res = report.results[0]
    assert res.status == eng.FAILED
    assert res.attempts == 3  # 1 + 2 retries
    assert backend.recovered == [2, 3]  # recover ran between attempts
    assert report.aborted_at == "s1"


def test_retry_recovers_when_the_second_attempt_works():
    backend = FakeBackend(inventory={"stone": 5}, script=[{}, {"stone-furnace": 1}])
    engine = eng.Engine(backend, log=lambda *_: None)
    report = engine.run(m.Mission(name="t", steps=[craft_step(retries=3)]))
    assert report.ok
    assert report.results[0].attempts == 2


def test_unknown_verdict_is_unverified_and_not_retried():
    backend = FakeBackend(inventory={"coal": 1})
    step = craft_step(expect=[m.researched("automation")], retries=5)
    report = eng.Engine(backend, log=lambda *_: None).run(m.Mission(name="t", steps=[step]))
    res = report.results[0]
    assert res.status == eng.UNVERIFIED
    assert res.attempts == 1  # retrying cannot make the world observable
    assert not report.ok


def test_blocked_step_never_runs_the_action():
    backend = FakeBackend(inventory={})
    step = craft_step(require=[m.has_item("stone", 5)])
    report = eng.Engine(backend, log=lambda *_: None).run(m.Mission(name="t", steps=[step]))
    assert report.results[0].status == eng.BLOCKED
    assert backend.calls == []
    assert "stone=0<5" in report.results[0].detail
    assert report.results[0].checks[0]["phase"] == "require"


def test_backend_without_a_handler_fails_the_step_without_raising():
    class Bare:
        def observe(self):
            return m.WorldView()

    report = eng.Engine(Bare(), log=lambda *_: None).run(m.Mission(name="t", steps=[craft_step()]))
    assert report.results[0].status == eng.FAILED
    assert "cannot perform 'craft'" in report.results[0].detail
    assert report.results[0].attempts == 1


def test_exception_in_the_action_is_a_failed_attempt():
    class Boom(FakeBackend):
        def do_craft(self, step):
            raise RuntimeError("cursor lost the stack")

    report = eng.Engine(Boom(), log=lambda *_: None).run(
        m.Mission(name="t", steps=[craft_step(retries=1)])
    )
    res = report.results[0]
    assert res.status == eng.FAILED and res.attempts == 2
    assert "cursor lost the stack" in res.detail


def test_on_fail_continue_keeps_going():
    steps = [craft_step("a", on_fail="continue", retries=0), craft_step("b", retries=0)]
    backend = FakeBackend(script=[{}, {"stone-furnace": 1}])
    report = eng.Engine(backend, log=lambda *_: None).run(m.Mission(name="t", steps=steps))
    assert [r.status for r in report.results] == [eng.FAILED, eng.VERIFIED]
    assert report.aborted_at is None
    assert not report.ok  # a failure anywhere still sinks the run


def test_on_fail_skip_to_checkpoint():
    steps = [
        craft_step("a", on_fail="skip_to_checkpoint", retries=0),
        craft_step("b", retries=0),
        m.Step(
            id="cp",
            kind="checkpoint",
            params={"name": "after-a"},
            expect=[m.has_item("stone", 0)],
        ),
        craft_step("c", retries=0),
    ]
    backend = FakeBackend(script=[{}, {"stone-furnace": 1}, {}, {"stone-furnace": 1}])
    report = eng.Engine(backend, log=lambda *_: None).run(m.Mission(name="t", steps=steps))
    statuses = {r.step_id: r.status for r in report.results}
    assert statuses["a"] == eng.FAILED
    assert statuses["b"] == eng.SKIPPED
    assert statuses["cp"] == eng.VERIFIED
    assert statuses["c"] == eng.VERIFIED
    assert "b" not in backend.calls


def test_wait_step_polls_until_the_world_catches_up():
    backend = FakeBackend(inventory={})
    ticks = {"n": 0}

    def fake_sleep(_seconds):
        ticks["n"] += 1
        if ticks["n"] >= 3:
            backend.inventory["iron-plate"] = 8

    step = m.Step(
        id="w",
        kind="wait",
        params={"poll": 0.1},
        expect=[m.has_item("iron-plate", 8)],
        timeout=30.0,
    )
    clock = iter(range(0, 100))
    engine = eng.Engine(
        backend, log=lambda *_: None, clock=lambda: next(clock) * 0.1, sleep=fake_sleep
    )
    report = engine.run(m.Mission(name="t", steps=[step]))
    assert report.ok
    assert ticks["n"] == 3
    assert backend.calls == []  # a wait performs no action


def test_a_long_poll_interval_is_capped_so_a_wait_does_not_overshoot_by_it():
    """The world is ready 16 s in; a 15 s interval would notice at 30 s."""
    backend = FakeBackend(inventory={})
    now = {"t": 0.0}
    looks = []

    def fake_sleep(seconds):
        looks.append(seconds)
        now["t"] += seconds
        if now["t"] >= 16.0:
            backend.inventory["iron-plate"] = 8

    step = m.Step(
        id="w",
        kind="wait",
        params={"poll": 15.0},
        expect=[m.has_item("iron-plate", 8)],
        timeout=300.0,
    )
    engine = eng.Engine(backend, log=lambda *_: None, clock=lambda: now["t"], sleep=fake_sleep)
    assert engine.run(m.Mission(name="t", steps=[step])).ok
    assert max(looks) == eng.WAIT_POLL_MAX
    assert now["t"] <= 16.0 + eng.WAIT_POLL_MAX


def test_a_backend_may_act_when_a_wait_starts_and_again_while_it_drags_on():
    """The LAN bot fuels boilers and wires poles while a wait goes unsatisfied (before_wait)."""
    backend = FakeBackend(inventory={})
    now = {"t": 0.0}
    hooked = []
    backend.before_wait = lambda step: hooked.append((step.id, now["t"]))

    def fake_sleep(seconds):
        now["t"] += seconds
        if now["t"] >= 300.0:
            backend.inventory["iron-plate"] = 8

    step = m.Step(
        id="w",
        kind="wait",
        params={"poll": 30.0},
        expect=[m.has_item("iron-plate", 8)],
        timeout=1800.0,
    )
    engine = eng.Engine(backend, log=lambda *_: None, clock=lambda: now["t"], sleep=fake_sleep)
    assert engine.run(m.Mission(name="t", steps=[step])).ok
    assert [t for _id, t in hooked][0] == 0.0  # once as the wait starts
    assert len(hooked) == 3  # then at 120 s and 240 s, until the plates are there
    assert all(
        b - a >= eng.WAIT_HOOK_EVERY for (_i, a), (_j, b) in zip(hooked, hooked[1:], strict=False)
    )


def test_wait_step_times_out_once_without_retrying():
    backend = FakeBackend(inventory={})
    now = {"t": 0.0}

    def clock():
        return now["t"]

    def fake_sleep(seconds):
        now["t"] += seconds

    step = m.Step(
        id="w",
        kind="wait",
        params={"poll": 1.0},
        expect=[m.has_item("iron-plate", 8)],
        timeout=3.0,
        retries=4,
        on_fail="continue",
    )
    engine = eng.Engine(backend, log=lambda *_: None, clock=clock, sleep=fake_sleep)
    report = engine.run(m.Mission(name="t", steps=[step]))
    res = report.results[0]
    assert res.status == eng.FAILED and res.attempts == 1
    assert "timed out after 3.0s" in res.detail


def test_entity_delta_reports_added_removed_and_changed():
    before = m.WorldView(
        entities=[
            m.EntitySpec("wooden-chest", 1.5, 1.5),
            m.EntitySpec("stone-furnace", 4.0, 4.0, recipe=None),
        ]
    )
    after = m.WorldView(
        entities=[
            m.EntitySpec("stone-furnace", 4.0, 4.0, recipe="iron-plate"),
            m.EntitySpec("lab", 8.5, 8.5),
        ]
    )
    delta = eng.entity_delta(before, after)
    assert [e["name"] for e in delta["added"]] == ["lab"]
    assert [e["name"] for e in delta["removed"]] == ["wooden-chest"]
    assert delta["changed"][0]["recipe"] == "iron-plate"
    assert eng.entity_delta(before, before) == {}


def test_journal_is_written_and_resumed(tmp_path):
    journal = tmp_path / "run" / "journal.jsonl"
    steps = [craft_step("a"), craft_step("b", expect=[m.has_item("iron-chest", 1)], retries=0)]
    backend = FakeBackend(script=[{"stone-furnace": 1}])
    report = eng.Engine(backend, journal=journal, log=lambda *_: None).run(
        m.Mission(name="t", steps=steps)
    )
    assert report.results[0].status == eng.VERIFIED
    assert report.results[1].status == eng.FAILED
    lines = [json.loads(line) for line in journal.read_text().splitlines()]
    assert [entry["step"] for entry in lines] == ["a", "b"]
    assert lines[0]["delta"]["inventory"] == {"stone-furnace": 1}
    assert eng.verified_steps(journal) == {"a"}

    # Resuming skips "a" and retries "b" only.
    backend2 = FakeBackend(script=[{"iron-chest": 1}])
    report2 = eng.Engine(backend2, journal=journal, log=lambda *_: None).run(
        m.Mission(name="t", steps=steps), resume=True
    )
    assert [r.status for r in report2.results] == [eng.SKIPPED, eng.VERIFIED]
    assert backend2.calls == ["b"]
    assert report2.ok


def test_verified_steps_tolerates_a_truncated_journal(tmp_path):
    journal = tmp_path / "journal.jsonl"
    journal.write_text(
        json.dumps({"step": "a", "status": "verified"}) + "\n" + '{"step": "b", "sta\n'
    )
    assert eng.verified_steps(journal) == {"a"}
    assert eng.verified_steps(tmp_path / "missing.jsonl") == set()


def test_report_as_dict_and_on_step_callback():
    backend = FakeBackend(script=[{"stone-furnace": 1}])
    seen = []
    report = eng.Engine(backend, log=lambda *_: None).run(
        m.Mission(name="t", steps=[craft_step()]),
        on_step=lambda s, r: seen.append((s.id, r.status)),
    )
    data = report.as_dict()
    assert data["ok"] is True
    assert data["counts"]["verified"] == 1
    assert data["steps"][0]["kind"] == "craft"
    assert seen == [("s1", eng.VERIFIED)]


def test_run_validates_the_mission_first():
    backend = FakeBackend()
    with pytest.raises(m.MissionError):
        eng.Engine(backend, log=lambda *_: None).run(
            m.Mission(name="t", steps=[craft_step(expect=[])])
        )


def test_recover_failure_does_not_kill_the_run():
    class BadRecover(FakeBackend):
        def recover(self, step, attempt):
            raise RuntimeError("recover exploded")

    backend = BadRecover(script=[{}, {"stone-furnace": 1}])
    logs: list[str] = []
    report = eng.Engine(backend, log=logs.append).run(
        m.Mission(name="t", steps=[craft_step(retries=2)])
    )
    assert report.ok
    assert any("recover raised" in line for line in logs)


class TickingBackend(FakeBackend):
    """A backend whose clock advances 10 ticks per look, like a live game."""

    def __init__(self, **kw):
        super().__init__(**kw)
        self.tick = 100

    def observe(self) -> m.WorldView:
        view = super().observe()
        self.tick += 10
        view.tick = self.tick
        return view


def test_the_journal_records_the_game_ticks_at_the_first_and_last_look(tmp_path):
    backend = TickingBackend(inventory={"stone": 5}, script=[{"stone": -5, "stone-furnace": 1}])
    journal = tmp_path / "journal.jsonl"
    res = eng.Engine(backend, journal=journal, log=lambda *_: None).run_step(craft_step())
    assert (res.tick0, res.tick1) == (110, 120)
    entry = json.loads(journal.read_text())
    assert (entry["tick0"], entry["tick1"]) == (110, 120)


def test_a_backend_without_a_tick_leaves_the_tick_keys_out():
    backend = FakeBackend(inventory={"stone": 5}, script=[{"stone": -5, "stone-furnace": 1}])
    res = eng.Engine(backend, log=lambda *_: None).run_step(craft_step())
    assert "tick0" not in res.as_dict() and "tick1" not in res.as_dict()


def test_a_backends_prepare_hook_runs_before_the_action():
    order = []

    class Prepared(FakeBackend):
        def prepare(self, step):
            order.append("prepare")

        def do_craft(self, step):
            order.append("act")
            return super().do_craft(step)

    backend = Prepared(inventory={"stone": 5}, script=[{"stone": -5, "stone-furnace": 1}])
    eng.Engine(backend, log=lambda *_: None).run_step(craft_step())
    assert order == ["prepare", "act"]


class WalkingBackend(FakeBackend):
    """FakeBackend plus walks: the character stands where the last walk sent it."""

    def __init__(self, pose=(0.0, 0.0), **kw):
        super().__init__(**kw)
        self.pose = pose

    def observe(self) -> m.WorldView:
        view = super().observe()
        view.x, view.y = self.pose
        return view

    def do_walk(self, step):
        self.calls.append(step.id)
        self.pose = (step.params["x"], step.params["y"])
        return "walked"


def walk_step(sid, x, y) -> m.Step:
    return m.Step(id=sid, kind="walk", params={"x": x, "y": y}, expect=[m.near(x, y, tol=1.5)])


def test_a_resume_walks_back_to_the_mission_pose_before_its_first_step(tmp_path):
    """Live m5-0223 (run-20261214-025002): the M3 checkpoint's journal had the
    walk to the copper patch verified, the resumed game woke 14 tiles east of
    it, and the first step played was the mining that walk set up. A resume
    now plays the last walk it skipped again first."""
    journal = tmp_path / "journal.jsonl"
    steps = [walk_step("w1", 5.0, 5.0), craft_step("c1"), walk_step("w2", 25.0, 104.0)]
    steps.append(craft_step("c2", expect=[m.has_item("iron-chest", 1)]))
    first = WalkingBackend(script=[{"stone-furnace": 1}, {}, {}, {}])
    eng.Engine(first, journal=journal, log=lambda *_: None).run(m.Mission(name="t", steps=steps))
    assert eng.verified_steps(journal) == {"w1", "c1", "w2"}

    seen, played = [], []
    again = WalkingBackend(pose=(39.5, 103.9), script=[{"iron-chest": 1}])
    report = eng.Engine(again, journal=journal, log=lambda *_: None).run(
        m.Mission(name="t", steps=steps),
        resume=True,
        before_step=lambda s: seen.append(s.id),
        on_step=lambda s, r: played.append((s.id, r.status)),
    )
    assert again.calls == ["w2", "c2"]
    assert seen == ["w2", "c2"]
    assert played == [("w2", eng.VERIFIED), ("c2", eng.VERIFIED)]
    assert report.ok


def test_a_resume_that_starts_on_a_walk_does_not_walk_twice(tmp_path):
    journal = tmp_path / "journal.jsonl"
    steps = [walk_step("w1", 5.0, 5.0), walk_step("w2", 9.0, 9.0), craft_step("c1")]
    eng.Engine(WalkingBackend(), journal=journal, log=lambda *_: None).run(
        m.Mission(name="t", steps=steps[:1])
    )
    again = WalkingBackend(script=[{"stone-furnace": 1}])
    eng.Engine(again, journal=journal, log=lambda *_: None).run(
        m.Mission(name="t", steps=steps), resume=True
    )
    assert again.calls == ["w2", "c1"]


def test_a_failed_walk_back_aborts_at_that_walk(tmp_path):
    journal = tmp_path / "journal.jsonl"
    steps = [walk_step("w1", 5.0, 5.0), craft_step("c1")]
    eng.Engine(WalkingBackend(), journal=journal, log=lambda *_: None).run(
        m.Mission(name="t", steps=steps[:1])
    )
    stuck = WalkingBackend(pose=(40.0, 40.0))
    stuck.do_walk = lambda step: stuck.calls.append(step.id) or "blocked"
    report = eng.Engine(stuck, journal=journal, log=lambda *_: None).run(
        m.Mission(name="t", steps=steps), resume=True
    )
    assert report.aborted_at == "w1"
    assert "c1" not in stuck.calls


def test_engine_observer_receives_step_start_and_end_without_altering_behaviour():
    events: list[tuple] = []

    class Obs:
        def on_step_start(self, step):
            events.append(("start", step.id))

        def on_step_end(self, step, result):
            events.append(("end", step.id, result.status))

    steps = [
        craft_step("ok"),
        craft_step("blocked", require=[m.has_item("iron-plate", 99)]),
    ]
    b_plain = FakeBackend(inventory={"stone": 5}, script=[{"stone": -5, "stone-furnace": 1}])
    b_obs = FakeBackend(inventory={"stone": 5}, script=[{"stone": -5, "stone-furnace": 1}])
    r_plain = eng.Engine(b_plain, log=lambda *_: None).run(m.Mission(name="t", steps=steps))
    r_obs = eng.Engine(b_obs, log=lambda *_: None, observer=Obs()).run(
        m.Mission(name="t", steps=steps)
    )
    assert [(r.step_id, r.status) for r in r_obs.results] == [
        (r.step_id, r.status) for r in r_plain.results
    ]
    assert events == [
        ("start", "ok"),
        ("end", "ok", eng.VERIFIED),
        ("start", "blocked"),
        ("end", "blocked", eng.BLOCKED),
    ]


def test_engine_observer_errors_are_logged_and_never_fail_the_step():
    logs: list[str] = []

    class BrokenObs:
        def on_step_start(self, step):
            raise RuntimeError("boom start")

        def on_step_end(self, step, result):
            raise ValueError("boom end")

    backend = FakeBackend(inventory={"stone": 5}, script=[{"stone": -5, "stone-furnace": 1}])
    report = eng.Engine(backend, log=logs.append, observer=BrokenObs()).run(
        m.Mission(name="t", steps=[craft_step()])
    )
    assert report.ok
    assert any("on_step_start" in line and "boom start" in line for line in logs)
    assert any("on_step_end" in line and "boom end" in line for line in logs)
    # A partial observer implementing neither method is a silent no-op
    backend2 = FakeBackend(inventory={"stone": 5}, script=[{"stone": -5, "stone-furnace": 1}])
    assert (
        eng.Engine(backend2, log=lambda *_: None, observer=object())
        .run(m.Mission(name="t", steps=[craft_step()]))
        .ok
    )


def test_an_exact_resume_starts_at_its_step_and_does_not_walk_back(tmp_path):
    """live/orch checkpoints hold the game at a step boundary: steps before it
    were played (even the failed ones), and the pose in the save is exact."""
    journal = tmp_path / "journal.jsonl"
    steps = [walk_step("w1", 5.0, 5.0), craft_step("c1"), craft_step("c2"), craft_step("c3")]
    again = WalkingBackend(pose=(5.0, 5.0), script=[{"stone-furnace": 1}])
    report = eng.Engine(again, journal=journal, log=lambda *_: None).run(
        m.Mission(name="t", steps=steps), resume=True, start_at="c3"
    )
    assert again.calls == ["c3"]
    assert [r.status for r in report.results] == [eng.SKIPPED] * 3 + [eng.VERIFIED]
    assert report.results[1].detail == "played before the resume point"


def test_an_exact_resume_point_must_be_a_step():
    with pytest.raises(ValueError, match="not a step"):
        eng.Engine(FakeBackend(), log=lambda *_: None).run(
            m.Mission(name="t", steps=[craft_step("a")]), start_at="zz"
        )


# -- fatal errors: the run stops, nothing is retried (card t_d60a8ff2) ----------------


class DyingBackend(FakeBackend):
    """The character dies during the `die_on`-th action: every look after it fails."""

    def __init__(self, die_on=1, where="action", **kw):
        super().__init__(**kw)
        self.die_on, self.where, self.dead = die_on, where, False

    def observe(self):
        if self.dead:
            raise eng.FatalError("the character is dead near (-164.1, 137.0)")
        return super().observe()

    def do_craft(self, step):
        self.calls.append(step.id)
        if len(self.calls) >= self.die_on:
            self.dead = True
            if self.where == "action":
                raise eng.FatalError("the character is dead near (-164.1, 137.0)")
        return self._apply()


@pytest.mark.parametrize("where", ["action", "look-after"])
def test_a_fatal_error_fails_the_step_once_and_stops_the_mission(tmp_path, where):
    backend = DyingBackend(die_on=2, where=where, script=[{"stone-furnace": 1}])
    logs = []
    engine = eng.Engine(backend, journal=tmp_path / "j.jsonl", log=logs.append)
    steps = [
        craft_step("s1"),
        craft_step("s2", retries=3, on_fail="continue"),
        craft_step("s3"),
    ]
    report = engine.run(m.Mission(name="t", steps=steps))
    assert [r.status for r in report.results] == [eng.VERIFIED, eng.FAILED]
    dead = report.results[1]
    assert dead.fatal and dead.attempts == 1 and "character is dead" in dead.detail
    assert report.aborted_at == "s2" and report.fatal == dead.detail  # on_fail does not apply
    assert backend.calls == ["s1", "s2"] and backend.recovered == []
    assert report.as_dict()["fatal"] == dead.detail and not report.ok
    entry = json.loads((tmp_path / "j.jsonl").read_text().splitlines()[-1])
    assert entry["step"] == "s2" and entry["fatal"] is True and entry["status"] == eng.FAILED
    assert any("s2: fatal: the character is dead" in line for line in logs)


def test_a_fatal_error_at_the_first_look_is_reported_not_raised():
    backend = DyingBackend()
    backend.dead = True
    report = eng.Engine(backend, log=lambda *_: None).run(
        m.Mission(name="t", steps=[craft_step("s1")])
    )
    assert report.aborted_at == "s1" and report.results[0].fatal and backend.calls == []


def test_a_fatal_error_in_a_recovery_is_not_swallowed():
    class Backend(FakeBackend):
        def recover(self, step, attempt):
            raise eng.FatalError("walked into a nest")

    backend = Backend()  # the craft changes nothing: attempt 2 asks for a recovery
    report = eng.Engine(backend, log=lambda *_: None).run(
        m.Mission(name="t", steps=[craft_step("s1", retries=2)])
    )
    assert report.fatal == "walked into a nest" and backend.calls == ["s1"]


def test_an_ordinary_result_is_not_fatal():
    res = eng.StepResult(step_id="s", kind="craft", status=eng.FAILED)
    assert res.fatal is False and "fatal" not in res.as_dict()
    assert eng.RunReport(mission="t").as_dict()["fatal"] is None
