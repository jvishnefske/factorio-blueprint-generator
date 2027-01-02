"""The GUI trace recorder against the real Engine and a fake backend (no game, no window)."""

from __future__ import annotations

import json
import threading
import time
from pathlib import Path

import pytest

from az.traces import features, gui, labels
from az.traces import format as fmt
from live.engine import Engine
from live.mission import EntitySpec, Mission, Step, WorldView, has_item

NAMES = gui.Names(frozenset({"stone-furnace", "boiler"}), frozenset({"iron-ore", "coal"}))


class World:
    """A backend whose world the steps change: every look costs 30 ticks."""

    def __init__(self):
        self.tick = 0
        self.looks = 0
        self.pos = (0.0, 0.0)
        self.inventory = {"wood": 1}
        self.entities = [
            EntitySpec("tree-01", 3.0, 3.0),
            EntitySpec("iron-ore", 5.0, 0.0),
            EntitySpec("iron-ore", 50.0, 0.0),
            EntitySpec("character", 0.0, 0.0, contents={"wood": 1}),
        ]
        self.researched = None
        self.fail_place = 0

    def observe(self) -> WorldView:
        self.tick += 30
        self.looks += 1
        return WorldView(
            x=self.pos[0],
            y=self.pos[1],
            tick=self.tick,
            inventory=dict(self.inventory),
            entities=list(self.entities),
            researched=self.researched,
            researching="automation" if self.researched is not None else None,
            research_queue=("logistics",) if self.researched is not None else (),
            production={"iron-plate": 3.0} if self.researched is not None else None,
        )

    def do_walk(self, step):
        self.pos = (float(step.params["x"]), float(step.params["y"]))
        return "walked"

    def do_mine_resource(self, step):
        self.inventory["iron-ore"] = self.inventory.get("iron-ore", 0) + int(step.params["count"])
        return "mined"

    def do_place(self, step):
        if self.fail_place:
            self.fail_place -= 1
            return "missed"
        self.entities.append(
            EntitySpec(
                "stone-furnace", 2.0, 2.0, direction=0, contents={"iron-ore": 2}, fuel={"coal": 1}
            )
        )
        return "clicked (1, 2)"


def steps() -> list[Step]:
    return [
        Step(
            "m1-0001-walk",
            "walk",
            {"x": 4.0, "y": 0.0},
            expect=[has_item("wood", 1)],
            milestone="M1",
        ),
        Step(
            "m1-0002-mine",
            "mine_resource",
            {"resource": "iron-ore", "count": 5, "x": 5.0, "y": 0.0},
            expect=[has_item("iron-ore", 5)],
            milestone="M1",
        ),
        Step(
            "m1-0003-place",
            "place",
            {"entity": "stone-furnace", "x": 2.0, "y": 2.0},
            expect=[has_item("wood", 1)],
        ),
    ]


def writer(tmp_path: Path, video: bool = True, **kw) -> fmt.TraceWriter:
    header = gui.make_header(
        trace_id="run-1",
        seed=424242,
        speed=10.0,
        pristine=False,
        mission_name="speedrun-m3",
        n_steps=3,
        through="M3",
        radius=24.0,
        video=video,
        code={"git_sha": "abc", "dirty": False},
        host={},
        **kw,
    )
    return fmt.TraceWriter(tmp_path / "trace", header)


def play(tmp_path: Path, world: World | None = None, threaded: bool = False, link=None):
    world = world or World()
    obs = gui.GuiTraceObserver(
        writer(tmp_path, video=link is not None),
        NAMES,
        radius=24.0,
        video=(lambda: link) if link is not None else None,
        threaded=threaded,
    )
    engine = Engine(world, log=lambda m: None, observer=obs)
    results = [engine.run_step(s) for s in steps()]
    return world, obs, results


def test_the_header_says_gui_speed_seed_commit_and_what_it_cannot_record(tmp_path):
    w = writer(tmp_path)
    h = w.header
    assert h["backend"] == "gui" and h["speed"] == 10.0 and h["seed"] == 424242
    assert h["pristine"] is False and h["code"]["git_sha"] == "abc"
    assert h["plan"]["kind"] == "compiler" and h["plan"]["through"] == "M3"
    caps = h["recorder"]["capabilities"]
    assert caps == {
        "crc": False,
        "echo": False,
        "snapshots": True,
        "positions": "engine-looks",
        "video": True,
    }
    assert "crc" in h["recorder"]["unavailable"]
    w.close()
    assert fmt.validate(tmp_path / "trace") == []


def test_an_unknown_seed_is_written_as_unknown_not_as_a_number(tmp_path):
    h = gui.make_header(
        trace_id="r",
        seed=None,
        speed=1.0,
        pristine=True,
        mission_name="m",
        n_steps=1,
        through="M1",
        radius=24.0,
        video=False,
        code={},
        host={},
    )
    assert h["seed"] == -1 and h["map_gen"] == {
        "seed": None,
        "seed_known": False,
        "settings": "default (factorio --create)",
    }


def test_every_step_is_recorded_with_the_views_the_engine_itself_read(tmp_path):
    link = gui.VideoLink("run-1/run.mp4", 10.0, started_wall=time.time() - 5.0)
    world, obs, results = play(tmp_path, link=link)
    looks = world.looks
    obs.close({"complete": True, "milestone_ticks": {"M1": 100}})
    assert world.looks == looks == 6  # the recorder read nothing: two looks per step
    t = fmt.Trace.open(tmp_path / "trace")
    assert fmt.validate(t.dir) == []
    assert [s["step"] for s in t.steps] == [s.id for s in steps()]
    assert [s["kind"] for s in t.steps] == ["walk", "mine_resource", "place"]
    assert all(r.status == "verified" for r in results)
    assert len(t.snapshots) == 6
    first, mine, place = t.steps
    assert (first["snap_before"], first["snap_after"]) == (0, 1)
    assert (first["tick0"], first["tick1"]) == (30, 60)
    before, after = t.snapshot_for(mine), t.snapshot_for(mine, after=True)
    assert before["inventory"] == {"wood": 1} and after["inventory"]["iron-ore"] == 5
    assert before["pos"] == [4.0, 0.0] and before["source"] == "observed"
    assert before["natural"] == {"tree-01": 1} and before["resources"] == {"iron-ore": 2}
    assert before["resource_tiles"][0] == ["iron-ore", 5.0, 0.0]  # nearest first
    assert before["research"] is None and before["cursor"] is None
    assert mine["delta"] == {"inventory": {"iron-ore": 5}}
    assert mine["checks"] == [
        {
            "kind": "has_item",
            "args": {"item": "iron-ore", "at_least": 5},
            "verdict": "pass",
            "detail": mine["checks"][0]["detail"],
        }
    ]
    assert mine["verdict"] == "pass" and mine["outcome"] == "accepted" and mine["looks"] == 2
    furnace = t.snapshot_for(place, after=True)["entities"]
    assert furnace == [
        {
            "name": "stone-furnace",
            "cls": None,
            "x": 2.0,
            "y": 2.0,
            "dir": 0,
            "recipe": None,
            "contents": {"iron-ore": 2},
            "fuel": {"coal": 1},
        }
    ]
    assert place["delta"]["entities"]["added"][0]["name"] == "stone-furnace"
    assert place["detail"] == "clicked (1, 2)"
    # the video link: seconds from the first frame and the frame at the capture's rate
    v = mine["video"]
    assert v["file"] == "run-1/run.mp4" and 4.9 < v["t0"] <= v["t1"] < 7.0
    assert v["frame0"] == int(v["t0"] * 10) and v["frame1"] == int(v["t1"] * 10)
    assert t.final["video"]["fps"] == 10.0 and t.final["steps_recorded"] == 3
    # positions are the engine's own looks
    assert list(t.ticks["pos_tick"]) == [30, 60, 90, 120, 150, 180]
    assert float(t.ticks["pos_x"][1]) == 4.0
    assert len(t.ticks["crc"]) == 0
    events = [e["type"] for e in t.events]
    assert events == ["step-in-milestone", "step-in-milestone"]
    oh = t.final["recorder_overhead"]
    assert oh["bot_thread_calls"] == 3 * 2 + 6  # start and end of three steps, six looks
    assert set(oh) == {
        "bot_thread_calls",
        "bot_thread_s",
        "bot_thread_max_call_ms",
        "bot_thread_mean_call_us",
        "recorder_thread_cpu_s",
    }


def test_research_seen_by_the_engine_is_in_the_snapshot(tmp_path):
    world = World()
    world.researched = frozenset({"steam-power", "electronics"})
    _w, obs, _r = play(tmp_path, world)
    obs.close()
    snap = fmt.Trace.open(tmp_path / "trace").snapshots[0]
    assert snap["research"]["researched"] == ["electronics", "steam-power"]
    assert snap["research"]["current"] == "automation"
    assert snap["research"]["queue"] == ["logistics"]
    assert snap["research"]["production"] == {"iron-plate": 3.0}


def test_a_failed_step_and_a_recovered_one_keep_their_outcome(tmp_path):
    world = World()
    world.fail_place = 1
    obs = gui.GuiTraceObserver(writer(tmp_path), NAMES, radius=24.0, threaded=False)
    engine = Engine(world, log=lambda m: None, observer=obs)
    place = Step(
        "m1-0003-place",
        "place",
        {"entity": "stone-furnace", "x": 2.0, "y": 2.0},
        expect=[has_item("wood", 1)],
        retries=1,
    )
    blocked = Step("m1-0009-x", "walk", {"x": 0, "y": 0}, require=[has_item("coal", 99)])
    missing = Step("m1-0010-x", "launch", {})
    engine.run_step(place)
    world.inventory = {}
    engine.run_step(place)
    engine.run_step(blocked)
    engine.run_step(missing)
    obs.close({"complete": False})
    t = fmt.Trace.open(tmp_path / "trace")
    assert fmt.validate(t.dir) == []
    assert [s["outcome"] for s in t.steps] == ["accepted", "failed", "failed", "failed"]
    assert t.steps[1]["attempts"] == 2 and t.steps[1]["checks"][0]["verdict"] == "fail"
    assert t.steps[2]["status"] == "blocked" and t.steps[2]["checks"][0]["phase"] == "require"
    # a blocked step looked once: its before and after are the same snapshot
    assert t.steps[2]["snap_before"] == t.steps[2]["snap_after"]
    assert t.steps[3]["detail"].startswith("backend cannot perform")
    assert t.steps[0]["video"] is None  # no video recorder, no link


def test_the_recorder_thread_writes_the_same_trace_and_drains_on_close(tmp_path):
    _world, obs, _r = play(tmp_path, threaded=True)
    assert obs._thread is not None and obs._thread.is_alive()
    obs.on_supervisor("milestone", steps()[1])
    obs.on_supervisor("step", steps()[1])  # only milestones become events
    obs.event("note", {"why": "test"})
    obs.close({"complete": True})
    obs.close({"complete": False})  # a second close changes nothing
    obs.on_step_end(steps()[0], None)  # and events after it are dropped
    assert not obs._thread.is_alive()
    t = fmt.Trace.open(tmp_path / "trace")
    assert fmt.validate(t.dir) == []
    assert len(t.steps) == 3 and len(t.snapshots) == 6
    assert t.final["complete"] is True and t.final["recorder_error_count"] == 0
    kinds = [e["type"] for e in t.events]
    assert kinds.count("milestone") == 1 and kinds.count("note") == 1
    ms = next(e for e in t.events if e["type"] == "milestone")
    assert ms["data"] == {"step": "m1-0002-mine", "tag": "M1"} and ms["tick"] == 180


def test_what_the_recorder_raises_is_counted_and_never_reaches_the_run(tmp_path):
    world = World()
    obs = gui.GuiTraceObserver(writer(tmp_path), NAMES, radius=24.0, threaded=False)
    said = []
    engine = Engine(world, log=said.append, observer=obs)

    def boom(rec):
        raise OSError("disk full")

    obs.writer.add_step = boom
    result = engine.run_step(steps()[0])
    assert result.status == "verified"
    assert obs.errors == ["OSError: disk full"]
    obs.close()
    final = json.loads((tmp_path / "trace" / fmt.FINAL).read_text())
    assert final["recorder_error_count"] == 1 and final["recorder_errors"] == ["OSError: disk full"]


def test_an_observer_that_raises_on_observe_is_logged_by_the_engine():
    class Bad:
        def on_observe(self, view):
            raise RuntimeError("no")

    said = []
    engine = Engine(World(), log=said.append, observer=Bad())
    assert engine.run_step(steps()[0]).status == "verified"
    assert any("on_observe raised RuntimeError" in m for m in said)


def test_a_look_outside_a_step_is_not_a_snapshot(tmp_path):
    obs = gui.GuiTraceObserver(writer(tmp_path), NAMES, radius=24.0, threaded=False)
    obs.on_observe(WorldView(tick=7))
    obs.event("boot")
    obs.close()
    t = fmt.Trace.open(tmp_path / "trace")
    assert t.snapshots == [] and t.events == [{"tick": 7, "type": "boot", "data": {}}]


def test_a_thread_that_does_not_finish_is_reported(tmp_path):
    obs = gui.GuiTraceObserver(writer(tmp_path), NAMES, radius=24.0, threaded=True)
    gate = threading.Event()
    obs._queue.put(("event", 1, "first", {}))
    original = obs.writer.add_event
    obs.writer.add_event = lambda *a: (gate.wait(5), original(*a))
    obs.close(timeout=0.05)
    gate.set()
    obs._thread.join(5)
    assert "did not finish" in obs.errors[0]


def test_video_link_of_a_recorder():
    class Rec:
        video = Path("/somewhere/run-7/run-part2.mp4")
        started = 100.0
        fps = 10

    link = gui.video_link(Rec())
    assert link == gui.VideoLink("run-7/run-part2.mp4", 10.0, 100.0)
    assert link.at(103.26) == (3.26, 32) and link.at(50.0) == (0.0, 0)
    assert link.header() == {"file": "run-7/run-part2.mp4", "fps": 10.0, "started_wall": 100.0}
    Rec.started = 0.0
    assert gui.video_link(Rec()) is None  # not recording yet
    Rec.started = 100.0

    class Proc:
        code = None

        def poll(self):
            return self.code

    Rec.proc = Proc()
    assert gui.video_link(Rec()) is not None  # the capture is running
    Rec.proc.code = 1
    assert gui.video_link(Rec()) is None  # it died: there are no frames to point at
    assert gui.video_link(None) is None


def test_final_from_report_drops_the_step_list_and_paths():
    report = {
        "complete": False,
        "milestone_ticks": {"M1": 10, "M2": None},
        "milestones_reached": ["M1"],
        "furthest_milestone": "M1",
        "stopped_at": "m2-0030-x",
        "stop_reason": "why",
        "recoveries": [{"step": "a"}],
        "pristine": False,
        "fast": 10,
        "steps": [1, 2, 3],
        "workdir": "/home/someone/run",
        "argv": ["x"],
        "video": {"dir": "/home/someone/v"},
        "seed": 424242,
    }
    final = gui.final_from_report(report)
    assert final["milestone_ticks"] == {"M1": 10} and final["outcome"] == "incomplete"
    assert final["stopped_at"] == "m2-0030-x" and final["fast"] == 10
    assert set(final["report"]) == set(report) - {"steps", "workdir", "argv", "video"}
    assert gui.final_from_report({})["complete"] is False


def test_names_come_from_the_game_data():
    names = gui.Names.load()
    assert names.is_built("stone-furnace") and not names.is_built("tree-01")
    assert "iron-ore" in names.resources and "stone-furnace" not in names.resources


def test_next_part_and_traces_root(tmp_path, monkeypatch):
    assert gui.next_part(tmp_path, "run-1") == tmp_path / "run-1"
    (tmp_path / "run-1").mkdir()
    (tmp_path / "run-1" / fmt.HEADER).write_text("{}")
    assert gui.next_part(tmp_path, "run-1") == tmp_path / "run-1-part2"
    (tmp_path / "run-1-part2").mkdir()
    (tmp_path / "run-1-part2" / fmt.HEADER).write_text("{}")
    assert gui.next_part(tmp_path, "run-1") == tmp_path / "run-1-part3"
    with pytest.raises(fmt.TraceError):
        gui.next_part(tmp_path, "../x")
    monkeypatch.setenv("FBOT_TRACES", str(tmp_path / "t"))
    assert gui.traces_root() == tmp_path / "t"
    monkeypatch.delenv("FBOT_TRACES")
    assert gui.traces_root().parts[-3:] == (".cache", "factorio-bot", "traces")


def test_open_trace_records_a_whole_mission_and_the_trace_feeds_the_extractors(tmp_path):
    mission = Mission("speedrun-m1", steps())
    world = World()
    obs = gui.open_trace(
        tmp_path / "trace",
        run_id="run-9",
        seed=7,
        speed=1.0,
        pristine=True,
        mission=mission,
        through="M1",
        radius=24.0,
        names=NAMES,
        code={"git_sha": "s", "dirty": True},
        threaded=False,
    )
    report = Engine(world, log=lambda m: None, observer=obs).run(mission)
    assert report.ok
    obs.close(gui.final_from_report({"complete": True, "milestone_ticks": {"M1": 180}}))
    t = fmt.Trace.open(tmp_path / "trace")
    assert fmt.validate(t.dir) == []
    assert t.header["plan"]["n_steps"] == 3 and t.header["trace_id"] == "run-9"
    assert t.header["host"]["cpu_count"] and t.plan_kind == "compiler"
    # the offline pipeline reads it like any compiler trace
    raw = features.EXTRACTORS["raw-counts-v1"].extract(t)
    assert raw.shape == (6, len(features.RAW_NAMES))
    assert raw[-1, features.RAW_NAMES.index("ent:stone-furnace")] == 1.0
    assert features.EXTRACTORS["az172-v1"].extract(t).shape == (6, 174)
    ls = labels.compute("L1_action", t)
    assert [ls.classes[i] for i in ls.y] == ["walk", "mine_resource", "place"]
    assert len(labels.compute("L2_to_end", t).rows) == 3


def test_a_crowded_view_is_converted_in_slices_and_a_step_nobody_looked_at_has_no_snapshot(
    tmp_path,
):
    world = World()
    world.entities += [EntitySpec(f"tree-{n % 7:02d}", float(n), 1.0) for n in range(600)]
    obs = gui.GuiTraceObserver(writer(tmp_path), NAMES, radius=24.0, threaded=True)
    engine = Engine(world, log=lambda m: None, observer=obs)
    assert engine.run_step(steps()[0]).status == "verified"
    blind = steps()[1]
    obs.on_step_start(blind)
    obs.on_step_end(blind, engine.run_step(steps()[2]))  # a result, but no look of its own
    obs.close()
    t = fmt.Trace.open(tmp_path / "trace")
    assert sum(t.snapshots[0]["natural"].values()) == 601
    last = t.steps[-1]
    assert last["step"] == blind.id and last["snap_before"] is None and last["snap_after"] is None
    assert fmt.validate(t.dir) == []


def test_the_benchmark_reports_the_cost_per_step(tmp_path, capsys):
    out = gui.bench(tmp_path, entities=20, steps=6, rounds=2)
    assert out["entities_per_view"] == 20 and out["steps"] == 6 and out["rounds"] == 2
    assert out["plain_us_per_step"] > 0 and out["recorded_us_per_step"] > 0
    assert out["bot_thread_us_per_step"] > 0 and out["spread_us_per_step"] >= 0
    assert out["built_per_view"] == 1 and out["recorder_thread_cpu_us_per_step"] > 0
    t = fmt.Trace.open(tmp_path / "bench-1")
    assert len(t.steps) == 6 and fmt.validate(t.dir) == []
    assert gui.main(["bench", "--entities", "5", "--steps", "3", "--rounds", "1"]) == 0
    assert json.loads(capsys.readouterr().out)["steps"] == 3


def test_the_recorder_subscribes_to_the_common_backends_observer_surface(tmp_path):
    from live.backend import OBSERVER_EVENTS, Observers

    obs = gui.GuiTraceObserver(writer(tmp_path), NAMES, radius=24.0, threaded=False)
    assert all(hasattr(obs, e) for e in ("on_step_start", "on_step_end", "on_observe"))
    assert {"on_step_start", "on_step_end", "on_observe"} <= set(OBSERVER_EVENTS)
    hub = Observers()
    unsubscribe = hub.subscribe(obs)
    engine = Engine(World(), log=lambda m: None, observer=hub)
    for step in steps():
        engine.run_step(step)
    unsubscribe()
    obs.close()
    t = fmt.Trace.open(tmp_path / "trace")
    assert len(t.steps) == len(steps()) and fmt.validate(t.dir) == []
    assert all(s["snap_before"] is not None and s["snap_after"] is not None for s in t.steps)
