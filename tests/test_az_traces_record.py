"""The recorder against fake readers, and the hook against the real Engine with a fake backend."""

from __future__ import annotations

import time
from dataclasses import dataclass, field

import pytest

from az.traces import format as fmt
from az.traces import hook, record
from live.mission import Step, WorldView, has_item


@dataclass
class Ent:
    name: str
    x: float
    y: float
    cls: str = "Furnace"
    direction: int | None = 0
    recipe: str | None = None
    contents: dict | None = None
    fuel: dict | None = None


class Fake:
    """Readers over a tick the test sets (``t``)."""

    def __init__(self):
        self.t = 0
        self.pos = (1.0, 2.0)
        self.inv = {"wood": 3}
        self.ents = [
            Ent("stone-furnace", 5.0, 5.0, contents={"iron-ore": 4}, fuel={"coal": 2}),
            Ent("tree-01", 6.0, 6.0, cls="Tree"),
            Ent("iron-ore", 7.0, 7.0, cls="ResourceEntity"),
            Ent("iron-ore", 40.0, 40.0, cls="ResourceEntity"),
            Ent("character", 1.0, 2.0, cls="Character"),
        ]
        self.echo_list: list = []
        self.research: dict | None = {"researched": ["b", "a"], "current": "x", "queue": ["y"]}
        self.dev = 0
        self.fail_pos = False

    def tick(self):
        return self.t

    def position(self):
        if self.fail_pos:
            raise OSError("torn read")
        return self.pos

    def readers(self) -> record.Readers:
        return record.Readers(
            tick=self.tick,
            position=self.position,
            inventory=lambda: dict(self.inv),
            cursor=lambda: ("wood", 1),
            entities=lambda x, y, r: self.ents,
            research=lambda: self.research,
            research_age_s=lambda: 12.5,
            is_built=lambda n: n in {"stone-furnace", "boiler"},
            echo=lambda: self.echo_list,
            deviations=lambda: self.dev,
            wall=lambda: 1234.5678,
        )


def header():
    return {
        "trace_id": "t",
        "seed": 1,
        "map_gen": {},
        "game": {},
        "pristine": True,
        "speed": 1.0,
        "plan": {"id": "p", "kind": "compiler", "n_steps": 2},
        "code": {},
        "host": {},
        "recorder": {},
    }


def test_build_snapshot_splits_built_natural_and_resources():
    f = Fake()
    snap = record.build_snapshot(f.readers(), record.RecorderConfig(), after_step=3)
    assert snap["after_step"] == 3
    assert snap["pos"] == [1.0, 2.0]
    assert [e["name"] for e in snap["entities"]] == ["stone-furnace"]
    assert snap["entities"][0]["contents"] == {"iron-ore": 4}
    assert snap["natural"] == {"tree-01": 1}
    assert snap["resources"] == {"iron-ore": 2}
    assert snap["resource_tiles"] == [["iron-ore", 7.0, 7.0]]  # the far one is outside 20 tiles
    assert snap["cursor"] == ["wood", 1]
    assert snap["research"]["researched"] == ["a", "b"]
    assert snap["research"]["age_s"] == 12.5
    assert snap["wall"] == 1234.568


def test_build_snapshot_without_character_or_research():
    f = Fake()
    f.research = None
    f.pos = None
    assert record.build_snapshot(f.readers(), record.RecorderConfig(), 0) is None
    f.pos = (0.0, 0.0)
    assert record.build_snapshot(f.readers(), record.RecorderConfig(), 0)["research"] is None


def test_slim_delta_keeps_built_rows_and_counts_natural():
    def built(name: str) -> bool:
        return name == "boiler"

    delta = {
        "inventory": {"wood": 4},
        "entities": {
            "added": [{"name": "boiler", "x": 1}, {"name": "tree-01"}, {"name": "tree-01"}],
            "removed": [{"name": "rock"}],
        },
    }
    out = record.slim_delta(delta, built)
    assert out["inventory"] == {"wood": 4}
    assert out["entities"]["added"] == [{"name": "boiler", "x": 1}]
    assert out["entities"]["added_natural"] == {"tree-01": 2}
    assert out["entities"]["removed_natural"] == {"rock": 1}
    assert record.slim_delta(None, built) == {}
    assert record.slim_delta({}, built) == {}


def test_recorder_writes_steps_and_snapshots(tmp_path):
    f = Fake()
    rec = record.Recorder(fmt.TraceWriter(tmp_path / "t", header()), f.readers())
    s1, s2 = Step("a", "walk", {"x": 1}, milestone="M1"), Step("b", "mine", {"x": 2})

    @dataclass
    class R:
        status: str = "verified"
        attempts: int = 1
        tick0: int | None = 60
        tick1: int | None = 120
        detail: str = ""
        delta: dict = field(default_factory=lambda: {"inventory": {"wood": 1}})

    rec.step_begin(s1)
    rec.step_end(s1, R())
    rec.step_begin(s2)
    f.dev = 1
    rec.step_end(s2, R(attempts=2, tick0=None, tick1=None))
    rec.event("note", {"a": 1})
    rec.close({"outcome": "complete"})
    t = fmt.Trace.open(tmp_path / "t")
    assert [s["step"] for s in t.steps] == ["a", "b"]
    first, second = t.steps
    assert first["snap_before"] == 0
    assert first["snap_after"] == 1
    assert second["snap_before"] == 1  # reuses the previous closing snapshot
    assert first["outcome"] == "accepted"
    assert second["outcome"] == "deviation"
    assert second["deviations"] == 1
    assert first["milestone"] == "M1"
    assert second["tick0"] is not None  # filled from the readers when the engine had none
    assert {e["type"] for e in t.events} == {"step-in-milestone", "note"}
    assert t.final["steps_recorded"] == 2
    assert t.final["snapshots_recorded"] == 3
    assert t.final["recorder_error_count"] == 0
    assert fmt.validate(tmp_path / "t") == []


def test_snapshot_failure_is_recorded_not_raised(tmp_path):
    f = Fake()
    f.fail_pos = True
    rec = record.Recorder(fmt.TraceWriter(tmp_path / "t", header()), f.readers())
    s = Step("a", "walk")
    rec.step_begin(s)
    idx = rec.step_end(
        s,
        type(
            "R",
            (),
            {"status": "failed", "attempts": 1, "tick0": 1, "tick1": 2, "detail": "", "delta": {}},
        )(),
    )
    assert idx == 0
    assert rec.errors
    assert "torn read" in rec.errors[0]
    rec.close()
    t = fmt.Trace.open(tmp_path / "t")
    assert t.steps[0]["snap_after"] is None
    assert t.steps[0]["outcome"] == "failed"
    assert t.final["recorder_error_count"] >= 1


def test_sampler_pass_samples_positions_and_drains_echo(tmp_path):
    f = Fake()
    rec = record.Recorder(
        fmt.TraceWriter(tmp_path / "t", header()),
        f.readers(),
        record.RecorderConfig(pos_every_ticks=100),
    )
    f.echo_list.extend([(10, 1, "StartWalking", (0.5, b"\x01")), (11, 1, "Craft", {"n": 1})])
    f.t = 60
    last = rec.sample(None)  # the first position
    assert last == 60
    f.t = 120
    assert rec.sample(last) == 60  # only 60 ticks since: no new sample
    f.t = 180
    assert rec.sample(last) == 180  # 120 >= 100
    f.echo_list.append((12, 1, "Mine", "x"))
    rec.sample(180)
    new_list = [(20, 2, "Other", None)]
    f.echo_list = new_list  # a rejoin: the client's list is a different object
    rec.sample(180)
    rec.close()
    t = fmt.Trace.open(tmp_path / "t")
    assert [e[2] for e in t.echo] == ["StartWalking", "Craft", "Mine", "Other"]
    assert t.echo[0][3] == [0.5, "01"]
    assert t.ticks["pos_tick"].tolist() == [60, 180]
    assert any(e["type"] == "echo-source-changed" for e in t.events)


def test_sample_swallows_reader_errors(tmp_path):
    f = Fake()
    f.fail_pos = True
    rec = record.Recorder(fmt.TraceWriter(tmp_path / "t", header()), f.readers())
    assert rec.sample(None) is None
    assert "torn read" in rec.errors[0]
    for _ in range(300):
        rec.sample(None)
    assert len(rec.errors) <= 200
    rec.close()


def test_sampler_thread_runs_and_stops(tmp_path):
    f = Fake()
    ticks = iter(range(0, 10**6, 10))
    readers = f.readers()
    readers.tick = lambda: next(ticks)
    rec = record.Recorder(
        fmt.TraceWriter(tmp_path / "t", header()),
        readers,
        record.RecorderConfig(sampler_wall_s=0.001, flush_every_s=0.0, pos_every_ticks=1),
    )
    s = record.Sampler(rec)
    s.start()
    for _ in range(500):
        if len(rec.writer._pos) >= 3:
            break
        time.sleep(0.01)
    s.stop()
    rec.close()
    t = fmt.Trace.open(tmp_path / "t")
    assert len(t.ticks["pos_tick"]) >= 3
    record.Sampler(rec).stop()  # stopping a sampler that never started is harmless


def test_host_load_shape():
    h = record.host_load(3)
    assert h["concurrent_factorio"] == 3
    assert h["cpu_count"]
    assert "loadavg" in h


def test_host_load_without_proc_files_leaves_load_and_memory_unset(monkeypatch):
    """No loadavg or /proc/meminfo (a sandbox, another OS): the shape stays, values go empty."""

    def no_loadavg():
        raise OSError("getloadavg unavailable")

    def no_proc_file(self, *args, **kwargs):
        raise OSError(f"{self} unreadable")

    monkeypatch.setattr(record.os, "getloadavg", no_loadavg)
    monkeypatch.setattr(record.Path, "read_text", no_proc_file)
    h = record.host_load(1)
    assert h["loadavg"] == []
    assert h["mem_available_gb"] is None
    assert h["concurrent_factorio"] == 1


def test_readers_without_an_entity_reader_see_nothing_around():
    readers = record.Readers(tick=lambda: 0, position=lambda: None, inventory=dict)
    assert readers.entities(1.0, 2.0, 48.0) == []


def test_plain_converts_everything():
    assert record._plain((1, b"\xff", {"a": {1, 2}}, None, 2.5)) == [
        1,
        "ff",
        {"a": "{1, 2}"},
        None,
        2.5,
    ]


# -- the hook, with the real Engine and a fake backend ----------------------------------------


def walk(name: str, **params) -> Step:
    """A step the engine verifies on a fake world: it expects at least 0 wood."""
    return Step(name, "walk", params, expect=[has_item("wood", 0)])


class FakeBackend:
    def __init__(self):
        self.t = 0
        self.state = None
        self.session = None
        self.research = None

    def observe(self) -> WorldView:
        self.t += 30
        return WorldView(tick=self.t)

    def do_walk(self, step):
        return "walked"


class FakeSession:
    """Stands in for NetSession: takes crc_sink like the lan-m5-stall one."""

    def __init__(self, server=None, username="x", log=print, crc_sink=None):
        self.crc_sink = crc_sink


def test_taps_wrap_engine_and_restore(tmp_path, monkeypatch):
    from live import engine as engine_mod
    from live import netsession as session_mod

    monkeypatch.setattr(session_mod, "NetSession", FakeSession)
    original_engine = engine_mod.Engine
    f = Fake()
    made = []

    def make_recorder(backend):
        assert isinstance(backend, FakeBackend)
        rec = record.Recorder(fmt.TraceWriter(tmp_path / "t", header()), f.readers())
        made.append(rec)
        return rec

    tap = hook.Tap(make_recorder)
    with hook.taps(tap):
        assert engine_mod.Engine is not original_engine
        sess = session_mod.NetSession(("h", 1), "u")  # pre-recorder CRCs are buffered
        sess.crc_sink(5, 99)
        engine = engine_mod.Engine(FakeBackend())
        res = engine.run_step(walk("w1", x=1))
        sess.crc_sink(6, 100)
        assert res.status == "verified"
        assert tap.session is sess
    assert engine_mod.Engine is original_engine
    tap.finish({"outcome": "complete"})
    t = fmt.Trace.open(tmp_path / "t")
    assert [s["step"] for s in t.steps] == ["w1"]
    assert t.ticks["crc_tick"].tolist() == [5, 6]
    assert t.final["outcome"] == "complete"


def test_taps_chain_an_existing_crc_sink(monkeypatch):
    from live import netsession as session_mod

    monkeypatch.setattr(session_mod, "NetSession", FakeSession)
    seen = []
    tap = hook.Tap(lambda b: None)
    with hook.taps(tap):
        sess = session_mod.NetSession(crc_sink=lambda t, v: seen.append((t, v)))
        sess.crc_sink(1, 2)
    assert seen == [(1, 2)]
    assert tap._early == [(1, 2)]


def test_taps_leave_a_session_without_crc_sink_alone(monkeypatch):
    from live import netsession as session_mod

    class Old:
        def __init__(self, server=None, username="x", log=print):
            pass

    monkeypatch.setattr(session_mod, "NetSession", Old)
    assert not hook.session_supports_crc(Old)
    tap = hook.Tap(lambda b: None)
    with hook.taps(tap):
        sess = session_mod.NetSession()
        assert not hasattr(sess, "crc_sink")


def test_a_recorder_that_cannot_start_never_stops_the_run(monkeypatch):
    from live import engine as engine_mod

    def boom(backend):
        raise RuntimeError("no disk")

    msgs = []
    tap = hook.Tap(boom, log=msgs.append)
    with hook.taps(tap):
        res = engine_mod.Engine(FakeBackend()).run_step(walk("w"))
        engine_mod.Engine(FakeBackend()).run_step(walk("w2"))  # not retried
    assert res.status == "verified"
    assert tap.failed == "RuntimeError: no disk"
    assert len(msgs) == 1
    tap.finish(None)


def test_recorder_exceptions_in_step_hooks_are_recorded(tmp_path, monkeypatch):
    from live import engine as engine_mod

    f = Fake()
    rec = record.Recorder(fmt.TraceWriter(tmp_path / "t", header()), f.readers())

    def bad(step, result):
        raise ValueError("boom")

    monkeypatch.setattr(rec, "step_end", bad)
    tap = hook.Tap(lambda b: rec)
    with hook.taps(tap):
        res = engine_mod.Engine(FakeBackend()).run_step(walk("w"))
    assert res.status == "verified"
    assert "boom" in rec.errors[0]
    tap.finish(None)


def test_readers_for_a_backend(monkeypatch):
    class State:
        def character_position(self):
            return (1.0, 1.0)

        def read_inventory(self):
            return {"a": 1}

        def cursor_stack(self):
            return None

        def entities_near(self, x, y, r, contents=False):
            assert contents
            return []

    class Client:
        class stats:
            echoed_actions = [(1, 1, "x", None)]

    class Session:
        tick = 77
        client = Client()

    class Research:
        progress = {"researched": []}
        progress_time = 0.0

    class Backend:
        state = State()
        session = Session()
        research = Research()
        power_topups = 2

    r = hook.readers_for(Backend())
    assert r.tick() == 77
    assert r.inventory() == {"a": 1}
    assert r.deviations() == 2
    assert r.echo() == [(1, 1, "x", None)]
    assert r.research() == {"researched": []}
    assert r.research_age_s() is None
    assert r.is_built("stone-furnace")
    assert not r.is_built("tree-01")
    Backend.research = None
    Session.client = None
    r = hook.readers_for(Backend())
    assert r.research() is None
    assert r.echo() == []
    assert r.research_age_s() is None


@pytest.mark.parametrize("kind", ["compiler", "scripted", "perturbed"])
def test_plan_kinds_are_known(kind):
    assert kind in fmt.PLAN_KINDS


def test_tap_observer_without_backend_records_nothing_and_never_raises():
    tap = hook.Tap(lambda b: pytest.fail("no backend, no recorder"))
    obs = hook.TapObserver(tap)
    assert tap.crc_supported
    obs.on_session_event("server_started", {"pid": 1})  # ignored
    obs.on_step_start(walk("w1", x=1))
    obs.on_step_end(walk("w1", x=1), None)
    obs.on_tick(3, 4)
    assert tap.recorder is None
    assert tap._early == [(3, 4)]
