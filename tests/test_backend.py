"""live/backend.py and live/backend_real.py without a game.

The adapters are given stand-ins of the objects they wrap (a scripted console, rigs made of
plain attributes), so what is checked is the mapping: which attribute of which owner each
read, clock, checkpoint and audit comes from. That a real game answers the same way is
tests/test_backend_conformance.py under ``-m game``.
"""

from __future__ import annotations

import json
import os
import time
from pathlib import Path
from types import SimpleNamespace

import pytest

from live import backend as gb
from live import backend_real
from live import headless_backend as hb
from live import mission as m
from live.engine import VERIFIED, Engine
from live.mission import WorldView
from live.simworld import SimWorld
from live.state import EntityView
from tests.test_headless_backend import RAW_WORLD, Console

# -- observers --------------------------------------------------------------------------------


class Listener:
    def __init__(self):
        self.seen: list[tuple] = []

    def on_tick(self, tick, crc):
        self.seen.append(("tick", tick, crc))

    def on_session_event(self, event, payload):
        self.seen.append((event, payload))


def test_observers_fan_out_and_unsubscribe_is_idempotent():
    hub = gb.Observers()
    a, b = Listener(), Listener()
    drop_a = hub.subscribe(a)
    hub.subscribe(b)
    assert len(hub) == 2
    hub.on_tick(7, 99)
    hub.on_step_start(object())  # neither listener implements it: skipped, not an error
    drop_a()
    drop_a()
    hub.on_session_event("ready", {"n": 1})
    assert a.seen == [("tick", 7, 99)]
    assert b.seen == [("tick", 7, 99), ("ready", {"n": 1})]


def test_an_emit_reaches_those_subscribed_when_it_started():
    hub = gb.Observers()
    late = Listener()
    calls: list[str] = []

    class Leaver:
        def on_tick(self, tick, crc):
            calls.append("leaver")
            drop_self()  # leaving mid-emit does not skip the next subscriber
            hub.subscribe(late)  # joining mid-emit is seen from the next emit on

    drop_self = hub.subscribe(Leaver())
    after = Listener()
    hub.subscribe(after)
    hub.on_tick(1, 2)
    assert calls == ["leaver"]
    assert after.seen == [("tick", 1, 2)]
    assert late.seen == []
    assert len(hub) == 2
    hub.on_tick(3, 4)
    assert calls == ["leaver"]
    assert after.seen == [("tick", 1, 2), ("tick", 3, 4)]
    assert late.seen == [("tick", 3, 4)]


def test_what_an_observer_raises_is_logged_and_never_reaches_the_run():
    lines: list[str] = []

    class Broken:
        def on_observe(self, view):
            raise RuntimeError("boom")

    after = Listener()
    after.on_observe = lambda view: after.seen.append(view)
    for hub in (gb.Observers(lines.append), gb.Observers()):
        hub.subscribe(Broken())
        hub.subscribe(after)
        hub.on_observe("view")
    assert after.seen == ["view", "view"]
    assert lines == ["[observer] on_observe raised RuntimeError: boom"]


def test_the_hub_only_emits_the_observer_events():
    hub = gb.Observers()
    hub.subscribe(Listener())
    with pytest.raises(ValueError, match="not an observer event"):
        hub.emit("on_nothing", 1)
    for event in gb.OBSERVER_EVENTS:
        assert callable(getattr(hub, event))  # the hub is itself a full observer


# -- the base adapter -------------------------------------------------------------------------


def test_a_bare_adapter_names_what_a_subclass_must_provide():
    bare = gb.BackendAdapter(gb.BackendInfo("sim", False, None, "model", "stepped"))
    for call in (lambda: bare.raw, bare.tick, lambda: bare.advance(1.0)):
        with pytest.raises(NotImplementedError):
            call()
    assert bare.start_tick == 0
    assert bare.research_progress() == {}
    assert bare.audit() == {"pristine": None, "error": None}
    with pytest.raises(AttributeError, match="no attribute 'console'"):
        _ = bare.console  # only the engine seam passes through
    bare.close()  # nothing to release
    assert bare.closed


def test_research_the_backend_cannot_observe_is_none_not_empty():
    class Blind(gb.BackendAdapter):
        raw = SimpleNamespace(observe=lambda: WorldView(x=1.0, y=2.0, inventory={"wood": 1}))

    blind = Blind(gb.BackendInfo("gui", True, True, "process-memory", "realtime"))
    assert blind.research() is None  # "cannot say", which is not "nothing researched"
    assert blind.position() == (1.0, 2.0)
    assert blind.inventory() == {"wood": 1}
    assert blind.supports("wait")
    assert not blind.supports("walk")


# -- the offline model ------------------------------------------------------------------------


def test_open_backend_refuses_an_unknown_kind_and_dispatches_the_rest(tmp_path):
    cfg = gb.BackendConfig(workdir=tmp_path)
    with pytest.raises(ValueError, match="unknown backend 'rcon'"):
        gb.open_backend("rcon", cfg)
    assert gb.open_backend("gui", cfg, openers={"gui": lambda c: ("gui", c)}) == ("gui", cfg)
    # the real openers are found without importing a game
    assert set(backend_real.OPENERS) == {"headless", "gui", "lan"}
    assert gb._real_openers() is backend_real.OPENERS


def test_the_sim_backend_opens_with_a_start_kit_and_simworld_arguments(tmp_path):
    cfg = gb.BackendConfig(
        workdir=tmp_path, start_kit={"wood": 3}, extra={"start": (2.0, 5.0)}, log=lambda m: None
    )
    with gb.open_backend("sim", cfg) as game:
        assert isinstance(game, gb.GameBackend)
        assert game.info.kind == "sim"
        assert game.inventory() == {"wood": 3}
        assert game.position() == (2.0, 5.0)
        assert game.research() == (frozenset(), None)
        assert game.exact_research("automation") is False
        game.world.researched.add("automation")
        assert game.exact_research("automation") is True
        assert game.save("anything") is None
        assert not game.closed
    assert game.closed


def test_close_tells_the_subscribers_once(fake_backend):
    listener = Listener()
    fake_backend.subscribe(listener)
    fake_backend.close()
    fake_backend.close()
    assert listener.seen == [("close", {"kind": "sim"})]


def test_the_engine_runs_on_game_time_and_takes_a_callers_engine_class(fake_backend):
    class Counting(Engine):
        steps = 0

        def run_step(self, step):
            Counting.steps += 1
            return super().run_step(step)

    engine = fake_backend.engine(factory=Counting, log=lambda *_: None)
    assert isinstance(engine, Counting)
    assert engine.backend is fake_backend.raw
    t0 = engine.clock()
    engine.sleep(2.0)
    assert engine.clock() - t0 == pytest.approx(2.0)  # the model's clock, not the wall's
    wait = m.Step(id="w", kind="wait", expect=[m.near(0.0, 0.0, tol=5.0)], timeout=1.0)
    assert engine.run_step(wait).status == VERIFIED
    assert Counting.steps == 1


def test_world_stream_samples_the_backend_on_the_tick_scheduler(fake_backend):
    pytest.importorskip("reactivex")
    from live.tickstream import TickScheduler

    sched = TickScheduler(fake_backend.tick)
    got: list = []
    gb.world_stream(fake_backend, sched).subscribe(got.append)
    fake_backend.advance(1.0)
    sched.advance()
    assert [tick for tick, _view in got] == [60]
    assert got[0][1].inventory == fake_backend.inventory()


# -- the headless adapter ---------------------------------------------------------------------


class SavingConsole(Console):
    def __init__(self, run_dir: Path):
        super().__init__()
        self.run_dir = run_dir

    def save_game(self, name: str) -> Path:
        path = self.run_dir / f"{name}.zip"
        path.write_bytes(b"PK")
        return path


@pytest.fixture
def headless(tmp_path):
    con = SavingConsole(tmp_path)
    con.tick = 600
    con.when("R.tick = game.tick", RAW_WORLD)
    raw = hb.HeadlessBackend(con, log=lambda *_: None)
    return gb.HeadlessGame(raw, log=lambda *_: None)


def test_the_headless_adapter_reads_the_console(headless):
    con = headless.backend.console
    assert isinstance(headless, gb.GameBackend)
    assert headless.info.pristine is False
    assert headless.info.clock == "stepped"
    assert headless.tick() == 600
    assert headless.start_tick == 600
    headless.advance(1.5)
    assert con.ticks == [90]
    assert headless.game_seconds() == pytest.approx(1.5)
    assert headless.position() == (1.5, -2.0)
    assert headless.inventory() == {"iron-plate": 8}
    assert [e.name for e in headless.entities_near(1.5, 1.5, 1.0)] == ["wooden-chest"]
    assert headless.research() == (frozenset({"automation"}), "logistics")
    assert headless.research_progress() == {
        "ticks": 600,
        "current": "logistics",
        "queue": ["logistics", "stone-wall"],
    }


def test_the_headless_adapter_asks_the_force_about_one_technology(headless):
    con = headless.backend.console
    con.when("technologies[", lambda lua: {"done": '"automation"' in lua})
    assert headless.exact_research("automation") is True
    assert headless.exact_research("logistics") is False
    assert 'technologies["logistics"]' in con.last("technologies[")


def test_the_headless_engine_waits_in_game_time(headless):
    engine = headless.engine()
    t0 = engine.clock()
    engine.sleep(2.0)
    assert engine.clock() - t0 == pytest.approx(2.0)
    assert engine.backend is headless.backend
    assert engine.observer is headless.observers


def test_a_headless_checkpoint_is_the_save_and_the_state_beside_it(headless, tmp_path):
    saved = headless.save("ck-1")
    assert saved == tmp_path / "ck-1.zip"
    assert saved.exists()
    state = json.loads((tmp_path / "ck-1.state.json").read_text())
    assert state["tick"] == 600
    assert state["start_tick"] == 600
    with pytest.raises(ValueError, match="bad checkpoint name"):
        headless.save("a/b")
    audit = headless.audit()
    assert audit["pristine"] is False
    assert "console" in audit["error"]
    headless.close()
    assert headless.backend.console.stopped


# -- the LAN adapter --------------------------------------------------------------------------


def lan_rig(tmp_path, **over):
    ent = EntityView(0, "x", "stone-furnace", 3.0, 4.0, contents={"coal": 2}, fuel={"coal": 2})
    research = SimpleNamespace(progress={"ticks": 120, "queue": ["automation"]})
    rig = SimpleNamespace(
        cfg=SimpleNamespace(speed=None, workdir=tmp_path),
        pristine=True,
        say=lambda msg: None,
        timings={"total_s": 1.5},
        tick0=100,
        rcon=None,
        session=SimpleNamespace(tick=160),
        state=SimpleNamespace(
            character_position=lambda: (1.0, 2.0),
            read_inventory=lambda: {"wood": 1},
            entities_near=lambda x, y, r, contents=False: [ent] if contents else [],
        ),
        research=lambda: (frozenset({"automation"}), None),
        backend=SimWorld(log=lambda *_: None),
        audit=lambda: {"pristine": True, "error": None},
        closed=0,
    )
    rig.research = type(
        "R",
        (),
        {"__call__": lambda self: (frozenset(), "automation"), "progress": research.progress},
    )()
    rig.close = lambda: setattr(rig, "closed", rig.closed + 1)
    for key, value in over.items():
        setattr(rig, key, value)
    return rig


def test_the_lan_adapter_reads_the_rig(tmp_path):
    rig = lan_rig(tmp_path)
    game = gb.LanGame(rig)
    assert isinstance(game, gb.GameBackend)
    assert game.info == gb.BackendInfo("lan", True, True, "server-memory", "realtime", None)
    assert game.timings == {"total_s": 1.5}
    assert game.exact_research is None
    assert (game.tick(), game.start_tick, game.game_seconds()) == (160, 100, 1.0)
    assert game.position() == (1.0, 2.0)
    assert game.inventory() == {"wood": 1}
    assert [e.name for e in game.entities_near(3.0, 4.0, 1.5)] == ["stone-furnace"]
    assert game.research() == (frozenset(), "automation")
    assert game.research_progress() == {"ticks": 120, "queue": ["automation"]}
    assert game.raw is rig.backend
    assert game.supports("walk")
    assert game.do_walk.__self__ is rig.backend
    assert game.audit() == {"pristine": True, "error": None}
    engine = game.engine()
    assert engine.backend is rig.backend
    assert engine.clock is time.monotonic
    game.close()
    game.close()
    assert rig.closed == 1


def test_the_lan_adapter_covers_what_a_rig_may_lack(tmp_path):
    slept: list[float] = []
    rig = lan_rig(
        tmp_path,
        pristine=False,
        cfg=SimpleNamespace(speed=8.0, workdir=tmp_path),
        rcon=SimpleNamespace(researched=lambda tech: tech == "automation"),
        sleep=slept.append,
    )
    rig.session.tick = None  # before the first tick closure
    rig.state.character_position = lambda: None  # the character is not found yet
    game = gb.LanGame(rig)
    assert game.info.pristine is False
    assert game.info.speed == 8.0
    assert game.exact_research("automation") is True
    assert game.tick() == 0
    assert game.position() == (0.0, 0.0)
    game.advance(0.25)
    assert slept == [0.25]
    assert game.save("ck") is None  # no server to copy an autosave from
    with pytest.raises(ValueError):
        game.save("no/slash")


def test_a_lan_checkpoint_is_the_servers_newest_autosave(tmp_path):
    saves = tmp_path / "server" / "saves"
    saves.mkdir(parents=True)
    rig = lan_rig(tmp_path, server=SimpleNamespace(dir=tmp_path / "server"))
    game = gb.LanGame(rig)
    assert game.save("early") is None  # the server has not saved yet
    for i, name in enumerate(("_autosave1.zip", "_autosave2.zip")):
        (saves / name).write_bytes(name.encode())
        os.utime(saves / name, (1000 + i, 1000 + i))
    saved = game.save("ck-2")
    assert saved == tmp_path / "checkpoints" / "ck-2.zip"
    assert saved.read_bytes() == b"_autosave2.zip"


# -- the GUI adapter --------------------------------------------------------------------------


def gui_rig(tmp_path, fast=None, research=None):
    clock = SimpleNamespace(now=0.0)
    clock.game = lambda: clock.now
    clock.sleep_game = lambda s: setattr(clock, "now", clock.now + s)
    ent = EntityView(0, "x", "boiler", 1.0, 1.0, contents={}, fuel={})
    rig = SimpleNamespace(
        workdir=tmp_path,
        fast=fast,
        log=lambda msg: None,
        boot_timings={"total": 70.0},
        tick=SimpleNamespace(read=lambda: 5000 + round(clock.now * 60)),
        pose=SimpleNamespace(read=lambda: (3, -4)),
        state=SimpleNamespace(
            read_inventory=lambda: {"stone-furnace": 1},
            entities_near=lambda x, y, r, contents=False: [ent],
        ),
        research=research,
        clock=clock,
        backend=SimWorld(log=lambda *_: None),
        closed=0,
    )
    rig.close = lambda: setattr(rig, "closed", rig.closed + 1)
    return rig


def test_the_gui_adapter_reads_the_rig_and_follows_a_restart(tmp_path):
    rig = gui_rig(tmp_path)
    game = gb.GuiGame(rig)
    assert isinstance(game, gb.GameBackend)
    assert game.info == gb.BackendInfo("gui", True, True, "process-memory", "realtime", None)
    assert game.timings == {"total": 70.0}
    assert game.exact_research is None
    assert game.start_tick == 5000
    game.advance(2.0)
    assert game.tick() == 5120
    assert game.game_seconds() == 2.0
    assert game.position() == (3.0, -4.0)
    assert game.inventory() == {"stone-furnace": 1}
    assert [e.name for e in game.entities_near(1.0, 1.0, 2.0)] == ["boiler"]
    assert game.research() is None
    assert game.research_progress() == {}  # no reader: cannot say
    engine = game.engine()
    assert engine.clock is rig.clock.game
    assert engine.sleep is rig.clock.sleep_game
    first = rig.backend
    rig.backend = SimWorld(log=lambda *_: None)  # a restart from an autosave builds a new one
    assert game.raw is rig.backend
    assert game.raw is not first
    game.close()
    assert rig.closed == 1


def test_the_gui_adapter_reads_research_from_the_rigs_reader(tmp_path):
    reader = type(
        "Reader",
        (),
        {"__call__": lambda self: (frozenset({"automation"}), None), "progress": {"ticks": 9}},
    )()
    game = gb.GuiGame(gui_rig(tmp_path, research=reader))
    assert game.research() == (frozenset({"automation"}), None)
    assert game.research_progress() == {"ticks": 9}


def test_the_gui_audit_and_checkpoint_come_from_the_games_own_directory(tmp_path):
    game_dir = tmp_path / "game"
    (game_dir / "saves").mkdir(parents=True)
    game = gb.GuiGame(gui_rig(tmp_path))
    assert game.save("none-yet") is None
    (game_dir / "saves" / "manual.zip").write_bytes(b"not an autosave")
    (game_dir / "saves" / "_autosave1.zip").write_bytes(b"auto")
    assert game.save("ck").read_bytes() == b"auto"
    assert game.audit() == {"pristine": True, "error": None}
    (game_dir / "game.log").write_text("1.0 [COMMAND] player (command): game.speed=8\n")
    audit = game.audit()
    assert audit["pristine"] is False
    assert "console command detected" in audit["error"]


def test_a_fast_gui_game_is_never_pristine(tmp_path):
    (tmp_path / "game").mkdir()
    game = gb.GuiGame(gui_rig(tmp_path, fast=SimpleNamespace(speed=8)))
    assert game.info.pristine is False
    assert game.info.speed == 8.0
    assert game.audit() == {"pristine": False, "error": None}


def test_copy_newest_save_refuses_a_name_that_is_not_a_file_name(tmp_path):
    for bad in ("", "../x", "a b", "a.zip"):
        with pytest.raises(ValueError):
            gb.copy_newest_save(tmp_path, tmp_path / "out", bad)
    assert gb.copy_newest_save(tmp_path, tmp_path / "out", "ok-name_1") is None


# -- the real openers, with the game replaced ---------------------------------------------------


def test_open_headless_boots_a_fresh_game_and_sets_the_hands(tmp_path, monkeypatch):
    con = Console()
    con.when("inv.clear()", {"ok": True})
    seen = {}

    def fake_open(root=None, seed=None, log=print):
        seen.update(root=root, seed=seed)
        return hb.HeadlessBackend(con, log=log)

    monkeypatch.setattr(hb.HeadlessBackend, "open", staticmethod(fake_open))
    cfg = gb.BackendConfig(
        workdir=tmp_path, root=tmp_path / "root", seed=7, start_kit={"wood": 1}, log=lambda m: None
    )
    game = gb.open_backend("headless", cfg)
    assert isinstance(game, gb.HeadlessGame)
    assert game.timings["total_s"] >= 0.0
    assert seen == {"root": tmp_path / "root", "seed": 7}
    assert '{["wood"] = 1}' in con.last("inv.clear()")


def test_open_headless_resumes_a_checkpoint_without_touching_the_hands(tmp_path, monkeypatch):
    from live import headless_server as hs

    con = Console()
    seen = {}

    def fake_boot(run_dir, save, root, log=print, state=None):
        seen.update(run_dir=run_dir, save=save, root=root, state=state)
        return hb.HeadlessBackend(con, log=log)

    monkeypatch.setattr(hb.HeadlessBackend, "boot", staticmethod(fake_boot))
    monkeypatch.setattr(hs, "default_root", lambda: tmp_path / "default")
    monkeypatch.setattr(hs, "new_run_dir", lambda root: root / "runs" / "r1")
    cfg = gb.BackendConfig(
        workdir=tmp_path, save=tmp_path / "ck.zip", state={"tick": 9}, start_kit={"wood": 1}
    )
    backend_real.open_headless(cfg)
    assert seen == {
        "run_dir": tmp_path / "default" / "runs" / "r1",
        "save": tmp_path / "ck.zip",
        "root": tmp_path / "default",
        "state": {"tick": 9},
    }
    assert con.queries == []  # a resumed game keeps the hands it was saved with


def test_open_headless_stops_the_server_when_the_setup_fails(tmp_path, monkeypatch):
    con = Console()  # no rule for the start-kit query: it raises

    def fake_open(**kw):
        return hb.HeadlessBackend(con, log=lambda *_: None)

    monkeypatch.setattr(hb.HeadlessBackend, "open", staticmethod(fake_open))
    cfg = gb.BackendConfig(workdir=tmp_path, root=tmp_path, start_kit={"wood": 1})
    with pytest.raises(AssertionError, match="no rule for query"):
        backend_real.open_headless(cfg)
    assert con.stopped


class FakeLiveRig:
    made: list = []
    fail = False

    def __init__(self, workdir, display=None, research=True, log=print, fast=None):
        self.workdir, self.display, self.want_research, self.fast = workdir, display, research, fast
        self.log = log
        self.booted = None
        self.closed = False
        self.boot_timings = {}
        self.tick = SimpleNamespace(read=lambda: 42)
        FakeLiveRig.made.append(self)

    def boot(self, save):
        if FakeLiveRig.fail:
            raise RuntimeError("the game did not load")
        self.booted = save

    def close(self):
        self.closed = True


@pytest.fixture
def live_rig(monkeypatch, tmp_path):
    from live import lab, rig

    def fake_create_save(rundir):
        save = rundir / "saves" / "bench.zip"
        save.parent.mkdir(parents=True, exist_ok=True)
        save.write_bytes(b"fresh map")
        return save

    FakeLiveRig.made, FakeLiveRig.fail = [], False
    monkeypatch.setattr(rig, "LiveRig", FakeLiveRig)
    monkeypatch.setattr(lab, "create_save", fake_create_save)
    return FakeLiveRig


def test_open_gui_boots_the_rig_on_a_copy_of_a_fresh_map(tmp_path, live_rig):
    work = tmp_path / "w"
    game = backend_real.open_gui(gb.BackendConfig(workdir=work, display=":123", research=False))
    rig = live_rig.made[0]
    assert isinstance(game, gb.GuiGame)
    assert game.rig is rig
    assert game.start_tick == 42
    assert rig.booted == work / "game-save.zip"
    assert rig.booted.read_bytes() == b"fresh map"
    assert (rig.display, rig.want_research, rig.fast) == (":123", False, None)
    assert game.info.pristine is True


def test_open_gui_takes_a_save_and_a_speed(tmp_path, live_rig):
    save = tmp_path / "ck.zip"
    save.write_bytes(b"checkpoint")
    cfg = gb.BackendConfig(workdir=tmp_path / "w", seed=1, save=save, speed=8)
    game = backend_real.open_gui(cfg)
    rig = live_rig.made[0]
    assert rig.booted.read_bytes() == b"checkpoint"
    assert rig.fast.speed == 8
    assert game.info.pristine is False
    assert game.info.speed == 8.0


def test_open_gui_refuses_a_seed_it_cannot_create_and_closes_a_failed_boot(tmp_path, live_rig):
    with pytest.raises(ValueError, match="seed 424242 maps only"):
        backend_real.open_gui(gb.BackendConfig(workdir=tmp_path / "a", seed=1))
    assert live_rig.made == []
    live_rig.fail = True
    with pytest.raises(RuntimeError, match="did not load"):
        backend_real.open_gui(gb.BackendConfig(workdir=tmp_path / "b"))
    assert live_rig.made[0].closed


def test_open_lan_starts_the_rig_and_closes_it_if_the_start_fails(tmp_path, monkeypatch):
    from az.real import rig as rig_mod

    class FakeGameRig:
        made: list = []
        fail = False

        def __init__(self, cfg):
            self.cfg, self.say, self.pristine = cfg, cfg.log, cfg.speed is None
            self.timings, self.rcon, self.closed, self.started = {}, None, False, False
            FakeGameRig.made.append(self)

        def start(self):
            if FakeGameRig.fail:
                raise RuntimeError("no server")
            self.started = True

        def close(self):
            self.closed = True

    monkeypatch.setattr(rig_mod, "GameRig", FakeGameRig)
    with pytest.raises(ValueError, match="needs root, port and oracle_port"):
        backend_real.open_lan(gb.BackendConfig(workdir=tmp_path))
    cfg = gb.BackendConfig(workdir=tmp_path, root=tmp_path, port=1, oracle_port=2, seed=5)
    game = backend_real.open_lan(cfg)
    rig = FakeGameRig.made[0]
    assert isinstance(game, gb.LanGame)
    assert rig.started
    assert (rig.cfg.port, rig.cfg.oracle_port, rig.cfg.seed) == (1, 2, 5)
    FakeGameRig.fail = True
    with pytest.raises(RuntimeError, match="no server"):
        backend_real.open_lan(cfg)
    assert FakeGameRig.made[1].closed
