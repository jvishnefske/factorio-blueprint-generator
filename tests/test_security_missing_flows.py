"""Isolated protocol orchestration tests; doubles do not represent a game world."""

import json
from types import SimpleNamespace
from unittest.mock import MagicMock, Mock

import pytest

from live import lan
from tools import netbot_spike as spike


class Clock:
    def __init__(self):
        self.now = 0.0

    def monotonic(self):
        return self.now

    def sleep(self, seconds):
        self.now += seconds


@pytest.fixture
def clock(monkeypatch):
    clock = Clock()
    monkeypatch.setattr(spike.time, "monotonic", clock.monotonic)
    monkeypatch.setattr(spike.time, "sleep", clock.sleep)
    return clock


def test_walk_steers_then_stops_at_tree(clock):
    client = Mock()
    mem = Mock()
    mem.position.side_effect = [(0, 0), (1, 0), (3, 0), (3.1, 0)]
    result = spike._walk_to_nearest_tree(client, mem, 42, [(5, 0)], (0, 0))
    assert result == (3.1, 0)
    assert client.act.call_args_list[0].args == (spike.P.ACTION["StartWalking"], (0.9999, 0.0))
    assert client.act.call_args_list[-1].args == (spike.P.ACTION["StopWalking"],)


def test_walk_stops_if_character_disappears(clock):
    client = Mock()
    mem = Mock()
    mem.position.return_value = None
    assert spike._walk_to_nearest_tree(client, mem, 1, [(3, 0)], (0, 0)) is None
    client.act.assert_called_once_with(spike.P.ACTION["StopWalking"])


def test_walk_stops_when_blocked(clock):
    client = Mock()
    mem = Mock()
    mem.position.return_value = (0, 0)
    assert spike._walk_to_nearest_tree(client, mem, 1, [(10, 0)], (0, 0)) == (0, 0)
    assert clock.now >= 1
    assert client.act.call_count == 2


@pytest.mark.parametrize(
    "inventories,entities,expected",
    [
        ([{7: 2}, {7: 3}], [], (True, True, [2, 3])),
        ([{7: 2}] * 50, [(10, 4, 5)], (False, False, [2, 2])),
    ],
)
def test_mining_checks_inventory_and_tree_presence(
    monkeypatch, clock, inventories, entities, expected
):
    monkeypatch.setattr(spike, "prototype_ids", lambda *_: {"wood": 7})
    counts = iter(inventories)
    monkeypatch.setattr(spike, "character_inventory", lambda *_: next(counts))
    client = Mock()
    mem = Mock()
    mem.entities.return_value = entities
    out = spike._mine_tree_at(client, mem, 1, 4, 5, 123)
    assert (out["ok"], out["tree_gone"], out["wood"]) == expected
    assert [c.args[0] for c in client.act.call_args_list] == [
        spike.P.ACTION["SelectedEntityChanged"],
        spike.P.ACTION["BeginMining"],
        spike.P.ACTION["StopMining"],
    ]
    assert client.act.call_args_list[0].args[1] == (4 * spike.FIXED_SCALE, 5 * spike.FIXED_SCALE)


def test_mine_nearest_respects_exclusions_and_reports_result(monkeypatch, clock):
    monkeypatch.setattr(spike, "vtable_ptr", lambda *_: 123)
    mem = Mock(pid=5)
    mem.entities.return_value = [(1, 2, 0), (2, 5, 0)]
    mem.position.return_value = (0, 0)
    walk = Mock(return_value=(3, 0))
    mine = Mock(return_value={"ok": True, "wood": [0, 1]})
    monkeypatch.setattr(spike, "_walk_to_nearest_tree", walk)
    monkeypatch.setattr(spike, "_mine_tree_at", mine)
    client = Mock()
    result = spike.mine_nearest_tree(client, mem, 12, exclude=[(2, 0)])
    assert result == {
        "start": (0, 0),
        "trees_seen": 1,
        "reached": (3, 0),
        "tree": (5, 0),
        "walk_s": 0,
        "distance": 2,
        "ok": True,
        "wood": [0, 1],
    }
    mine.assert_called_once_with(client, mem, 12, 5, 0, 123)
    walk.return_value = None
    assert spike.mine_nearest_tree(client, mem, 12)["why"].startswith("character vanished")
    mem.entities.return_value = []
    assert spike.mine_nearest_tree(client, mem, 12)["why"] == "no tree or no character"


@pytest.mark.parametrize("crc,disconnected", [(True, None), (False, "timeout")])
def test_probe_records_events_and_closes(monkeypatch, clock, capsys, crc, disconnected):
    client = Mock(last_server_tick=40, disconnected_reason=disconnected)
    client.trace_snapshot.return_value = [(1, "send"), (2, "latency")]
    server = Mock()
    server.log_text.return_value = "noise\nJOIN player\nWarning: lag\n"
    report = {}
    assert spike._probe(SimpleNamespace(probe_crc=crc, probe_stall=2), client, server, report) == 0
    assert report["latency_events"] == [(2, "latency")]
    assert report["server_log_tail"] == ["JOIN player", "Warning: lag"]
    assert json.loads(capsys.readouterr().out)["disconnected_reason"] == disconnected
    server.stop.assert_called_once()
    assert client.leave.called == (disconnected is None)
    if crc:
        client.act.assert_called_once_with(spike.P.ACTION["CheckCRC"], (0, 40))
    else:
        client.start_background.assert_called_once()


def setup_spike(monkeypatch, tmp_path, clock, *, disconnected=None, pristine=True, chars=None):
    server = Mock(dir=tmp_path, pid=123, port=9999)
    server.log_text.return_value = "startup\nJOIN player\nLEAVE player\n"
    if not pristine:
        server.check_pristine.side_effect = RuntimeError("modified")
    mem = Mock()
    mem.characters.side_effect = [[], [(99,)] if chars is None else chars]
    mem.position.side_effect = [(0, 0), (2, 0)]
    client = Mock(
        peer_id=7, map_crc_matches=True, last_server_tick=100, disconnected_reason=disconnected
    )
    client.sent_actions = []
    client.stats = SimpleNamespace(
        echoed_actions=[(1, 0, "StartWalking")],
        states=[(1, "ready")],
        s2c_heartbeats=2,
        c2s_heartbeats=3,
        resent_on_request=0,
        skipped_closures=0,
        crc_actions_seen=0,
        closures_sent=2,
    )
    client.trace_snapshot.return_value = [(1, "send", "x"), (2, "latency", "y")]
    monkeypatch.setattr(spike, "PristineServer", lambda: server)
    monkeypatch.setattr(spike, "ServerMemory", lambda _: mem)
    monkeypatch.setattr(spike, "NetClient", lambda *_: client)
    monkeypatch.setattr(spike, "mine_nearest_tree", lambda *_: {"ok": True})
    return server, mem, client


@pytest.mark.parametrize("pristine,expected", [(True, 0), (False, 1)])
def test_spike_report_verdict_and_cleanup(monkeypatch, tmp_path, clock, capsys, pristine, expected):
    server, mem, client = setup_spike(monkeypatch, tmp_path, clock, pristine=pristine)
    assert spike.main(["--stay", "0", "--walk", "0.2"]) == expected
    report = json.loads((tmp_path / "netbot-spike-report.json").read_text())
    assert report["walk"]["dx_tiles"] == 2
    assert report["verdict"] == ("PASS" if pristine else "FAIL")
    assert report["server_log_join_lines"] == ["JOIN player", "LEAVE player"]
    assert json.loads(capsys.readouterr().out) == report
    assert (tmp_path / "netclient-trace.txt").exists()
    mem.close.assert_called_once()
    server.stop.assert_called_once()
    client.leave.assert_called_once()


def test_spike_disconnect_saves_trace_and_cleans_up(monkeypatch, tmp_path, clock):
    server, mem, client = setup_spike(monkeypatch, tmp_path, clock, disconnected="lost")
    with pytest.raises(RuntimeError, match="lost"):
        spike.main(["--stay", "0"])
    assert "latency" in (tmp_path / "netclient-trace.txt").read_text()
    mem.close.assert_called_once()
    server.stop.assert_called_once()
    client.leave.assert_not_called()


def test_spike_rejects_missing_character_and_cleans_up(monkeypatch, tmp_path, clock):
    server, mem, _ = setup_spike(monkeypatch, tmp_path, clock, chars=[])
    with pytest.raises(RuntimeError, match="exactly one character"):
        spike.main([])
    mem.close.assert_called_once()
    server.stop.assert_called_once()


def test_observer_error_isolated_and_crc_log_preserved():
    observer = SimpleNamespace(on_tick=Mock(side_effect=ValueError("bad observer")))
    log, crc = Mock(), Mock()
    lan.compose_crc_sink(crc, observer, log=log)(12, 345)
    crc.assert_called_once_with(12, 345)
    assert "ValueError: bad observer" in log.call_args.args[0]
    assert lan.compose_crc_sink(crc, None) is crc


def test_await_control_schedules_nudges_and_times_out(monkeypatch):
    clock = Clock()
    monkeypatch.setattr(lan.time, "monotonic", clock.monotonic)
    monkeypatch.setattr(lan.time, "sleep", clock.sleep)
    client = Mock(next_closure_tick=10)
    session = Mock(client=client)
    state = Mock()
    state.character_position.side_effect = [(0, 0), (0.1, 0), (0.4, 0)]
    assert lan.await_control(session, None, state, Mock(), timeout=1) == pytest.approx(0.4)
    assert client.schedule.call_args_list[0].args == (12, 67, (0.9999, 0.0))
    assert client.schedule.call_args_list[1].args == (16, 1)
    state.character_position.side_effect = None
    state.character_position.return_value = (0, 0)
    with pytest.raises(RuntimeError, match="never answered"):
        lan.await_control(session, None, state, Mock(), timeout=0.5)


def test_lan_report_stamp_and_tick(tmp_path):
    report = tmp_path / "report.json"
    lan.stamp_report(report, {"pristine": True})
    assert not report.exists()
    report.write_text('{"existing": 3}')
    lan.stamp_report(report, {"pristine": False})
    assert json.loads(report.read_text()) == {"existing": 3, "pristine": False}
    session = SimpleNamespace(tick=None)
    with pytest.raises(RuntimeError, match="no tick"):
        lan.NetTick(session).read()
    session.tick = 123
    assert lan.NetTick(session).read() == 123


def test_seed_from_run_uses_newest_save_and_rolls_back_journal(monkeypatch, tmp_path):
    import os

    from live import supervisor

    monkeypatch.setattr(lan, "SCRATCH_ROOT", tmp_path)
    monkeypatch.setattr(lan, "lan_root", lambda: tmp_path)
    source = tmp_path / "old"
    saves = source / "game" / "saves"
    saves.mkdir(parents=True)
    (source / "mission.json").write_text('{"mission": true}')
    (source / "map.json").write_text('{"map": true}')
    (source / "journal.jsonl").write_text("journal contents")
    old, new = saves / "_autosave1.zip", saves / "_autosave2.zip"
    old.write_bytes(b"old")
    new.write_bytes(b"new")
    os.utime(old, (100, 100))
    os.utime(new, (200, 200))
    rollback = Mock(return_value=2)
    monkeypatch.setattr(supervisor, "rollback_journal", rollback)
    dest = tmp_path / "new"
    result = lan.seed_from_run(SimpleNamespace(resume_from=str(source)), dest, Mock())
    assert result == {"run": str(source), "autosave": new.name, "rolled_back": 2}
    assert (dest / "game-save.zip").read_bytes() == b"new"
    assert (dest / "mission.json").read_text() == '{"mission": true}'
    assert (dest / "map.json").read_text() == '{"map": true}'
    rollback.assert_called_once_with(dest / "journal.jsonl", 200)


def test_seed_from_run_rejects_missing_autosave(monkeypatch, tmp_path):
    monkeypatch.setattr(lan, "SCRATCH_ROOT", tmp_path)
    monkeypatch.setattr(lan, "lan_root", lambda: tmp_path)
    source = tmp_path / "old"
    source.mkdir()
    with pytest.raises(RuntimeError, match="no mission or no autosave"):
        lan.seed_from_run(SimpleNamespace(resume_from=str(source)), tmp_path / "new", Mock())
    assert not (tmp_path / "new").exists()


def test_oracle_map_caches_result_by_seed(monkeypatch, tmp_path):
    from live import netserver, oracle

    monkeypatch.setattr(lan, "SCRATCH_ROOT", tmp_path)
    monkeypatch.setattr(netserver, "default_root", lambda: tmp_path)
    template = tmp_path / "template.zip"
    ensure = Mock(return_value=template)
    dump = Mock(return_value={"water": [{"x": 1, "y": 2}]})
    monkeypatch.setattr(netserver, "ensure_template", ensure)
    monkeypatch.setattr(oracle, "dump_map", dump)
    root = tmp_path / "lan"
    first = lan.oracle_map(root, 11, Mock())
    assert first == {"water": [{"x": 1, "y": 2}]}
    assert lan.oracle_map(root, 11, Mock()) == first
    ensure.assert_called_once_with(tmp_path, 11)
    dump.assert_called_once_with(
        template,
        root / "map" / "oracle-11",
        radius=lan.MAP_RADIUS,
        trees_cap=20000,
        rocks_cap=2000,
        water_cap=20000,
    )


@pytest.fixture
def isolated_lan_run(monkeypatch, tmp_path):
    """Stub external server, process memory and mission collaborators, not LAN control flow."""
    from factorio_bot import gamedata
    from live import (
        checkpoint,
        compiler,
        engine,
        netclient,
        netexec,
        netmove,
        netserver,
        netsession,
        netstate,
        netverbs,
        oracle,
        routemetric,
        servermem,
        simworld,
        speedrun,
        supervisor,
    )

    root = tmp_path / "lan"
    workdir = root / "run"
    monkeypatch.setattr(lan, "SCRATCH_ROOT", tmp_path)
    monkeypatch.setattr(lan, "lan_root", lambda: root)
    monkeypatch.setattr(lan.signal, "signal", lambda *_: None)
    monkeypatch.setattr(checkpoint, "CHECKPOINT_CAP_BYTES", checkpoint.CHECKPOINT_CAP_BYTES)
    monkeypatch.setattr(lan.time, "sleep", lambda _: None)
    monkeypatch.setattr(lan.shutil, "disk_usage", lambda _: SimpleNamespace(free=10_000_000_000))
    monkeypatch.setattr(lan, "oracle_map", lambda *_: {"water": [{"x": 2, "y": 3}]})
    monkeypatch.setattr(simworld.SimMap, "from_oracle", lambda _: object())
    monkeypatch.setattr(netserver, "server_settings", lambda _: {})
    server = Mock(pid=234, dir=workdir / "game")
    server_factory = Mock(return_value=server)
    monkeypatch.setattr(netserver, "PristineServer", server_factory)
    crc = Mock()
    monkeypatch.setattr(netclient, "CrcLog", lambda _: crc)
    session = Mock(tick=17, joins=1, rejoins=0)
    session.client.peer_id = 4
    session_factory = Mock(return_value=session)
    monkeypatch.setattr(netsession, "NetSession", session_factory)
    state = Mock()
    state.read_inventory.return_value = {"iron-plate": 4}
    monkeypatch.setattr(netstate.ServerState, "attach", lambda *a, **k: state)
    monkeypatch.setattr(servermem, "prototype_ids", lambda *_: {})
    monkeypatch.setattr(netverbs, "Verbs", lambda *_: Mock())
    monkeypatch.setattr(lan, "await_control", lambda *_: 1.2)
    mission = MagicMock(name="mission")
    mission.name = "test mission"
    mission.meta = {}
    mission.__len__ = Mock(return_value=2)
    mission.save.side_effect = lambda path: path.write_text(json.dumps(mission.meta))
    compile_mock = Mock(return_value=(mission, "M1", None))
    monkeypatch.setattr(speedrun, "compile_furthest", compile_mock)
    monkeypatch.setattr(speedrun, "compile_config", lambda _: {"labs": 2})
    monkeypatch.setattr(speedrun, "make_craftable", lambda _: "craftable")
    monkeypatch.setattr(gamedata, "load", lambda: {})
    monkeypatch.setattr(lan, "building_size", lambda _: lambda _: (1, 1))
    monkeypatch.setattr(netmove, "NetMover", lambda *a, **k: Mock())
    monkeypatch.setattr(netexec, "NetBackend", lambda *a, **k: Mock(deviations=[]))
    monkeypatch.setattr(engine, "Engine", lambda *a, **k: Mock())
    checkpointer = Mock()
    monkeypatch.setattr(checkpoint, "Checkpointer", lambda *a, **k: checkpointer)
    monkeypatch.setattr(routemetric, "route_metrics", lambda _: {"distance": 8})
    monkeypatch.setattr(lan, "git_head", lambda _: "test-commit")
    outcome = Mock(complete=True)
    outcome.summary.return_value = "complete"
    captured = {}

    class SupervisorDouble:
        def __init__(self, eng, mis, **kwargs):
            captured.update(kwargs)
            assert mis is mission

        def run(self, resume):
            assert resume is True
            captured["observer"]("verified", "step", "result")
            extra = captured["extra"]()
            captured["report_path"].write_text(json.dumps(extra))
            return outcome

    monkeypatch.setattr(supervisor, "Supervisor", SupervisorDouble)
    audit = Mock()
    monkeypatch.setattr(oracle, "assert_pristine", audit)
    return SimpleNamespace(
        root=root,
        workdir=workdir,
        server=server,
        server_factory=server_factory,
        session=session,
        session_factory=session_factory,
        state=state,
        crc=crc,
        mission=mission,
        compile=compile_mock,
        checkpointer=checkpointer,
        outcome=outcome,
        captured=captured,
        audit=audit,
        compiler=compiler,
    )


def test_lan_run_compiles_mission_writes_report_and_releases_resources(isolated_lan_run):
    t = isolated_lan_run
    observer = Mock()
    rc = lan.main(
        [
            "--workdir",
            str(t.workdir),
            "--bind",
            "127.0.0.1",
            "--port",
            "34567",
            "--seed",
            "42",
            "--labs",
            "2",
            "--through",
            "M1",
            "--no-research",
            "--allow-player",
            "friend",
            "--checkpoint-wait",
            "5",
        ],
        observer=observer,
    )
    assert rc == 0
    assert json.loads((t.workdir / "map.json").read_text())["water"] == [{"x": 2, "y": 3}]
    assert json.loads((t.workdir / "mission.json").read_text())["plan"]["planned_through"] == "M1"
    report = json.loads((t.workdir / "report.json").read_text())
    assert report["pristine"] is True
    assert report["lan"]["port"] == 34567
    assert report["lan"]["first_control_after_s"] == 1.2
    assert report["route_metrics"] == {"distance": 8}
    assert t.server_factory.call_args.kwargs["whitelist"] == ["netbot", "friend"]
    assert t.server_factory.call_args.kwargs["settings"]["autosave_slots"] == 3
    assert t.compile.call_args.args[1].start_inventory == {"iron-plate": 4}
    t.checkpointer.observe.assert_called_once_with("verified", "step", "result")
    assert t.checkpointer.flush.call_args.kwargs["timeout"] == 5
    assert [call.args[0] for call in observer.on_session_event.call_args_list] == [
        "server_started",
        "ready",
        "finished",
    ]
    t.state.close.assert_called_once()
    t.session.close.assert_called_once()
    t.crc.close.assert_called_once()
    t.server.stop.assert_called_once()
    t.audit.assert_called_once_with(t.server.dir)


def test_lan_failed_audit_is_recorded_and_resources_still_closed(isolated_lan_run):
    t = isolated_lan_run
    t.audit.side_effect = RuntimeError("unexpected mod")
    t.outcome.complete = False
    assert lan.main(["--workdir", str(t.workdir), "--bind", "127.0.0.1", "--no-research"]) == 1
    report = json.loads((t.workdir / "report.json").read_text())
    assert report["pristine"] is False
    assert report["pristine_error"] == "unexpected mod"
    t.state.close.assert_called_once()
    t.session.close.assert_called_once()
    t.server.stop.assert_called_once()


def test_lan_interrupt_connect_still_closes_server_and_session(isolated_lan_run):
    t = isolated_lan_run
    t.session.connect.side_effect = KeyboardInterrupt
    observer = Mock()
    assert (
        lan.main(["--workdir", str(t.workdir), "--bind", "127.0.0.1", "--no-research"], observer)
        == 130
    )
    assert not (t.workdir / "report.json").exists()
    t.state.close.assert_not_called()
    t.session.close.assert_called_once()
    t.crc.close.assert_called_once()
    t.server.stop.assert_called_once()
    assert observer.on_session_event.call_args_list[-1].args[0] == "finished"
    assert observer.on_session_event.call_args_list[-1].args[1]["outcome"] is None


def test_lan_refuses_low_disk_before_starting_server(isolated_lan_run, monkeypatch):
    t = isolated_lan_run
    monkeypatch.setattr(lan.shutil, "disk_usage", lambda _: SimpleNamespace(free=1_000_000_000))
    assert lan.main(["--workdir", str(t.workdir), "--bind", "127.0.0.1"]) == 2
    t.server_factory.assert_not_called()
    assert "refusing to start" in (t.workdir / "run.log").read_text()
