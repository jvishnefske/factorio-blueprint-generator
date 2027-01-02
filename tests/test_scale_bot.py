"""live/scale/botlogic.py (pure logic) and live/scale/bot.py / xbot.py wiring with fakes."""

from __future__ import annotations

import argparse
import io
import json
import signal
import subprocess
import sys
import threading
import time
from pathlib import Path

import pytest

from factorio_bot.safepath import SCRATCH_ROOT
from live.scale import botlogic as L

REPO = Path(__file__).resolve().parent.parent
SCRATCH = Path(SCRATCH_ROOT)


class Clock:
    """A manual clock; `sleep` advances it, so nothing in these tests really waits."""

    def __init__(self, now: float = 100.0):
        self.now = now

    def __call__(self) -> float:
        return self.now


# -- events ------------------------------------------------------------------------


def test_emit_writes_one_flushed_json_line():
    out = io.StringIO()
    L.emit({"event": "x", "n": 1}, out)
    assert out.getvalue() == '{"event":"x","n":1}\n'


def test_emit_defaults_to_stdout(capsys):
    L.emit({"event": "x"})
    assert json.loads(capsys.readouterr().out) == {"event": "x"}


def test_ready_and_exit_events():
    ev = L.ready_event({"bot": 1, "server": None}, 35801, ksm="ok")
    assert ev == {"event": "ready", "pids": {"bot": 1, "server": None}, "port": 35801, "ksm": "ok"}
    assert L.exit_event("signal SIGTERM", errors=[]) == {
        "event": "exit",
        "reason": "signal SIGTERM",
        "errors": [],
    }


def test_tick_emitter_fires_on_the_interval():
    clock, got = Clock(), []
    em = L.TickEmitter(lambda: {"tick": 7, "wood": None}, got.append, 5.0, clock)
    assert em.poll() is True  # the first poll emits at once
    clock.now += 4.9
    assert em.poll() is False
    clock.now += 0.2
    assert em.poll() is True
    assert [e["wall"] for e in got] == pytest.approx([100.0, 105.1])
    assert got[0] == {"event": "tick", "wall": 100.0, "tick": 7, "wood": None}
    assert em.count == 2


# -- shutdown and sessions -----------------------------------------------------------


class FakeSignal:
    SIGTERM = 15
    SIGINT = 2

    def __init__(self):
        self.handlers = {}

    def signal(self, num, handler):
        self.handlers[num] = handler


def test_shutdown_install_and_reason():
    sd, sig = L.Shutdown(), FakeSignal()
    sd.install(sig)
    assert set(sig.handlers) == {15, 2}
    assert not sd.requested
    assert sd.reason == "stop requested"
    sig.handlers[15](15, None)
    sig.handlers[2](2, None)  # the first signal names the reason
    assert sd.requested
    assert sd.reason == "signal SIGTERM"
    assert sd.wait(0) is True


def test_shutdown_request_without_a_signal():
    sd = L.Shutdown()
    sd.request()
    assert sd.requested
    assert sd.signum is None


def make_session(alive=lambda: None, seconds=0.0, clock=None, ticks=None, shutdown=None):
    clock = clock or Clock()
    shutdown = shutdown or L.Shutdown()
    shutdown.wait = lambda t: (setattr(clock, "now", clock.now + t), shutdown.requested)[1]
    em = ticks or L.TickEmitter(lambda: {}, lambda e: None, 5.0, clock)
    return L.Session(shutdown, em, alive, seconds, clock, 0.25), clock, shutdown


def test_session_pause_runs_its_course():
    session, clock, _ = make_session()
    assert session.pause(1.0) is None
    assert clock.now == pytest.approx(101.0)


def test_session_stops_on_shutdown():
    session, _, sd = make_session()
    sd.request(signal.SIGTERM)
    stop = session.pause(10.0)
    assert stop == L.Stop("signal SIGTERM", True)
    assert stop.code == 0


def test_session_stops_when_the_time_is_up():
    session, clock, _ = make_session(seconds=2.0)
    stop = session.pause(10.0)
    assert stop == L.Stop("seconds elapsed", True)
    assert clock.now == pytest.approx(102.0)


def test_session_stops_when_the_connection_is_lost():
    lost = {"why": None}
    session, _, _ = make_session(alive=lambda: lost["why"])
    assert session.check() is None
    lost["why"] = "server exited (rc -9)"
    stop = session.check()
    assert stop == L.Stop("server exited (rc -9)", False)
    assert stop.code == L.EXIT_LOST


def test_session_emits_ticks_while_waiting():
    clock, got = Clock(), []
    em = L.TickEmitter(lambda: {"tick": 1}, got.append, 5.0, clock)
    session, _, _ = make_session(clock=clock, ticks=em)
    session.pause(12.0)
    assert len(got) == 3  # at +0, +5 and +10 seconds


def test_guarded_client_blocks_actions_after_shutdown():
    sent = []

    class C:
        last_server_tick = 9

        def act(self, kind, data=()):
            sent.append((kind, data))

    sd = L.Shutdown()
    g = L.GuardedClient(C(), sd)
    g.act(1, (0.5, 0.5))
    assert g.last_server_tick == 9
    sd.request()
    with pytest.raises(L.Stopped):
        g.act(2)
    assert sent == [(1, (0.5, 0.5))]


def test_close_all_runs_every_step_and_reports_failures():
    order = []

    def boom():
        raise RuntimeError("gone")

    errors = L.close_all(
        [("a", lambda: order.append("a")), ("b", boom), ("c", lambda: order.append("c"))]
    )
    assert order == ["a", "c"]
    assert errors == ["b: RuntimeError: gone"]


# -- walking and mining ----------------------------------------------------------------


def test_square_legs_cycle_east_south_west_north():
    gen = L.square_legs()
    names = [next(gen)[0] for _ in range(6)]
    assert names == ["east", "south", "west", "north", "east", "south"]
    assert sum(v[0] for _n, v in L.SQUARE) == 0
    assert sum(v[1] for _n, v in L.SQUARE) == 0


def test_walk_leg_stops_walking_even_when_cut_short():
    acts = []
    stop = L.walk_leg(
        lambda k, d: acts.append((k, d)), lambda s: L.Stop("x", True), (1, 0), 4, 10, 11
    )
    assert stop == L.Stop("x", True)
    assert acts == [(10, (1, 0)), (11, ())]


def test_walk_leg_normal_completion():
    acts = []
    result = L.walk_leg(lambda k, d: acts.append(k), lambda s: None, (0, 1), 4, 10, 11)
    assert result is None
    assert acts == [10, 11]


def run_tree_loop(results, **kw):
    """tree_loop over scripted attempt results; stops after they are used up."""
    seen_exclude, legs, pauses = [], [], []
    queue = list(results)
    state: dict = {}

    def attempt(exclude):
        seen_exclude.append(list(exclude))
        item = queue.pop(0)
        if isinstance(item, BaseException):
            raise item
        return item

    L.tree_loop(
        attempt,
        kw.get("leg") or (lambda v: legs.append(v)),
        kw.get("pause") or (lambda s: pauses.append(s)),
        state,
        lambda: not queue,
        retry_s=0.0,
    )
    return state, seen_exclude, legs, pauses


def test_tree_loop_counts_trees_and_wood():
    state, excl, _, _ = run_tree_loop([{"ok": True, "wood": [0, 4]}, {"ok": True, "wood": [4, 8]}])
    assert (state["attempts"], state["trees"], state["wood"], state["errors"]) == (2, 2, 8, 0)
    assert excl == [[], []]


def test_tree_loop_excludes_a_failed_tree_then_forgets_on_success():
    state, excl, legs, pauses = run_tree_loop(
        [
            {"ok": False, "tree": (3.0, 4.5), "wood": [2, 2]},
            {"ok": False, "tree": (9, 9)},
            {"ok": True, "wood": [2, 3]},
            {"ok": True},
        ]
    )
    assert excl == [[], [(3.0, 4.5)], [(3.0, 4.5), (9.0, 9.0)], []]
    assert state["trees"] == 2
    assert state["wood"] == 3
    assert legs == []
    assert pauses == [0.2, 0.2]


def test_tree_loop_walks_a_square_when_no_tree_is_reachable():
    state, excl, legs, _ = run_tree_loop(
        [{"ok": False, "tree": (1, 1)}, {"ok": False, "why": "no tree"}] * 2 + [{"ok": True}]
    )
    assert legs == [(1.0, 0.0), (0.0, 1.0)]  # east, then south
    assert excl[1] == [(1.0, 1.0)]
    assert excl[2] == []


def test_tree_loop_survives_exceptions():
    state, _, legs, _ = run_tree_loop([RuntimeError("boom"), {"ok": True}])
    assert state["errors"] == 1
    assert "boom" in state["last_error"]
    assert state["trees"] == 1
    assert len(legs) == 1  # the failed attempt looked like "no tree": a leg


def test_tree_loop_ends_quietly_on_stopped():
    state, _, legs, _ = run_tree_loop([L.Stopped(), {"ok": True}])
    assert state["attempts"] == 0
    assert legs == []


def test_tree_loop_returns_when_a_pause_or_leg_reports_a_stop():
    stop = L.Stop("x", True)
    _, _, legs, _ = run_tree_loop(
        [{"ok": False, "tree": (1, 1)}, {"ok": True}], pause=lambda s: stop
    )
    assert legs == []
    seen = []
    run_tree_loop([{"ok": False}, {"ok": True}], leg=lambda v: (seen.append(v), stop)[1])
    assert len(seen) == 1


def test_tree_loop_leg_errors_are_counted_not_fatal():
    def bad_leg(v):
        raise OSError("socket")

    state, _, _, pauses = run_tree_loop([{"ok": False}, {"ok": True}], leg=bad_leg)
    assert state["errors"] == 1
    assert "socket" in state["last_error"]
    assert pauses == [0.0]
    stop = L.Stop("x", True)
    state, _, _, _ = run_tree_loop([{"ok": False}, {"ok": True}], leg=bad_leg, pause=lambda s: stop)
    assert state["errors"] == 1


def test_tree_loop_leg_stopped_ends_it():
    def stopped_leg(v):
        raise L.Stopped

    state, _, _, _ = run_tree_loop([{"ok": False}, {"ok": True}], leg=stopped_leg)
    assert state["attempts"] == 1


def test_tree_loop_exclusions_are_bounded():
    results = [{"ok": False, "tree": (i, i)} for i in range(L.EXCLUDE_LIMIT + 5)]
    _, excl, _, _ = run_tree_loop(results + [{"ok": True}])
    assert max(len(e) for e in excl) == L.EXCLUDE_LIMIT


# -- the X11 bot's cycle --------------------------------------------------------------


class FakeGame:
    def __init__(self):
        self.calls = []

    def hold(self, key, seconds):
        self.calls.append(("hold", key, seconds))

    def mouse_move(self, x, y):
        self.calls.append(("move", x, y))

    def mouse_down(self, b):
        self.calls.append(("down", b))

    def mouse_up(self, b):
        self.calls.append(("up", b))


def test_cycle_order_and_durations():
    game, waits = FakeGame(), []
    result = L.run_cycle(game, lambda s: waits.append(s), (540, 270))
    assert result is None
    assert game.calls == [
        ("hold", "d", 3.0),
        ("hold", "a", 3.0),
        ("move", 540, 270),
        ("down", 1),
        ("up", 1),
    ]
    assert waits == [0.0, 0.0, 2.0, 2.0]  # two checks after the holds, mine 2 s, idle 2 s


def test_cycle_releases_the_button_when_stopped_while_mining():
    game, stop = FakeGame(), L.Stop("x", True)
    got = L.run_cycle(game, lambda s: stop if s == 2.0 else None, (1, 1))
    assert got == stop
    assert game.calls[-1] == ("up", 1)


def test_cycle_stops_after_a_hold():
    game, stop = FakeGame(), L.Stop("x", True)
    assert L.run_cycle(game, lambda s: stop, (1, 1)) == stop
    assert game.calls == [("hold", "d", 3.0)]


def test_cycle_stops_while_idle():
    game, stop = FakeGame(), L.Stop("x", True)
    calls = iter([None, None, None, stop])
    assert L.run_cycle(game, lambda s: next(calls), (1, 1)) == stop


def test_mine_target_is_right_of_the_centre():
    assert L.mine_target((960, 540)) == (540, 270)


def test_ingame_probes_for_the_default_window():
    assert L.ingame_probes((960, 540)) == ((850, 52), (400, 316), (560, 316))


# -- the GUI game log ------------------------------------------------------------------

LOG = """\
   0.000 2026-12-15 13:52:47; Factorio 2.0.77 (build 84539, linux64, full, space-age)
  15.723 Info Scenario.cpp:154: Map version 2.0.77-0
  76.211 Info AppManager.cpp:324: Saving to _autosave1 (blocking).
  76.342 Info AppManagerStates.cpp:2111: Saving finished
 136.465 Info AppManager.cpp:324: Saving to _autosave2 (blocking).
 136.591 Info AppManagerStates.cpp:2111: Saving finished
 140.000 Info AppManager.cpp:324: Saving to server.zip (blocking).
"""


def test_autosave_times_only_counts_autosave_lines():
    assert L.autosave_times(LOG) == [76.211, 136.465]
    assert L.autosave_times("") == []


def test_last_log_time():
    assert L.last_log_time(LOG) == 140.0
    assert L.last_log_time("no stamps here\n") is None


def test_autosave_snapshot_reads_the_file_and_tolerates_its_absence(tmp_path):
    log = tmp_path / "factorio-current.log"
    assert L.autosave_snapshot(log) == {"autosaves": 0, "autosave_s": [], "log_s": None}
    log.write_text(LOG)
    snap = L.autosave_snapshot(log)
    assert snap == {"autosaves": 2, "autosave_s": [76.211, 136.465], "log_s": 140.0}


def test_ksm_outcome_from_a_process_log():
    assert L.ksm_outcome('{"ksm_prctl": "ok"}\n  0.000 2026 Factorio\n') == "ok"
    assert L.ksm_outcome('{"ksm_prctl": "errno 22: Invalid argument"}\n').startswith("errno 22")
    assert L.ksm_outcome("  0.000 Factorio\n") is None
    assert L.ksm_outcome('{"ksm_prctl": \n') is None
    assert L.ksm_outcome('{"other": 1, "ksm_prctl"\n') is None


# -- arguments --------------------------------------------------------------------------


def test_bot_args_headless():
    root = SCRATCH / "fbot-scale" / "agent2" / "t1"
    a = L.parse_bot_args(
        ["--mode", "headless", "--root", str(root), "--name", "h1", "--port", "35801", "--ksm"]
    )
    assert a.mode == "headless"
    assert a.root == root
    assert a.port == 35801
    assert a.ksm
    assert a.seconds == 0.0
    assert a.template is None
    assert a.host == "127.0.0.1"


def test_bot_args_client():
    a = L.parse_bot_args(
        ["--mode", "client", "--host", "10.0.0.2", "--port", "35802", "--seconds", "5"]
    )
    assert (a.mode, a.host, a.port, a.seconds) == ("client", "10.0.0.2", 35802, 5.0)


@pytest.mark.parametrize(
    "argv",
    [
        [],
        ["--mode", "client"],
        ["--mode", "headless"],
        ["--mode", "client", "--port", "80"],
        ["--mode", "client", "--port", "35801", "--seconds", "-1"],
    ],
)
def test_bot_args_rejects_bad_input(argv):
    with pytest.raises(SystemExit):
        L.parse_bot_args(argv)


def test_bot_paths_are_confined(capsys):
    with pytest.raises(SystemExit):  # argparse turns the UnsafePathError into a usage error
        L.parse_bot_args(["--mode", "headless", "--root", "/etc/not-ours"])
    assert "outside" in capsys.readouterr().err
    with pytest.raises(SystemExit):
        L.parse_bot_args(
            ["--mode", "headless", "--root", str(SCRATCH / "x" / "y"), "--template", "/etc/passwd"]
        )


def test_xbot_args():
    save = SCRATCH / "fbot-scale" / "agent2" / "tpl.zip"
    a = L.parse_xbot_args(
        [
            "--display",
            "290",
            "--root",
            str(SCRATCH / "z" / "r"),
            "--name",
            "x1",
            "--save",
            str(save),
        ]
    )
    assert a.display == ":290"
    assert a.size == (960, 540)
    assert a.autosave_minutes == 1
    assert a.save == save
    assert a.name == "x1"
    assert not a.ksm
    assert a.seconds == 0.0
    b = L.parse_xbot_args(
        [
            "--display",
            ":291",
            "--root",
            str(SCRATCH / "z" / "r"),
            "--name",
            "x2",
            "--save",
            str(save),
            "--size",
            "1280x720",
            "--ksm",
            "--seconds",
            "90",
            "--autosave-minutes",
            "2",
        ]
    )
    assert b.size == (1280, 720)
    assert b.ksm
    assert b.seconds == 90.0
    assert b.autosave_minutes == 2


@pytest.mark.parametrize(
    "extra",
    [["--name", "../x"], ["--name", "ok", "--seconds", "-3"], ["--name", "ok", "--size", "big"]],
)
def test_xbot_args_rejects_bad_input(extra):
    base = [
        "--display",
        ":290",
        "--root",
        str(SCRATCH / "z" / "r"),
        "--save",
        str(SCRATCH / "t.zip"),
    ]
    if "--name" not in extra:
        extra = ["--name", "x", *extra]
    with pytest.raises(SystemExit):
        L.parse_xbot_args(base + extra)


def test_xbot_display_must_be_local():
    with pytest.raises(SystemExit):
        L.parse_xbot_args(
            [
                "--display",
                "evil:0",
                "--root",
                str(SCRATCH / "z"),
                "--name",
                "x",
                "--save",
                str(SCRATCH / "t"),
            ]
        )


def test_parse_size():
    assert L.parse_size("960x540") == (960, 540)
    with pytest.raises(Exception, match="not a size"):
        L.parse_size("9x5")


def test_seed_template_copies_once(tmp_path):
    tpl = tmp_path / "t.zip"
    tpl.write_bytes(b"first")
    dest = L.seed_template(tmp_path / "root", tpl, 424242)
    assert dest == tmp_path / "root" / "base" / "proto-424242.zip"
    assert dest.read_bytes() == b"first"
    tpl.write_bytes(b"second")
    assert L.seed_template(tmp_path / "root", tpl, 424242).read_bytes() == b"first"
    assert sorted(p.name for p in dest.parent.iterdir()) == ["proto-424242.zip"]


# -- the real SIGTERM path -------------------------------------------------------------

DRIVER = """
import sys, time
sys.path.insert(0, {repo!r})
from live.scale import botlogic as L
sd = L.Shutdown(); sd.install()
em = L.TickEmitter(lambda: {{"tick": 1, "wood": None}}, L.emit, 0.2)
session = L.Session(sd, em)
L.emit(L.ready_event({{"bot": 0, "server": None}}, 1))
stop = session.pause(60)
L.emit(L.exit_event(stop.reason))
sys.exit(stop.code)
"""


def test_sigterm_closes_a_real_process_gracefully():
    proc = subprocess.Popen(
        [sys.executable, "-I", "-c", DRIVER.format(repo=str(REPO))],
        stdout=subprocess.PIPE,
        text=True,
    )
    assert json.loads(proc.stdout.readline())["event"] == "ready"
    assert json.loads(proc.stdout.readline())["event"] == "tick"
    t0 = time.monotonic()
    proc.send_signal(signal.SIGTERM)
    rest = proc.stdout.read().splitlines()
    assert proc.wait(timeout=10) == 0
    assert time.monotonic() - t0 < 5
    assert json.loads(rest[-1]) == {"event": "exit", "reason": "signal SIGTERM"}


# -- bot.py and xbot.py wired to fakes ---------------------------------------------------


@pytest.fixture
def botmod():
    return pytest.importorskip("live.scale.bot")


class FakeClient:
    def __init__(self):
        self.acts, self.left = [], False
        self.last_server_tick = 123
        self.disconnected_reason = None

    def act(self, kind, data=()):
        self.acts.append((kind, data))

    def leave(self):
        self.left = True


class FakeServer:
    instances: list = []

    def __init__(self, **kw):
        self.kw, self.port, self.pid, self.stopped = kw, kw.get("port") or 35801, 4242, False
        self.proc = type(
            "P", (), {"poll": lambda s: None if not self.stopped else 0, "returncode": 0}
        )()
        FakeServer.instances.append(self)

    def start(self):
        return self

    def log_text(self):
        return '{"ksm_prctl": "ok"}\n'

    def stop(self):
        self.stopped = True


class FakeMem:
    def __init__(self, pid):
        self.pid, self.closed = pid, False

    def characters(self):
        return [(0x1000, 0.0, 0.0)]

    def close(self):
        self.closed = True


def patch_headless(monkeypatch, botmod, client, attempt_results=None):
    FakeServer.instances.clear()
    monkeypatch.setattr(botmod, "PristineServer", FakeServer)
    monkeypatch.setattr(botmod, "ServerMemory", FakeMem)
    monkeypatch.setattr(botmod, "new_client", lambda host, port, name: client)
    monkeypatch.setattr(botmod, "prototype_ids", lambda mem, sym: {"wood": 5})
    monkeypatch.setattr(botmod, "character_inventory", lambda mem, char: {5: 3})
    calls = []

    def fake_mine(c, mem, char, exclude):
        calls.append(list(exclude))
        c.act(1, (1.0, 0.0))
        return {"ok": True, "wood": [3, 4]}

    monkeypatch.setattr(botmod, "mine_nearest_tree", fake_mine)
    return calls


def test_headless_run_sigterm_path(botmod, monkeypatch, tmp_path, capsys):
    client = FakeClient()
    mined = patch_headless(monkeypatch, botmod, client)
    sd = L.Shutdown()
    args = L.parse_bot_args(
        [
            "--mode",
            "headless",
            "--root",
            str(SCRATCH / "unit" / "h"),
            "--name",
            "h",
            "--port",
            "35801",
            "--ksm",
        ]
    )
    threading.Timer(0.6, sd.request, args=(signal.SIGTERM,)).start()
    rc = botmod.run_headless(args, sd)
    lines = [json.loads(x) for x in capsys.readouterr().out.splitlines()]
    assert rc == 0
    assert lines[0]["event"] == "ready"
    assert lines[0]["pids"]["server"] == 4242
    assert lines[0]["ksm"] == "ok"
    assert any(e["event"] == "tick" and e["tick"] == 123 for e in lines)
    assert lines[-1]["event"] == "exit"
    assert lines[-1]["reason"] == "signal SIGTERM"
    assert lines[-1]["close_errors"] == []
    srv = FakeServer.instances[0]
    assert srv.stopped
    assert client.left
    assert srv.kw["launcher_prefix"][-1] == "--"
    assert mined  # the worker ran


def test_headless_exits_nonzero_when_the_server_dies(botmod, monkeypatch, capsys):
    client = FakeClient()
    patch_headless(monkeypatch, botmod, client)
    sd = L.Shutdown()
    args = L.parse_bot_args(
        ["--mode", "headless", "--root", str(SCRATCH / "unit" / "h"), "--port", "35801"]
    )
    threading.Timer(0.6, lambda: setattr(FakeServer.instances[0], "stopped", True)).start()
    rc = botmod.run_headless(args, sd)
    last = json.loads(capsys.readouterr().out.splitlines()[-1])
    assert rc == 1
    assert last["reason"].startswith("server exited")


def test_headless_exits_nonzero_when_disconnected(botmod, monkeypatch, capsys):
    client = FakeClient()
    patch_headless(monkeypatch, botmod, client)
    args = L.parse_bot_args(
        ["--mode", "headless", "--root", str(SCRATCH / "unit" / "h"), "--port", "35801"]
    )
    threading.Timer(0.6, lambda: setattr(client, "disconnected_reason", "timeout")).start()
    assert botmod.run_headless(args, L.Shutdown()) == 1
    assert json.loads(capsys.readouterr().out.splitlines()[-1])["reason"] == "disconnected: timeout"


def test_headless_seconds_ends_cleanly(botmod, monkeypatch, capsys):
    patch_headless(monkeypatch, botmod, FakeClient())
    args = L.parse_bot_args(
        [
            "--mode",
            "headless",
            "--root",
            str(SCRATCH / "unit" / "h"),
            "--port",
            "35801",
            "--seconds",
            "0.5",
        ]
    )
    assert botmod.run_headless(args, L.Shutdown()) == 0
    assert json.loads(capsys.readouterr().out.splitlines()[-1])["reason"] == "seconds elapsed"


def test_headless_startup_failure_is_reported(botmod, monkeypatch, capsys):
    patch_headless(monkeypatch, botmod, FakeClient())

    def broken(host, port, name):
        raise RuntimeError("join timed out")

    monkeypatch.setattr(botmod, "new_client", broken)
    args = L.parse_bot_args(
        ["--mode", "headless", "--root", str(SCRATCH / "unit" / "h"), "--port", "35801"]
    )
    assert botmod.run_headless(args, L.Shutdown()) == 1
    out = [json.loads(x) for x in capsys.readouterr().out.splitlines()]
    assert out == [{"event": "exit", "reason": "RuntimeError: join timed out", "close_errors": []}]
    assert FakeServer.instances[0].stopped


def test_client_run_walks_and_closes_on_sigterm(botmod, monkeypatch, capsys):
    client = FakeClient()
    monkeypatch.setattr(botmod, "new_client", lambda host, port, name: client)
    monkeypatch.setattr(L, "SQUARE_LEG_S", 0.3)
    botmod.L.SQUARE_LEG_S = 0.3
    sd = L.Shutdown()
    args = L.parse_bot_args(["--mode", "client", "--port", "35802", "--name", "c"])
    threading.Timer(0.5, sd.request, args=(signal.SIGTERM,)).start()
    rc = botmod.run_client(args, sd)
    lines = [json.loads(x) for x in capsys.readouterr().out.splitlines()]
    assert rc == 0
    assert client.left
    assert lines[0]["pids"]["server"] is None
    assert lines[0]["port"] == 35802
    assert lines[-1]["reason"] == "signal SIGTERM"
    kinds = [k for k, _ in client.acts]
    assert kinds[0] != kinds[1]  # StartWalking, then StopWalking


def test_client_run_reports_a_failed_join(botmod, monkeypatch, capsys):
    def broken(host, port, name):
        raise OSError("refused")

    monkeypatch.setattr(botmod, "new_client", broken)
    args = L.parse_bot_args(["--mode", "client", "--port", "35802"])
    assert botmod.run_client(args, L.Shutdown()) == 1
    assert "refused" in json.loads(capsys.readouterr().out)["reason"]


def test_client_run_notices_a_dead_connection(botmod, monkeypatch, capsys):
    client = FakeClient()
    monkeypatch.setattr(botmod, "new_client", lambda host, port, name: client)
    args = L.parse_bot_args(["--mode", "client", "--port", "35802"])
    threading.Timer(0.4, lambda: setattr(client, "disconnected_reason", "lost")).start()
    assert botmod.run_client(args, L.Shutdown()) == 1
    assert "disconnected: lost" in capsys.readouterr().out


def test_wait_character_gives_up(botmod, monkeypatch):
    class NoChars(FakeMem):
        def characters(self):
            return []

    sd = L.Shutdown()
    sd.request()
    no_chars = NoChars(1)
    with pytest.raises(RuntimeError, match="no character"):
        botmod.wait_character(no_chars, sd)
    assert botmod.wait_character(FakeMem(1), L.Shutdown()) == 0x1000


def test_attempt_without_a_character(botmod):
    class NoChars(FakeMem):
        def characters(self):
            return []

    attempt = botmod.make_attempt(FakeClient(), NoChars(1), {})
    assert attempt([]) == {"ok": False, "why": "no character"}


def test_main_dispatches_on_mode(botmod, monkeypatch):
    seen = []
    monkeypatch.setattr(botmod, "run_client", lambda a, s: seen.append(("client", a.port)) or 0)
    monkeypatch.setattr(botmod, "run_headless", lambda a, s: seen.append(("headless", a.port)) or 0)
    monkeypatch.setattr(L.Shutdown, "install", lambda self, sig=None: None)
    assert botmod.main(["--mode", "client", "--port", "35802"]) == 0
    assert (
        botmod.main(["--mode", "headless", "--root", str(SCRATCH / "u" / "h"), "--port", "35803"])
        == 0
    )
    assert seen == [("client", 35802), ("headless", 35803)]


def test_bot_log_goes_to_stderr(botmod, capsys):
    botmod.log_err("hello")
    cap = capsys.readouterr()
    assert cap.out == ""
    assert cap.err == "hello\n"


# -- xbot ---------------------------------------------------------------------------------


@pytest.fixture
def xbotmod():
    return pytest.importorskip("live.scale.xbot")


class FakeProc:
    def __init__(self, pid):
        self.pid, self.dead = pid, False

    def poll(self):
        return 0 if self.dead else None


class FakeSession:
    """A GameSession stand-in: boots after `boot_s`, records input and stop()."""

    instances: list = []
    boot_error: str | None = None

    def __init__(
        self, workdir, save=None, display=":99", size=(1280, 720), fbdir=None, autosave_minutes=2
    ):
        self.workdir, self.display, self.size = Path(workdir), display, size
        self.autosave_minutes = autosave_minutes
        self.xvfb = self.game = None
        self.boot_timings = {"xvfb": 0.1}
        self.calls, self.stops = [], 0
        FakeSession.instances.append(self)

    def start(self, timeout=120.0, launcher_prefix=None):
        self.prefix = launcher_prefix
        self.xvfb, self.game = FakeProc(11), FakeProc(12)
        time.sleep(0.1)

    def wait_loaded(self):
        if FakeSession.boot_error:
            raise RuntimeError(FakeSession.boot_error)

    def ensure_ingame(self, probes=None):
        self.probes = probes

    def stop(self):
        self.stops += 1
        for p in (self.game, self.xvfb):
            if p:
                p.dead = True

    def hold(self, key, seconds):
        self.calls.append(("hold", key))

    def mouse_move(self, x, y):
        self.calls.append(("move", x, y))

    def mouse_down(self, b):
        self.calls.append(("down", b))

    def mouse_up(self, b):
        self.calls.append(("up", b))


def xbot_args(tmp_name="x", extra=()):
    return L.parse_xbot_args(
        [
            "--display",
            ":290",
            "--root",
            str(SCRATCH / "unit" / tmp_name),
            "--name",
            "x",
            "--save",
            str(SCRATCH / "unit" / "t.zip"),
            *extra,
        ]
    )


def test_xbot_run_boots_cycles_and_closes_on_sigterm(xbotmod, monkeypatch, capsys):
    monkeypatch.setattr(FakeSession, "instances", [])
    monkeypatch.setattr(FakeSession, "boot_error", None)
    monkeypatch.setattr(xbotmod, "GameSession", FakeSession)
    monkeypatch.setattr(L, "XBOT_CYCLE", (("hold", "d", 0.0), ("idle", None, 0.1)))
    sd = L.Shutdown()
    threading.Timer(0.7, sd.request, args=(signal.SIGTERM,)).start()
    rc = xbotmod.run_xbot(xbot_args(extra=["--ksm"]), sd)
    lines = [json.loads(x) for x in capsys.readouterr().out.splitlines()]
    game = FakeSession.instances[0]
    assert rc == 0
    assert game.stops >= 1
    assert lines[0]["event"] == "ready"
    assert set(lines[0]["pids"]) == {"xvfb", "game", "bot"}
    assert lines[0]["pids"]["game"] == 12
    assert game.prefix[-1] == "--"
    assert game.probes == ((850, 52), (400, 316), (560, 316))
    assert game.autosave_minutes == 1
    assert game.size == (960, 540)
    tick = next(e for e in lines if e["event"] == "tick")
    assert tick["autosaves"] == 0
    assert tick["ticks_per_autosave"] == 3600
    assert lines[-1] == {"event": "exit", "reason": "signal SIGTERM", "errors": []}
    assert ("hold", "d") in game.calls


def test_xbot_game_exit_is_a_failure(xbotmod, monkeypatch, capsys):
    monkeypatch.setattr(FakeSession, "instances", [])
    monkeypatch.setattr(FakeSession, "boot_error", None)
    monkeypatch.setattr(xbotmod, "GameSession", FakeSession)
    threading.Timer(0.6, lambda: FakeSession.instances[0].game.__setattr__("dead", True)).start()
    rc = xbotmod.run_xbot(xbot_args(), L.Shutdown())
    assert rc == 1
    assert json.loads(capsys.readouterr().out.splitlines()[-1])["reason"] == "game exited"


def test_xbot_xvfb_exit_is_a_failure(xbotmod, monkeypatch, capsys):
    monkeypatch.setattr(FakeSession, "instances", [])
    monkeypatch.setattr(FakeSession, "boot_error", None)
    monkeypatch.setattr(xbotmod, "GameSession", FakeSession)
    threading.Timer(0.6, lambda: FakeSession.instances[0].xvfb.__setattr__("dead", True)).start()
    assert xbotmod.run_xbot(xbot_args(), L.Shutdown()) == 1
    assert json.loads(capsys.readouterr().out.splitlines()[-1])["reason"] == "Xvfb exited"


def test_xbot_boot_failure_stops_the_game(xbotmod, monkeypatch, capsys):
    monkeypatch.setattr(FakeSession, "instances", [])
    monkeypatch.setattr(FakeSession, "boot_error", "map never finished loading")
    monkeypatch.setattr(xbotmod, "GameSession", FakeSession)
    rc = xbotmod.run_xbot(xbot_args(), L.Shutdown())
    out = json.loads(capsys.readouterr().out.splitlines()[-1])
    assert rc == 1
    assert "boot failed" in out["reason"]
    assert "never finished" in out["reason"]
    assert FakeSession.instances[0].stops == 1


def test_xbot_sigterm_during_boot(xbotmod, monkeypatch, capsys):
    monkeypatch.setattr(FakeSession, "instances", [])
    monkeypatch.setattr(FakeSession, "boot_error", None)
    monkeypatch.setattr(xbotmod, "GameSession", FakeSession)
    sd = L.Shutdown()
    sd.request(signal.SIGTERM)
    rc = xbotmod.run_xbot(xbot_args(), sd)
    lines = [json.loads(x) for x in capsys.readouterr().out.splitlines()]
    assert rc == 0
    assert [e["event"] for e in lines] == ["exit"]
    assert FakeSession.instances[0].stops >= 2


def test_xbot_main_installs_the_handlers(xbotmod, monkeypatch, capsys):
    installed = []
    monkeypatch.setattr(L.Shutdown, "install", lambda self, sig=None: installed.append(1))
    monkeypatch.setattr(xbotmod, "run_xbot", lambda args, sd: 0)
    rc = xbotmod.main(
        [
            "--display",
            ":290",
            "--root",
            str(SCRATCH / "u" / "x"),
            "--name",
            "x",
            "--save",
            str(SCRATCH / "u" / "t.zip"),
        ]
    )
    assert rc == 0
    assert installed == [1]


def test_final_exit_event_survives_a_worker_counter_named_errors():
    ev = L.final_exit_event("signal SIGTERM", {"wood": 5, "errors": 2, "trees": 0}, ["x"])
    assert ev == {
        "event": "exit",
        "reason": "signal SIGTERM",
        "wood": 5,
        "errors": 2,
        "close_errors": ["x"],
    }


def test_host_must_be_loopback_or_private():
    for ok in ("127.0.0.1", "192.168.1.148", "10.0.0.7", "172.16.0.1"):
        assert L.local_address(ok) == ok
    for bad in (
        "8.8.8.8",
        "169.254.169.254",
        "0.0.0.0",
        "999.0.0.1",
        "0127.0.0.1",
        "::1",
        "example.com",
        "http://127.0.0.1",
        "",
        "127.0.0.1; ls",
    ):
        with pytest.raises(argparse.ArgumentTypeError):
            L.local_address(bad)


def test_headless_worker_ends_quietly_when_the_tree_loop_stops(botmod, monkeypatch):
    def stopped(*args, **kwargs):
        raise L.Stopped

    monkeypatch.setattr(L, "tree_loop", stopped)
    state: dict = {}
    botmod.headless_worker(FakeClient(), FakeMem(1), L.Shutdown(), state)
    assert "worker_died" not in state


def test_headless_worker_records_why_it_died(botmod, monkeypatch, capsys):
    def broken(*args, **kwargs):
        raise ValueError("no trees left")

    monkeypatch.setattr(L, "tree_loop", broken)
    state: dict = {}
    botmod.headless_worker(FakeClient(), FakeMem(1), L.Shutdown(), state)
    assert state["worker_died"] == "ValueError: no trees left"
    assert "[bot] worker died: ValueError: no trees left" in capsys.readouterr().err
