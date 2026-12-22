"""Unit tests for the headless server wrapper (live/headless_server.py), without a game.

The real server is exercised by tests/test_headless_game.py (marked ``game``).
Here: the confinement rules that keep console-tainted saves away from the
achievements-enabled ones, and the console conversation against a fake process.
"""

import json
import re
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from live import headless_server as hs  # noqa: E402


@pytest.fixture
def root(tmp_path, monkeypatch) -> Path:
    monkeypatch.setenv(hs.ROOT_ENV, str(tmp_path / "hb"))
    monkeypatch.delenv("FBOT_RUNS", raising=False)
    return hs.default_root()


# -- confinement ---------------------------------------------------------------------


def test_the_default_root_is_its_own_tree_not_the_live_runs(monkeypatch):
    monkeypatch.delenv(hs.ROOT_ENV, raising=False)
    default = hs.default_root()
    assert default.name == "fbot-headless-backend"
    for bad in hs.forbidden_roots():
        assert default != bad and bad not in default.parents and default not in bad.parents


def test_the_root_can_be_moved_with_the_environment(root, tmp_path):
    assert root == (tmp_path / "hb").resolve()


def test_paths_under_the_root_are_confined_and_resolved(root):
    inside = root / "runs" / "a" / ".." / "b"
    assert hs.assert_confined(inside) == (root / "runs" / "b").resolve()
    assert hs.assert_confined(root) == root


@pytest.mark.parametrize(
    "where",
    [
        "~/.factorio/saves/x.zip",  # the real game: achievements-enabled play
        "~/.factorio",
        "~/.hermes/cache/scratch/fbot/runs/run-1/saves",  # the live bot's runs
        "~/.hermes/cache/scratch/fbot-speedtrack/track",  # the speed-track library
        "/tmp/not-under-the-root",
    ],
)
def test_paths_that_are_not_ours_are_refused(root, where):
    with pytest.raises(hs.HeadlessError):
        hs.assert_confined(Path(where).expanduser(), root)


def test_a_root_placed_over_live_saves_is_refused(monkeypatch):
    monkeypatch.setenv(hs.ROOT_ENV, str(Path.home() / ".factorio" / "headless"))
    with pytest.raises(hs.HeadlessError, match="achievements-enabled"):
        hs.assert_confined(hs.default_root())


def test_the_runs_directory_named_by_the_environment_is_forbidden_too(monkeypatch, tmp_path):
    live = tmp_path / "live-runs"
    monkeypatch.setenv("FBOT_RUNS", str(live))
    monkeypatch.setenv(hs.ROOT_ENV, str(live / "inside"))
    assert live.resolve() in hs.forbidden_roots()
    with pytest.raises(hs.HeadlessError):
        hs.assert_confined(live / "inside" / "x")


def test_a_run_directory_is_marked_console_tainted(root):
    run = hs.new_run_dir(root, stamp="t1")
    assert run == root / "runs" / "run-t1" and (run / "saves").is_dir()
    assert "achievements are OFF" in (run / "TAINTED.txt").read_text()
    with pytest.raises(FileExistsError):
        hs.new_run_dir(root, stamp="t1")  # a run directory is never reused


def test_the_template_save_is_made_once_and_never_booted(root, monkeypatch):
    calls = []

    def fake_run(cmd, **kw):
        calls.append(cmd)
        Path(cmd[cmd.index("--create") + 1]).write_bytes(b"zip")
        return type("P", (), {"returncode": 0, "stdout": "", "stderr": ""})()

    monkeypatch.setattr(hs.subprocess, "run", fake_run)
    save = hs.ensure_base_save(root, seed=7)
    assert save == root / "base" / "bench-7.zip" and save.read_bytes() == b"zip"
    assert json.loads((root / "base" / "map-gen-settings.json").read_text()) == {"seed": 7}
    assert "--start-server" not in calls[0]
    assert hs.ensure_base_save(root, seed=7) == save and len(calls) == 1  # cached


def test_a_failed_create_is_reported(root, monkeypatch):
    monkeypatch.setattr(
        hs.subprocess,
        "run",
        lambda *a, **k: type("P", (), {"returncode": 1, "stdout": "boom", "stderr": ""})(),
    )
    with pytest.raises(hs.HeadlessError, match="--create failed"):
        hs.ensure_base_save(root, seed=8)


def test_free_udp_port_is_bindable():
    assert 1024 < hs.free_udp_port() < 65536


# -- the console -----------------------------------------------------------------------------


class FakeProc:
    """Stands in for the server process: answers `/c` lines by writing the result file."""

    returncode = None

    def __init__(self, server: hs.HeadlessServer, ignore_first=True, fail_with=None, ticks=None):
        self.server = server
        self.sent: list[str] = []
        self.ignore_first = ignore_first
        self.fail_with = fail_with
        self.stdin = self
        self.ticks = ticks

    def poll(self):
        return self.returncode

    def flush(self):
        pass

    def write(self, data: bytes):
        line = data.decode()
        self.sent.append(line)
        if self.ignore_first and len(self.sent) == 1:
            # the achievements warning: the first command is not run
            with self.server.stdout_log.open("a") as log:
                log.write(f"[WARNING] Using Lua console commands ... {hs.REPEAT_MARKER}.\n")
            return
        if self.fail_with:
            with self.server.stdout_log.open("a") as log:
                log.write(f"... Cannot execute command. Error: {self.fail_with}\n")
            return
        name = re.search(r'write_file\("(q\d+\.json)"', line).group(1)
        self.server.script_output.mkdir(parents=True, exist_ok=True)
        (self.server.script_output / name).write_text(json.dumps({"echo": len(self.sent)}))


@pytest.fixture
def server(root, tmp_path) -> hs.HeadlessServer:
    run = hs.new_run_dir(root, stamp="srv")
    srv = hs.HeadlessServer(run, tmp_path / "template.zip", port=34999)
    srv.stdout_log.write_text("boot\n")
    return srv


def test_the_first_query_is_sent_twice_and_later_ones_once(server):
    server.proc = FakeProc(server)
    assert server.query("R.a = 1") == {"echo": 2}
    assert len(server.proc.sent) == 2 and server.proc.sent[0] == server.proc.sent[1]
    assert server.query("R.b = 2") == {"echo": 3}
    assert len(server.proc.sent) == 3
    line = server.proc.sent[0]
    assert line.startswith("/c local R = {} ") and line.endswith("\n") and line.count("\n") == 1


def test_a_save_that_is_already_tainted_runs_the_first_query_once(server):
    # A checkpoint save already saw console use: the server runs the first
    # command at once, and sending it twice would run it twice.
    server.proc = FakeProc(server, ignore_first=False)
    assert server.query("R.a = 1") == {"echo": 1}
    assert server.query("R.b = 2") == {"echo": 2}
    assert len(server.proc.sent) == 2 and server.proc.sent[0] != server.proc.sent[1]


def test_a_reply_file_is_consumed(server):
    server.proc = FakeProc(server, ignore_first=False)
    server.query("R.a = 1")
    assert not list(server.script_output.glob("q*.json"))


def test_a_lua_error_is_raised_from_the_consoles_own_message(server):
    server.proc = FakeProc(server, ignore_first=False, fail_with="attempt to index nil")
    with pytest.raises(hs.HeadlessError, match="attempt to index nil"):
        server.query("R.a = nil.x", timeout=2)


def test_an_unanswered_query_times_out_with_the_log_path(server):
    server.proc = FakeProc(server)
    server._tainted = True  # so the only send is the ignored one
    with pytest.raises(hs.HeadlessError, match="no answer"):
        server.query("R.a = 1", timeout=0.05)


def test_a_dead_server_is_an_error_not_a_hang(server):
    proc = FakeProc(server)
    proc.returncode = 1
    server.proc = proc
    with pytest.raises(hs.HeadlessError, match="not running"):
        server.query("R.a = 1")
    server.proc = None
    with pytest.raises(hs.HeadlessError, match="not running"):
        server.query("R.a = 1")


def test_a_server_that_dies_mid_query_is_reported(server):
    proc = FakeProc(server, ignore_first=True)
    server.proc = proc
    server._tainted = True

    class Dies(FakeProc):
        def write(self, data):
            self.returncode = 3

    dying = Dies(server)
    server.proc = dying
    with pytest.raises(hs.HeadlessError, match="exited"):
        server.query("R.a = 1", timeout=2)


def test_a_half_written_reply_is_waited_out(server):
    class Slow(FakeProc):
        def write(self, data):
            name = re.search(r'write_file\("(q\d+\.json)"', data.decode()).group(1)
            self.server.script_output.mkdir(parents=True, exist_ok=True)
            (self.server.script_output / name).write_text('{"a": ')  # torn

    server.proc = Slow(server)
    server._tainted = True
    with pytest.raises(hs.HeadlessError, match="no answer"):
        server.query("R.a = 1", timeout=0.05)


def test_run_ticks_steps_the_game_and_reports_what_ran(server, monkeypatch):
    replies = iter([{}, {"tick": 100, "left": 40}, {"tick": 160, "left": 0}])
    seen = []
    monkeypatch.setattr(server, "query", lambda lua, **k: seen.append(lua) or next(replies))
    server.tick = 100
    assert server.run_ticks(60) == 60
    assert "game.ticks_to_run = 60" in seen[0] and server.tick == 160
    assert server.run_ticks(0) == 0 and len(seen) == 3


def test_run_ticks_that_a_script_cut_short_report_the_short_count(server, monkeypatch):
    replies = iter([{}, {"tick": 112, "left": 0}])
    monkeypatch.setattr(server, "query", lambda lua, **k: next(replies))
    server.tick = 100
    assert server.run_ticks(5000) == 12


def test_run_ticks_gives_up_on_a_game_that_never_finishes(server, monkeypatch):
    monkeypatch.setattr(server, "query", lambda lua, **k: {"tick": 5, "left": 9})
    with pytest.raises(hs.HeadlessError, match="did not finish"):
        server.run_ticks(10, timeout=0.01)


def test_start_boots_the_copy_not_the_template(server, monkeypatch, tmp_path):
    server.template.write_bytes(b"template")
    booted = {}

    class Proc(FakeProc):
        def wait(self, timeout=None):
            return 0

    def fake_start(save, workdir, port, die_with_parent=False):
        booted.update(save=save, workdir=workdir, port=port, die=die_with_parent)
        return Proc(server, ignore_first=True), server.stdout_log

    monkeypatch.setattr(hs.oracle, "start_server", fake_start)
    monkeypatch.setattr(hs.oracle, "wait_in_game", lambda *a, **k: None)
    monkeypatch.setattr(hs.oracle, "stop_server", lambda proc: booted.update(stopped=True))
    monkeypatch.setattr(server, "query", lambda lua, **k: {"tick": 35})
    with server.start() as running:
        assert running is server
        assert booted["save"] == server.save != server.template
        assert booted["port"] == 34999 and booted["workdir"] == server.run_dir
        assert server.save.read_bytes() == b"template"  # a copy, byte for byte
        assert server.tick == 35  # where the game was when we took it over
    assert booted["stopped"] and server.proc is None
    assert server.template.read_bytes() == b"template"


def test_a_failed_boot_stops_the_server(server, monkeypatch):
    server.template.write_bytes(b"x")
    stopped = []
    monkeypatch.setattr(
        hs.oracle, "start_server", lambda *a, **k: (FakeProc(server), server.stdout_log)
    )
    monkeypatch.setattr(
        hs.oracle, "wait_in_game", lambda *a, **k: (_ for _ in ()).throw(TimeoutError("never"))
    )
    monkeypatch.setattr(hs.oracle, "stop_server", lambda proc: stopped.append(proc))
    with pytest.raises(TimeoutError):
        server.start()
    assert stopped and server.proc is None


def test_the_pid_is_the_server_process(server):
    assert server.pid is None
    server.proc = FakeProc(server)
    server.proc.pid = 4242
    assert server.pid == 4242


class SavingProc(FakeProc):
    """Answers server_save by writing a zip (optionally in two growing chunks)."""

    def __init__(self, server, payload=b"level", corrupt=False, moved=False):
        super().__init__(server, ignore_first=False)
        self.payload = payload
        self.corrupt = corrupt
        self.moved = moved

    def write(self, data: bytes):
        import zipfile

        line = data.decode()
        m = re.search(r'game.server_save\("([\w-]+)"\)', line)
        if m:
            path = self.server.run_dir / "saves" / f"{m.group(1)}.zip"
            if self.corrupt:
                path.write_bytes(b"not a zip")
            else:
                with zipfile.ZipFile(path, "w") as zf:
                    zf.writestr("level.dat0", self.payload)
            name = re.search(r'write_file\("(q\d+\.json)"', line).group(1)
            self.server.script_output.mkdir(parents=True, exist_ok=True)
            tick = self.server.tick + (1 if self.moved else 0)
            (self.server.script_output / name).write_text(json.dumps({"tick": tick}))
            return
        super().write(data)


def test_save_returns_a_verified_zip_at_the_current_tick(server):
    import zipfile

    server.tick = 77
    server.proc = SavingProc(server)
    path = server.save_game("ck-1")
    assert path == server.run_dir / "saves" / "ck-1.zip"
    assert zipfile.ZipFile(path).read("level.dat0") == b"level"


def test_save_refuses_a_bad_name(server):
    with pytest.raises(hs.HeadlessError, match="bad save name"):
        server.save_game('x"); game.print("y')


def test_save_that_never_becomes_a_valid_zip_times_out(server):
    server.proc = SavingProc(server, corrupt=True)
    with pytest.raises(hs.HeadlessError, match="did not appear complete"):
        server.save_game("ck", timeout=0.3)


def test_save_notices_a_game_that_ran_while_saving(server):
    server.proc = SavingProc(server, moved=True)
    with pytest.raises(hs.HeadlessError, match="moved while saving"):
        server.save_game("ck")


def test_save_notices_a_server_that_died(server):
    class Dying(SavingProc):
        def write(self, data):
            super().write(data)
            if b"server_save" in data:
                (self.server.run_dir / "saves" / "ck.zip").unlink()
                self.returncode = 1

    server.proc = Dying(server)
    with pytest.raises(hs.HeadlessError, match="exited while saving"):
        server.save_game("ck")
