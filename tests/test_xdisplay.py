"""Tests for live/xdisplay.py (bot display discovery) and the CLIs that use it.

No X server and no real processes: listings are built by hand, and the
/proc reader runs against a fake /proc tree in tmp_path.
"""

from __future__ import annotations

import io
import os
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "live"))

from live import xclip, xdisplay  # noqa: E402
from live.xdisplay import (  # noqa: E402
    Choice,
    Proc,
    describe,
    find_display,
    pick_display,
    scan_proc,
    xvfb_display,
)

XVFB = "/run/current-system/sw/bin/Xvfb"
GAME = "/nix/store/x-factorio-space-age-2.0.77/bin/.factorio-wrapped"


def xvfb(pid, display, start):
    return Proc(pid, (XVFB, display, "-screen", "0", "1280x720x24"), start)


def game(pid, display, start):
    return Proc(pid, (GAME, "--load-game", "s.zip"), start, display)


# -- parsing ---------------------------------------------------------------------


def test_xvfb_display_reads_the_display_argument():
    assert xvfb_display((XVFB, ":96", "-screen", "0", "1x1x24")) == ":96"
    assert xvfb_display(("Xvfb", "-screen", "0", "1x1x24", ":7")) == ":7"


def test_xvfb_with_no_display_argument_serves_zero():
    assert xvfb_display(("Xvfb",)) == ":0"


def test_other_programs_are_not_servers():
    assert xvfb_display(("/usr/bin/Xwayland", ":1")) is None
    assert xvfb_display(("python", "Xvfb", ":5")) is None
    assert xvfb_display(()) is None


# -- choice ----------------------------------------------------------------------


def test_no_xvfb_means_no_choice():
    assert pick_display([Proc(1, ("bash",), 5), game(2, ":0", 6)]) is None


def test_single_idle_server_is_chosen():
    assert pick_display([xvfb(10, ":98", 100)]) == Choice(":98", (":98",), False)


def test_server_with_factorio_beats_a_newer_idle_one():
    procs = [xvfb(10, ":95", 100), game(11, ":95", 101), xvfb(20, ":97", 500)]
    assert pick_display(procs) == Choice(":95", (":95", ":97"), True)


def test_newest_wins_among_servers_with_factorio():
    # the situation seen live: the M3 lab on :95, a newer speedrun on :96
    procs = [
        xvfb(4065097, ":95", 1000),
        game(4065099, ":95", 1001),
        xvfb(436438, ":96", 9000),
        game(436544, ":96", 9005),
    ]
    assert pick_display(procs) == Choice(":96", (":95", ":96"), True)


def test_factorio_on_the_desktop_display_does_not_count():
    procs = [xvfb(10, ":97", 100), game(11, ":0", 900), xvfb(20, ":98", 50)]
    assert pick_display(procs).display == ":97"  # both idle: newest
    assert pick_display(procs).has_game is False


def test_candidates_sort_numerically():
    procs = [xvfb(1, ":100", 1), xvfb(2, ":95", 2), xvfb(3, ":99", 3)]
    assert pick_display(procs).candidates == (":95", ":99", ":100")


def test_find_display_raises_without_a_server():
    with pytest.raises(RuntimeError, match="pass --display"):
        find_display([])


def test_find_display_uses_the_given_listing():
    assert find_display([xvfb(1, ":95", 1)]).display == ":95"


def test_describe_names_the_others():
    assert describe(Choice(":96", (":96",), True)) == "using display :96 (with Factorio)"
    line = describe(Choice(":96", (":95", ":96"), False))
    assert line.startswith("using display :96 (no Factorio on it)")
    assert "also running: :95" in line


# -- /proc -----------------------------------------------------------------------


def fake_proc(root: Path, pid, argv, start, environ=None, comm="x"):
    d = root / str(pid)
    d.mkdir()
    (d / "cmdline").write_bytes(b"".join(a.encode() + b"\0" for a in argv))
    rest = ["S"] + ["0"] * 18 + [str(start), "0"]  # field 3 .. 23; field 22 = start
    (d / "stat").write_text(f"{pid} ({comm}) {' '.join(rest)}\n")
    if environ is not None:
        (d / "environ").write_bytes(b"".join(v.encode() + b"\0" for v in environ))
    return d


def test_scan_proc_reads_argv_start_and_game_display(tmp_path):
    fake_proc(tmp_path, 10, [XVFB, ":95"], 111)
    fake_proc(tmp_path, 11, [GAME], 222, ["HOME=/h", "DISPLAY=:95"], comm="a (b) c")
    fake_proc(tmp_path, 12, ["bash"], 333, ["DISPLAY=:1"])  # not a game: env unread
    fake_proc(tmp_path, 13, [], 1)  # kernel thread: empty cmdline
    (tmp_path / "self").mkdir()  # not a pid
    procs = {p.pid: p for p in scan_proc(tmp_path)}
    assert set(procs) == {10, 11, 12}
    assert procs[10] == Proc(10, (XVFB, ":95"), 111)
    assert procs[11] == Proc(11, (GAME,), 222, ":95")
    assert procs[12].display is None
    assert pick_display(list(procs.values())) == Choice(":95", (":95",), True)


def test_scan_proc_skips_unreadable_entries(tmp_path):
    fake_proc(tmp_path, 10, [XVFB, ":95"], 1)
    (tmp_path / "11").mkdir()  # vanished between listing and reading
    (tmp_path / "13").symlink_to(tmp_path / "gone")  # stat itself fails
    fake_proc(tmp_path, 12, [GAME], 2)  # game with no readable environ
    procs = {p.pid: p for p in scan_proc(tmp_path)}
    assert set(procs) == {10, 12}
    assert procs[12].display is None


def test_scan_proc_skips_other_users(tmp_path):
    fake_proc(tmp_path, 10, [XVFB, ":95"], 1)
    assert scan_proc(tmp_path, uid=os.getuid() + 1) == []


def test_scan_proc_on_the_real_proc_finds_this_test():
    me = [p for p in scan_proc() if p.pid == os.getpid()]
    assert len(me) == 1 and me[0].start > 0


# -- xclip CLI -------------------------------------------------------------------


class FakeOwner:
    made: list[tuple[str, str]] = []

    def __init__(self, display, text):
        self.data = text.encode()
        FakeOwner.made.append((display, text))

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        pass

    def stats(self):
        return {}


@pytest.fixture
def cli(monkeypatch):
    FakeOwner.made = []
    monkeypatch.setattr(xclip, "ClipboardOwner", FakeOwner)

    def stop(_):
        raise KeyboardInterrupt

    monkeypatch.setattr(xclip.time, "sleep", stop)
    monkeypatch.setattr(xdisplay, "scan_proc", lambda: [xvfb(1, ":96", 5), game(2, ":96", 6)])
    return monkeypatch


def stdin(monkeypatch, text, tty=False):
    s = io.StringIO(text)
    s.isatty = lambda: tty
    monkeypatch.setattr(sys, "stdin", s)


def test_xclip_reads_piped_stdin_and_finds_the_display(cli, capsys):
    stdin(cli, "0eNqBP\n")
    assert xclip.main([]) == 0
    assert FakeOwner.made == [(":96", "0eNqBP")]
    assert "using display :96 (with Factorio)" in capsys.readouterr().out


def test_xclip_explicit_display_and_text_skip_discovery(cli):
    cli.setattr(xdisplay, "scan_proc", lambda: pytest.fail("discovery ran"))
    stdin(cli, "", tty=True)
    assert xclip.main([":97", "--text", "abc"]) == 0
    assert FakeOwner.made == [(":97", "abc")]


def test_xclip_text_file(cli, tmp_path):
    f = tmp_path / "bp.txt"
    f.write_text("0eNfile\n")
    stdin(cli, "", tty=True)
    cli.chdir(tmp_path)  # the text file must lie in the checkout or the cwd
    assert xclip.main(["--text-file", str(f)]) == 0
    assert FakeOwner.made == [(":96", "0eNfile")]


def test_xclip_without_text_on_a_terminal_is_an_error(cli, capsys):
    stdin(cli, "", tty=True)
    with pytest.raises(SystemExit):
        xclip.main([])
    assert "pipe it on stdin" in capsys.readouterr().err


def test_xclip_without_a_display_is_an_error(cli, capsys):
    cli.setattr(xdisplay, "scan_proc", lambda: [])
    stdin(cli, "abc")
    with pytest.raises(SystemExit):
        xclip.main([])
    assert "no bot display found" in capsys.readouterr().err


# -- vncview CLI -----------------------------------------------------------------


@pytest.fixture
def vnc(monkeypatch):
    import vncview

    calls = []

    class Proc_:
        def wait(self):
            raise KeyboardInterrupt

        def terminate(self):
            calls.append("terminate")

    def attach(display, port, view_only):
        calls.append((display, port, view_only))
        return Proc_()

    monkeypatch.setattr(vncview, "attach_vnc", attach)
    monkeypatch.setattr(vncview, "find_display", lambda: Choice(":96", (":95", ":96"), True))
    return vncview, calls


def test_vnc_default_port_follows_the_display():
    import vncview

    assert vncview.default_port(":96") == 5996
    assert vncview.default_port(":99.0") == 5999


def test_vnc_with_no_arguments_finds_display_and_port(vnc, monkeypatch, capsys):
    vncview, calls = vnc
    monkeypatch.setattr(sys, "argv", ["vncview.py"])
    assert vncview.main() == 0
    assert calls == [(":96", 5996, False), "terminate"]
    out = capsys.readouterr().out
    assert "also running: :95" in out and "localhost:5996" in out


def test_vnc_explicit_arguments_are_kept(vnc, monkeypatch):
    vncview, calls = vnc
    monkeypatch.setattr(vncview, "find_display", lambda: pytest.fail("discovery ran"))
    monkeypatch.setattr(sys, "argv", ["vncview.py", "--display", ":97", "--port", "6000"])
    assert vncview.main() == 0
    assert calls[0] == (":97", 6000, False)


def test_vnc_without_a_display_is_an_error(vnc, monkeypatch, capsys):
    vncview, _ = vnc

    def none():
        raise RuntimeError("no bot display found (no Xvfb running): pass --display")

    monkeypatch.setattr(vncview, "find_display", none)
    monkeypatch.setattr(sys, "argv", ["vncview.py"])
    with pytest.raises(SystemExit):
        vncview.main()
    assert "no bot display found" in capsys.readouterr().err


# -- vncview --watch -------------------------------------------------------------


class FakeServer:
    def __init__(self, display):
        self.display = display
        self.code = None
        self.stopped = False

    def poll(self):
        return self.code

    def terminate(self):
        self.code = -15
        self.stopped = True

    def wait(self, timeout=None):
        return self.code


class World:
    """A mutable process listing plus recorders for the watcher's actions."""

    def __init__(self, *procs):
        self.procs = list(procs)
        self.servers: list[FakeServer] = []
        self.viewers: list[FakeServer] = []
        self.logs: list[str] = []
        self.fail = False

    def attach(self, display, port, view_only):
        assert port == 5999 and view_only is False
        if self.fail:
            raise RuntimeError(f"x11vnc exited immediately (is {display} up?)")
        s = FakeServer(display)
        self.servers.append(s)
        return s

    def open_viewer(self, port):
        v = FakeServer(f"viewer:{port}")
        self.viewers.append(v)
        return v

    def watcher(self, **kw):
        import vncview

        return vncview.Watcher(
            scan=lambda: self.procs,
            attach=self.attach,
            open_viewer=self.open_viewer,
            log=lambda m, flush=False: self.logs.append(m),
            **kw,
        )


def test_watch_target_follows_the_bot_display_or_the_pin():
    import vncview

    procs = [xvfb(1, ":95", 1), game(2, ":95", 2), xvfb(3, ":97", 9)]
    assert vncview.watch_target(procs) == ":95"
    assert vncview.watch_target(procs, ":97") == ":97"
    assert vncview.watch_target(procs, ":98") is None
    assert vncview.watch_target([]) is None


def test_watch_waits_then_attaches_when_a_display_appears():
    w = World()
    watcher = w.watcher()
    watcher.step()
    watcher.step()
    assert w.servers == [] and w.logs == ["waiting for a bot display ..."]  # said once
    w.procs = [xvfb(1, ":96", 5)]
    watcher.step()
    watcher.step()  # still alive, same target: nothing to do
    assert [s.display for s in w.servers] == [":96"]
    assert w.logs[-1] == "mirroring :96 on localhost:5999"


def test_watch_reattaches_when_the_display_dies_and_a_new_run_starts():
    w = World(xvfb(1, ":96", 5), game(2, ":96", 6))
    watcher = w.watcher()
    watcher.step()
    first = w.servers[0]
    w.procs = []  # the run ended: Xvfb gone, x11vnc exits with it
    first.code = 1
    watcher.step()
    assert "x11vnc on :96 has exited" in w.logs
    assert w.logs[-1] == "waiting for a bot display ..."
    w.procs = [xvfb(7, ":95", 50), game(8, ":95", 51)]  # next run, other display
    watcher.step()
    assert [s.display for s in w.servers] == [":96", ":95"]
    assert watcher.display == ":95"


def test_watch_switches_to_a_newer_run_while_the_old_one_lives():
    w = World(xvfb(1, ":95", 5), game(2, ":95", 6))
    watcher = w.watcher()
    watcher.step()
    w.procs += [xvfb(3, ":96", 90), game(4, ":96", 91)]
    watcher.step()
    assert w.servers[0].stopped and watcher.display == ":96"
    assert ":96 is now current: leaving :95" in w.logs


def test_watch_pinned_display_reattaches_only_to_that_display():
    w = World(xvfb(1, ":97", 5))
    watcher = w.watcher(pinned=":97")
    watcher.step()
    w.procs = [xvfb(3, ":96", 90), game(4, ":96", 91)]  # :97 gone, a newer run elsewhere
    w.servers[0].code = 1
    watcher.step()
    assert len(w.servers) == 1 and w.logs[-1] == "waiting for display :97 ..."
    w.procs.append(xvfb(5, ":97", 99))
    watcher.step()
    assert [s.display for s in w.servers] == [":97", ":97"]


def test_watch_retries_a_failed_attach():
    w = World(xvfb(1, ":96", 5))
    w.fail = True
    watcher = w.watcher()
    watcher.step()
    assert watcher.server is None and "will retry" in w.logs[-1]
    w.fail = False
    watcher.step()
    assert watcher.display == ":96"


def test_watch_viewer_is_reopened_after_each_attach():
    w = World(xvfb(1, ":96", 5))
    watcher = w.watcher(viewer=True)
    watcher.step()
    assert len(w.viewers) == 1
    w.servers[0].code = 1  # display restarted under the same number
    watcher.step()
    assert len(w.viewers) == 2 and w.viewers[0].stopped
    watcher.close()
    assert w.servers[-1].stopped and w.viewers[-1].stopped


def test_watch_run_stops_cleanly_on_ctrl_c():
    w = World(xvfb(1, ":96", 5))
    watcher = w.watcher()
    ticks = []

    def sleep(s):
        ticks.append(s)
        if len(ticks) == 2:
            raise KeyboardInterrupt

    watcher.run(interval=0.5, sleep=sleep)
    assert ticks == [0.5, 0.5] and w.servers[0].stopped and watcher.server is None


def test_stop_kills_a_server_that_ignores_terminate():
    import subprocess

    import vncview

    class Stubborn(FakeServer):
        def terminate(self):
            pass

        def wait(self, timeout=None):
            if timeout is not None:
                raise subprocess.TimeoutExpired("x11vnc", timeout)
            return self.code

        def kill(self):
            self.code = -9

    s = Stubborn(":96")
    vncview._stop(s, timeout=0.01)
    assert s.code == -9
    vncview._stop(None)  # nothing to stop


def test_vnc_main_watch_mode(monkeypatch, capsys):
    import vncview

    made = {}

    class FakeWatcher:
        def __init__(self, *a):
            made["args"] = a

        def run(self, interval):
            made["interval"] = interval

    monkeypatch.setattr(vncview, "Watcher", FakeWatcher)
    monkeypatch.setattr(sys, "argv", ["vncview.py", "--watch", "--viewer", "--interval", "1"])
    assert vncview.main() == 0
    assert made == {"args": (5999, False, None, True), "interval": 1.0}
    assert "localhost:5999" in capsys.readouterr().out


def test_vnc_viewer_needs_watch(monkeypatch):
    import vncview

    monkeypatch.setattr(sys, "argv", ["vncview.py", "--viewer"])
    with pytest.raises(SystemExit):
        vncview.main()
