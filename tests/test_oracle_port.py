"""The save-copy server's UDP port (live/oracle.start_server)."""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from live import oracle  # noqa: E402


class FakePopen:
    def __init__(self, cmd, **kw):
        self.cmd = cmd


def _port_of(proc) -> int:
    return int(proc.cmd[proc.cmd.index("--port") + 1])


def test_two_save_copy_servers_on_one_host_do_not_share_a_port(tmp_path, monkeypatch):
    """Two runs dump their autosaves at the same time; on the one fixed port
    the second server exited at once ("factorio exited early (code 1)",
    run-20270101-190121 next to three other runs)."""
    import socket

    monkeypatch.setattr(oracle.subprocess, "Popen", FakePopen)
    # a port held as a running server holds it: the next server's must differ
    with socket.socket(socket.AF_INET, socket.SOCK_DGRAM) as held:
        held.bind(("127.0.0.1", 0))
        proc, log = oracle.start_server(tmp_path / "a.zip", tmp_path)
        assert _port_of(proc) != held.getsockname()[1]
        assert 1024 <= _port_of(proc) <= 65535
    assert log == tmp_path / "server-stdout.log" and (tmp_path / "config.ini").exists()
    assert proc.cmd[proc.cmd.index("--bind") + 1] == "127.0.0.1"


def test_a_reserved_port_is_used_as_given(tmp_path, monkeypatch):
    monkeypatch.setattr(oracle.subprocess, "Popen", FakePopen)
    proc, _ = oracle.start_server(tmp_path / "a.zip", tmp_path, port=36951)
    assert _port_of(proc) == 36951
    # live/netresearch reserves one by setting oracle.PORT for the length of a dump
    monkeypatch.setattr(oracle, "PORT", 34322)
    assert oracle.server_port() == 34322
    proc, _ = oracle.start_server(tmp_path / "a.zip", tmp_path)
    assert _port_of(proc) == 34322
