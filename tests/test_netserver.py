"""Offline checks of the pristine-server launcher's pure parts (the real server is -m game)."""

import contextlib
import ipaddress

from live import netserver


def test_lan_address_is_a_unicast_ipv4():
    addr = ipaddress.ip_address(netserver.lan_address())
    assert addr.version == 4 and not addr.is_multicast and not addr.is_unspecified


def test_server_settings_are_a_private_bot_server():
    s = netserver.server_settings("x")
    assert s["require_user_verification"] is False
    assert s["auto_pause"] is False
    assert s["visibility"] == {"public": False, "lan": False}


def test_bind_address_is_passed_to_the_server(tmp_path, monkeypatch):
    seen = {}

    class Boom(RuntimeError):
        pass

    def fake_popen(cmd, **kw):
        seen["cmd"] = cmd
        raise Boom

    monkeypatch.setattr(netserver.subprocess, "Popen", fake_popen)
    monkeypatch.setattr(netserver, "ensure_template", lambda root, seed: tmp_path / "t.zip")
    (tmp_path / "t.zip").write_bytes(b"zip")
    srv = netserver.PristineServer(root=tmp_path, name="n", port=34999, bind="192.0.2.7")
    with contextlib.suppress(Boom):
        srv.start()
    cmd = seen["cmd"]
    assert cmd[cmd.index("--bind") + 1] == "192.0.2.7"
    assert cmd[cmd.index("--port") + 1] == "34999"
    assert "--use-server-whitelist" not in cmd


def test_whitelist_writes_json_and_passes_server_flags(tmp_path, monkeypatch):
    import json
    from pathlib import Path

    seen = {}

    class Boom(RuntimeError):
        pass

    def fake_popen(cmd, **kw):
        seen["cmd"] = cmd
        raise Boom

    monkeypatch.setattr(netserver.subprocess, "Popen", fake_popen)
    monkeypatch.setattr(netserver, "ensure_template", lambda root, seed: tmp_path / "t.zip")
    (tmp_path / "t.zip").write_bytes(b"zip")
    srv = netserver.PristineServer(
        root=tmp_path, name="wl", port=39625, whitelist=["netbot", "owner"]
    )
    with contextlib.suppress(Boom):
        srv.start()
    cmd = seen["cmd"]
    assert "--use-server-whitelist" in cmd
    wl_path = Path(cmd[cmd.index("--server-whitelist") + 1])
    assert json.loads(wl_path.read_text()) == ["netbot", "owner"]
