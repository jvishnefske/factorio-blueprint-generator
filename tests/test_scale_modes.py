from __future__ import annotations

import socket
from pathlib import Path

import pytest

from live.scale import modes


def test_pick_port_skips_busy_and_forbidden():
    busy = {35001, 35002}
    assert modes.pick_port(0, free=lambda p: p not in busy) == 35000
    assert modes.pick_port(1, free=lambda p: p not in busy) == 35003
    assert modes.pick_port(0, base=35000, free=lambda p: True) == 35000


def test_pick_port_never_hands_out_the_owners_ports(monkeypatch):
    monkeypatch.setattr(modes, "PORT_BASE", 34190)
    monkeypatch.setattr(modes, "PORT_LAST", 34300)
    assert modes.pick_port(7, base=34190, last=34300, free=lambda p: True) == 34198
    assert modes.pick_port(107, base=34190, last=34300, free=lambda p: True) == 34298


def test_pick_port_range_and_exhaustion():
    with pytest.raises(ValueError, match="leaves"):
        modes.pick_port(0, base=34000, last=35100)
    with pytest.raises(RuntimeError, match="no free UDP port"):
        modes.pick_port(0, base=35990, last=35999, free=lambda p: False)


def test_udp_port_free_reflects_a_real_bind():
    with socket.socket(socket.AF_INET, socket.SOCK_DGRAM) as s:
        s.bind(("127.0.0.1", 0))  # a port held on one interface only is not free either
        port = s.getsockname()[1]
        assert modes.udp_port_free(port) is False
    assert modes.udp_port_free(port) is True


def test_udp_port_free_reads_both_tables(tmp_path: Path):
    header = "  sl  local_address rem_address   st tx_queue rx_queue\n"
    (tmp_path / "udp").write_text(header + "   0: 0100007F:8AE3 00000000:0000 07\n")
    assert modes.udp_port_free(0x8AE3, tmp_path) is False
    assert modes.udp_port_free(0x8AE4, tmp_path) is True  # no udp6 table: IPv4 only
    (tmp_path / "udp6").write_text(
        header + "   0: 00000000000000000000000000000000:8AE4 " + "0" * 32 + ":0000 07\n"
    )
    assert modes.udp_port_free(0x8AE4, tmp_path) is False


def test_pick_display_skips_used():
    assert modes.pick_display(0, set()) == ":200"
    assert modes.pick_display(0, {200, 201}) == ":202"
    assert modes.pick_display(3, {203}) == ":204"
    used = set(range(200, 1300))
    with pytest.raises(RuntimeError):
        modes.pick_display(0, used)


def test_argv_builders():
    h = modes.argv_headless("i001", 35001, Path("/r"), Path("/r/t.zip"), True, python="py")
    assert h[:3] == ["py", "-m", "live.scale.bot"]
    assert h[-1] == "--ksm"
    assert h[h.index("--port") + 1] == "35001"
    assert h[h.index("--template") + 1] == "/r/t.zip"
    assert "--ksm" not in modes.argv_headless("i", 1, Path("/r"), Path("/t"), False)
    c = modes.argv_client("i002", 35000, python="py")
    assert c[c.index("--mode") + 1] == "client"
    assert c[c.index("--host") + 1] == "127.0.0.1"
    x = modes.argv_x11("i003", ":200", Path("/r"), Path("/s.zip"), "960x540", False, python="py")
    assert x[:3] == ["py", "-m", "live.scale.xbot"]
    assert "--ksm" not in x
    assert x[x.index("--display") + 1] == ":200"
    assert x[x.index("--size") + 1] == "960x540"
    assert modes.argv_x11("i", ":1", Path("/r"), Path("/s"), "1x1", True)[-1] == "--ksm"
