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
        s.bind(("0.0.0.0", 0))
        port = s.getsockname()[1]
        assert modes.udp_port_free(port) is False
    assert modes.udp_port_free(port) is True


def test_pick_display_skips_used():
    assert modes.pick_display(0, set()) == ":200"
    assert modes.pick_display(0, {200, 201}) == ":202"
    assert modes.pick_display(3, {203}) == ":204"
    with pytest.raises(RuntimeError):
        modes.pick_display(0, set(range(200, 1300)))


def test_x_displays_in_use(tmp_path):
    for n in ("X0", "X1024", "X200", "Xfoo", "notx", "X"):
        (tmp_path / n).touch()
    assert modes.x_displays_in_use(str(tmp_path)) == {0, 1024, 200}
    assert modes.x_displays_in_use(str(tmp_path / "missing")) == set()


def test_argv_builders():
    h = modes.argv_headless("i001", 35001, Path("/r"), Path("/r/t.zip"), True, python="py")
    assert h[:3] == ["py", "-m", "live.scale.bot"] and h[-1] == "--ksm"
    assert h[h.index("--port") + 1] == "35001" and h[h.index("--template") + 1] == "/r/t.zip"
    assert "--ksm" not in modes.argv_headless("i", 1, Path("/r"), Path("/t"), False)
    c = modes.argv_client("i002", 35000, python="py")
    assert c[c.index("--mode") + 1] == "client" and c[c.index("--host") + 1] == "127.0.0.1"
    x = modes.argv_x11("i003", ":200", Path("/r"), Path("/s.zip"), "960x540", False, python="py")
    assert x[:3] == ["py", "-m", "live.scale.xbot"] and "--ksm" not in x
    assert x[x.index("--display") + 1] == ":200" and x[x.index("--size") + 1] == "960x540"
    assert modes.argv_x11("i", ":1", Path("/r"), Path("/s"), "1x1", True)[-1] == "--ksm"
