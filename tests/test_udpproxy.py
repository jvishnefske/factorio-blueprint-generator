"""live/udpproxy.py: capture format and a real relay over localhost sockets."""

from __future__ import annotations

import socket
import threading

import pytest

from live import udpproxy as U


def test_capture_round_trip(tmp_path):
    ds = [U.Datagram(1.5, U.C2S, 4000, b"abc"), U.Datagram(2.0, U.S2C, 4000, b"")]
    path = tmp_path / "x.fcap"
    U.write_capture(path, ds)
    assert list(U.read_capture(path)) == ds
    assert ds[0].arrow == "C>S" and ds[1].arrow == "S>C"


def test_capture_errors():
    with pytest.raises(ValueError):
        list(U.parse_capture(b"nope"))
    rec = U.encode_record(U.Datagram(0.0, 0, 1, b"abcd"))
    with pytest.raises(ValueError):
        list(U.parse_capture(U.MAGIC + rec[:5]))
    with pytest.raises(ValueError):
        list(U.parse_capture(U.MAGIC + rec[:-1]))


def test_hostport():
    assert U._hostport("10.0.0.1:5") == ("10.0.0.1", 5)
    assert U._hostport(":7") == ("127.0.0.1", 7)


def test_proxy_relays_and_records(tmp_path):
    server = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
    server.bind(("127.0.0.1", 0))
    server.settimeout(5)
    out = tmp_path / "cap.fcap"
    proxy = U.Proxy(("127.0.0.1", 0), server.getsockname(), out)
    listen = proxy.front.getsockname()
    t = threading.Thread(target=proxy.run, kwargs={"duration": 5.0})
    t.start()
    client = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
    client.settimeout(5)
    try:
        client.sendto(b"hello", listen)
        cport = client.getsockname()[1]
        data, peer = server.recvfrom(100)
        assert data == b"hello"
        server.sendto(b"world", peer)
        data, _ = client.recvfrom(100)
        assert data == b"world"
    finally:
        proxy.running = False
        t.join()
        client.close()
        server.close()
    recs = list(U.read_capture(out))
    assert [(r.direction, r.data) for r in recs] == [(U.C2S, b"hello"), (U.S2C, b"world")]
    assert recs[0].client_port == recs[1].client_port == cport


def test_main_runs_for_duration(tmp_path, capsys, monkeypatch):
    monkeypatch.chdir(tmp_path)  # the capture must go in the checkout or the cwd
    out = tmp_path / "m.fcap"
    assert (
        U.main(["--listen", "0", "--server", "127.0.0.1:9", "--out", str(out), "--duration", "0.2"])
        == 0
    )
    assert out.read_bytes() == U.MAGIC
    assert "c2s=0 s2c=0" in capsys.readouterr().out
