"""az/real/rcon.py against a fake RCON server on a local socket."""

from __future__ import annotations

import socket
import threading

import pytest

from az.real import rcon


class FakeServer:
    def __init__(self, password="pw", replies=None, empty_first=False, swallow_first=False):
        self.swallow_first = swallow_first
        self.speed = "1"
        self.password = password
        self.replies = replies or {}
        self.empty_first = empty_first
        self.seen: list[str] = []
        self.srv = socket.socket()
        self.srv.bind(("127.0.0.1", 0))
        self.srv.listen(1)
        self.port = self.srv.getsockname()[1]
        self.thread = threading.Thread(target=self.run, daemon=True)
        self.thread.start()

    def run(self):
        conn, _ = self.srv.accept()
        with conn:
            try:
                while True:
                    pid, kind, body = rcon.read_packet(conn)
                    if kind == rcon.AUTH:
                        if self.empty_first:
                            conn.sendall(rcon.pack(pid, rcon.RESPONSE, ""))
                        ok = body == self.password
                        conn.sendall(rcon.pack(pid if ok else -1, rcon.AUTH_RESPONSE, ""))
                    else:
                        self.seen.append(body)
                        out = self.replies.get(body, "")
                        if body.startswith("/c game.speed ="):
                            if self.swallow_first:  # the achievements warning eats the first /c
                                self.swallow_first = False
                            else:
                                self.speed = body.split("=")[1].strip()
                        elif body == "/c rcon.print(game.speed)" and body not in self.replies:
                            out = self.speed
                        conn.sendall(rcon.pack(pid, rcon.RESPONSE, out))
            except rcon.RconError:
                pass  # the client hung up: this one-connection server is done
        self.srv.close()


def test_pack_layout():
    data = rcon.pack(7, rcon.EXEC, "hi")
    assert data[:4] == (4 + 4 + 2 + 2).to_bytes(4, "little")
    assert data.endswith(b"hi\x00\x00")


def test_auth_and_commands():
    fake = FakeServer(replies={"/c rcon.print(game.tick)": "1234\n"})
    with rcon.Rcon("127.0.0.1", fake.port, "pw") as r:
        assert r.tick() == 1234
        r.set_speed(4)
    assert fake.seen == [
        "/c rcon.print(game.tick)",
        "/c game.speed = 4",
        "/c rcon.print(game.speed)",
    ]


def test_empty_response_before_auth_is_tolerated():
    fake = FakeServer(empty_first=True)
    with rcon.Rcon("127.0.0.1", fake.port, "pw"):
        pass


def test_wrong_password_refused():
    fake = FakeServer(password="right")
    with pytest.raises(rcon.RconError, match="refused"):
        rcon.Rcon("127.0.0.1", fake.port, "wrong")


def test_researched_parses_true_false_and_rejects_bad_names():
    cmd = "/c rcon.print(tostring(game.forces.player.technologies['automation'].researched))"
    fake = FakeServer(replies={cmd: "true\n"})
    with rcon.Rcon("127.0.0.1", fake.port, "pw") as r:
        assert r.researched("automation") is True
        with pytest.raises(ValueError):
            r.researched("x'] = nil --")


def test_set_speed_bounds():
    fake = FakeServer()
    with rcon.Rcon("127.0.0.1", fake.port, "pw") as r:
        with pytest.raises(ValueError):
            r.set_speed(0)
        with pytest.raises(ValueError):
            r.set_speed(1000)


def test_server_hanging_up_is_an_error():
    s = socket.socket()
    s.bind(("127.0.0.1", 0))
    s.listen(1)
    port = s.getsockname()[1]

    def accept_and_close():
        c, _ = s.accept()
        c.close()

    threading.Thread(target=accept_and_close, daemon=True).start()
    with pytest.raises(rcon.RconError):
        rcon.Rcon("127.0.0.1", port, "pw")
    s.close()


def test_bad_packet_size_is_an_error():
    a, b = socket.socketpair()
    b.sendall((3).to_bytes(4, "little") + b"abc")
    with pytest.raises(rcon.RconError, match="size"):
        rcon.read_packet(a)


def test_set_speed_repeats_the_swallowed_first_console_command():
    fake = FakeServer(swallow_first=True)
    with rcon.Rcon("127.0.0.1", fake.port, "pw") as r:
        r.set_speed(8)
    assert fake.speed == "8" and fake.seen.count("/c game.speed = 8") == 2


def test_set_speed_gives_up_when_it_never_takes_effect():
    fake = FakeServer(replies={"/c rcon.print(game.speed)": "not a number"})
    fake.swallow_first = True
    with (
        rcon.Rcon("127.0.0.1", fake.port, "pw") as r,
        pytest.raises(rcon.RconError, match="did not become"),
    ):
        r.set_speed(8, tries=2)
