"""A minimal Source-RCON client (the protocol Factorio's ``--rcon-port`` speaks).

Used for exactly two things, both flagged **non-pristine** in the episode record because an
RCON command is a console command (it disables achievements and the log audit sees it):
setting ``game.speed`` for iteration, and reading the exact tick a technology finished.
The default (pristine) path never opens this connection.
"""

from __future__ import annotations

import contextlib
import socket
import struct

AUTH = 3
AUTH_RESPONSE = 2
EXEC = 2
RESPONSE = 0
MAX_SPEED = 64.0


class RconError(RuntimeError):
    pass


def pack(packet_id: int, kind: int, body: str) -> bytes:
    payload = struct.pack("<ii", packet_id, kind) + body.encode() + b"\x00\x00"
    return struct.pack("<i", len(payload)) + payload


def _read_exact(sock: socket.socket, n: int) -> bytes:
    buf = b""
    while len(buf) < n:
        try:
            chunk = sock.recv(n - len(buf))
        except OSError as exc:
            raise RconError(f"RCON connection failed: {exc}") from exc
        if not chunk:
            raise RconError("the server closed the RCON connection")
        buf += chunk
    return buf


def read_packet(sock: socket.socket) -> tuple[int, int, str]:
    (size,) = struct.unpack("<i", _read_exact(sock, 4))
    if size < 10 or size > 1 << 20:
        raise RconError(f"bad RCON packet size {size}")
    data = _read_exact(sock, size)
    packet_id, kind = struct.unpack("<ii", data[:8])
    return packet_id, kind, data[8:-2].decode(errors="replace")


class Rcon:
    def __init__(self, host: str, port: int, password: str, timeout: float = 10.0):
        self.sock = socket.create_connection((host, port), timeout=timeout)
        self._next = 1
        try:
            self._auth(password)
        except Exception:
            self.close()
            raise

    def _auth(self, password: str) -> None:
        self.sock.sendall(pack(self._next, AUTH, password))
        want = self._next
        self._next += 1
        for _ in range(3):  # some servers send an empty RESPONSE before the AUTH_RESPONSE
            packet_id, kind, _body = read_packet(self.sock)
            if kind == AUTH_RESPONSE:
                if packet_id != want:
                    raise RconError("RCON authentication refused")
                return
        raise RconError("no RCON authentication answer")

    def command(self, text: str) -> str:
        pid = self._next
        self._next += 1
        self.sock.sendall(pack(pid, EXEC, text))
        packet_id, kind, body = read_packet(self.sock)
        if kind != RESPONSE or packet_id != pid:
            raise RconError(f"unexpected RCON reply (id {packet_id}, type {kind})")
        return body

    def set_speed(self, speed: float, tries: int = 3) -> None:
        """``game.speed = speed`` (a console command: the episode is non-pristine).

        The first ``/c`` of a game only prints the achievements warning and does nothing
        (measured over RCON as in the GUI), so the command is repeated until the speed reads
        back."""
        if not 0.05 <= speed <= MAX_SPEED:
            raise ValueError(f"game speed {speed} outside 0.05..{MAX_SPEED}")
        for _ in range(tries):
            self.command(f"/c game.speed = {speed:g}")
            got = self.command("/c rcon.print(game.speed)").strip()
            try:
                if abs(float(got) - speed) < 1e-6:
                    return
            except ValueError:
                pass  # a reply that is not a number is not the new speed: ask again
        raise RconError(f"game.speed did not become {speed} after {tries} tries")

    def researched(self, tech: str) -> bool:
        """Whether the player force has finished `tech` (exact: read at this tick)."""
        if not tech.replace("-", "").isalnum():
            raise ValueError(f"not a technology name: {tech!r}")
        out = self.command(
            f"/c rcon.print(tostring(game.forces.player.technologies['{tech}'].researched))"
        )
        return out.strip() == "true"

    def tick(self) -> int:
        return int(self.command("/c rcon.print(game.tick)").strip())

    def close(self) -> None:
        with contextlib.suppress(OSError):
            self.sock.close()

    def __enter__(self) -> Rcon:
        return self

    def __exit__(self, *exc) -> None:
        self.close()
