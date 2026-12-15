"""A logging UDP proxy: records every datagram between game clients and a server.

Used to capture ground truth for live/PROTOCOL.md: the real GUI client joins
``127.0.0.1:<listen>`` and the proxy relays to the real headless server,
writing each datagram with its direction and a timestamp. Pure stdlib.

Each client source address gets its own upstream socket, so the server sees a
distinct peer per client (as it would without the proxy).

Capture file format (``.fcap``), all little-endian:

    header:  b"FCAP1\\n"
    record:  f64 unix-time, u8 direction (0 = client->server, 1 = server->client),
             u16 client-port (the client's source port, to tell clients apart),
             u32 length, then `length` payload bytes

Usage::

    python -m live.udpproxy --listen 34200 --server 127.0.0.1:34197 --out cap.fcap
"""

from __future__ import annotations

import argparse
import selectors
import signal
import socket
import struct
import time
from collections.abc import Iterator
from dataclasses import dataclass
from pathlib import Path

MAGIC = b"FCAP1\n"
_REC = struct.Struct("<dBHI")
C2S = 0
S2C = 1


@dataclass(frozen=True)
class Datagram:
    t: float
    direction: int  # C2S or S2C
    client_port: int
    data: bytes

    @property
    def arrow(self) -> str:
        return "C>S" if self.direction == C2S else "S>C"


def encode_record(d: Datagram) -> bytes:
    return _REC.pack(d.t, d.direction, d.client_port, len(d.data)) + d.data


def read_capture(path: Path | str) -> Iterator[Datagram]:
    """Every datagram in a capture file, in recorded order."""
    raw = Path(path).read_bytes()
    yield from parse_capture(raw)


def parse_capture(raw: bytes) -> Iterator[Datagram]:
    if not raw.startswith(MAGIC):
        raise ValueError("not an FCAP1 capture")
    pos = len(MAGIC)
    while pos < len(raw):
        if pos + _REC.size > len(raw):
            raise ValueError(f"truncated record header at {pos}")
        t, direction, port, n = _REC.unpack_from(raw, pos)
        pos += _REC.size
        if pos + n > len(raw):
            raise ValueError(f"truncated record payload at {pos}")
        yield Datagram(t, direction, port, raw[pos : pos + n])
        pos += n


def write_capture(path: Path | str, datagrams: list[Datagram]) -> None:
    with open(path, "wb") as f:
        f.write(MAGIC)
        for d in datagrams:
            f.write(encode_record(d))


class Proxy:
    def __init__(self, listen: tuple[str, int], server: tuple[str, int], out: Path):
        self.server = server
        self.front = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
        self.front.bind(listen)
        self.sel = selectors.DefaultSelector()
        self.sel.register(self.front, selectors.EVENT_READ, None)
        self.upstream: dict[tuple[str, int], socket.socket] = {}
        self.out = open(out, "wb")  # noqa: SIM115 - held for the proxy's lifetime, closed in close()
        self.out.write(MAGIC)
        self.out.flush()
        self.count = [0, 0]
        self.running = True

    def _record(self, direction: int, client: tuple[str, int], data: bytes) -> None:
        self.out.write(encode_record(Datagram(time.time(), direction, client[1], data)))
        self.count[direction] += 1

    def run(self, duration: float | None = None) -> None:
        deadline = None if duration is None else time.monotonic() + duration
        last_flush = time.monotonic()
        while self.running and (deadline is None or time.monotonic() < deadline):
            for key, _ in self.sel.select(timeout=0.2):
                if key.data is None:  # from a client
                    data, client = self.front.recvfrom(65535)
                    up = self.upstream.get(client)
                    if up is None:
                        up = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
                        up.bind(("127.0.0.1", 0))
                        self.upstream[client] = up
                        self.sel.register(up, selectors.EVENT_READ, client)
                    self._record(C2S, client, data)
                    up.sendto(data, self.server)
                else:  # from the server, for client key.data
                    client = key.data
                    data, _ = key.fileobj.recvfrom(65535)
                    self._record(S2C, client, data)
                    self.front.sendto(data, client)
            if time.monotonic() - last_flush > 0.5:
                self.out.flush()
                last_flush = time.monotonic()
        self.close()

    def close(self) -> None:
        if not self.out.closed:
            self.out.flush()
            self.out.close()
        for s in self.upstream.values():
            s.close()
        self.front.close()


def _hostport(s: str) -> tuple[str, int]:
    host, _, port = s.rpartition(":")
    return host or "127.0.0.1", int(port)


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--listen", type=int, required=True, help="UDP port clients connect to")
    ap.add_argument("--server", required=True, help="host:port of the real server")
    ap.add_argument("--out", required=True, type=Path)
    ap.add_argument("--duration", type=float, default=None)
    args = ap.parse_args(argv)
    from factorio_bot.safepath import SCRATCH_ROOT, confined
    from live.netserver import default_root

    # The capture goes in the checkout, the cwd or the protocol scratch tree.
    args.out = confined(args.out, SCRATCH_ROOT, default_root())
    proxy = Proxy(("127.0.0.1", args.listen), _hostport(args.server), args.out)

    def _stop(*_):
        proxy.running = False

    signal.signal(signal.SIGTERM, _stop)
    signal.signal(signal.SIGINT, _stop)
    proxy.run(args.duration)
    print(f"c2s={proxy.count[0]} s2c={proxy.count[1]} -> {args.out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
