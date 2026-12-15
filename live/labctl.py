"""Client for live/lab.py: send a python snippet, print the reply.

Usage: python live/labctl.py <socket> <<'PY'
print(session.pid)
PY
"""

from __future__ import annotations

import json
import os
import socket
import stat
import struct
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))


def lab_socket(sock_path: str) -> str:
    """The lab's UNIX socket, resolved: inside the checkout or the cwd, and a socket.

    Only a local lab socket is ever dialled - no host:port, no other file.
    """
    from factorio_bot.safepath import confine

    full = confine(sock_path)
    if not stat.S_ISSOCK(os.stat(full).st_mode):
        raise ValueError(f"{sock_path!r} is not a UNIX socket (is live/lab.py running?)")
    return full


def run(sock_path: str, code: str, timeout: float = 600.0) -> dict:
    target = lab_socket(sock_path)
    conn = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
    conn.settimeout(timeout)
    conn.connect(target)
    conn.sendall(struct.pack("<I", len(code.encode())) + code.encode())
    hdr = b""
    while len(hdr) < 4:
        chunk = conn.recv(4 - len(hdr))
        if not chunk:
            raise RuntimeError("lab closed the connection")
        hdr += chunk
    (n,) = struct.unpack("<I", hdr)
    buf = b""
    while len(buf) < n:
        chunk = conn.recv(min(1 << 16, n - len(buf)))
        if not chunk:
            break
        buf += chunk
    conn.close()
    if buf == b"bye":
        return {"ok": True, "stdout": "shutdown\n"}
    return json.loads(buf.decode())


def main() -> None:
    sock_path = sys.argv[1]
    code = sys.argv[2] if len(sys.argv) > 2 else sys.stdin.read()
    reply = run(sock_path, code)
    sys.stdout.write(reply.get("stdout", ""))
    if "result" in reply:
        print("result:", reply["result"])
    if not reply.get("ok"):
        sys.stdout.write(reply.get("tb", ""))
        sys.exit(1)


if __name__ == "__main__":
    main()
