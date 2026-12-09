"""Client for live/lab.py: send a python snippet, print the reply.

Usage: python live/labctl.py <socket> <<'PY'
print(session.pid)
PY
"""

from __future__ import annotations

import json
import socket
import struct
import sys


def run(sock_path: str, code: str, timeout: float = 600.0) -> dict:
    conn = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
    conn.settimeout(timeout)
    conn.connect(sock_path)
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
