"""Cut the committed protocol fixture out of a full session capture.

Keeps every datagram except the bulk of the map transfer (the map is a save of
our own throwaway game; two TransferBlocks and their requests are kept to pin the
framing), then checks the result is small and carries no secrets: the handshake
password / server-key fields must be empty and the only username the throwaway
one.

    python tools/netcap_fixtures.py <session.fcap> tests/fixtures/netcap-session.fcap
"""

from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from live import netproto as P  # noqa: E402
from live.udpproxy import read_capture, write_capture  # noqa: E402

KEEP_BLOCKS = 2
MAX_BYTES = 1 << 20
THROWAWAY = b"protobot"


def main(argv: list[str]) -> int:
    from factorio_bot.safepath import SCRATCH_ROOT, confine
    from live.netserver import default_root

    # The session capture may come from the protocol scratch tree; the fixture
    # is written into the checkout or the cwd.
    src = confine(argv[1], SCRATCH_ROOT, default_root())
    dst = confine(argv[2])
    kept = []
    blocks = requests = 0
    for d in read_capture(src):
        t = d.data[0] & 0x1F
        if t == P.TRANSFER_BLOCK:
            blocks += 1
            if blocks > KEEP_BLOCKS:
                continue
        if t == P.TRANSFER_BLOCK_REQUEST:
            requests += 1
            if requests > KEEP_BLOCKS:
                continue
        g = P.decode(d.data)
        if isinstance(g.body, P.ConnectionRequestReplyConfirm):
            b = g.body
            assert b.password_hash == b.server_key == b.server_key_timestamp == b"", (
                "secret in handshake"
            )
            assert b.username == THROWAWAY, b.username
        kept.append(d)
    write_capture(dst, kept)
    size = Path(dst).stat().st_size
    assert size < MAX_BYTES, size
    print(f"kept {len(kept)} datagrams, {size} bytes -> {dst}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv))
