"""Live ``-m game`` test of the server username whitelist (t_189a74d0).

Boots a pristine headless server with ``whitelist=["netbot"]`` on UDP port 39625, verifies that
an unlisted username is rejected with ``JoinError`` (status 15), that ``netbot`` joins cleanly,
and that ``check_pristine()`` passes.
"""

from __future__ import annotations

import pytest
from test_netstate_game import link_template

from live import netserver
from live.netclient import JoinError
from live.netsession import NetSession

WHITELIST_PORT = 39625


@pytest.mark.game
def test_server_whitelist_rejects_unlisted_user_and_accepts_bot(tmp_path):
    link_template(tmp_path)
    with netserver.PristineServer(root=tmp_path, port=WHITELIST_PORT, whitelist=["netbot"]) as srv:
        intruder = NetSession(("127.0.0.1", srv.port), "intruder", log=lambda *_: None)
        try:
            with pytest.raises(JoinError, match="status 15"):
                intruder.connect()
        finally:
            intruder.close()

        bot = NetSession(("127.0.0.1", srv.port), "netbot", log=lambda *_: None)
        try:
            bot.connect()
            assert bot.client.peer_id >= 1
        finally:
            bot.close()
        srv.check_pristine()
