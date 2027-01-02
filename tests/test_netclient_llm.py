"""live.netclient: branches the captured-session tests miss.

First drafts by a local model (mimo-v2.6 via llama.cpp, card t_61cf6fe0), kept only where
they passed, then reviewed: the socket the client opens is closed, and the assertion
names the notices that must survive instead of comparing a length with a flag.
"""

from __future__ import annotations

import pytest

from live.netclient import SKIP_STORM_SECONDS, JoinError, NetClient


@pytest.fixture
def client():
    c = NetClient(("127.0.0.1", 9), "x", log=lambda *_: None)
    c.sock.close()  # nothing here sends or receives
    return c


def test_note_skip_forgets_notices_older_than_twice_the_storm_window(client):
    client._note_skip(0.0)
    client._note_skip(1.0)
    late = 2 * SKIP_STORM_SECONDS + 0.5
    client._note_skip(late)
    assert list(client._skip_times) == [1.0, late]
    assert client.disconnected_reason is None


def test_schedule_refuses_once_the_session_has_ended(client):
    client.disconnected_reason = "server dropped us (reason 3)"
    with pytest.raises(JoinError, match="not connected: server dropped us"):
        client.schedule(1000, 1)
    assert client.scheduled == []
