"""The session's reconnect and flush logic with a scripted fake client."""

import pytest

from live.netclient import JoinError
from live.netsession import EFFECT_TICKS, NetSession


class FakeStats:
    actions_sent = 0
    actions_echoed = 0
    last_echo_tick = 0


class FakeClient:
    made: list = []

    def __init__(self, server, username, log=print):
        self.server, self.username = server, username
        self.disconnected_reason = None
        self.last_server_tick = 100
        self.pending_actions: list = []
        self.scheduled: list = []
        self.sent_actions: list = []
        self.acts: list = []
        self.joined = self.started = self.stopped = self.left = False
        self.latency = 4
        self.stats = FakeStats()
        FakeClient.made.append(self)

    def join(self, timeout=60.0):
        self.joined = True

    def start_background(self):
        self.started = True

    def stop_background(self):
        self.stopped = True

    def act(self, t, d=()):
        self.acts.append((t, d))

    def schedule(self, tick, t, d=()):
        self.acts.append((tick, t, d))

    def leave(self):
        self.left = True


@pytest.fixture(autouse=True)
def _reset():
    FakeClient.made = []


def session(**kw):
    return NetSession(
        ("h", 1), "bot", log=lambda *_: None, client_factory=FakeClient, sleep=lambda _s: None, **kw
    )


def test_connect_ensure_and_rejoin_after_a_drop():
    s = session()
    assert s.ensure() is True  # never joined
    first = s.client
    assert first.joined and first.started and s.joins == 1
    assert s.ensure() is False
    first.disconnected_reason = "server dropped us (reason 1)"
    s.act(5, (1,))  # act() rejoins on its own
    assert s.client is not first and s.joins == 2 and first.stopped
    assert s.client.acts == [(5, (1,))]
    assert s.rejoins == ["never joined", "server dropped us (reason 1)"]
    s.client.disconnected_reason = "again"
    s.schedule(10, 6, ())
    assert s.joins == 3 and s.client.acts == [(10, 6, ())]


def test_rejoin_gives_up_after_three_failures():
    class Refusing(FakeClient):
        def join(self, timeout=60.0):
            raise JoinError("player already connected")

    s = NetSession(
        ("h", 1), "bot", log=lambda *_: None, client_factory=Refusing, sleep=lambda _s: None
    )
    with pytest.raises(JoinError, match="could not join again"):
        s.ensure()
    assert len(FakeClient.made) == 3


def test_tick_and_waits():
    ticks = {"t": 0.0}

    def clock():
        ticks["t"] += 0.01
        return ticks["t"]

    def sleep(dt):
        if s.client is not None:
            s.client.last_server_tick += 2

    s = NetSession(
        ("h", 1), "bot", log=lambda *_: None, client_factory=FakeClient, clock=clock, sleep=sleep
    )
    assert s.tick is None and s.wait_ticks(3) is False
    s.connect()
    assert s.tick == 100
    assert s.wait_ticks(5) is True and s.tick >= 105
    assert s.wait_tick(10**9, timeout=0.05) is False
    s.client.disconnected_reason = "gone"
    assert s.wait_tick(10**9) is False


def test_flush_waits_for_the_queue_the_echo_and_the_servers_own_tick():
    state = {"t": 0.0}

    def clock():
        state["t"] += 0.01
        return state["t"]

    def sleep(dt):
        c = s.client
        c.pending_actions.clear()
        c.scheduled.clear()
        c.last_server_tick += 1
        if c.stats.actions_echoed < c.stats.actions_sent:
            c.stats.actions_echoed += 1  # the server echoes what it took
            c.stats.last_echo_tick = c.last_server_tick

    s = NetSession(
        ("h", 1), "bot", log=lambda *_: None, client_factory=FakeClient, clock=clock, sleep=sleep
    )
    assert s.flush() is False  # nothing connected
    s.connect()
    assert s.flush() is True  # nothing was ever sent
    s.client.pending_actions.append(object())
    s.client.stats.actions_sent = 2
    assert s.flush() is True
    assert s.client.stats.actions_echoed == 2
    assert s.client.last_server_tick >= s.client.stats.last_echo_tick + 4 + EFFECT_TICKS
    s.client.scheduled.append((999, object()))
    s.client.disconnected_reason = "gone"
    assert s.flush() is False


def test_flush_gives_up_when_an_action_is_never_echoed():
    state = {"t": 0.0}

    def clock():
        state["t"] += 1.0
        return state["t"]

    s = NetSession(
        ("h", 1),
        "bot",
        log=lambda *_: None,
        client_factory=FakeClient,
        clock=clock,
        sleep=lambda _s: None,
    )
    s.connect()
    s.client.stats.actions_sent = 1  # sent into a closure the server skipped: no echo, ever
    assert s.flush(timeout=3.0) is False
    s.client.disconnected_reason = "gone"
    assert s.flush(timeout=3.0) is False


def test_flush_times_out_when_the_queue_never_drains():
    state = {"t": 0.0}

    def clock():
        state["t"] += 1.0
        return state["t"]

    s = NetSession(
        ("h", 1),
        "bot",
        log=lambda *_: None,
        client_factory=FakeClient,
        clock=clock,
        sleep=lambda _s: None,
    )
    s.connect()
    s.client.pending_actions.append(object())
    assert s.flush(timeout=3.0) is False


def test_close_leaves_politely_even_if_the_server_is_gone():
    s = session()
    s.connect()
    c = s.client
    s.close()
    assert c.left and s.client is None
    s.close()  # nothing to do

    class Broken(FakeClient):
        def leave(self):
            raise OSError("socket gone")

    s2 = NetSession(
        ("h", 1), "bot", log=lambda *_: None, client_factory=Broken, sleep=lambda _s: None
    )
    s2.connect()
    s2.close()
    assert s2.client is None


def test_clock_properties_follow_the_current_client():
    s = session()
    assert s.next_closure_tick is None and s.last_server_tick is None
    assert s.disconnected_reason == "not connected"
    s.connect()
    s.client.next_closure_tick = 105
    assert (s.next_closure_tick, s.last_server_tick, s.disconnected_reason) == (105, 100, None)


def test_the_crc_sink_is_given_to_every_client_the_session_joins():
    got = []

    class WithSink(FakeClient):
        def __init__(self, server, username, log=print, crc_sink=None):
            super().__init__(server, username, log)
            got.append(crc_sink)

    def sink(tick, crc):
        return None

    s = NetSession(
        ("h", 1),
        "bot",
        log=lambda *_: None,
        client_factory=WithSink,
        sleep=lambda _s: None,
        crc_sink=sink,
    )
    s.connect()
    s.client.disconnected_reason = "x"
    s.ensure()
    assert got == [sink, sink]


def test_session_emits_lifecycle_events_and_swallows_callback_errors():
    seen: list[tuple[str, dict]] = []
    s = session(on_event=lambda ev, payload: seen.append((ev, payload)))
    s.connect()
    s.client.disconnected_reason = "skip storm"
    s.ensure()
    s.close()
    assert [ev for ev, _ in seen] == ["connected", "rejoining", "connected", "rejoined", "closed"]
    assert seen[0][1]["joins"] == 1
    assert seen[1][1]["reason"] == "skip storm"
    assert seen[3][1]["joins"] == 2

    logs: list[str] = []

    def bad_event(ev, payload):
        raise RuntimeError(f"observer broke on {ev}")

    s2 = NetSession(
        ("h", 1),
        "bot",
        log=logs.append,
        client_factory=FakeClient,
        sleep=lambda _s: None,
        on_event=bad_event,
    )
    s2.connect()
    assert s2.joins == 1
    assert any("observer broke on connected" in line for line in logs)


def test_session_emits_rejoin_failed_before_raising():
    seen: list[tuple[str, dict]] = []

    class Refusing(FakeClient):
        def join(self, timeout=60.0):
            raise JoinError("busy")

    s = NetSession(
        ("h", 1),
        "bot",
        log=lambda *_: None,
        client_factory=Refusing,
        sleep=lambda _s: None,
        on_event=lambda ev, payload: seen.append((ev, payload)),
    )
    with pytest.raises(JoinError):
        s.ensure()
    assert [ev for ev, _ in seen] == ["rejoining", "rejoin_failed"]
    assert "busy" in seen[1][1]["error"]
