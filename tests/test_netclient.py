"""live/netclient.py against a stub server that speaks the decoded protocol.

The real thing is exercised by tools/netbot_spike.py (and the `game` test below);
this checks the client's bookkeeping deterministically: handshake, map download,
the join state machine, closure continuity across a latency increase and a skipped
closure, resend-on-request, and an InputAction riding in a closure.
"""

from __future__ import annotations

import os
import shutil
import socket
import threading
import time
from pathlib import Path

import pytest

from live import netproto as P
from live.netclient import JoinError, NetClient
from live.udpproxy import read_capture

FIX = Path(__file__).parent / "fixtures" / "netcap-session.fcap"


def _captured_accept() -> P.ConnectionAcceptOrDeny:
    for d in read_capture(FIX):
        g = P.decode(d.data)
        if isinstance(g.body, P.ConnectionAcceptOrDeny):
            return g.body
    raise AssertionError("no accept in fixture")


class StubServer:
    MAP = bytes(range(256)) * 4 + b"auxaux"  # 1024 map bytes + 6 aux bytes

    def __init__(self, deny: bool = False, host: str = "127.0.0.1"):
        self.sock = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
        self.sock.bind((host, 0))
        self.sock.settimeout(0.002)
        self.addr = self.sock.getsockname()
        self.deny = deny
        self.fragment_accept = 0  # >0: send the ConnectionAcceptOrDeny in pieces of this many bytes
        self.client = None
        self.seq = 100
        self.tick = 1000
        self.c2s: list[P.Heartbeat] = []
        self.states: list[str] = []
        self.sync_queue: list[P.SyncAction] = []
        self.request_queue: list[int] = []
        self.running = True
        self.in_game = False
        self.start_tick = None
        self.fragment_tick = None
        self.frozen = False
        self.msg_id = 100
        self.fragmented_sent = 0
        self.thread = threading.Thread(target=self.run, daemon=True)

    def send_fragmented(self, hb, pieces: int = 2):
        """The heartbeat as the server sends one too big for a datagram (live: 72 actions in
        one tick came as 508 + 250 bytes): fragments of one message id, the last marked."""
        hb.closures[0].actions += [
            P.InputAction(P.ACTION["SelectedEntityChanged"], 0, (i * 256, 0)) for i in range(72)
        ]
        whole = P.encode(P.Datagram(P.Header(P.S2C_HEARTBEAT), hb))
        payload = whole[1:]  # one header byte for a heartbeat
        cut = len(payload) // pieces
        self.msg_id += 1
        for i in range(pieces):
            part = payload[i * cut :] if i == pieces - 1 else payload[i * cut : (i + 1) * cut]
            h = P.Header(
                P.S2C_HEARTBEAT,
                fragmented=True,
                last_fragment=i == pieces - 1,
                msg_id=self.msg_id,
                fragment_id=i,
            )
            self.sock.sendto(P.encode_header(h) + part, self.client)
        self.fragmented_sent += 1

    def send(self, header, body):
        self.sock.sendto(P.encode(P.Datagram(header, body)), self.client)

    def send_fragmented_accept(self, body, size: int) -> None:
        """`body` as a ConnectionAcceptOrDeny split over datagrams of `size` payload bytes."""
        whole = P.encode(P.Datagram(P.Header(P.CONNECTION_ACCEPT_OR_DENY), body))
        payload = whole[P.parse_header(whole)[1] :]
        chunks = [payload[i : i + size] for i in range(0, len(payload), size)]
        for i, chunk in reversed(
            list(enumerate(chunks))
        ):  # last piece first: order must not matter
            header = P.Header(
                P.CONNECTION_ACCEPT_OR_DENY,
                fragmented=True,
                last_fragment=i == len(chunks) - 1,
                msg_id=1,
                fragment_id=i,
            )
            self.sock.sendto(P.encode_header(header) + chunk, self.client)

    def on(self, g: P.Datagram) -> None:
        b = g.body
        if isinstance(b, P.ConnectionRequest):
            self.send(
                P.Header(
                    P.CONNECTION_REQUEST_REPLY,
                    fragmented=True,
                    last_fragment=True,
                    msg_id=0,
                    fragment_id=0,
                    confirms=[0],
                ),
                P.ConnectionRequestReply(P.GAME_VERSION, b.client_request_id, 0xABCD, 508),
            )
        elif isinstance(b, P.ConnectionRequestReplyConfirm):
            acc = _captured_accept()
            acc.client_request_id = b.client_request_id
            acc.status = 3 if self.deny else 0
            acc.first_sequence_number = self.seq
            acc.client_first_sequence_number = 5000
            if self.fragment_accept:
                self.send_fragmented_accept(acc, self.fragment_accept)
                return
            self.send(
                P.Header(
                    P.CONNECTION_ACCEPT_OR_DENY,
                    fragmented=True,
                    last_fragment=True,
                    msg_id=1,
                    fragment_id=0,
                    confirms=[1],
                ),
                acc,
            )
        elif isinstance(b, P.TransferBlockRequest):
            data = self.MAP[b.block * P.BLOCK_SIZE : (b.block + 1) * P.BLOCK_SIZE]
            self.send(
                P.Header(P.TRANSFER_BLOCK),
                P.TransferBlock(b.block, data.ljust(P.BLOCK_SIZE, b"\0")),
            )
        elif isinstance(b, P.Heartbeat):
            self.c2s.append(b)
            for s in b.sync_actions:
                if s.name != "ClientChangedState":
                    continue
                st = P.CLIENT_STATES[s.data[0]]
                self.states.append(st)
                if st == "ConnectedWaitingForMap":
                    import zlib

                    m = P.MapReady(
                        1024,
                        6,
                        zlib.crc32(self.MAP[:1024]),
                        self.tick,
                        0,
                        1,
                        1,
                        0,
                        [(b"level", 1)],
                        [],
                        [],
                    )
                    self.sync_queue.append(P.SyncAction(P.SYNC["MapReadyForDownload"], (m,), 1))
                elif st == "WaitingForCommandToStartSendingTickClosures":
                    self.start_tick = self.tick + 10
                    self.sync_queue.append(
                        P.SyncAction(
                            P.SYNC["ClientShouldStartSendingTickClosures"], (self.start_tick,), 1
                        )
                    )
                elif st == "InGame":
                    self.in_game = True

    def run(self):
        last = time.monotonic()
        while self.running:
            try:
                data, addr = self.sock.recvfrom(65535)
                self.client = addr
                self.on(P.decode(data))
            except TimeoutError:
                pass  # no datagram this interval: check the stop flag and listen again
            if (
                self.client
                and not self.frozen
                and time.monotonic() - last > 0.004
                and self.seq_started()
            ):
                last = time.monotonic()
                hb = P.Heartbeat(
                    True,
                    self.seq,
                    [
                        P.TickClosure(
                            self.tick,
                            [
                                P.InputAction(
                                    P.ACTION["CheckCRCHeuristic"],
                                    P.SERVER_PLAYER,
                                    (1234, self.tick - 1),
                                )
                            ],
                        )
                    ],
                )
                hb.sync_actions, self.sync_queue = self.sync_queue, []
                hb.requests, self.request_queue = self.request_queue, []
                if self.fragment_tick is not None and self.tick == self.fragment_tick:
                    self.send_fragmented(hb)
                else:
                    self.send(P.Header(P.S2C_HEARTBEAT), hb)
                self.seq += 1
                self.tick += 1

    def seq_started(self) -> bool:
        return any(isinstance(x, P.Heartbeat) for x in self.c2s) or self.states != []


@pytest.fixture
def stub():
    s = StubServer()
    s.thread.start()
    yield s
    s.running = False
    s.thread.join(timeout=2)
    s.sock.close()


def closure_ticks(hbs):
    return [c.tick for hb in hbs for c in hb.closures]


def test_join_stay_act_against_stub(stub):
    c = NetClient(stub.addr, "stubbot", log=lambda *_: None)
    c.join(timeout=10)
    assert c.peer_id == 1
    assert c.seq > 5000
    assert c.map_bytes == StubServer.MAP[:1030]
    assert c.map_crc_matches == ["map"]
    assert stub.states[:5] == [
        "ConnectedWaitingForMap",
        "ConnectedDownloadingMap",
        "ConnectedLoadingMap",
        "TryingToCatchUp",
        "WaitingForCommandToStartSendingTickClosures",
    ]
    c.run_for(0.2)
    assert stub.in_game

    # latency increase by 2: the client must skip exactly two closure ticks and say so
    stub.sync_queue.append(P.SyncAction(P.SYNC["ChangeLatency"], (6,), 0))
    c.run_for(0.2)
    # a skipped closure must be confirmed, without breaking the sequence
    stub.sync_queue.append(P.SyncAction(P.SYNC["SkippedTickClosure"], (stub.tick,), 0))
    # the server asks for one of our heartbeats again
    resend = stub.c2s[-1].sequence
    stub.request_queue.append(resend)
    c.act(P.ACTION["StartWalking"], (1.0, 0.0))
    c.run_for(0.3)
    c.leave()

    ticks = closure_ticks(stub.c2s)
    confirms = [
        s for hb in stub.c2s for s in hb.sync_actions if s.name == "IncreasedLatencyConfirm"
    ]
    assert len(confirms) == 1
    assert confirms[0].data[1] == 2
    gap_start = confirms[0].data[0]
    skips = [s for hb in stub.c2s for s in hb.sync_actions if s.name == "SkippedTickClosureConfirm"]
    assert len(skips) == 1
    # Ticks the client must never send: the latency gap and each skip-confirm tick
    # (as the real client does: capture never sends 2772 and 3003).
    never = {gap_start, gap_start + 1, skips[0].data[0]}
    expected = [t for t in range(ticks[0], max(ticks) + 1) if t not in never]
    uniq = list(dict.fromkeys(ticks))  # the resent heartbeat repeats old closures
    assert uniq == expected
    assert ticks[0] == stub.start_tick
    assert c.stats.resent_on_request == 1
    assert [hb.sequence for hb in stub.c2s].count(resend) == 2
    walks = [(cl.tick, a.data) for hb in stub.c2s for cl in hb.closures for a in cl.actions]
    assert len(walks) == 1
    assert walks[0][1] == (1.0, 0.0)
    assert c.stats.crc_actions_seen > 10


def test_join_over_the_lan_address():
    """The client picks its source address by route: a server on the LAN IP works, not
    only one on loopback (the LAN bot's setup, live/LAN.md)."""
    from live.netserver import lan_address

    host = lan_address()
    s = StubServer(host=host)
    s.thread.start()
    try:
        assert s.addr[0] == host
        c = NetClient(s.addr, "lanbot", log=lambda *_: None)
        c.join(timeout=10)
        assert c.client_state == P.CLIENT_STATE["InGame"]
        c.leave()
    finally:
        s.running = False
        s.thread.join(timeout=2)
        s.sock.close()


def test_join_when_the_accept_is_fragmented(stub):
    # a server with many peers sends a peer list larger than one datagram (53+ players)
    stub.fragment_accept = 60
    c = NetClient(stub.addr, "stubbot", log=lambda *_: None)
    accept = c.handshake(timeout=5)
    assert accept.status == 0
    assert c.peer_id == accept.peer_id
    assert c.seq == 5000


def test_denied(stub):
    stub.deny = True
    c = NetClient(stub.addr, "stubbot", log=lambda *_: None)
    with pytest.raises(JoinError, match="denied"):
        c.handshake(timeout=5)


def test_no_server():
    s = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
    s.bind(("127.0.0.1", 0))
    addr = s.getsockname()
    s.close()
    c = NetClient(addr, "x", log=lambda *_: None)
    with pytest.raises(JoinError):
        c.handshake(timeout=1.5)


FACTORIO = Path(
    "/nix/store/abpw0vjyakaln493j027lqhjp5r3scwq-factorio-space-age-2.0.77/bin/factorio"
)


@pytest.mark.game
@pytest.mark.skipif(not FACTORIO.exists() or not shutil.which("python3"), reason="needs the game")
def test_spike_against_real_server(tmp_path):
    """Real headless server, protocol-only client, walk verified in server memory."""
    import importlib.util

    os.environ["FBOT_PROTOCOL_ROOT"] = str(tmp_path)
    path = Path(__file__).resolve().parent.parent / "tools" / "netbot_spike.py"
    spec = importlib.util.spec_from_file_location("netbot_spike", path)
    spike = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(spike)
    assert spike.main(["--stay", "10", "--walk", "1.0"]) == 0


def test_join_without_downloading_the_map(stub):
    """The server only needs the state reports (PROTOCOL.md 0.3); no block is fetched."""
    c = NetClient(stub.addr, "stubbot", log=lambda *_: None, download_map=False)
    c.join(timeout=10)
    assert c.blocks == {}
    assert c.map_bytes is None
    assert stub.states[:5] == [
        "ConnectedWaitingForMap",
        "ConnectedDownloadingMap",
        "ConnectedLoadingMap",
        "TryingToCatchUp",
        "WaitingForCommandToStartSendingTickClosures",
    ]
    c.leave()


def test_seq_before_wraps():
    from live.netclient import seq_before

    assert seq_before(1, 2)
    assert not seq_before(2, 1)
    assert not seq_before(5, 5)
    assert seq_before(0xFFFFFFFF, 0)
    assert not seq_before(0, 0xFFFFFFFF)


def test_background_thread_act_and_bad_data(stub):
    c = NetClient(stub.addr, "stubbot", log=lambda *_: None)
    c.join(timeout=10)
    c.start_background()
    c.start_background()  # idempotent
    with pytest.raises(ValueError, match="bad data for StartWalking"):
        c.act(P.ACTION["StartWalking"], (1.0,))
    c.act(P.ACTION["StartWalking"], (0.5, 0.5))
    time.sleep(0.3)
    assert c.disconnected_reason is None
    c.leave()  # stops the thread first
    assert c._thread is None
    walks = [a.data for hb in stub.c2s for cl in hb.closures for a in cl.actions]
    assert walks == [(0.5, 0.5)]
    assert any(t[1] == "send" for t in c.trace_snapshot())


def test_background_failure_is_recorded(stub):
    c = NetClient(stub.addr, "stubbot", log=lambda *_: None)
    c.join(timeout=10)

    def boom(*_a, **_k):
        raise OSError("socket gone")

    c._send_heartbeat = boom
    c.start_background()
    deadline = time.monotonic() + 3
    while c.disconnected_reason is None and time.monotonic() < deadline:
        time.sleep(0.01)
    assert "socket gone" in (c.disconnected_reason or "")
    with pytest.raises(JoinError):
        c.act(P.ACTION["StopWalking"])
    c.stop_background()


def _client_after_accept(first_server_seq: int) -> NetClient:
    c = NetClient(("127.0.0.1", 9), "x", log=lambda *_: None)
    c.server_seq_next = first_server_seq
    c.sent = {7: b"old-heartbeat-7", 8: b"old-heartbeat-8"}
    c.sock.close()
    c.sent_log = []

    class FakeSock:
        def send(self, data):
            c.sent_log.append(data)

    c.sock = FakeSock()
    return c


def test_stale_requests_in_a_resent_heartbeat_are_ignored():
    c = _client_after_accept(10)
    c._on_server_heartbeat(P.Heartbeat(True, 9, requests=[7]))  # old copy: ignore
    assert c.sent_log == []
    c._on_server_heartbeat(P.Heartbeat(True, 10, requests=[8]))  # new: honour
    assert c.sent_log == [b"old-heartbeat-8"]
    assert c.stats.resent_on_request == 1


def test_gap_in_server_heartbeats_is_requested_and_wraps():
    c = _client_after_accept(0xFFFFFFFE)
    c._on_server_heartbeat(P.Heartbeat(True, 0xFFFFFFFE))
    assert c.server_seq_next == 0xFFFFFFFF
    c._on_server_heartbeat(P.Heartbeat(True, 1))  # 0xFFFFFFFF and 0 missing
    c.server_gap_since = time.monotonic() - 1
    c._on_server_heartbeat(P.Heartbeat(True, 2))
    assert c.requests_out == [0xFFFFFFFF, 0]
    c._on_server_heartbeat(P.Heartbeat(True, 0xFFFFFFFF))
    c._on_server_heartbeat(P.Heartbeat(True, 0))
    assert c.server_seq_next == 3
    assert c.requests_out == []
    assert not c.server_pending


def test_skip_storm_ends_the_session_but_a_stall_burst_does_not():
    c = NetClient(("127.0.0.1", 9), "x", log=lambda *_: None)
    c.sock.close()
    # a stalled client is told about 700 skipped ticks all at once: not a storm
    for _ in range(700):
        c._note_skip(100.0)
    assert c.disconnected_reason is None
    # notices that keep arriving in real time for seconds are one
    c2 = NetClient(("127.0.0.1", 9), "x", log=lambda *_: None)
    c2.sock.close()
    t = 200.0
    while c2.disconnected_reason is None and t < 210.0:
        c2._note_skip(t)
        t += 1 / 60
    assert c2.disconnected_reason
    assert c2.disconnected_reason.startswith("skip storm")
    assert 3.0 <= t - 200.0 < 3.5


def test_scheduled_actions_ride_the_closure_of_their_tick(stub):
    c = NetClient(stub.addr, "stubbot", log=lambda *_: None)
    c.join(timeout=10)
    c.run_for(0.2)
    t0 = c.next_closure_tick + 6
    c.schedule(t0, P.ACTION["StartWalking"], (1.0, 0.0))
    c.schedule(t0 + 10, P.ACTION["StopWalking"])
    with pytest.raises(ValueError, match="bad data"):
        c.schedule(t0, P.ACTION["StartWalking"], (1.0,))
    c.run_for(0.5)
    c.leave()
    sent = {cl.tick: [a.name for a in cl.actions] for hb in stub.c2s for cl in hb.closures}
    assert sent[t0] == ["StartWalking"]
    assert sent[t0 + 10] == ["StopWalking"]
    assert sum(1 for names in sent.values() if names) == 2


def test_echo_counter_ignores_actions_the_server_writes_for_us(stub):
    c = NetClient(stub.addr, "stubbot", log=lambda *_: None)
    c.join(timeout=10)
    own = P.InputAction(P.ACTION["StopWalking"], 0)
    server_made = [
        P.InputAction(P.ACTION["StopMovementInTheNextTick"], 0),
        P.InputAction(P.ACTION["PlayerJoinGame"], 0, (1, 0, 1, b"x", 0, 0)),
    ]
    hb = P.Heartbeat(True, 5, [P.TickClosure(77, [*server_made, own])])
    c._process(hb)
    assert c.stats.actions_echoed == 1
    assert c.stats.last_echo_tick == 77
    c.leave()


def test_a_heartbeat_split_over_several_datagrams_is_put_back_together(stub):
    """Live (r18-m5, and reproduced with 72 actions in one closure): the server splits a
    heartbeat bigger than a datagram into fragments. The client used to drop them, never
    advanced its sequence, kept asking for the same heartbeat, and the server dropped it."""
    c = NetClient(stub.addr, "stubbot", log=lambda *_: None)
    c.join(timeout=10)
    c.run_for(0.2)
    stub.fragment_tick = stub.tick + 20
    c.run_for(0.6)
    assert stub.fragmented_sent == 1
    assert c.reassembler.completed == 1
    assert not c.server_pending and not c.requests_out
    assert c.last_server_tick >= stub.fragment_tick + 20  # it kept up after the big one
    seen = [a for _t, _p, n, a in c.stats.echoed_actions if n == "SelectedEntityChanged"]
    assert len(seen) == 72
    c.leave()


def test_a_server_whose_tick_stops_is_a_dead_session(stub):
    """Live (r18-m5): the server had dropped the client and its heartbeats stopped carrying
    new ticks; nothing noticed, and the bot waited on a link that was gone."""
    c = NetClient(stub.addr, "stubbot", log=lambda *_: None, dead_after=0.4)
    c.join(timeout=10)
    c.run_for(0.2)
    assert c.disconnected_reason is None and c.check_alive()
    stub.frozen = True  # the server stops advancing its tick (and its heartbeats)
    c.run_for(1.0)
    assert c.disconnected_reason and c.disconnected_reason.startswith("no server tick")
    assert not c.check_alive()
    c.leave()


def test_check_alive_waits_for_the_game_to_start():
    c = NetClient(("127.0.0.1", 9), "x", log=lambda *_: None, dead_after=0.0)
    c.sock.close()
    assert c.check_alive(now=1e9)  # no tick seen yet: still joining, not dead


def test_crc_stream_is_logged_once_per_tick(stub, tmp_path):
    """The server's per-tick CheckCRCHeuristic is a free state hash: a determinism oracle."""
    from live.netclient import CrcLog

    log = CrcLog(tmp_path / "crc.bin", flush_every=5)
    c = NetClient(stub.addr, "stubbot", log=lambda *_: None, crc_sink=log)
    c.join(timeout=10)
    c.run_for(0.4)
    c.leave()
    log.close()
    got = CrcLog.read(tmp_path / "crc.bin")
    assert len(got) == log.count > 20
    assert [t for t, _ in got] == sorted(set(t for t, _ in got))  # in order, none twice
    assert {crc for _, crc in got} == {1234}  # what the stub's CheckCRCHeuristic carries
    log(got[-1][0], 99)  # a tick that was already written is skipped
    log.close()
    assert len(CrcLog.read(tmp_path / "crc.bin")) == len(got)


@pytest.mark.game
@pytest.mark.skipif(not FACTORIO.exists(), reason="needs the game")
def test_72_actions_in_one_closure_do_not_stall_the_session(tmp_path):
    """The M5 stall, live: 72 actions in one tick make the server's heartbeat exceed a
    datagram (508 + 250 bytes). Without reassembly the tick froze and the server dropped us."""
    from live.netserver import PristineServer

    with PristineServer(root=tmp_path, name="frag") as server:
        c = NetClient(("127.0.0.1", server.port), "fragbot", log=lambda *_: None)
        c.join()
        c.start_background()
        try:
            time.sleep(1.0)
            for i in range(72):
                c.act(P.ACTION["SelectedEntityChanged"], (i * 256, 0))
            tick = c.last_server_tick
            time.sleep(3.0)
            assert c.disconnected_reason is None
            assert c.reassembler.completed >= 1
            assert c.last_server_tick - tick > 120  # 3 s of a running server
            assert not c.requests_out
        finally:
            c.leave()
