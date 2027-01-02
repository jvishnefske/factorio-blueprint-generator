"""A Factorio multiplayer client without the game: native protocol, no simulation.

Spike for the "headless bot" route (live/PROTOCOL.md section 0): joins a server
over UDP the way the real client does (handshake, map download, the join state
machine), then keeps the connection alive with one heartbeat per tick carrying
empty tick closures, and can put InputActions (StartWalking, ...) into a
closure. It never simulates the game, so it never checks the server's CRCs: in
Factorio 2.0.77 desync detection is client-side (the server only sends
CheckCRCHeuristic actions; see PROTOCOL.md), which is what makes this work.

State is not read from the network: read the server process's memory
(live/servermem.py) instead.

Usage (spike):

    python -m live.netclient --server 127.0.0.1:34197 --stay 300 --walk east:1.0
"""

from __future__ import annotations

import argparse
import random
import selectors
import socket
import struct
import threading
import time
import zlib
from collections import deque
from dataclasses import dataclass, field
from pathlib import Path

from live import netproto as P

#: Values a real 2.0.77 client with base + space-age + quality + elevated-rails sends
#: in ConnectionRequestReplyConfirm (captured, tests/fixtures/netcap-handshake.fcap).
CORE_CHECKSUM = 0xF99EB575
PROTOTYPE_CHECKSUM = 0xC472F368
MODS = [
    P.ModID(b"base", (2, 0, 77), 0x70059C86),
    P.ModID(b"elevated-rails", (2, 0, 77), 0x04317902),
    P.ModID(b"quality", (2, 0, 77), 0x441A8746),
    P.ModID(b"space-age", (2, 0, 77), 0x5A0AE76B),
]
EMPTY_STARTUP_SETTINGS = bytes([5, 0, 0, 0, 0, 0])  # PropertyTree: empty dictionary

TICK_SECONDS = 1 / 60
MAX_OUTSTANDING_BLOCKS = 64
BLOCK_RETRY_S = 0.3
#: Keep heartbeats small after a stall: the rest goes out in the next heartbeats.
MAX_CLOSURES_PER_HEARTBEAT = 60
MAX_SYNC_PER_HEARTBEAT = 32
#: A stalled client is told about every tick the server ran without it, all at once when
#: it wakes. A *skip storm* is different: skip notices that keep arriving in real time for
#: this long mean the closure stream and the server's schedule have come apart (seen live
#: after repeated stalls: the client confirms one skip per tick and never sends a closure
#: again, until the server drops it). The only way out is to rejoin.
#: A server that runs sends one heartbeat with a new tick every 1/60 s. This long without the
#: newest tick moving, while we keep sending, is a dead session: the server dropped us (its
#: PeerDisconnect never reached us), the link is gone, or our sequence stalled (a heartbeat
#: the server no longer holds; live r17/r18-m5). The longest legitimate silence is a blocking
#: autosave, well under this.
DEAD_SECONDS = 10.0
SKIP_STORM_SECONDS = 3.0
SKIP_STORM_MIN_NOTICES = 90


#: Actions that appear in the closures under our player's index without our having sent them.
SERVER_WRITTEN = frozenset({"PlayerJoinGame", "PlayerLeaveGame", "StopMovementInTheNextTick"})


class CrcLog:
    """Appends (tick, crc) records to a file: 12 bytes each (u64 tick, u32 crc, little-endian).

    One record per server tick is about 2.6 MB per game hour. Ticks are written once, in order:
    a tick seen again (a resent heartbeat, a rejoin) is skipped. Records are buffered and
    appended every `flush_every` ticks and by `close`."""

    RECORD = struct.Struct("<QI")

    def __init__(self, path, flush_every: int = 600):
        self.path = Path(path)
        self._last = -1
        self._buffer = bytearray()
        self._flush_every = flush_every
        self.count = 0

    def __call__(self, tick: int, crc: int) -> None:
        if tick <= self._last:
            return
        self._last = tick
        self._buffer += self.RECORD.pack(tick, crc)
        self.count += 1
        if len(self._buffer) >= self._flush_every * self.RECORD.size:
            self.flush()

    def flush(self) -> None:
        if self._buffer:
            with self.path.open("ab") as fh:
                fh.write(self._buffer)
            self._buffer.clear()

    close = flush

    @classmethod
    def read(cls, path) -> list[tuple[int, int]]:
        raw = Path(path).read_bytes()
        n = cls.RECORD.size
        return [cls.RECORD.unpack_from(raw, i) for i in range(0, len(raw) - n + 1, n)]


class JoinError(RuntimeError):
    pass


def seq_before(a: int, b: int) -> bool:
    """`a` precedes `b` in u32 sequence-number order (wrap-around safe)."""
    return a != b and ((b - a) & 0xFFFFFFFF) < 0x80000000


@dataclass
class Stats:
    s2c_heartbeats: int = 0
    c2s_heartbeats: int = 0
    resent_on_request: int = 0
    skipped_closures: int = 0
    crc_actions_seen: int = 0
    closures_sent: int = 0
    echoed_actions: list = field(default_factory=list)
    #: Actions we put into closures, and how many of them the server has echoed back (an
    #: action in a closure the server skipped or dropped is never echoed: it did not happen).
    actions_sent: int = 0
    actions_echoed: int = 0
    last_echo_tick: int = 0
    states: list = field(default_factory=list)


class NetClient:
    def __init__(
        self,
        server: tuple[str, int],
        username: str = "netbot",
        log=print,
        download_map: bool = True,
        dead_after: float = DEAD_SECONDS,
        crc_sink=None,
    ):
        #: Called with (tick, crc) for every CheckCRCHeuristic the server broadcasts. The hash
        #: is the server's own state hash: two runs of one plan are identical iff their
        #: sequences match (a determinism oracle, see CrcLog).
        self.crc_sink = crc_sink
        self.dead_after = dead_after
        self._progress_at: float | None = None  # when last_server_tick last moved
        self.server = server
        self.username = username.encode()
        self.download_map = download_map
        self.log = log
        self.sock = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
        self.sock.setsockopt(socket.SOL_SOCKET, socket.SO_RCVBUF, 4 << 20)
        # connect() binds an ephemeral port on the interface the route to the server leaves by
        self.sock.connect(server)
        self.sel = selectors.DefaultSelector()
        self.sel.register(self.sock, selectors.EVENT_READ)
        self.stats = Stats()
        self.reassembler = P.Reassembler()  # server messages larger than one datagram
        # set by the handshake
        self.peer_id: int | None = None
        self.accept: P.ConnectionAcceptOrDeny | None = None
        self.seq = 0
        # heartbeat bookkeeping
        self.sent: dict[int, bytes] = {}
        self.sent_order: deque[int] = deque()
        self.server_seq_next = 0  # next server heartbeat sequence number to process
        self.server_pending: dict[int, P.Heartbeat] = {}
        self.server_gap_since: float | None = None
        self.last_server_tick: int | None = None  # newest server tick closure processed
        self.sync_out: list[P.SyncAction] = []
        self.requests_out: list[int] = []
        # game join
        self.client_state = P.CLIENT_STATE["Ready"]
        self.map_ready: P.MapReady | None = None
        self.blocks: dict[int, bytes] = {}
        self.block_asked: dict[int, float] = {}
        self.map_bytes: bytes | None = None
        self.map_crc_matches: list[str] = []
        self.start_tick: int | None = None
        self.next_closure_tick: int | None = None
        self.latency = 4
        self.pending_actions: list[P.InputAction] = []
        #: (tick, action): actions held back for a given closure tick (see `schedule`).
        self.scheduled: list[tuple[int, P.InputAction]] = []
        self.sent_actions: list[tuple[int, P.InputAction]] = []
        self.disconnected_reason: str | None = None
        self.pending_skips = 0
        self._skip_times: deque[float] = deque()
        self.trace: deque = deque(maxlen=400)
        self._lock = threading.Lock()
        self._thread: threading.Thread | None = None
        self._stop = threading.Event()
        self.server_peer_disconnects: list[int] = []

    # -- low level -------------------------------------------------------------

    def _send(self, header: P.Header, body) -> bytes:
        header.random_bit = random.random() < 0.5
        data = P.encode(P.Datagram(header, body))
        self.sock.send(data)
        return data

    def _recv(self, timeout: float) -> list[P.Datagram]:
        out = []
        deadline = time.monotonic() + timeout
        while True:
            left = deadline - time.monotonic()
            if not self.sel.select(timeout=max(0.0, left)):
                break
            while True:
                try:
                    data = self.sock.recv(65535, socket.MSG_DONTWAIT)
                except BlockingIOError:
                    break
                except ConnectionRefusedError:
                    raise JoinError("server port closed (ICMP refused)") from None
                try:
                    whole = self.reassembler.add(P.decode(data))
                    if whole is not None:
                        out.append(whole)
                except P.ProtocolError as e:
                    self.log(f"[net] undecodable datagram ({e}): {data[:48].hex()}")
            if out or left <= 0:
                break
        return out

    # -- handshake ---------------------------------------------------------------

    def handshake(self, timeout: float = 10.0) -> P.ConnectionAcceptOrDeny:
        req_id = random.getrandbits(32)
        deadline = time.monotonic() + timeout
        reply = None
        while reply is None:
            if time.monotonic() > deadline:
                raise JoinError("no ConnectionRequestReply")
            self._send(
                P.Header(P.CONNECTION_REQUEST, msg_id=0),
                P.ConnectionRequest(P.GAME_VERSION, req_id),
            )
            for d in self._recv(0.5):
                if (
                    isinstance(d.body, P.ConnectionRequestReply)
                    and d.body.client_request_id == req_id
                ):
                    reply = d.body
        self.log(
            f"[net] reply: server version {reply.version} "
            f"server_request_id={reply.server_request_id:#x}"
        )
        confirm = P.ConnectionRequestReplyConfirm(
            req_id,
            reply.server_request_id,
            random.getrandbits(32),
            self.username,
            b"",
            b"",
            b"",
            CORE_CHECKSUM,
            PROTOTYPE_CHECKSUM,
            MODS,
            EMPTY_STARTUP_SETTINGS,
        )
        accept = None
        while accept is None:
            if time.monotonic() > deadline:
                raise JoinError("no ConnectionAcceptOrDeny")
            self._send(P.Header(P.CONNECTION_REQUEST_REPLY_CONFIRM, msg_id=1), confirm)
            for d in self._recv(0.5):
                if isinstance(d.body, P.ConnectionAcceptOrDeny):
                    accept = d.body
                elif isinstance(d.body, P.Heartbeat):
                    self._on_server_heartbeat(d.body)  # may arrive before the accept
        if accept.status != 0:
            raise JoinError(f"connection denied, status {accept.status}")
        self.accept = accept
        self.peer_id = accept.peer_id
        self.seq = accept.client_first_sequence_number
        self.server_seq_next = accept.first_sequence_number
        self.log(
            f"[net] accepted: peer {self.peer_id}, server seq {self.server_seq_next}, "
            f"client seq {self.seq}, server name {accept.server_name!r}"
        )
        return accept

    # -- heartbeats ----------------------------------------------------------------

    def _on_server_heartbeat(self, hb: P.Heartbeat) -> None:
        self.stats.s2c_heartbeats += 1
        if seq_before(hb.sequence, self.server_seq_next):
            # A duplicate (e.g. a resend we asked for). Its request list is stale:
            # honouring it would resend old closures, which the server rejects
            # ("Received wrong tick closure (old) instead of (expected)").
            return
        self.server_pending[hb.sequence] = hb
        while self.server_seq_next in self.server_pending:
            self._process(self.server_pending.pop(self.server_seq_next))
            self.server_seq_next = (self.server_seq_next + 1) & 0xFFFFFFFF
        if self.server_pending:
            self.server_gap_since = self.server_gap_since or time.monotonic()
            if time.monotonic() - self.server_gap_since > 0.05:
                ahead = max((q - self.server_seq_next) & 0xFFFFFFFF for q in self.server_pending)
                missing = [
                    (self.server_seq_next + i) & 0xFFFFFFFF
                    for i in range(ahead)
                    if (self.server_seq_next + i) & 0xFFFFFFFF not in self.server_pending
                ]
                self.requests_out = missing[:32]
                self._trace("request", self.requests_out[:4])
        else:
            self.server_gap_since = None
            self.requests_out = []

    def _process(self, hb: P.Heartbeat) -> None:
        for q in hb.requests:
            if q in self.sent:
                self.sock.send(self.sent[q])
                self.stats.resent_on_request += 1
                self._trace("resend", q)
        for c in hb.closures:
            newest = c.tick if self.last_server_tick is None else max(self.last_server_tick, c.tick)
            if newest != self.last_server_tick:
                self._progress_at = time.monotonic()
            self.last_server_tick = newest
            for a in c.actions:
                if a.type in (P.ACTION["CheckCRCHeuristic"], P.ACTION["CheckCRC"]):
                    self.stats.crc_actions_seen += 1
                    if self.crc_sink is not None and a.type == P.ACTION["CheckCRCHeuristic"]:
                        self.crc_sink(a.data[1], a.data[0])  # (the tick it checks, the hash)
                elif a.player != P.SERVER_PLAYER:
                    self.stats.echoed_actions.append((c.tick, a.player, a.name, a.data))
                    # the server also writes actions for our player (PlayerJoinGame; a
                    # StopMovementInTheNextTick for each tick a latency increase skips)
                    if a.name not in SERVER_WRITTEN:
                        self.stats.actions_echoed += 1
                        self.stats.last_echo_tick = c.tick
        for s in hb.sync_actions:
            self._on_sync(s)

    def _on_sync(self, s: P.SyncAction) -> None:
        name = s.name
        if name == "MapReadyForDownload" and s.peer == self.peer_id:
            self.map_ready = s.data[0]
            self.log(
                f"[net] map ready: {self.map_ready.size}+{self.map_ready.aux_size} bytes, "
                f"{self.map_ready.blocks} blocks, crc {self.map_ready.crc:#x}, "
                f"tick {self.map_ready.tick}"
            )
            self._set_state("ConnectedDownloadingMap")
            if not self.download_map:  # probe: report the states without fetching a block
                for st in (
                    "ConnectedLoadingMap",
                    "TryingToCatchUp",
                    "WaitingForCommandToStartSendingTickClosures",
                ):
                    self._set_state(st)
        elif name == "ClientShouldStartSendingTickClosures" and s.peer == self.peer_id:
            self.start_tick = s.data[0]
            self.next_closure_tick = self.start_tick
            self.log(f"[net] start sending tick closures at {self.start_tick}")
            self._set_state("InGame")
        elif name == "SkippedTickClosure":
            # The server ran one of our ticks without our closure (it came late). The
            # client answers each skip by NOT sending one future tick and naming it:
            # SkippedTickClosureConfirm(t) for its next unsent tick t (capture: skip 2768 ->
            # closure 2771 + confirm 2772, and 2772 is never sent; the server keeps
            # expecting consecutive closures otherwise).
            self.stats.skipped_closures += 1
            self.pending_skips += 1
            self._note_skip(time.monotonic())
            self._trace("skipped", s.data, s.peer)
        elif name == "ChangeLatency":
            # Latency (ticks our closures run ahead) changed. On an increase by n the
            # real client skips n closure ticks and says so: IncreasedLatencyConfirm(first
            # skipped tick, n); the server then expects the next closure at tick + n
            # (capture: ChangeLatency 4->5, confirm (3003, 1), next closure 3004).
            new = s.data[0]
            self._trace("latency", self.latency, new)
            if new > self.latency and self.next_closure_tick is not None:
                n = new - self.latency
                self.sync_out.append(
                    P.SyncAction(P.SYNC["IncreasedLatencyConfirm"], (self.next_closure_tick, n))
                )
                self.next_closure_tick += n
            self.latency = new
        elif name == "PeerDisconnect":
            self.server_peer_disconnects.append(s.peer)
            if s.peer == self.peer_id:
                self.disconnected_reason = f"server dropped us (reason {s.data[0]})"
                self.log(f"[net] {self.disconnected_reason}")

    def _note_skip(self, now: float) -> None:
        """Remember a skip notice; end the session if they keep coming (SKIP_STORM_*)."""
        times = self._skip_times
        times.append(now)
        while times and now - times[0] > 2 * SKIP_STORM_SECONDS:
            times.popleft()
        if (
            self.disconnected_reason is None
            and len(times) >= SKIP_STORM_MIN_NOTICES
            and now - times[0] >= SKIP_STORM_SECONDS
        ):
            self.disconnected_reason = (
                f"skip storm: {len(times)} skip notices in {now - times[0]:.1f} s"
            )
            self.log(f"[net] {self.disconnected_reason}")

    def _trace(self, what: str, *data) -> None:
        self.trace.append((round(time.monotonic(), 3), what, *data))

    def _set_state(self, name: str) -> None:
        self.client_state = P.CLIENT_STATE[name]
        self.stats.states.append((time.monotonic(), name))
        self.sync_out.append(P.SyncAction(P.SYNC["ClientChangedState"], (self.client_state,)))

    def _send_heartbeat(self) -> None:
        hb = P.Heartbeat(s2c=False, sequence=self.seq)
        if self.next_closure_tick is not None and self.last_server_tick is not None:
            target = self.last_server_tick + self.latency + 1
            while (
                self.next_closure_tick <= target and len(hb.closures) < MAX_CLOSURES_PER_HEARTBEAT
            ):
                tc = P.TickClosure(self.next_closure_tick)
                due = [a for t, a in self.scheduled if t <= tc.tick]
                if due:
                    self.scheduled = [(t, a) for t, a in self.scheduled if t > tc.tick]
                if self.pending_actions or due:
                    tc.actions = sorted([*self.pending_actions, *due], key=lambda a: a.player)
                    self.sent_actions.extend((tc.tick, a) for a in tc.actions)
                    self.stats.actions_sent += len(tc.actions)
                    self.pending_actions = []
                hb.closures.append(tc)
                self.next_closure_tick += 1
                self.stats.closures_sent += 1
        hb.next_server_tick = (self.last_server_tick or 0) + 1
        while self.pending_skips and self.next_closure_tick is not None:
            if len(self.sync_out) >= MAX_SYNC_PER_HEARTBEAT:
                break
            self.sync_out.append(
                P.SyncAction(P.SYNC["SkippedTickClosureConfirm"], (self.next_closure_tick,))
            )
            self.next_closure_tick += 1  # that tick is never sent
            self.pending_skips -= 1
        hb.sync_actions, self.sync_out = self.sync_out, []
        hb.requests = list(self.requests_out)
        data = self._send(P.Header(P.C2S_HEARTBEAT), hb)
        if hb.closures or hb.sync_actions:
            self._trace(
                "send",
                self.seq,
                [c.tick for c in hb.closures][:3],
                len(hb.closures),
                [a.name for a in hb.sync_actions],
            )
        self.sent[self.seq] = data
        self.sent_order.append(self.seq)
        while len(self.sent_order) > 600:
            self.sent.pop(self.sent_order.popleft(), None)
        self.seq = (self.seq + 1) & 0xFFFFFFFF
        self.stats.c2s_heartbeats += 1

    # -- map download ----------------------------------------------------------------

    def _pump_download(self) -> None:
        m = self.map_ready
        if m is None or self.map_bytes is not None or not self.download_map:
            return
        now = time.monotonic()
        outstanding = [b for b, t in self.block_asked.items() if b not in self.blocks]
        for b in outstanding:
            if now - self.block_asked[b] > BLOCK_RETRY_S:
                self.block_asked[b] = now
                self._send(P.Header(P.TRANSFER_BLOCK_REQUEST), P.TransferBlockRequest(b))
        nxt = len(self.block_asked)
        while nxt < m.blocks and len(outstanding) < MAX_OUTSTANDING_BLOCKS:
            self.block_asked[nxt] = now
            self._send(P.Header(P.TRANSFER_BLOCK_REQUEST), P.TransferBlockRequest(nxt))
            outstanding.append(nxt)
            nxt += 1
        if len(self.blocks) == m.blocks:
            data = b"".join(self.blocks[i] for i in range(m.blocks))[: m.size + m.aux_size]
            self.map_bytes = data
            crc = zlib.crc32(data[: m.size])
            variants = {
                "map": crc,
                "map+aux": zlib.crc32(data),
                "aux+map": zlib.crc32(data[m.size :] + data[: m.size]),
                "aux": zlib.crc32(data[m.size :]),
            }
            hit = [k for k, v in variants.items() if v == m.crc]
            self.map_crc_matches = hit
            tried = {k: hex(v) for k, v in variants.items()}
            self.log(
                f"[net] map downloaded: {len(data)} bytes; announced crc {m.crc:#x} "
                f"matches crc32 of {hit or f'none of {tried}'}"
            )
            # The real client now loads the map and simulates to catch up. We do neither:
            # report the same state transitions and finish at once.
            for st in (
                "ConnectedLoadingMap",
                "TryingToCatchUp",
                "WaitingForCommandToStartSendingTickClosures",
            ):
                self._set_state(st)

    # -- public loop -----------------------------------------------------------------

    def join(self, timeout: float = 60.0) -> None:
        if self.accept is None:
            self.handshake()
        self._set_state("ConnectedWaitingForMap")
        deadline = time.monotonic() + timeout
        while self.client_state != P.CLIENT_STATE["InGame"]:
            if time.monotonic() > deadline:
                raise JoinError(f"join timed out in state {P.CLIENT_STATES[self.client_state]}")
            self.step()

    def step(self, duration: float = TICK_SECONDS) -> None:
        """One heartbeat period: receive, download, send one heartbeat."""
        end = time.monotonic() + duration
        while True:
            left = end - time.monotonic()
            for d in self._recv(max(0.0, min(left, 0.005))):
                if isinstance(d.body, P.Heartbeat):
                    self._on_server_heartbeat(d.body)
                elif isinstance(d.body, P.TransferBlock):
                    if d.body.block not in self.blocks:
                        self.blocks[d.body.block] = d.body.data
                    self._pump_download()
            self._pump_download()
            if time.monotonic() >= end:
                break
        self._send_heartbeat()
        self.check_alive()

    def check_alive(self, now: float | None = None) -> bool:
        """End the session (set `disconnected_reason`) when the server's tick has stood still
        for `dead_after` seconds. True while the session looks alive."""
        if self.disconnected_reason is not None:
            return False
        if self._progress_at is None:
            return True
        now = time.monotonic() if now is None else now
        if now - self._progress_at > self.dead_after:
            stuck = now - self._progress_at
            self.disconnected_reason = (
                f"no server tick for {stuck:.0f} s (stuck at {self.last_server_tick})"
            )
            self.log(f"[net] {self.disconnected_reason}")
            return False
        return True

    def run_for(self, seconds: float) -> None:
        end = time.monotonic() + seconds
        next_beat = time.monotonic()
        while time.monotonic() < end and self.disconnected_reason is None:
            next_beat += TICK_SECONDS
            self.step(max(0.0, next_beat - time.monotonic()))

    def start_background(self) -> None:
        """Keep heartbeating on a thread, so the caller may block (memory scans...)."""
        if self._thread is not None:
            return
        self._stop.clear()
        self._thread = threading.Thread(target=self._background, name="netclient", daemon=True)
        self._thread.start()

    def stop_background(self) -> None:
        if self._thread is None:
            return
        self._stop.set()
        self._thread.join(timeout=5)
        if self._thread.is_alive():
            raise RuntimeError("netclient thread did not stop")
        self._thread = None

    def _background(self) -> None:
        next_beat = time.monotonic()
        try:
            while not self._stop.is_set() and self.disconnected_reason is None:
                next_beat = max(next_beat + TICK_SECONDS, time.monotonic() - 0.1)
                with self._lock:
                    self.step(max(0.0, next_beat - time.monotonic()))
        except Exception as e:  # any failure ends the session: record why instead of dying silently
            self.disconnected_reason = f"client loop failed: {type(e).__name__}: {e}"
            self.log(f"[net] {self.disconnected_reason}")

    def act(self, action_type: int, data: tuple = ()) -> None:
        """Queue an InputAction for our player; it rides in the next tick closure.

        The data is encoded here once, so a wrong shape raises in the caller instead
        of breaking a heartbeat later."""
        with self._lock:
            if self.disconnected_reason is not None:
                raise JoinError(f"not connected: {self.disconnected_reason}")
            action = P.InputAction(action_type, self._player_index(), tuple(data))
            try:
                action.write_data(P.Writer())
            except (P.ProtocolError, TypeError, ValueError, struct.error) as e:
                raise ValueError(f"bad data for {action.name}: {data!r} ({e})") from e
            self.pending_actions.append(action)

    def schedule(self, tick: int, action_type: int, data: tuple = ()) -> None:
        """Queue an InputAction for the closure of a given tick (or the first after it).

        With it, two actions can be a chosen number of ticks apart: a StartWalking
        and a StopWalking `n` ticks later move the character `n` ticks exactly."""
        with self._lock:
            if self.disconnected_reason is not None:
                raise JoinError(f"not connected: {self.disconnected_reason}")
            action = P.InputAction(action_type, self._player_index(), tuple(data))
            try:
                action.write_data(P.Writer())
            except (P.ProtocolError, TypeError, ValueError, struct.error) as e:
                raise ValueError(f"bad data for {action.name}: {data!r} ({e})") from e
            self.scheduled.append((tick, action))

    def _player_index(self) -> int:
        # PlayerJoinGame (echoed by the server) carries our player index; default 0.
        for _tick, _player, name, data in self.stats.echoed_actions:
            if name == "PlayerJoinGame" and data and data[0] == self.peer_id:
                return data[1]
        return 0

    def leave(self) -> None:
        self.stop_background()
        with self._lock:
            try:
                self.sync_out.append(P.SyncAction(P.SYNC["PeerDisconnect"], (0,)))
                self._set_state("DisconnectScheduled")
                self._send_heartbeat()
                for _ in range(5):
                    self._send(
                        P.Header(P.REQUEST_FOR_HEARTBEAT_WHEN_DISCONNECTING),
                        P.RequestForHeartbeatWhenDisconnecting(self.seq, [self.server_seq_next]),
                    )
                    self._recv(0.03)
            except OSError:
                pass  # the server may already be gone; leaving is best effort
            finally:
                self.sock.close()

    def trace_snapshot(self) -> list:
        """A copy of the trace that is safe to iterate while the thread runs."""
        with self._lock:
            return list(self.trace)


WALK_DIRS = {"east": (1.0, 0.0), "west": (-1.0, 0.0), "south": (0.0, 1.0), "north": (0.0, -1.0)}


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--server", required=True)
    ap.add_argument("--name", default="netbot")
    ap.add_argument("--stay", type=float, default=10.0, help="seconds to idle after joining")
    ap.add_argument("--walk", default=None, help="direction:seconds, e.g. east:1.0")
    args = ap.parse_args(argv)
    host, _, port = args.server.rpartition(":")
    c = NetClient((host, int(port)), args.name)
    c.join()
    c.run_for(args.stay)
    if args.walk:
        d, secs = args.walk.split(":")
        c.act(P.ACTION["StartWalking"], WALK_DIRS[d])
        c.run_for(float(secs))
        c.act(P.ACTION["StopWalking"])
        c.run_for(1.0)
    print(c.stats)
    c.leave()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
