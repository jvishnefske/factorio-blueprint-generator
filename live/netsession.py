"""A connection that survives: joins a server, flushes actions, rejoins after a drop.

A protocol-only client is dropped whenever the server's schedule and ours come apart
(a long stall, a skip storm; live/netclient.py). Nothing is lost by that: the player's
character and inventory stay in the world, and joining again with the same name gives
them back (seen live: same character, same inventory, a new peer id). So the session
treats a drop as an incident, not an end: :meth:`ensure` joins again, and everything the
backend does is verified by read-back anyway.

``act`` and ``schedule`` are what live/netverbs.py needs of a client.
"""

from __future__ import annotations

import contextlib
import time

from live.netclient import JoinError, NetClient

#: Ticks after the last action's echo before the server's memory shows its effect. Measured
#: live: a pick-up shows on the cursor 20-40 ms after the echo came in, however low the
#: latency; the first guess (3 ticks) was read too soon after a walk and missed a pick-up.
EFFECT_TICKS = 8


class SessionLost(JoinError):
    """The link to the server is dead (dropped, or the server's tick stopped). A step that
    fails with this is retried after the engine's recover hook joins again."""


class NetSession:
    def __init__(
        self,
        server: tuple[str, int],
        username: str = "netbot",
        log=print,
        client_factory=NetClient,
        clock=time.monotonic,
        sleep=time.sleep,
        crc_sink=None,
        on_event=None,
    ):
        self.crc_sink = crc_sink  # given to every client we join with (live/netclient.CrcLog)
        self.on_event = on_event
        self.server = server
        self.username = username
        self.log = log
        self.client_factory = client_factory
        self.clock = clock
        self.sleep = sleep
        self.client = None
        self.joins = 0
        self.rejoins: list[str] = []  # why each rejoin happened

    def _emit(self, event: str, payload: dict) -> None:
        if self.on_event is None:
            return
        try:
            self.on_event(event, payload)
        except Exception as exc:
            self.log(f"[netsession] on_event({event!r}) raised {type(exc).__name__}: {exc}")

    # -- connection ---------------------------------------------------------------

    def connect(self, join_timeout: float = 90.0) -> NetClient:
        if self.client is not None:
            self.client.stop_background()
        kwargs = {} if self.crc_sink is None else {"crc_sink": self.crc_sink}
        client = self.client_factory(self.server, self.username, log=self.log, **kwargs)
        client.join(timeout=join_timeout)
        client.start_background()
        self.client = client
        self.joins += 1
        self._emit(
            "connected",
            {
                "peer_id": getattr(client, "peer_id", None),
                "tick": client.last_server_tick,
                "joins": self.joins,
            },
        )
        return client

    def ensure(self) -> bool:
        """Join again if the server dropped us; True when that happened."""
        if self.client is not None and self.client.disconnected_reason is None:
            return False
        reason = "never joined" if self.client is None else self.client.disconnected_reason
        self.log(f"[netsession] joining again ({reason})")
        self.rejoins.append(str(reason))
        self._emit("rejoining", {"reason": str(reason), "rejoins": len(self.rejoins)})
        last: Exception | None = None
        for _ in range(3):
            try:
                self.connect()
                self._emit("rejoined", {"reason": str(reason), "joins": self.joins})
                return True
            except (JoinError, OSError) as exc:  # the old peer may linger a moment on the server
                last = exc
                self.sleep(2.0)
        self._emit("rejoin_failed", {"reason": str(reason), "error": str(last)})
        raise JoinError(f"could not join again: {last}")

    def close(self) -> None:
        if self.client is not None:
            with contextlib.suppress(OSError, RuntimeError):  # the server may be gone already
                self.client.leave()
            self.client = None
            self._emit("closed", {"joins": self.joins})

    # -- what the verbs need --------------------------------------------------------------

    def act(self, action_type: int, data: tuple = ()) -> None:
        self.ensure()
        self.client.act(action_type, data)

    def schedule(self, tick: int, action_type: int, data: tuple = ()) -> None:
        self.ensure()
        self.client.schedule(tick, action_type, data)

    # -- the client's clocks, for the mover (it schedules actions on closure ticks) ----------

    @property
    def next_closure_tick(self) -> int | None:
        return None if self.client is None else self.client.next_closure_tick

    @property
    def last_server_tick(self) -> int | None:
        return None if self.client is None else self.client.last_server_tick

    @property
    def disconnected_reason(self) -> str | None:
        return "not connected" if self.client is None else self.client.disconnected_reason

    # -- time -----------------------------------------------------------------------------

    @property
    def tick(self) -> int | None:
        return None if self.client is None else self.client.last_server_tick

    def wait_ticks(self, n: int, timeout: float = 30.0) -> bool:
        """Wait until the server has run `n` more ticks than it has now."""
        c = self.client
        if c is None or c.last_server_tick is None:
            return False
        return self.wait_tick(c.last_server_tick + n, timeout)

    def wait_tick(self, tick: int, timeout: float = 30.0) -> bool:
        deadline = self.clock() + timeout
        while self.clock() < deadline:
            c = self.client
            if c is None or c.disconnected_reason is not None:
                return False
            if c.last_server_tick is not None and c.last_server_tick >= tick:
                return True
            self.sleep(0.005)
        return False

    def flush(self, timeout: float = 10.0) -> bool:
        """Wait until everything queued has gone out, the server has echoed every action back
        and has run past the last of them, so a read of its memory shows the effect.

        The echo matters: a closure that lands on a tick the server skipped is dropped without
        a word (after a stall: live, a pick-up that never happened, found by the read-back),
        and only an echo says an action was taken. False on timeout or a drop."""
        deadline = self.clock() + timeout
        c = self.client
        while c is not None and (c.pending_actions or c.scheduled):
            if self.clock() > deadline or c.disconnected_reason is not None:
                return False
            self.sleep(0.005)
        if c is None:
            return False
        while c.stats.actions_echoed < c.stats.actions_sent:
            if self.clock() > deadline or c.disconnected_reason is not None:
                return False
            self.sleep(0.005)
        if not c.stats.actions_sent:
            return True
        # The server sends us each tick's closure `latency` ticks before it runs it, so the
        # newest tick we have seen is that far ahead of the one its memory shows.
        horizon = c.stats.last_echo_tick + c.latency + EFFECT_TICKS
        return self.wait_tick(horizon, max(0.1, deadline - self.clock()))
