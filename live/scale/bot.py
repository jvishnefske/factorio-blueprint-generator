"""One protocol-bot instance for the scale tests.

    python -m live.scale.bot --mode headless --root DIR --name N --port P [--template ZIP]
                             [--seconds S] [--ksm]
    python -m live.scale.bot --mode client --host H --port P [--name N] [--seconds S]

``headless``: a self-contained instance. This process spawns its own pristine
server (it must be the server's parent: only the parent may read its
``/proc/<pid>/mem`` under ptrace_scope 1), joins it with the protocol client and
keeps mining trees. ``client``: only the protocol client, walking a square, for
the one-server-many-clients variant.

stdout carries one JSON object per line: ``ready``, a ``tick`` every 5 s and a final
``exit``. Everything else goes to stderr. SIGTERM/SIGINT close it gracefully (leave,
stop the server, exit 0); losing the server or the connection exits non-zero.

The decisions live in live/scale/botlogic.py; this module only wires them to a
real server, client and server memory.
"""

from __future__ import annotations

import os
import sys
import threading
import time

from live import netproto as P
from live.netclient import NetClient
from live.netserver import SEED, PristineServer
from live.scale import botlogic as L
from live.scale.ksmwrap import ksm_prefix
from live.servermem import (
    SYM_ITEM_INDEX,
    ServerMemory,
    character_inventory,
    prototype_ids,
)
from tools.netbot_spike import mine_nearest_tree, walk_vector

CHARACTER_WAIT_S = 20.0
WORKER_JOIN_S = 3.0


def log_err(*parts) -> None:
    print(*parts, file=sys.stderr, flush=True)


def new_client(host: str, port: int, name: str) -> NetClient:
    addr = L.local_address(host)
    client = NetClient((addr, int(port)), name, log=log_err)
    client.join()
    client.start_background()
    return client


def wait_character(mem: ServerMemory, shutdown: L.Shutdown) -> int:
    """The address of our character, once the server created it."""
    deadline = time.monotonic() + CHARACTER_WAIT_S
    while time.monotonic() < deadline and not shutdown.requested:
        chars = mem.characters()
        if chars:
            return chars[0][0]
        shutdown.wait(0.5)
    raise RuntimeError("no character appeared after joining")


def make_attempt(client, mem: ServerMemory, state: dict):
    """`tree_loop`'s attempt: re-find the character, mine the nearest allowed tree."""
    wood_id: list[int] = []

    def wood_count(char: int) -> int:
        if not wood_id:
            wood_id.append(prototype_ids(mem, SYM_ITEM_INDEX)["wood"])
        return character_inventory(mem, char).get(wood_id[0], 0)

    def attempt(exclude):
        chars = mem.characters()
        if not chars:
            return {"ok": False, "why": "no character"}
        char = chars[0][0]
        state["wood"] = wood_count(char)
        return mine_nearest_tree(client, mem, char, exclude)

    return attempt


def headless_worker(client, mem, shutdown: L.Shutdown, state: dict) -> None:
    """The thread that mines trees; ends when `tree_loop` sees the shutdown flag."""
    guarded = L.GuardedClient(client, shutdown)

    def leg(vector):
        return L.walk_leg(
            guarded.act,
            lambda s: shutdown_pause(shutdown, s),
            walk_vector(*vector),
            L.SQUARE_LEG_S,
            P.ACTION["StartWalking"],
            P.ACTION["StopWalking"],
        )

    try:
        L.tree_loop(
            make_attempt(guarded, mem, state),
            leg,
            lambda s: shutdown_pause(shutdown, s),
            state,
            lambda: shutdown.requested,
        )
    except L.Stopped:
        pass  # a requested shutdown ends the cycle loop normally
    except Exception as e:  # keep the reason: the main loop keeps running and reports ticks
        state["worker_died"] = f"{type(e).__name__}: {e}"
        log_err(f"[bot] worker died: {state['worker_died']}")


def shutdown_pause(shutdown: L.Shutdown, seconds: float) -> L.Stop | None:
    """A worker-thread sleep that ends early on shutdown (the main loop owns the rest)."""
    if shutdown.wait(seconds):
        return L.Stop(shutdown.reason, True)
    return None


def close_instance(client, server, mem, worker, shutdown: L.Shutdown) -> list[str]:
    """Graceful close: unwind the worker, stop walking, leave, stop the server."""
    shutdown.request()
    if worker is not None:
        worker.join(WORKER_JOIN_S)
    steps = []
    if client is not None:
        steps += [
            ("stop walking", lambda: client.act(P.ACTION["StopWalking"])),
            ("leave", client.leave),
        ]
    if mem is not None and (worker is None or not worker.is_alive()):
        steps.append(("close memory", mem.close))
    if server is not None:
        steps.append(("stop server", server.stop))
    return L.close_all(steps)


def run_headless(args, shutdown: L.Shutdown) -> int:
    server = client = mem = worker = None
    state: dict = {"wood": None}
    stop: L.Stop | None = None
    try:
        args.root.mkdir(parents=True, exist_ok=True)
        if args.template:
            L.seed_template(args.root, args.template, SEED)
        server = PristineServer(
            root=args.root,
            name=args.name,
            port=args.port,
            launcher_prefix=ksm_prefix() if args.ksm else None,
        )
        server.start()
        mem = ServerMemory(server.pid)
        client = new_client("127.0.0.1", server.port, args.name)
        wait_character(mem, shutdown)
        ticks = L.TickEmitter(
            lambda: {
                "tick": client.last_server_tick,
                "wood": state.get("wood"),
                "trees": state.get("trees"),
            }
        )

        def alive() -> str | None:
            if client.disconnected_reason:
                return f"disconnected: {client.disconnected_reason}"
            if server.proc is None or server.proc.poll() is not None:
                return f"server exited (rc {server.proc.returncode if server.proc else '?'})"
            return None

        session = L.Session(shutdown, ticks, alive, args.seconds)
        L.emit(
            L.ready_event(
                {"bot": os.getpid(), "server": server.pid},
                server.port,
                ksm=L.ksm_outcome(server.log_text()) if args.ksm else None,
            )
        )
        worker = threading.Thread(
            target=headless_worker,
            args=(client, mem, shutdown, state),
            name="mine",
            daemon=True,
        )
        worker.start()
        while stop is None:
            stop = session.pause(0.5)
    except Exception as e:
        stop = L.Stop(f"{type(e).__name__}: {e}", shutdown.requested)
    errors = close_instance(client, server, mem, worker, shutdown)
    L.emit(L.final_exit_event(stop.reason, state, errors))
    return stop.code


def run_client(args, shutdown: L.Shutdown) -> int:
    client = None
    stop: L.Stop | None = None
    try:
        client = new_client(args.host, args.port, args.name)
        ticks = L.TickEmitter(lambda: {"tick": client.last_server_tick, "wood": None})
        session = L.Session(
            shutdown,
            ticks,
            lambda: (
                f"disconnected: {client.disconnected_reason}"
                if client.disconnected_reason
                else None
            ),
            args.seconds,
        )
        L.emit(L.ready_event({"bot": os.getpid(), "server": None}, args.port))
        legs = L.square_legs()
        while stop is None:
            stop = L.walk_leg(
                client.act,
                session.pause,
                walk_vector(*next(legs)[1]),
                L.SQUARE_LEG_S,
                P.ACTION["StartWalking"],
                P.ACTION["StopWalking"],
            )
    except Exception as e:
        stop = L.Stop(f"{type(e).__name__}: {e}", shutdown.requested)
    errors = close_instance(client, None, None, None, shutdown)
    L.emit(L.exit_event(stop.reason, errors=errors))
    return stop.code


def main(argv: list[str] | None = None) -> int:
    args = L.parse_bot_args(argv)
    shutdown = L.Shutdown()
    shutdown.install()
    return run_headless(args, shutdown) if args.mode == "headless" else run_client(args, shutdown)


if __name__ == "__main__":
    raise SystemExit(main())
