"""Spike: join a pristine headless server with live/netclient.py, stay, walk, verify.

1. boot a pristine server (live/netserver.py: stdin closed, no mods, no console);
2. join it with the protocol-only client (no game, no simulation);
3. stay connected for --stay seconds sending keepalive heartbeats;
4. send StartWalking(east) for --walk seconds, then StopWalking;
5. verify the character moved by reading the SERVER process's memory
   (live/servermem.py), and that the server echoed our actions back;
6. leave, stop the server, and check its logs are pristine.

Writes a JSON report next to the server's run directory and prints it.

    python tools/netbot_spike.py --stay 300 --walk 1.0
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from live import netproto as P  # noqa: E402
from live.netclient import NetClient  # noqa: E402
from live.netserver import PristineServer  # noqa: E402
from live.servermem import (  # noqa: E402
    FIXED_SCALE,
    SYM_ITEM_INDEX,
    TREE_VTABLE,
    ServerMemory,
    character_inventory,
    prototype_ids,
    vtable_ptr,
)


def walk_vector(dx: float, dy: float) -> tuple[float, float]:
    """Unit direction scaled just under 1: the game rejects longer vectors
    ("Bad InputAction::StartWalking. Walking vector can't be longer than 1")."""
    d = (dx * dx + dy * dy) ** 0.5
    return (dx / d * 0.9999, dy / d * 0.9999)


def _nearest_tree(
    trees: list[tuple[float, float]], pos: tuple[float, float]
) -> tuple[float, float]:
    return min(trees, key=lambda t: (t[0] - pos[0]) ** 2 + (t[1] - pos[1]) ** 2)


def _walk_to_nearest_tree(
    client: NetClient,
    mem: ServerMemory,
    char: int,
    trees: list[tuple[float, float]],
    start_pos: tuple[float, float],
) -> tuple[float, float] | None:
    """Walk toward the nearest tree in `trees`; return settled position or None if vanished."""
    t0 = time.monotonic()
    walking = None
    last, last_t = start_pos, t0
    while time.monotonic() - t0 < 30:
        p = mem.position(char)
        if p is None:
            client.act(P.ACTION["StopWalking"])
            return None
        tx, ty = _nearest_tree(trees, p)
        dx, dy = tx - p[0], ty - p[1]
        if dx * dx + dy * dy < 2.5**2:
            break
        if abs(p[0] - last[0]) + abs(p[1] - last[1]) > 0.05:
            last, last_t = p, time.monotonic()
        elif walking and time.monotonic() - last_t > 1.0:
            break  # blocked (by other trees): try to mine from here
        vec = walk_vector(dx, dy)
        if walking is None or abs(vec[0] - walking[0]) + abs(vec[1] - walking[1]) > 0.2:
            client.act(P.ACTION["StartWalking"], vec)
            walking = vec
        time.sleep(0.05)
    client.act(P.ACTION["StopWalking"])
    time.sleep(0.3)
    return mem.position(char)


def _mine_tree_at(
    client: NetClient,
    mem: ServerMemory,
    char: int,
    tx: float,
    ty: float,
    tree_vptr: int,
) -> dict:
    """Select the tree at `(tx, ty)`, mine until wood increases (up to 10s), return stats."""
    wood = prototype_ids(mem, SYM_ITEM_INDEX)["wood"]
    inv0 = character_inventory(mem, char)
    client.act(
        P.ACTION["SelectedEntityChanged"], (round(tx * FIXED_SCALE), round(ty * FIXED_SCALE))
    )
    client.act(P.ACTION["BeginMining"])
    t1 = time.monotonic()
    inv1 = inv0
    while time.monotonic() - t1 < 10:
        time.sleep(0.25)
        inv1 = character_inventory(mem, char)
        if inv1.get(wood, 0) > inv0.get(wood, 0):
            break
    client.act(P.ACTION["StopMining"])
    return {
        "wood": [inv0.get(wood, 0), inv1.get(wood, 0)],
        "mine_s": round(time.monotonic() - t1, 2),
        "tree_gone": all(abs(x - tx) + abs(y - ty) > 0.01 for _a, x, y in mem.entities(tree_vptr)),
        "ok": inv1.get(wood, 0) > inv0.get(wood, 0),
    }


def mine_nearest_tree(
    client: NetClient,
    mem: ServerMemory,
    char: int,
    exclude: list[tuple[float, float]] | None = None,
) -> dict:
    """Walk toward the nearest tree (closed loop on the server's memory), select it,
    BeginMining, and check the wood count in the character's inventory.

    Trees within 0.01 tiles of a position in `exclude` are ignored (a caller that
    failed on one tree asks for the next-nearest)."""
    tree_vptr = vtable_ptr(mem.pid, TREE_VTABLE)
    skip = exclude or []
    trees = [
        (x, y)
        for _a, x, y in mem.entities(tree_vptr)
        if all(abs(x - ex) + abs(y - ey) > 0.01 for ex, ey in skip)
    ]
    pos = mem.position(char)
    if not trees or pos is None:
        return {"ok": False, "why": "no tree or no character"}
    out: dict = {"start": pos, "trees_seen": len(trees)}
    t0 = time.monotonic()
    p = _walk_to_nearest_tree(client, mem, char, trees, pos)
    if p is None:
        return {**out, "ok": False, "why": "character vanished (died / respawned?)"}
    tx, ty = _nearest_tree(trees, p)
    out.update(
        reached=p,
        tree=(tx, ty),
        walk_s=round(time.monotonic() - t0, 2),
        distance=round(((tx - p[0]) ** 2 + (ty - p[1]) ** 2) ** 0.5, 2),
    )
    out.update(_mine_tree_at(client, mem, char, tx, ty, tree_vptr))
    return out


def _probe(args, client: NetClient, server: PristineServer, report: dict) -> int:
    """One protocol experiment; the verdict is what the server did, not pass/fail."""
    if args.probe_crc:
        tick = client.last_server_tick or 0
        client.act(P.ACTION["CheckCRC"], (0, tick))
        report["probe"] = f"sent CheckCRC(crc=0, tick={tick})"
    else:
        client.stop_background()
        t0 = time.monotonic()
        time.sleep(args.probe_stall)
        report["probe"] = f"no heartbeats for {time.monotonic() - t0:.1f} s"
        client.start_background()
    time.sleep(5.0)
    report["disconnected_reason"] = client.disconnected_reason
    report["latency_events"] = [t for t in client.trace_snapshot() if t[1] != "send"]
    client.stop_background()
    if client.disconnected_reason is None:
        client.leave()
    time.sleep(1.0)
    server.stop()
    report["server_log_tail"] = [
        ln.strip()
        for ln in server.log_text().splitlines()
        if "Warning" in ln or "disconnect" in ln.lower() or "JOIN" in ln or "LEAVE" in ln
    ][:20]
    print(json.dumps(report, indent=1, default=str))
    return 0


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--stay", type=float, default=30.0)
    ap.add_argument("--walk", type=float, default=1.0)
    ap.add_argument("--name", default="netbot")
    ap.add_argument(
        "--probe-crc",
        action="store_true",
        help="after joining, send a CheckCRC action and report how the server reacts",
    )
    ap.add_argument(
        "--probe-stall",
        type=float,
        default=0.0,
        help="after joining, stop heartbeating for this many seconds, then resume",
    )
    args = ap.parse_args(argv)

    report: dict = {"stay_s": args.stay, "walk_s": args.walk}
    t_start = time.monotonic()
    server = PristineServer()
    server.start()
    report["server_dir"] = str(server.dir)
    report["server_pid"] = server.pid
    mem = None
    try:
        mem = ServerMemory(server.pid)
        report["characters_before_join"] = mem.characters()
        client = NetClient(("127.0.0.1", server.port), args.name)
        client.join()
        client.start_background()
        report["joined_after_s"] = round(time.monotonic() - t_start, 2)
        report["peer_id"] = client.peer_id
        report["map_crc_matches"] = client.map_crc_matches
        time.sleep(3.0)  # let PlayerJoinGame create the character
        chars = mem.characters()
        report["characters_after_join"] = chars
        if len(chars) != 1:
            raise RuntimeError(f"expected exactly one character after joining, found {chars}")
        addr = chars[0][0]
        if args.probe_crc or args.probe_stall:
            return _probe(args, client, server, report)
        t_stay = time.monotonic()
        positions = []
        while time.monotonic() - t_stay < args.stay and client.disconnected_reason is None:
            time.sleep(max(0.0, min(10.0, args.stay - (time.monotonic() - t_stay))))
            positions.append(
                (round(time.monotonic() - t_stay, 1), mem.position(addr), client.last_server_tick)
            )
        report["stay_samples"] = positions
        report["stayed_s"] = round(time.monotonic() - t_stay, 1)
        report["disconnected_reason"] = client.disconnected_reason
        if client.disconnected_reason:
            (server.dir / "netclient-trace.txt").write_text(
                "\n".join(map(str, client.trace_snapshot()))
            )
            raise RuntimeError(client.disconnected_reason)

        before = mem.position(addr)
        tick_before = client.last_server_tick
        client.act(P.ACTION["StartWalking"], (1.0, 0.0))
        time.sleep(args.walk)
        client.act(P.ACTION["StopWalking"])
        time.sleep(1.5)
        after = mem.position(addr)
        report["walk"] = {
            "before": before,
            "after": after,
            "tick_before": tick_before,
            "tick_after": client.last_server_tick,
            "dx_tiles": None if not (before and after) else round(after[0] - before[0], 4),
            "dy_tiles": None if not (before and after) else round(after[1] - before[1], 4),
        }
        report["mine"] = mine_nearest_tree(client, mem, addr)
        report["our_actions_sent"] = [(t, a.name, a.data) for t, a in client.sent_actions]
        report["our_actions_echoed"] = [
            e for e in client.stats.echoed_actions if e[2] in ("StartWalking", "StopWalking")
        ]
        st = client.stats
        report["stats"] = {
            k: getattr(st, k)
            for k in (
                "s2c_heartbeats",
                "c2s_heartbeats",
                "resent_on_request",
                "skipped_closures",
                "crc_actions_seen",
                "closures_sent",
            )
        }
        report["client_states"] = [s for _, s in st.states]
        report["latency_events"] = [
            t
            for t in client.trace_snapshot()
            if t[1] in ("latency", "skipped", "resend", "request")
        ]
        (server.dir / "netclient-trace.txt").write_text(
            "\n".join(map(str, client.trace_snapshot()))
        )
        client.stop_background()
        client.leave()
        time.sleep(1.0)
    finally:
        if mem is not None:
            mem.close()
        server.stop()
    log = server.log_text()
    report["server_log_join_lines"] = [
        ln.strip()
        for ln in log.splitlines()
        if any(
            k in ln
            for k in (
                "JOIN",
                "LEAVE",
                "stateChanged",
                "desync",
                "Desync",
                "dropp",
                "Disconnect",
                "kick",
            )
        )
    ]
    try:
        server.check_pristine()
        report["pristine"] = True
    except RuntimeError as e:
        report["pristine"] = f"FAIL: {e}"
    moved = report.get("walk", {}).get("dx_tiles")
    report["verdict"] = (
        "PASS"
        if report.get("mine", {}).get("ok")
        and moved is not None
        and moved > 1.0
        and report["pristine"] is True
        and not report.get("disconnected_reason")
        else "FAIL"
    )
    out = server.dir / "netbot-spike-report.json"
    out.write_text(json.dumps(report, indent=1, default=str))
    print(json.dumps(report, indent=1, default=str))
    return 0 if report["verdict"] == "PASS" else 1


if __name__ == "__main__":
    raise SystemExit(main())
