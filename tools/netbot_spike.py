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
from live.servermem import ServerMemory  # noqa: E402


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--stay", type=float, default=30.0)
    ap.add_argument("--walk", type=float, default=1.0)
    ap.add_argument("--name", default="netbot")
    args = ap.parse_args(argv)

    report: dict = {"stay_s": args.stay, "walk_s": args.walk}
    t_start = time.monotonic()
    server = PristineServer()
    server.start()
    report["server_dir"] = str(server.dir)
    report["server_pid"] = server.pid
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
            (server.dir / "netclient-trace.txt").write_text("\n".join(map(str, client.trace)))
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
            t for t in client.trace if t[1] in ("latency", "skipped", "resend", "request")
        ]
        (server.dir / "netclient-trace.txt").write_text("\n".join(map(str, client.trace)))
        client.stop_background()
        client.leave()
        time.sleep(1.0)
        mem.close()
    finally:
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
        if moved is not None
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
