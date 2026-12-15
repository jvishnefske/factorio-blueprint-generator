"""Interactive measurement lab: one live GameSession, driven over a socket.

Booting Factorio under llvmpipe costs ~2 minutes, which makes edit-rerun
experiment loops painfully slow. This dev tool boots ONE session (fresh
deterministic map created with --create if the save does not exist), then
listens on a UNIX socket for python snippets, exec()s them against a shared
namespace (session, and whatever previous snippets defined) and replies with
captured stdout + the repr of a `result` variable if the snippet set one.

Dev tooling only — not part of the bot. Everything it does to the game is
achievement-safe (synthetic input + read-only /proc memory access).

Usage:
    nix-shell -p "python3.withPackages(p:[p.opencv4 p.numpy p.scipy p.xlib p.pytest])" \
        --run 'python live/lab.py live/runs/lab'
    python live/labctl.py live/runs/lab/lab.sock 'print(session.pid)'
"""

from __future__ import annotations

import io
import json
import shutil
import socket
import struct
import subprocess
import sys
import tempfile
import traceback
from contextlib import redirect_stderr, redirect_stdout
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from live.driver import FACTORIO, GameSession  # noqa: E402

SEED = 424242
DISPLAY = ":97"


def create_save(rundir: Path) -> Path:
    """Create a fresh deterministic freeplay save inside the run dir.

    Never touches ~/.factorio: a private config.ini keeps write-data in a
    staging directory made here, so every path on Factorio's command line is
    one this function built (never a caller's string); the finished save is
    then moved into ``rundir/saves``.
    """
    saves = rundir / "saves"
    saves.mkdir(parents=True, exist_ok=True)
    save = saves / f"bench-{SEED}.zip"
    if save.exists():
        return save
    stage = Path(tempfile.mkdtemp(prefix="fbot-create-save-"))
    try:
        staged = stage / f"bench-{SEED}.zip"
        mgs = stage / "map-gen-settings.json"
        mgs.write_text(json.dumps({"seed": SEED}))
        cfg_dir = stage / "create-workdir"
        cfg_dir.mkdir()
        data_dir = FACTORIO.parent.parent / "share" / "factorio" / "data"
        cfg = cfg_dir / "config.ini"
        cfg.write_text(f"[path]\nread-data={data_dir}\nwrite-data={cfg_dir}\n")
        res = subprocess.run(
            [
                str(FACTORIO),
                "-c",
                str(cfg),
                "--create",
                str(staged),
                "--map-gen-settings",
                str(mgs),
            ],
            capture_output=True,
            text=True,
            timeout=300,
        )
        if res.returncode != 0 or not staged.exists():
            raise RuntimeError(f"--create failed: {res.stdout[-2000:]} {res.stderr[-2000:]}")
        shutil.move(staged, save)
    finally:
        shutil.rmtree(stage, ignore_errors=True)
    return save


def recv_msg(conn: socket.socket) -> bytes | None:
    hdr = b""
    while len(hdr) < 4:
        chunk = conn.recv(4 - len(hdr))
        if not chunk:
            return None
        hdr += chunk
    (n,) = struct.unpack("<I", hdr)
    buf = b""
    while len(buf) < n:
        chunk = conn.recv(min(1 << 16, n - len(buf)))
        if not chunk:
            return None
        buf += chunk
    return buf


def send_msg(conn: socket.socket, payload: bytes) -> None:
    conn.sendall(struct.pack("<I", len(payload)) + payload)


def serve(rundir: Path) -> None:
    rundir.mkdir(parents=True, exist_ok=True)
    save = create_save(rundir)
    workdir = rundir / "game"
    if workdir.exists():
        shutil.rmtree(workdir)
    live_save = rundir / "game-save.zip"
    shutil.copyfile(save, live_save)  # play a copy; the bench master stays pristine

    session = GameSession(workdir=workdir, save=live_save, display=DISPLAY, fbdir=rundir / "fb")
    print("[lab] starting Factorio ...", flush=True)
    session.start()
    session.wait_loaded()
    session.ensure_ingame()
    print("[lab] in game", flush=True)

    ns: dict = {"session": session, "rundir": rundir, "ROOT": ROOT}
    sock_path = rundir / "lab.sock"
    sock_path.unlink(missing_ok=True)
    srv = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
    srv.bind(str(sock_path))
    srv.listen(1)
    print(f"[lab] ready on {sock_path}", flush=True)
    try:
        while True:
            conn, _ = srv.accept()
            try:
                code = recv_msg(conn)
                if code is None:
                    continue
                text = code.decode()
                if text.strip() == "__shutdown__":
                    send_msg(conn, b"bye")
                    break
                out = io.StringIO()
                ns.pop("result", None)
                try:
                    with redirect_stdout(out), redirect_stderr(out):
                        exec(text, ns)  # noqa: S102 - dev tool, local socket
                    reply = {"ok": True, "stdout": out.getvalue()}
                    if "result" in ns:
                        reply["result"] = repr(ns["result"])
                except Exception:
                    reply = {"ok": False, "stdout": out.getvalue(), "tb": traceback.format_exc()}
                try:
                    send_msg(conn, json.dumps(reply).encode())
                except OSError:
                    # client gave up waiting (long snippet); results live in ns/files
                    print("[lab] client disconnected before reply", flush=True)
            finally:
                conn.close()
    finally:
        srv.close()
        print("[lab] stopping game", flush=True)
        session.stop()


def main(argv: list[str]) -> None:
    from factorio_bot.safepath import confined

    serve(confined(argv[1]))  # the run dir: inside the checkout or the cwd


if __name__ == "__main__":
    main(sys.argv)
