"""Capture a real multiplayer session through the logging UDP proxy (ground truth).

Boots a pristine headless server (live/netserver.py), starts live/udpproxy.py in
front of it, and joins it with the real GUI game (``--mp-connect``) on a private
Xvfb. Then: idle, walk (xdotool key holds), open/close the inventory, try to mine
around the character, idle, quit. Every step is timestamped in events.json so
the datagrams can be lined up with what was done.

Output directory (default under ~/.hermes/cache/scratch/fbot-protocol/captures/):
session.fcap, events.json, client/ (client write-dir + game.log), server run dir.

Needs Xvfb and xdotool on PATH (the flake devshell has them).

    python tools/netcap_session.py --display :71
"""

from __future__ import annotations

import argparse
import json
import os
import shutil
import subprocess
import sys
import time
from datetime import datetime
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from live import oracle  # noqa: E402
from live.netserver import PristineServer, default_root, free_udp_port  # noqa: E402

USERNAME = "protobot"  # throwaway name; the handshake carries it in clear


class Session:
    def __init__(self, out: Path, display: str):
        self.out = out
        self.display = display
        self.events: list[dict] = []
        self.procs: list[subprocess.Popen] = []

    def mark(self, what: str, **kw) -> None:
        ev = {"t": time.time(), "what": what, **kw}
        self.events.append(ev)
        print(f"[{datetime.now():%H:%M:%S}] {what} {kw if kw else ''}", flush=True)
        (self.out / "events.json").write_text(json.dumps(self.events, indent=1))

    def env(self) -> dict:
        env = dict(os.environ)
        env["DISPLAY"] = self.display
        return env

    def xdo(self, *args: str) -> None:
        subprocess.run(
            [shutil.which("xdotool") or "xdotool", *args],
            env=self.env(),
            capture_output=True,
            check=False,
        )


def client_config(workdir: Path) -> Path:
    workdir.mkdir(parents=True, exist_ok=True)
    cfg = workdir / "config.ini"
    cfg.write_text(
        "[path]\n"
        f"read-data={oracle.FACTORIO_DATA}\n"
        f"write-data={workdir}\n"
        "[graphics]\nfull-screen=false\nwindow-width=1280\nwindow-height=720\n"
        "graphics-quality=very-low\nvideo-memory-usage=low\n"
        "[sound]\nmaster-volume=0.0\n"
        "[interface]\nshow-tips-and-tricks-notifications=false\n"
    )
    (workdir / "player-data.json").write_text(
        json.dumps({"service-username": USERNAME, "latest-multiplayer-connections": []})
    )
    return cfg


def wait_log(path: Path, needle: str, timeout: float, proc: subprocess.Popen | None = None) -> bool:
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        if path.exists() and needle in path.read_text(errors="replace"):
            return True
        if proc is not None and proc.poll() is not None:
            return False
        time.sleep(0.5)
    return False


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--display", default=":71")
    ap.add_argument("--out", type=Path, default=None)
    ap.add_argument("--idle", type=float, default=20.0)
    args = ap.parse_args(argv)
    from factorio_bot.safepath import confined, x_display

    # ':N' rebuilt from its number: nothing else reaches Xvfb's or the game's argv.
    args.display = x_display(args.display)
    root = default_root()
    out = args.out or root / "captures" / datetime.now().strftime("cap-%Y%m%d-%H%M%S")
    out = confined(out, root)
    out.mkdir(parents=True, exist_ok=False)
    s = Session(out, args.display)

    server = PristineServer(root=root, name=out.name + "-server")
    proxy_port = free_udp_port()
    xvfb = proxy = game = None
    try:
        s.mark("server-start", port=server.port)
        server.start()
        s.mark("server-ingame", pid=server.pid, dir=str(server.dir))
        proxy = subprocess.Popen(
            [
                sys.executable,
                "-m",
                "live.udpproxy",
                "--listen",
                str(proxy_port),
                "--server",
                f"127.0.0.1:{server.port}",
                "--out",
                str(out / "session.fcap"),
            ],
            cwd=Path(__file__).resolve().parent.parent,
        )
        s.mark("proxy-start", pid=proxy.pid, port=proxy_port)
        xvfb = subprocess.Popen(
            [shutil.which("Xvfb") or "Xvfb", args.display, "-screen", "0", "1280x720x24"],
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
        )
        time.sleep(1.5)
        if xvfb.poll() is not None:
            raise RuntimeError(f"Xvfb could not bind {args.display}")
        cdir = out / "client"
        cfg = client_config(cdir)
        log = (cdir / "game.log").open("wb")
        game = subprocess.Popen(
            [
                str(oracle.FACTORIO_BIN),
                "-c",
                str(cfg),
                "--disable-migration-window",
                "--mp-connect",
                f"127.0.0.1:{proxy_port}",
            ],
            stdout=log,
            stderr=subprocess.STDOUT,
            env=s.env(),
        )
        s.mark("client-start", pid=game.pid)
        if not wait_log(cdir / "game.log", "to(InGame)", 240, game):
            s.mark("client-never-ingame")
            return 1
        s.mark("client-ingame")
        time.sleep(3)
        win = subprocess.run(
            [shutil.which("xdotool") or "xdotool", "search", "--name", "Factorio"],
            env=s.env(),
            capture_output=True,
            text=True,
        ).stdout.split()
        if win:
            s.xdo("windowfocus", "--sync", win[0])
        s.mark("idle-begin")
        time.sleep(args.idle)
        s.mark("idle-end")

        for key, secs in (("d", 1.0), ("s", 1.0), ("a", 0.5)):
            s.mark("walk-keydown", key=key)
            s.xdo("keydown", key)
            time.sleep(secs)
            s.xdo("keyup", key)
            s.mark("walk-keyup", key=key)
            time.sleep(1.0)

        time.sleep(2)
        s.mark("inventory-open")
        s.xdo("key", "e")
        time.sleep(2)
        s.mark("inventory-close")
        s.xdo("key", "e")
        time.sleep(2)

        # Mine whatever is around the character (trees, rocks, ore): hold right button.
        for dx, dy in (
            (0, 0),
            (64, 0),
            (-64, 0),
            (0, 64),
            (0, -64),
            (96, 96),
            (-96, -96),
            (128, -64),
            (-128, 64),
        ):
            x, y = 640 + dx, 360 + dy
            s.xdo("mousemove", str(x), str(y))
            time.sleep(0.3)
            s.mark("mine-down", x=x, y=y)
            s.xdo("mousedown", "3")
            time.sleep(1.5)
            s.xdo("mouseup", "3")
            s.mark("mine-up", x=x, y=y)
            time.sleep(0.5)

        s.mark("idle2-begin")
        time.sleep(10)
        s.mark("idle2-end")
        subprocess.run(
            [shutil.which("import") or "import", "-window", "root", str(out / "final.png")],
            env=s.env(),
            capture_output=True,
        )
        s.mark("client-quit")
        game.terminate()
        game.wait(timeout=30)
        time.sleep(3)
        return 0
    finally:
        for p in (game, xvfb):
            if p is not None and p.poll() is None:
                p.terminate()
                try:
                    p.wait(timeout=20)
                except subprocess.TimeoutExpired:
                    p.kill()
        if proxy is not None and proxy.poll() is None:
            proxy.terminate()
            proxy.wait(timeout=10)
        server.stop()
        shutil.copy(server.stdout_log, out / "server-stdout.log")
        try:
            server.check_pristine()
            s.mark("server-pristine-ok")
        except RuntimeError as e:
            s.mark("server-pristine-FAIL", err=str(e))


if __name__ == "__main__":
    raise SystemExit(main())
