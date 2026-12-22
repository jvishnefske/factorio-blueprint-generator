"""A pristine headless Factorio server for the native-protocol bot (live/netclient.py).

Unlike live/headless_server.py (which drives the server with ``/c`` commands and
is therefore console-tainted), this server never gets a console: stdin is
``/dev/null``, no mods beyond the shipped ones, and :meth:`PristineServer.check_pristine`
scans its logs with :func:`live.oracle.assert_pristine` afterwards. The bot talks to
it only over the game's own UDP protocol and reads state from its memory.

Everything lives under one scratch root (default
``~/.hermes/cache/scratch/fbot-protocol``), never under ``~/.factorio`` or the live
runs::

    <root>/base/proto-<seed>.zip    template created once with --create, never booted
    <root>/runs/<name>/             server write-dir: config.ini, server-settings.json,
                                    saves/server.zip, server-stdout.log, factorio-current.log
"""

from __future__ import annotations

import json
import os
import shutil
import socket
import subprocess
import time
from datetime import datetime
from pathlib import Path

from live import oracle

SEED = 424242
ROOT_ENV = "FBOT_PROTOCOL_ROOT"


def default_root() -> Path:
    env = os.environ.get(ROOT_ENV)
    if env:
        return Path(env).expanduser().resolve()
    return (Path.home() / ".hermes" / "cache" / "scratch" / "fbot-protocol").resolve()


def free_udp_port() -> int:
    with socket.socket(socket.AF_INET, socket.SOCK_DGRAM) as sock:
        sock.bind(("127.0.0.1", 0))
        return int(sock.getsockname()[1])


def lan_address() -> str:
    """This host's primary LAN IPv4 address (the interface the default route uses).

    A UDP ``connect`` only selects a route; nothing is sent."""
    with socket.socket(socket.AF_INET, socket.SOCK_DGRAM) as sock:
        sock.connect(
            ("192.0.2.1", 9)
        )  # TEST-NET-1: never routed anywhere, only the route is chosen
        return str(sock.getsockname()[0])


def server_settings(name: str = "fbot-protocol") -> dict:
    """server-settings.json for a private localhost bot server.

    ``require_user_verification`` must be false: the bot has no factorio.com token.
    ``auto_pause`` is off so the map keeps ticking whoever is connected.
    """
    return {
        "name": name,
        "description": "factorio-bot native protocol spike",
        "visibility": {"public": False, "lan": False},
        "max_players": 0,
        "require_user_verification": False,
        "allow_commands": "admins-only",
        "auto_pause": False,
        "autosave_interval": 0,
        "autosave_slots": 1,
        "afk_autokick_interval": 0,
        "non_blocking_saving": False,
        "max_upload_in_kilobytes_per_second": 0,
        "minimum_latency_in_ticks": 0,
        "only_admins_can_pause_the_game": True,
    }


def ensure_template(root: Path, seed: int = SEED) -> Path:
    """A ``--create``'d save for `seed` under `root`/base; never booted, only copied."""
    base = root / "base"
    save = base / f"proto-{seed}.zip"
    if save.exists():
        return save
    work = base / "create-workdir"
    work.mkdir(parents=True, exist_ok=True)
    (work / "config.ini").write_text(
        f"[path]\nread-data={oracle.FACTORIO_DATA}\nwrite-data={work}\n"
    )
    mgs = base / "map-gen-settings.json"
    mgs.write_text(json.dumps({"seed": seed}))
    res = subprocess.run(
        [
            str(oracle.FACTORIO_BIN),
            "-c",
            str(work / "config.ini"),
            "--create",
            str(save),
            "--map-gen-settings",
            str(mgs),
        ],
        capture_output=True,
        text=True,
        timeout=300,
    )
    if res.returncode != 0 or not save.exists():
        raise RuntimeError(f"--create failed: {res.stdout[-800:]} {res.stderr[-800:]}")
    return save


class PristineServer:
    """``factorio --start-server`` on a copy of the template, stdin closed."""

    def __init__(
        self,
        root: Path | None = None,
        name: str | None = None,
        port: int | None = None,
        seed: int = SEED,
        settings: dict | None = None,
        bind: str = "127.0.0.1",
        run_dir: Path | None = None,
        save: Path | None = None,
        extra_args: list[str] | None = None,
        launcher_prefix: list[str] | None = None,
        whitelist: list[str] | None = None,
    ):
        self.bind = bind
        #: Extra command-line arguments (az/real: ``--rcon-port``/``--rcon-password`` for the
        #: flagged non-pristine fast mode). None keeps the console-free default.
        self.extra_args = list(extra_args or [])
        #: argv words put in front of the game command (e.g. a wrapper that execs it)
        self.launcher_prefix = list(launcher_prefix) if launcher_prefix else []
        #: Optional username whitelist written to ``server-whitelist.json``; when set, Factorio
        #: rejects every other LAN username with status 15 (pristine, no console/mods needed).
        self.whitelist = list(whitelist) if whitelist is not None else None
        self.start_save = save  # a save to boot instead of the seed's fresh template
        self.root = (root or default_root()).resolve()
        self.name = name or datetime.now().strftime("srv-%Y%m%d-%H%M%S-%f")
        self.dir = Path(run_dir).resolve() if run_dir else self.root / "runs" / self.name
        self.port = port or free_udp_port()
        self.seed = seed
        self.settings = settings or server_settings()
        self.proc: subprocess.Popen | None = None
        self.stdout_log = self.dir / "server-stdout.log"

    @property
    def pid(self) -> int:
        assert self.proc is not None
        return self.proc.pid

    def start(self, timeout: float = 180.0) -> PristineServer:
        template = self.start_save or ensure_template(self.root, self.seed)
        (self.dir / "saves").mkdir(parents=True, exist_ok=True)  # a seeded run already has one
        save = self.dir / "saves" / "server.zip"
        shutil.copyfile(template, save)
        (self.dir / "config.ini").write_text(
            f"[path]\nread-data={oracle.FACTORIO_DATA}\nwrite-data={self.dir}\n"
        )
        (self.dir / "server-settings.json").write_text(json.dumps(self.settings, indent=2))
        cmd = [
            *self.launcher_prefix,
            str(oracle.FACTORIO_BIN),
            "-c",
            str(self.dir / "config.ini"),
            "--start-server",
            str(save),
            "--server-settings",
            str(self.dir / "server-settings.json"),
            "--port",
            str(self.port),
            "--bind",
            self.bind,
        ]
        if self.whitelist is not None:
            wl_path = self.dir / "server-whitelist.json"
            wl_path.write_text(json.dumps(self.whitelist))
            cmd += ["--use-server-whitelist", "--server-whitelist", str(wl_path)]
        cmd += self.extra_args
        with self.stdout_log.open("wb") as log:
            # stdin is /dev/null: no console command can ever reach this server.
            self.proc = subprocess.Popen(
                cmd,
                stdin=subprocess.DEVNULL,
                stdout=log,
                stderr=subprocess.STDOUT,
                start_new_session=True,
            )
        deadline = time.monotonic() + timeout
        while time.monotonic() < deadline:
            if self.stdout_log.exists() and "to(InGame)" in self.stdout_log.read_text(
                errors="replace"
            ):
                return self
            if self.proc.poll() is not None:
                raise RuntimeError(
                    f"server exited early ({self.proc.returncode}); see {self.stdout_log}"
                )
            time.sleep(0.3)
        self.stop()
        raise TimeoutError(f"server never reached InGame; see {self.stdout_log}")

    def log_text(self) -> str:
        return self.stdout_log.read_text(errors="replace") if self.stdout_log.exists() else ""

    def check_pristine(self) -> None:
        """Raise unless the server's logs show no console command and no extra mods."""
        oracle.assert_pristine(self.dir)

    def stop(self) -> None:
        if self.proc is not None and self.proc.poll() is None:
            self.proc.terminate()
            try:
                self.proc.wait(timeout=20)
            except subprocess.TimeoutExpired:
                self.proc.kill()
                self.proc.wait(timeout=10)
        self.proc = None

    def __enter__(self) -> PristineServer:
        return self.start()

    def __exit__(self, *exc) -> None:
        self.stop()


def main(argv: list[str] | None = None) -> int:
    """Run a pristine server until SIGTERM/SIGINT: the long-lived server of a lab session.

    python -m live.netserver --bind lan --port 34297 --root ~/.hermes/cache/scratch/fbot-lan
    """
    import argparse
    import signal

    ap = argparse.ArgumentParser(description=(main.__doc__ or "").splitlines()[0])
    ap.add_argument("--bind", default="127.0.0.1", help="address, or 'lan' for this host's LAN IP")
    ap.add_argument("--port", type=int, default=None)
    ap.add_argument("--root", type=Path, default=None)
    ap.add_argument("--name", default=None)
    ap.add_argument("--seed", type=int, default=SEED)
    ap.add_argument("--autosave-minutes", type=float, default=0.0)
    args = ap.parse_args(argv)
    settings = server_settings()
    settings["autosave_interval"] = args.autosave_minutes
    bind = lan_address() if args.bind == "lan" else args.bind
    srv = PristineServer(
        root=args.root,
        name=args.name,
        port=args.port,
        seed=args.seed,
        settings=settings,
        bind=bind,
    )
    stop = False

    def _stop(*_):
        nonlocal stop
        stop = True

    signal.signal(signal.SIGTERM, _stop)
    signal.signal(signal.SIGINT, _stop)
    srv.start()
    print(
        json.dumps({"pid": srv.pid, "bind": bind, "port": srv.port, "dir": str(srv.dir)}),
        flush=True,
    )
    try:
        while not stop and srv.proc is not None and srv.proc.poll() is None:
            time.sleep(0.5)
    finally:
        srv.stop()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
