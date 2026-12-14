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
    ):
        self.root = (root or default_root()).resolve()
        self.name = name or datetime.now().strftime("srv-%Y%m%d-%H%M%S-%f")
        self.dir = self.root / "runs" / self.name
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
        template = ensure_template(self.root, self.seed)
        (self.dir / "saves").mkdir(parents=True, exist_ok=False)
        save = self.dir / "saves" / "server.zip"
        shutil.copyfile(template, save)
        (self.dir / "config.ini").write_text(
            f"[path]\nread-data={oracle.FACTORIO_DATA}\nwrite-data={self.dir}\n"
        )
        (self.dir / "server-settings.json").write_text(json.dumps(self.settings, indent=2))
        cmd = [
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
            "127.0.0.1",
        ]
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
