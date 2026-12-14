"""A real headless Factorio server on a disposable save, driven over stdin.

This is the transport under live/headless_backend.py. Everything about *how* to
boot and talk to a headless ``--start-server`` is live/oracle.py's (boot, the
``to(InGame)`` readiness wait, the one-line ``/c`` collapse, the achievements
warning that makes the first command go twice, the JSON-through-script-output
round trip); this module only keeps one server up across many commands and
adds what a long conversation needs on top:

- **A reply you can trust.** Every query writes its own numbered file; the
  console's own error line ("Cannot execute command ...") is read from the
  captured stdout, so a Lua error is raised at once instead of timing out.
- **Stepping.** The server runs paused; :meth:`HeadlessServer.run_ticks` lets it
  simulate an exact number of ticks (``game.ticks_to_run``) and returns how
  many actually ran. Commands are still answered while it is paused, and the
  simulation is not in real time: an empty map steps at several thousand ticks
  per second.
- **Confinement.** Console use switches achievements off for the save it ran
  on (oracle.py's module docstring). A headless backend run is therefore only
  ever allowed to live under its own root (:func:`default_root`), never under
  ``~/.factorio`` or next to the achievements-enabled live runs, and every run
  directory carries a ``TAINTED.txt`` that says so.

Layout, all under the root::

    <root>/base/bench-<seed>.zip           pristine --create'd template, never booted
    <root>/runs/<stamp>/saves/headless.zip the disposable copy the server runs on
    <root>/runs/<stamp>/                   server write-dir: logs, script-output,
                                           checkpoints/, TAINTED.txt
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

SEED = 424242  # the map every live run and the compiler's oracle dump use
ROOT_ENV = "FBOT_HEADLESS_ROOT"
#: Simulation speed the server is set to. Stepping with ``ticks_to_run`` runs
#: as fast as the machine allows whatever this is, but the engine caps the
#: ticks it simulates per wall-clock frame by it, so it is set high.
GAME_SPEED = 1000.0
QUERY_TIMEOUT = 60.0
TAINT_NOTE = (
    "This directory belongs to the headless backend (live/headless_backend.py).\n"
    "Lua console commands ran on every save in it, so achievements are OFF for all of\n"
    "them. Never copy one into a live (achievements-enabled) run or a save library.\n"
)


class HeadlessError(RuntimeError):
    """The server refused or failed a command (or a path was not ours to use)."""


def default_root() -> Path:
    """Where this backend keeps everything: its own tree, nobody else's."""
    env = os.environ.get(ROOT_ENV)
    if env:
        return Path(env).expanduser().resolve()
    return (Path.home() / ".hermes" / "cache" / "scratch" / "fbot-headless-backend").resolve()


def forbidden_roots() -> list[Path]:
    """Trees a console-tainted save must never be written under."""
    home = Path.home()
    runs = os.environ.get("FBOT_RUNS")
    roots = [
        home / ".factorio",  # the real game's saves (achievements-enabled play)
        home / ".hermes" / "cache" / "scratch" / "fbot" / "runs",  # the live runs
        home / ".hermes" / "cache" / "scratch" / "fbot-speedtrack",  # speed-track library
    ]
    if runs:
        roots.append(Path(runs).expanduser())
    return [r.resolve() for r in roots]


def assert_confined(path: Path | str, root: Path | None = None) -> Path:
    """`path` resolved, or HeadlessError unless it is under this backend's root
    and under none of :func:`forbidden_roots`."""
    resolved = Path(path).expanduser().resolve()
    root = (root or default_root()).resolve()
    for bad in forbidden_roots():
        if resolved == bad or bad in resolved.parents or resolved in bad.parents:
            raise HeadlessError(
                f"{resolved} overlaps {bad}, which holds achievements-enabled saves"
            )
    if root != resolved and root not in resolved.parents:
        raise HeadlessError(f"{resolved} is outside the headless backend's root {root}")
    return resolved


def ensure_base_save(root: Path, seed: int = SEED) -> Path:
    """The pristine template save for `seed`, created once with ``--create``.

    The template is only ever *copied*: no server is booted on it, so no
    console command has touched it.
    """
    root = assert_confined(root, root)
    base = root / "base"
    save = base / f"bench-{seed}.zip"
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
        raise HeadlessError(f"--create failed: {res.stdout[-800:]} {res.stderr[-800:]}")
    return save


def new_run_dir(root: Path, stamp: str | None = None) -> Path:
    """A fresh run directory under `root`/runs, marked as console-tainted."""
    root = assert_confined(root, root)
    stamp = stamp or datetime.now().strftime("%Y%m%d-%H%M%S-%f")
    run = assert_confined(root / "runs" / f"run-{stamp}", root)
    (run / "saves").mkdir(parents=True, exist_ok=False)
    (run / "TAINTED.txt").write_text(TAINT_NOTE)
    return run


def free_udp_port() -> int:
    with socket.socket(socket.AF_INET, socket.SOCK_DGRAM) as sock:
        sock.bind(("127.0.0.1", 0))
        return int(sock.getsockname()[1])


class HeadlessServer:
    """One headless server on one disposable save copy.

    ``query(lua)`` runs a statement list with a result table ``R`` in scope and
    returns ``R`` as a dict; ``run_ticks(n)`` simulates exactly up to `n` ticks.
    """

    def __init__(
        self, run_dir: Path, template: Path, port: int | None = None, root: Path | None = None
    ):
        # `root` defaults to the tree the run directory was made in (<root>/runs/<run>).
        run_dir = Path(run_dir)
        self.run_dir = assert_confined(run_dir, root or run_dir.parent.parent)
        self.template = Path(template)
        self.save = self.run_dir / "saves" / "headless.zip"
        self.port = port or free_udp_port()
        self.proc: subprocess.Popen | None = None
        self.stdout_log = self.run_dir / "server-stdout.log"
        self.script_output = self.run_dir / "script-output"
        self.tick = 0
        self._seq = 0
        self._tainted = False  # has the achievements warning been answered yet?

    # -- lifecycle -------------------------------------------------------

    def start(self) -> HeadlessServer:
        shutil.copyfile(self.template, self.save)
        self.proc, self.stdout_log = oracle.start_server(self.save, self.run_dir, self.port)
        try:
            oracle.wait_in_game(self.proc, self.stdout_log)
            # The first console command is answered with the achievements
            # warning and must be repeated: query() sends it twice.
            first = self.query(
                f"game.tick_paused = true game.speed = {GAME_SPEED} R.tick = game.tick"
            )
            self.tick = int(first["tick"])
        except BaseException:
            self.stop()
            raise
        return self

    def stop(self) -> None:
        if self.proc is not None:
            oracle.stop_server(self.proc)
            self.proc = None

    def __enter__(self) -> HeadlessServer:
        return self.start()

    def __exit__(self, *exc) -> None:
        self.stop()

    # -- the console ------------------------------------------------------

    def _send(self, line: str) -> None:
        if self.proc is None or self.proc.stdin is None or self.proc.poll() is not None:
            raise HeadlessError(f"the server is not running; see {self.stdout_log}")
        self.proc.stdin.write(line.encode())
        self.proc.stdin.flush()

    def query(self, lua: str, timeout: float = QUERY_TIMEOUT) -> dict:
        """Run `lua` (statements, no `--` comments) with a result table `R`."""
        self._seq += 1
        name = f"q{self._seq}.json"
        result = self.script_output / name
        result.unlink(missing_ok=True)
        offset = self.stdout_log.stat().st_size
        command = oracle.collapse_command(
            f'local R = {{}}\n{lua}\nhelpers.write_file("{name}", helpers.table_to_json(R))'
        )
        self._send(command)
        if not self._tainted:
            time.sleep(0.3)
            self._send(command)  # the first send only trips the achievements warning
            self._tainted = True
        deadline = time.monotonic() + timeout
        while time.monotonic() < deadline:
            error = self._console_error(offset)
            if error:
                raise HeadlessError(error)
            if result.exists():
                try:
                    data = json.loads(result.read_text())
                except json.JSONDecodeError:
                    pass  # still being written
                else:
                    result.unlink(missing_ok=True)
                    return data if isinstance(data, dict) else {}
            if self.proc is not None and self.proc.poll() is not None:
                raise HeadlessError(
                    f"the server exited ({self.proc.returncode}); see {self.stdout_log}"
                )
            time.sleep(0.002)
        raise HeadlessError(f"no answer to query {name} in {timeout}s; see {self.stdout_log}")

    def _console_error(self, offset: int) -> str:
        with self.stdout_log.open("rb") as fh:
            fh.seek(offset)
            new = fh.read().decode(errors="replace")
        for marker in ("Cannot execute command", "Error while running event"):
            at = new.find(marker)
            if at >= 0:
                return new[at : at + 700].strip()
        return ""

    def run_ticks(self, n: int, timeout: float = 600.0) -> int:
        """Simulate up to `n` ticks (fewer if a script zeroes ``ticks_to_run``).

        Returns how many ticks actually ran.
        """
        n = int(n)
        if n <= 0:
            return 0
        start = self.tick
        self.query(f"game.ticks_to_run = {n}")
        deadline = time.monotonic() + timeout
        while True:
            state = self.query("R.tick = game.tick R.left = game.ticks_to_run")
            self.tick = int(state["tick"])
            if int(state["left"]) == 0:
                return self.tick - start
            if time.monotonic() > deadline:
                raise HeadlessError(f"{n} ticks did not finish in {timeout}s (at tick {self.tick})")
            time.sleep(0.003)
