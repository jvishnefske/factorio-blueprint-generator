"""Research / launch / production reader for the LAN bot's headless server.

Memory does not give us the force's technology set (live/STATE.md), and the
server never gets a console, so the one read-only source is the server's own
autosave: ``autosave_interval`` (minutes of game time) makes it write
``<server dir>/saves/_autosave<N>.zip``, and the oracle (live/oracle.py)
dumps research, the research queue, production totals, the rocket-launch count
and the game tick from a COPY of that file with a separate headless run.

:class:`NetResearch` has exactly the call interface live/actions.AutosaveResearch
gives LiveBackend: ``research() -> (researched frozenset, current | None)``
(None before the first autosave has been read), ``.progress`` (the full dump:
``queue``, ``rockets_launched``, ``production``, ``ticks``, ...), ``.refresh()``
and ``.progress_time`` (wall-clock mtime of the autosave behind ``progress``).

Differences from AutosaveResearch, all for a server we run ourselves:

- it ignores half-written files: the newest autosave must be a complete zip
  and untouched for ``settle`` seconds (the game rewrites the one slot);
- the oracle's headless run needs a UDP port; ``port`` (default: the oracle's
  own) lets concurrent bots use distinct ones;
- the oracle workdir is the scratch directory (not the server's), and the
  copy of the save made for each dump is deleted afterwards (disk is scarce).
"""

from __future__ import annotations

import threading
import time
import zipfile
from pathlib import Path

from live import oracle

AUTOSAVE_GLOB = "_autosave*.zip"
TMP_MARK = ".tmp"  # the game's in-flight file name (``_autosave1.tmp.zip``)
_PORT_LOCK = threading.Lock()


def zip_complete(path: Path) -> bool:
    """True when `path` is a whole zip (the central directory is at the end,
    so a file the game is still writing fails)."""
    try:
        with zipfile.ZipFile(path) as zf:
            return bool(zf.namelist())
    except (zipfile.BadZipFile, OSError):
        return False


def newest_autosave(saves: Path, settle: float = 1.0, now=time.time) -> Path | None:
    """The newest complete autosave in `saves`, or None.

    Complete means: not the game's ``.tmp`` in-flight name, untouched for
    `settle` seconds, and a readable zip. An older complete file is returned
    rather than a newer one that is still being written.
    """
    files = [p for p in Path(saves).glob(AUTOSAVE_GLOB) if TMP_MARK not in p.name]
    for path in sorted(files, key=lambda p: p.stat().st_mtime, reverse=True):
        if now() - path.stat().st_mtime >= settle and zip_complete(path):
            return path
    return None


class NetResearch:
    """AutosaveResearch for a server directory: see the module docstring."""

    def __init__(
        self,
        server_dir: Path | str,
        scratch: Path | str | None = None,
        min_interval: float = 120.0,
        settle: float = 1.0,
        port: int | None = None,
        log=print,
        dump=None,
    ):
        self.server_dir = Path(server_dir)
        self.saves = self.server_dir / "saves"
        self.scratch = Path(scratch) if scratch is not None else self.server_dir / "oracle-progress"
        self.min_interval = min_interval
        self.settle = settle
        self.port = port
        self.log = log
        self._dump = dump or self._oracle_dump
        self._last = 0.0
        self._state: tuple[frozenset[str], str | None] | None = None
        self._seen: tuple[str, float] | None = None  # (save name, mtime) last dumped
        #: The last full progress dump, or None before an autosave has been read.
        self.progress: dict | None = None
        #: Wall-clock time the autosave behind `progress` was written.
        self.progress_time = 0.0

    def newest_autosave(self) -> Path | None:
        return newest_autosave(self.saves, self.settle)

    def _oracle_dump(self, save: Path) -> dict:
        """oracle.dump_progress on a copy; the copy is removed afterwards."""
        with _PORT_LOCK:
            old = oracle.PORT
            if self.port is not None:
                oracle.PORT = self.port
            try:
                return oracle.dump_progress(save, self.scratch)
            finally:
                oracle.PORT = old
                (self.scratch / "saves" / "oracle-copy.zip").unlink(missing_ok=True)

    def refresh(self) -> tuple[frozenset[str], str | None] | None:
        """Read the newest autosave now, ignoring the rate limit."""
        self._last = -1e18
        return self()

    def __call__(self) -> tuple[frozenset[str], str | None] | None:
        now = time.monotonic()
        if self._state is not None and now - self._last < self.min_interval:
            return self._state
        save = self.newest_autosave()
        if save is None:
            return self._state
        try:
            seen = (save.name, save.stat().st_mtime)
        except OSError:  # replaced between listing and stat
            return self._state
        if seen == self._seen:
            return self._state  # nothing newer to learn from
        try:
            db = self._dump(save)
        except Exception as exc:  # an oracle hiccup must not kill a run
            self.log(f"[netresearch] research read failed: {exc}")
            return self._state
        self.progress = db
        self.progress_time = seen[1]
        self._seen = seen
        self._state = (frozenset(db.get("researched", ())), db.get("current"))
        self._last = now
        return self._state
