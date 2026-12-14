"""The daemon <-> worker protocol: files and signals, nothing else.

A worker is a child process ``python -m live.orch.worker RUN_DIR``. Everything
it needs is in ``RUN_DIR/run.json`` (written by the daemon before the start);
everything it says goes to files in RUN_DIR, so a daemon that restarts (or one
that adopts a worker started by its crashed predecessor) can pick up where the
old one left off:

``run.json``  (daemon -> worker)
    {"job_id", "run_id", "attempt", "kind", "spec", "job_dir", "run_dir",
     "resume": "<checkpoint dir>" | null, "config": {...Config.as_dict()},
     "headless_root": "<path>"}

``events.jsonl``  (worker -> daemon, append-only, one JSON object per line)
    {"ev": "started", "t", "pid", "server_pid", "tick"}
    {"ev": "progress", "t", "tick", "ticks_per_s", "step", "milestone"}
    {"ev": "checkpoint", "t", "path", "tick", "reason", "milestone",
                         "steps_verified", "manifest_sha256"}
    {"ev": "milestone", "t", "milestone", "tick"}
    {"ev": "log", "t", "msg"}

``exit.json``  (worker -> daemon, written once, atomically, just before exit)
    {"outcome": "done" | "preempted" | "failed" | "cancelled",
     "tick", "result": {...} | null, "error": "..." | null,
     "checkpoint": "<dir>" | null}

``worker.log``  the worker's stdout+stderr (``live.orch tail``).

Signals (daemon -> worker, by the PID the daemon recorded):

- ``SIGUSR1``: checkpoint at the next step boundary, then exit ``preempted``.
  Used for preemption, pause and drain alike; the daemon knows which it asked.
- ``SIGTERM``: the same as SIGUSR1 (so a stray ``kill PID`` never loses work).
- ``SIGINT``: stop at the next step boundary without a checkpoint
  (``cancelled``).

A worker whose process is gone without an ``exit.json`` crashed (or was killed
-9): its job resumes from the newest checkpoint on disk.
"""

from __future__ import annotations

import json
import os
import time
from pathlib import Path

RUN_JSON = "run.json"
EVENTS = "events.jsonl"
EXIT = "exit.json"
LOG = "worker.log"

OUT_DONE = "done"
OUT_PREEMPTED = "preempted"
OUT_FAILED = "failed"
OUT_CANCELLED = "cancelled"
OUTCOMES = (OUT_DONE, OUT_PREEMPTED, OUT_FAILED, OUT_CANCELLED)


def write_json_atomic(path: Path, data: dict) -> None:
    path = Path(path)
    tmp = path.with_name(f".{path.name}.tmp{os.getpid()}")
    with tmp.open("w") as fh:
        json.dump(data, fh, indent=1, sort_keys=True, default=str)
        fh.flush()
        os.fsync(fh.fileno())
    os.replace(tmp, path)


def append_event(run_dir: Path, ev: str, **fields) -> dict:
    record = {"ev": ev, "t": time.time(), **fields}
    with (Path(run_dir) / EVENTS).open("a") as fh:
        fh.write(json.dumps(record, sort_keys=True, default=str) + "\n")
        fh.flush()
    return record


class EventReader:
    """Reads the complete new lines of an events file (a half line waits)."""

    def __init__(self, path: Path, offset: int = 0):
        self.path = Path(path)
        self.offset = offset

    def read(self) -> list[dict]:
        if not self.path.exists():
            return []
        with self.path.open("rb") as fh:
            fh.seek(self.offset)
            data = fh.read()
        end = data.rfind(b"\n")
        if end < 0:
            return []
        self.offset += end + 1
        out = []
        for line in data[: end + 1].splitlines():
            line = line.strip()
            if not line:
                continue
            try:
                out.append(json.loads(line))
            except json.JSONDecodeError:
                out.append({"ev": "log", "msg": f"unparsable event line: {line[:200]!r}"})
        return out


def read_exit(run_dir: Path) -> dict | None:
    path = Path(run_dir) / EXIT
    if not path.exists():
        return None
    try:
        data = json.loads(path.read_text())
    except json.JSONDecodeError:
        return None
    return data if isinstance(data, dict) and data.get("outcome") in OUTCOMES else None
