"""The episode ledger: one JSON line per finished (or failed) real episode.

Restartable after a kill: lines are appended with an fsync, a torn last line is ignored on
load, and ``done_ids`` says which job ids need no rerun.
"""

from __future__ import annotations

import json
import os
import time
from pathlib import Path


class Ledger:
    def __init__(self, path: Path | str, clock=time.time):
        self.path = Path(path)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self.clock = clock

    def append(self, record: dict) -> dict:
        """Add one record (stamped with the wall time); durable when this returns."""
        rec = {"wall_time": self.clock(), **record}
        line = json.dumps(rec, sort_keys=True) + "\n"
        if self._torn():  # a kill mid-write left a fragment: do not glue this record to it
            line = "\n" + line
        with self.path.open("a") as fh:
            fh.write(line)
            fh.flush()
            os.fsync(fh.fileno())
        return rec

    def _torn(self) -> bool:
        if not self.path.exists() or self.path.stat().st_size == 0:
            return False
        with self.path.open("rb") as fh:
            fh.seek(-1, os.SEEK_END)
            return fh.read(1) != b"\n"

    def records(self) -> list[dict]:
        """Every complete record, oldest first; a half-written last line is dropped."""
        if not self.path.exists():
            return []
        out = []
        for line in self.path.read_text().splitlines():
            line = line.strip()
            if not line:
                continue
            try:
                rec = json.loads(line)
            except json.JSONDecodeError:
                continue
            if isinstance(rec, dict):
                out.append(rec)
        return out

    def retract(self, job_id: str, why: str) -> dict:
        """Take back a job's final record (a failure that was the harness's, not the plan's):
        the job counts as not done again and a pool will play it once more."""
        return self.append({"id": job_id, "status": "retracted", "why": why})

    def done_ids(self, *, include_failed: bool = True) -> set[str]:
        """Job ids whose latest final record stands (``status`` ok, or failed when
        `include_failed`); a later ``retracted`` record takes the id out again."""
        done = {"ok", "failed"} if include_failed else {"ok"}
        out: set[str] = set()
        for r in self.records():
            if "id" not in r:
                continue
            if r.get("status") in done:
                out.add(r["id"])
            elif r.get("status") == "retracted":
                out.discard(r["id"])
        return out

    def pending(self, jobs: list[dict], *, include_failed: bool = True) -> list[dict]:
        """`jobs` (dicts with an ``id``) that have no final record yet, in order."""
        done = self.done_ids(include_failed=include_failed)
        return [j for j in jobs if j["id"] not in done]
