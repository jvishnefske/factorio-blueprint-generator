"""The orchestrator's state: one SQLite file, WAL mode.

Writers: the daemon (everything), and the CLI in short transactions (submitting a
job, setting a job's ``request`` or ``priority``, asking for a drain). Every
transaction is ``BEGIN IMMEDIATE`` so two writers never interleave half-done
changes; WAL keeps readers (``status``, the HTTP page) off the writers' backs.

Tables::

    jobs         one row per submitted job; ``state`` is the scheduler's state
                 machine (see STATES), ``request`` a pending CLI ask
    runs         one row per attempt (a process the daemon started for a job)
    checkpoints  every checkpoint a run wrote (rotated ones keep their row,
                 ``deleted`` set)
    events       the append-only log: submissions, starts, preemptions, ...
    kv           daemon facts: schema version, pid, heartbeat, drain request

Crash safety rests on two facts: a job's state only moves forward through
committed transactions, and a checkpoint is on disk (renamed into place, with a
manifest) before its row is written. :func:`recover` is what a starting daemon
runs: every run still marked running whose process is gone is closed as ``lost``
and its job goes back to the queue, to resume from its newest checkpoint.
"""

from __future__ import annotations

import json
import sqlite3
import time
from collections.abc import Iterator
from contextlib import contextmanager
from dataclasses import dataclass
from pathlib import Path

SCHEMA_VERSION = 1

#: Job states. Non-terminal states first.
QUEUED = "queued"  # waiting for a slot (fresh, or re-queued after a crash)
RUNNING = "running"  # a run holds a slot
PREEMPTING = "preempting"  # asked to checkpoint and stop, to free its slot
PREEMPTED = "preempted"  # stopped at a checkpoint by a preemption; runnable
PAUSING = "pausing"  # asked to checkpoint and stop, to be held
PAUSED = "paused"  # held; not runnable until resumed
CANCELLING = "cancelling"  # asked to stop without a checkpoint
DONE = "done"  # finished: the mission/rollout ended (its verdict is in result)
FAILED = "failed"  # the worker could not run it (exception, bad spec)
CANCELLED = "cancelled"
STATES = (
    QUEUED,
    RUNNING,
    PREEMPTING,
    PREEMPTED,
    PAUSING,
    PAUSED,
    CANCELLING,
    DONE,
    FAILED,
    CANCELLED,
)
TERMINAL = frozenset({DONE, FAILED, CANCELLED})
#: States that wait for a slot.
RUNNABLE = frozenset({QUEUED, PREEMPTED})
#: States that hold a slot (a process is alive for them).
ACTIVE = frozenset({RUNNING, PREEMPTING, PAUSING, CANCELLING})

#: Requests the CLI may leave on a job for the daemon to carry out.
REQUESTS = ("pause", "resume", "cancel")

#: Run states.
RUN_RUNNING = "running"
RUN_EXITED = "exited"  # the worker wrote its exit record
RUN_LOST = "lost"  # the process vanished without one (crash, kill -9)

SCHEMA = f"""
CREATE TABLE IF NOT EXISTS jobs (
    id INTEGER PRIMARY KEY,
    name TEXT NOT NULL,
    kind TEXT NOT NULL CHECK (kind IN ('mission', 'trace', 'rollout', 'live')),
    spec TEXT NOT NULL,
    priority INTEGER NOT NULL CHECK (priority BETWEEN 0 AND 9),
    state TEXT NOT NULL CHECK (state IN ({", ".join(repr(s) for s in STATES)})),
    request TEXT CHECK (request IS NULL OR request IN ({", ".join(repr(r) for r in REQUESTS)})),
    submitted REAL NOT NULL,
    enqueued REAL NOT NULL,
    started REAL,
    finished REAL,
    preemptions INTEGER NOT NULL DEFAULT 0,
    max_preemptions INTEGER NOT NULL,
    recoveries INTEGER NOT NULL DEFAULT 0,
    tick INTEGER,
    job_dir TEXT NOT NULL,
    result TEXT,
    error TEXT
);
CREATE INDEX IF NOT EXISTS jobs_state ON jobs (state, priority, submitted);
CREATE TABLE IF NOT EXISTS runs (
    id INTEGER PRIMARY KEY,
    job_id INTEGER NOT NULL REFERENCES jobs (id),
    attempt INTEGER NOT NULL,
    slot INTEGER NOT NULL,
    pid INTEGER,
    server_pid INTEGER,
    state TEXT NOT NULL CHECK (state IN ('running', 'exited', 'lost')),
    run_dir TEXT NOT NULL,
    from_checkpoint INTEGER REFERENCES checkpoints (id),
    started REAL NOT NULL,
    updated REAL,
    ended REAL,
    start_tick INTEGER,
    tick INTEGER,
    ticks_per_s REAL,
    step TEXT,
    outcome TEXT,
    exit TEXT,
    UNIQUE (job_id, attempt)
);
CREATE INDEX IF NOT EXISTS runs_state ON runs (state);
CREATE TABLE IF NOT EXISTS checkpoints (
    id INTEGER PRIMARY KEY,
    job_id INTEGER NOT NULL REFERENCES jobs (id),
    run_id INTEGER REFERENCES runs (id),
    tick INTEGER NOT NULL,
    reason TEXT NOT NULL,
    milestone TEXT,
    steps_verified INTEGER,
    path TEXT NOT NULL UNIQUE,
    manifest_sha256 TEXT NOT NULL,
    created REAL NOT NULL,
    deleted REAL
);
CREATE INDEX IF NOT EXISTS checkpoints_job ON checkpoints (job_id, tick);
CREATE TABLE IF NOT EXISTS events (
    id INTEGER PRIMARY KEY,
    t REAL NOT NULL,
    job_id INTEGER,
    run_id INTEGER,
    kind TEXT NOT NULL,
    detail TEXT
);
CREATE INDEX IF NOT EXISTS events_job ON events (job_id, id);
CREATE TABLE IF NOT EXISTS kv (
    key TEXT PRIMARY KEY,
    value TEXT
);
"""


class DBError(RuntimeError):
    pass


@dataclass(frozen=True)
class Job:
    id: int
    name: str
    kind: str
    spec: dict
    priority: int
    state: str
    request: str | None
    submitted: float
    enqueued: float
    started: float | None
    finished: float | None
    preemptions: int
    max_preemptions: int
    recoveries: int
    tick: int | None
    job_dir: str
    result: dict | None
    error: str | None

    @classmethod
    def from_row(cls, row: sqlite3.Row) -> Job:
        d = dict(row)
        d["spec"] = json.loads(d["spec"])
        d["result"] = json.loads(d["result"]) if d["result"] else None
        return cls(**d)


@dataclass(frozen=True)
class Run:
    id: int
    job_id: int
    attempt: int
    slot: int
    pid: int | None
    server_pid: int | None
    state: str
    run_dir: str
    from_checkpoint: int | None
    started: float
    updated: float | None
    ended: float | None
    start_tick: int | None
    tick: int | None
    ticks_per_s: float | None
    step: str | None
    outcome: str | None
    exit: dict | None

    @classmethod
    def from_row(cls, row: sqlite3.Row) -> Run:
        d = dict(row)
        d["exit"] = json.loads(d["exit"]) if d["exit"] else None
        return cls(**d)


@dataclass(frozen=True)
class Checkpoint:
    id: int
    job_id: int
    run_id: int | None
    tick: int
    reason: str
    milestone: str | None
    steps_verified: int | None
    path: str
    manifest_sha256: str
    created: float
    deleted: float | None

    @classmethod
    def from_row(cls, row: sqlite3.Row) -> Checkpoint:
        return cls(**dict(row))


class DB:
    """A connection to the state file. Not thread-safe: one per thread/process."""

    def __init__(self, path: Path | str, clock=time.time, timeout: float = 30.0):
        self.path = Path(path)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self.clock = clock
        self.conn = sqlite3.connect(str(self.path), timeout=timeout, isolation_level=None)
        self.conn.row_factory = sqlite3.Row
        self.conn.execute("PRAGMA journal_mode=WAL")
        self.conn.execute("PRAGMA synchronous=NORMAL")
        self.conn.execute("PRAGMA foreign_keys=ON")
        self.conn.executescript(SCHEMA)
        with self.tx() as c:
            row = c.execute("SELECT value FROM kv WHERE key = 'schema_version'").fetchone()
            if row is None:
                c.execute(
                    "INSERT INTO kv (key, value) VALUES ('schema_version', ?)",
                    (str(SCHEMA_VERSION),),
                )
            found = int(row["value"]) if row is not None else SCHEMA_VERSION
        if found != SCHEMA_VERSION:
            self.conn.close()  # refuse without leaking the connection
            raise DBError(f"{self.path}: schema {found}, this code wants {SCHEMA_VERSION}")

    def close(self) -> None:
        self.conn.close()

    @contextmanager
    def tx(self) -> Iterator[sqlite3.Connection]:
        """One immediate (write-locked) transaction; rolled back on any exception."""
        self.conn.execute("BEGIN IMMEDIATE")
        try:
            yield self.conn
        except BaseException:
            self.conn.execute("ROLLBACK")
            raise
        else:
            self.conn.execute("COMMIT")

    # -- kv ------------------------------------------------------------------

    def get(self, key: str, default: str | None = None) -> str | None:
        row = self.conn.execute("SELECT value FROM kv WHERE key = ?", (key,)).fetchone()
        return row["value"] if row else default

    def put(self, key: str, value: str | None) -> None:
        with self.tx() as c:
            if value is None:
                c.execute("DELETE FROM kv WHERE key = ?", (key,))
            else:
                c.execute(
                    "INSERT INTO kv (key, value) VALUES (?, ?) "
                    "ON CONFLICT (key) DO UPDATE SET value = excluded.value",
                    (key, value),
                )

    # -- events --------------------------------------------------------------

    def event(
        self,
        kind: str,
        /,
        job_id: int | None = None,
        run_id: int | None = None,
        conn: sqlite3.Connection | None = None,
        **detail,
    ) -> None:
        sql = "INSERT INTO events (t, job_id, run_id, kind, detail) VALUES (?, ?, ?, ?, ?)"
        args = (self.clock(), job_id, run_id, kind, json.dumps(detail) if detail else None)
        if conn is not None:
            conn.execute(sql, args)
        else:
            with self.tx() as c:
                c.execute(sql, args)

    def events(self, job_id: int | None = None, after: int = 0, limit: int = 1000) -> list[dict]:
        if job_id is None:
            rows = self.conn.execute(
                "SELECT * FROM events WHERE id > ? ORDER BY id LIMIT ?", (after, limit)
            ).fetchall()
        else:
            rows = self.conn.execute(
                "SELECT * FROM events WHERE job_id = ? AND id > ? ORDER BY id LIMIT ?",
                (job_id, after, limit),
            ).fetchall()
        out = []
        for r in rows:
            d = dict(r)
            d["detail"] = json.loads(d["detail"]) if d["detail"] else {}
            out.append(d)
        return out

    # -- jobs ----------------------------------------------------------------

    def submit(
        self,
        name: str,
        kind: str,
        spec: dict,
        priority: int,
        max_preemptions: int,
        job_dir_root: Path,
    ) -> int:
        """Insert a queued job; its directory is ``job_dir_root/<id>``."""
        now = self.clock()
        with self.tx() as c:
            cur = c.execute(
                "INSERT INTO jobs (name, kind, spec, priority, state, submitted, enqueued,"
                " max_preemptions, job_dir) VALUES (?, ?, ?, ?, ?, ?, ?, ?, '')",
                (
                    name,
                    kind,
                    json.dumps(spec, sort_keys=True),
                    priority,
                    QUEUED,
                    now,
                    now,
                    max_preemptions,
                ),
            )
            job_id = int(cur.lastrowid)
            job_dir = Path(job_dir_root) / f"{job_id:06d}"
            c.execute("UPDATE jobs SET job_dir = ? WHERE id = ?", (str(job_dir), job_id))
            self.event("submitted", job_id, conn=c, name=name, kind=kind, priority=priority)
        return job_id

    def job(self, job_id: int) -> Job:
        row = self.conn.execute("SELECT * FROM jobs WHERE id = ?", (job_id,)).fetchone()
        if row is None:
            raise DBError(f"no job {job_id}")
        return Job.from_row(row)

    def find_job(self, ref: str | int) -> Job:
        """A job by id, or by name (the newest of that name)."""
        if isinstance(ref, int) or str(ref).isdigit():
            return self.job(int(ref))
        row = self.conn.execute(
            "SELECT * FROM jobs WHERE name = ? ORDER BY id DESC LIMIT 1", (str(ref),)
        ).fetchone()
        if row is None:
            raise DBError(f"no job named {ref!r}")
        return Job.from_row(row)

    def jobs(self, states: tuple[str, ...] | frozenset | None = None) -> list[Job]:
        if states:
            marks = ", ".join("?" for _ in states)
            rows = self.conn.execute(
                f"SELECT * FROM jobs WHERE state IN ({marks}) ORDER BY id", tuple(states)
            ).fetchall()
        else:
            rows = self.conn.execute("SELECT * FROM jobs ORDER BY id").fetchall()
        return [Job.from_row(r) for r in rows]

    def set_job(self, job_id: int, conn: sqlite3.Connection | None = None, **fields) -> None:
        if not fields:
            return
        for key in ("result", "spec"):
            if key in fields and fields[key] is not None and not isinstance(fields[key], str):
                fields[key] = json.dumps(fields[key], sort_keys=True)
        cols = ", ".join(f"{k} = ?" for k in fields)
        sql = f"UPDATE jobs SET {cols} WHERE id = ?"
        args = (*fields.values(), job_id)
        if conn is not None:
            conn.execute(sql, args)
        else:
            with self.tx() as c:
                c.execute(sql, args)

    def request(self, job_id: int, what: str) -> None:
        """CLI: leave `what` (pause/resume/cancel) for the daemon."""
        if what not in REQUESTS:
            raise DBError(f"unknown request {what!r}")
        with self.tx() as c:
            row = c.execute("SELECT state FROM jobs WHERE id = ?", (job_id,)).fetchone()
            if row is None:
                raise DBError(f"no job {job_id}")
            if row["state"] in TERMINAL:
                raise DBError(f"job {job_id} is {row['state']}")
            c.execute("UPDATE jobs SET request = ? WHERE id = ?", (what, job_id))
            self.event("requested", job_id, conn=c, request=what)

    def reprioritise(self, job_id: int, priority: int) -> None:
        if not 0 <= int(priority) <= 9:
            raise DBError("priority must be 0-9")
        with self.tx() as c:
            row = c.execute("SELECT state, priority FROM jobs WHERE id = ?", (job_id,)).fetchone()
            if row is None:
                raise DBError(f"no job {job_id}")
            if row["state"] in TERMINAL:
                raise DBError(f"job {job_id} is {row['state']}")
            c.execute("UPDATE jobs SET priority = ? WHERE id = ?", (int(priority), job_id))
            self.event("reprioritised", job_id, conn=c, old=row["priority"], new=int(priority))

    # -- runs ----------------------------------------------------------------

    def start_run(
        self,
        job_id: int,
        slot: int,
        run_dir: str,
        from_checkpoint: int | None,
        conn: sqlite3.Connection,
    ) -> int:
        row = conn.execute(
            "SELECT COALESCE(MAX(attempt), 0) + 1 AS n FROM runs WHERE job_id = ?", (job_id,)
        ).fetchone()
        cur = conn.execute(
            "INSERT INTO runs (job_id, attempt, slot, state, run_dir, from_checkpoint, started)"
            " VALUES (?, ?, ?, 'running', ?, ?, ?)",
            (job_id, int(row["n"]), slot, run_dir, from_checkpoint, self.clock()),
        )
        return int(cur.lastrowid)

    def run(self, run_id: int) -> Run:
        row = self.conn.execute("SELECT * FROM runs WHERE id = ?", (run_id,)).fetchone()
        if row is None:
            raise DBError(f"no run {run_id}")
        return Run.from_row(row)

    def runs(self, job_id: int | None = None, state: str | None = None) -> list[Run]:
        sql, args = "SELECT * FROM runs WHERE 1=1", []
        if job_id is not None:
            sql += " AND job_id = ?"
            args.append(job_id)
        if state is not None:
            sql += " AND state = ?"
            args.append(state)
        rows = self.conn.execute(sql + " ORDER BY id", args).fetchall()
        return [Run.from_row(r) for r in rows]

    def set_run(self, run_id: int, conn: sqlite3.Connection | None = None, **fields) -> None:
        if not fields:
            return
        if "exit" in fields and fields["exit"] is not None and not isinstance(fields["exit"], str):
            fields["exit"] = json.dumps(fields["exit"], sort_keys=True)
        cols = ", ".join(f"{k} = ?" for k in fields)
        sql = f"UPDATE runs SET {cols} WHERE id = ?"
        args = (*fields.values(), run_id)
        if conn is not None:
            conn.execute(sql, args)
        else:
            with self.tx() as c:
                c.execute(sql, args)

    # -- checkpoints -----------------------------------------------------------

    def add_checkpoint(
        self,
        job_id: int,
        run_id: int | None,
        tick: int,
        reason: str,
        path: str,
        manifest_sha256: str,
        milestone: str | None = None,
        steps_verified: int | None = None,
        conn: sqlite3.Connection | None = None,
    ) -> int:
        """Record a checkpoint already on disk; idempotent on `path`."""
        sql = (
            "INSERT INTO checkpoints (job_id, run_id, tick, reason, milestone, steps_verified,"
            " path, manifest_sha256, created) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)"
            " ON CONFLICT (path) DO NOTHING"
        )
        args = (
            job_id,
            run_id,
            tick,
            reason,
            milestone,
            steps_verified,
            path,
            manifest_sha256,
            self.clock(),
        )

        def go(c: sqlite3.Connection) -> int:
            c.execute(sql, args)
            row = c.execute("SELECT id FROM checkpoints WHERE path = ?", (path,)).fetchone()
            return int(row[0])

        if conn is not None:
            return go(conn)
        with self.tx() as c:
            return go(c)

    def checkpoints(self, job_id: int, include_deleted: bool = False) -> list[Checkpoint]:
        sql = "SELECT * FROM checkpoints WHERE job_id = ?"
        if not include_deleted:
            sql += " AND deleted IS NULL"
        rows = self.conn.execute(sql + " ORDER BY tick, id", (job_id,)).fetchall()
        return [Checkpoint.from_row(r) for r in rows]

    def newest_checkpoint(self, job_id: int) -> Checkpoint | None:
        cps = self.checkpoints(job_id)
        return cps[-1] if cps else None

    def checkpoint(self, cp_id: int) -> Checkpoint:
        row = self.conn.execute("SELECT * FROM checkpoints WHERE id = ?", (cp_id,)).fetchone()
        if row is None:
            raise DBError(f"no checkpoint {cp_id}")
        return Checkpoint.from_row(row)

    def mark_checkpoint_deleted(self, cp_id: int, conn: sqlite3.Connection | None = None) -> None:
        sql, args = "UPDATE checkpoints SET deleted = ? WHERE id = ?", (self.clock(), cp_id)
        if conn is not None:
            conn.execute(sql, args)
        else:
            with self.tx() as c:
                c.execute(sql, args)


def open_db(root: Path | str, clock=time.time) -> DB:
    """The state file of the orchestrator rooted at `root`."""
    return DB(Path(root) / "orch.sqlite", clock=clock)
