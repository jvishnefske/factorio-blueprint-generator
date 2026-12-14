"""Status and results rows, shared by the CLI (``live.orch status``/``results``)
and the HTTP page (live/orch/http.py), so both show the same thing.

Daemon facts come from the ``kv`` table: ``daemon_pid`` (the daemon's PID) and
``heartbeat`` (the UNIX time of its last loop), both written by the daemon;
``drain`` == ``"1"`` is the CLI's request to checkpoint everything and stop.
"""

from __future__ import annotations

import csv
import io
import json
import os
import sqlite3
import time
from datetime import datetime
from pathlib import Path

from live.orch import db as D

KV_PID = "daemon_pid"
KV_SLOTS = "slots"
KV_HEARTBEAT = "heartbeat"
KV_DRAIN = "drain"

#: Terminal jobs the default status view keeps (newest first).
RECENT_TERMINAL = 10

#: (key in a status row, table heading)
STATUS_COLUMNS = (
    ("id", "job"),
    ("name", "name"),
    ("kind", "kind"),
    ("priority", "priority"),
    ("state", "state"),
    ("tick", "tick"),
    ("ticks_per_s", "ticks/s"),
    ("slot", "slot"),
    ("checkpoints", "checkpoints"),
    ("preemptions", "preemptions"),
)

RESULT_FIELDS = (
    "id",
    "name",
    "kind",
    "priority",
    "state",
    "ok",
    "milestones",
    "final_tick",
    "game_ticks",
    "wall_seconds",
    "ticks_per_s",
    "preemptions",
    "recoveries",
    "checkpoints",
    "git_commit",
    "git_dirty",
    "submitted",
    "finished",
)


def open_readonly(root: Path | str) -> D.DB:
    """A read-only connection to an existing state file (for the HTTP page).

    ``D.DB()`` would create the schema and take a write lock; a reader needs
    neither, so this builds the DB object around a ``mode=ro`` connection.
    """
    path = Path(root) / "orch.sqlite"
    if not path.exists():
        raise D.DBError(f"no state file {path}")
    db = D.DB.__new__(D.DB)
    db.path = path
    db.clock = time.time
    db.conn = sqlite3.connect(f"{path.resolve().as_uri()}?mode=ro", uri=True, timeout=30.0)
    db.conn.row_factory = sqlite3.Row
    return db


def iso(t: float | None) -> str:
    """Local time with its UTC offset, to the second; '' for None."""
    if t is None:
        return ""
    return datetime.fromtimestamp(t).astimezone().isoformat(timespec="seconds")


def _pid_alive(pid: int) -> bool:
    try:
        os.kill(pid, 0)
    except ProcessLookupError:
        return False
    except PermissionError:
        return True  # someone else's process: it exists
    return True


def daemon_info(db: D.DB, slots_total: int | None, now: float | None = None) -> dict:
    """The daemon's PID and heartbeat age, and slot usage."""
    now = time.time() if now is None else now
    pid_s = db.get(KV_PID)
    hb_s = db.get(KV_HEARTBEAT)
    pid = int(pid_s) if pid_s and pid_s.isdigit() else None
    try:
        hb_age = now - float(hb_s) if hb_s else None
    except ValueError:
        hb_age = None
    used = len(db.runs(state=D.RUN_RUNNING))
    running = pid is not None and _pid_alive(pid)
    live_slots = db.get(KV_SLOTS)
    if running and live_slots and live_slots.isdigit():
        slots_total = int(live_slots)  # what the running daemon uses (daemon --slots)
    return {
        "pid": pid,
        "running": running,
        "heartbeat_age": hb_age,
        "slots_used": used,
        "slots_total": slots_total,
        "drain": db.get(KV_DRAIN) == "1",
    }


def header_line(info: dict) -> str:
    if info["running"]:
        age = info["heartbeat_age"]
        hb = f"heartbeat {age:.1f}s ago" if age is not None else "no heartbeat yet"
        daemon = f"daemon: pid {info['pid']}, {hb}"
    else:
        daemon = "daemon: not running"
    total = info["slots_total"] if info["slots_total"] is not None else "?"
    line = f"{daemon} | slots {info['slots_used']}/{total}"
    if info["drain"]:
        line += " | draining"
    return line


def _current_run(db: D.DB, job_id: int) -> D.Run | None:
    running = db.runs(job_id=job_id, state=D.RUN_RUNNING)
    return running[-1] if running else None


def select_jobs(db: D.DB, all_jobs: bool = False) -> list[D.Job]:
    """Every job, or the non-terminal ones plus the newest terminal ones."""
    jobs = db.jobs()
    if all_jobs:
        return jobs
    live = [j for j in jobs if j.state not in D.TERMINAL]
    done = sorted(
        (j for j in jobs if j.state in D.TERMINAL),
        key=lambda j: (j.finished or 0.0, j.id),
        reverse=True,
    )[:RECENT_TERMINAL]
    return sorted(live + done, key=lambda j: j.id)


def status_row(db: D.DB, job: D.Job) -> dict:
    run = _current_run(db, job.id)
    tick = run.tick if run is not None and run.tick is not None else job.tick
    return {
        "id": job.id,
        "name": job.name,
        "kind": job.kind,
        "priority": job.priority,
        "state": job.state,
        "request": job.request,
        "tick": tick,
        "ticks_per_s": run.ticks_per_s if run is not None else None,
        "slot": run.slot if run is not None else None,
        "checkpoints": len(db.checkpoints(job.id)),
        "preemptions": job.preemptions,
        "recoveries": job.recoveries,
    }


def status_rows(db: D.DB, all_jobs: bool = False) -> list[dict]:
    return [status_row(db, j) for j in select_jobs(db, all_jobs)]


def status_doc(db: D.DB, slots_total: int | None, all_jobs: bool = False) -> dict:
    """What ``status --json`` and ``/status.json`` return."""
    return {"daemon": daemon_info(db, slots_total), "jobs": status_rows(db, all_jobs)}


def status_cells(row: dict) -> list[str]:
    """A status row as display strings, in STATUS_COLUMNS order."""
    state = row["state"] + (f" ({row['request']}?)" if row.get("request") else "")
    tps = row["ticks_per_s"]
    preempt = str(row["preemptions"])
    if row["recoveries"]:
        preempt += f" (+{row['recoveries']})"
    return [
        str(row["id"]),
        row["name"],
        row["kind"],
        str(row["priority"]),
        state,
        "-" if row["tick"] is None else str(row["tick"]),
        "-" if tps is None else f"{tps:.0f}",
        "-" if row["slot"] is None else str(row["slot"]),
        str(row["checkpoints"]),
        preempt,
    ]


def format_table(headings: list[str], rows: list[list[str]]) -> str:
    widths = [len(h) for h in headings]
    for r in rows:
        widths = [max(w, len(c)) for w, c in zip(widths, r, strict=True)]
    lines = [
        "  ".join(c.ljust(w) for c, w in zip(line, widths, strict=True)).rstrip()
        for line in [headings, *rows]
    ]
    return "\n".join(lines)


def status_table(rows: list[dict]) -> str:
    return format_table([h for _, h in STATUS_COLUMNS], [status_cells(r) for r in rows])


def _get(d: object, key: str):
    return d.get(key) if isinstance(d, dict) else None


def result_row(db: D.DB, job: D.Job) -> dict:
    """One finished job as a results row; every field of ``job.result`` is optional.

    ``checkpoints`` counts every checkpoint the job wrote, rotated ones included.
    """
    res = job.result if isinstance(job.result, dict) else {}
    prov = _get(res, "provenance") or {}
    ms = res.get("milestones")
    final_tick = res.get("tick")
    return {
        "id": job.id,
        "name": job.name,
        "kind": job.kind,
        "priority": job.priority,
        "state": job.state,
        "ok": res.get("ok"),
        "milestones": ";".join(str(m) for m in ms) if isinstance(ms, list) else "",
        "final_tick": final_tick if final_tick is not None else job.tick,
        "game_ticks": res.get("game_ticks"),
        "wall_seconds": res.get("wall_seconds"),
        "ticks_per_s": res.get("ticks_per_s"),
        "preemptions": job.preemptions,
        "recoveries": job.recoveries,
        "checkpoints": len(db.checkpoints(job.id, include_deleted=True)),
        "git_commit": _get(prov, "git_commit"),
        "git_dirty": _get(prov, "git_dirty"),
        "submitted": iso(job.submitted),
        "finished": iso(job.finished),
    }


def result_rows(db: D.DB) -> list[dict]:
    return [result_row(db, j) for j in db.jobs(D.TERMINAL)]


def results_csv(rows: list[dict]) -> str:
    buf = io.StringIO()
    w = csv.DictWriter(buf, fieldnames=RESULT_FIELDS, lineterminator="\n")
    w.writeheader()
    for r in rows:
        w.writerow({k: "" if r[k] is None else r[k] for k in RESULT_FIELDS})
    return buf.getvalue()


def last_events(db: D.DB, job_id: int | None = None, n: int = 50) -> list[dict]:
    """The newest `n` events (of one job, or all), oldest first."""
    if job_id is None:
        rows = db.conn.execute("SELECT * FROM events ORDER BY id DESC LIMIT ?", (n,)).fetchall()
    else:
        rows = db.conn.execute(
            "SELECT * FROM events WHERE job_id = ? ORDER BY id DESC LIMIT ?", (job_id, n)
        ).fetchall()
    out = []
    for r in reversed(rows):
        d = dict(r)
        d["detail"] = json.loads(d["detail"]) if d["detail"] else {}
        out.append(d)
    return out


def event_line(ev: dict) -> str:
    detail = " ".join(f"{k}={v}" for k, v in sorted((ev.get("detail") or {}).items()))
    job = f"job {ev['job_id']}" if ev.get("job_id") is not None else "-"
    run = f"run {ev['run_id']}" if ev.get("run_id") is not None else ""
    parts = [f"#{ev['id']}", iso(ev["t"]), job, run, ev["kind"], detail]
    return " ".join(p for p in parts if p)
