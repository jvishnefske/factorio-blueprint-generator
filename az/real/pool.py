"""A pool of real-episode workers, bounded by a RAM guard, restartable from a ledger.

Each job is one subprocess (``python -m az.real.episode ...``) that owns its own headless
server, protocol bot and ports. The pool starts jobs while memory allows, closes the newest
worker under memory pressure, honours a stop file, and only ever signals processes it
started: it stores (pid, start time) at spawn and re-reads the start time before every
signal, so a recycled pid is never hit. The policy (``guard``) is a pure function with the
thresholds of the capacity test's orchestrator (start only above 14 GB MemAvailable, close
below 10 GB); everything with I/O is injectable so the tests need no game.
"""

from __future__ import annotations

import json
import os
import signal
import subprocess
import time
from collections import deque
from dataclasses import dataclass, field
from pathlib import Path

from az.real.ledger import Ledger

GB_KB = 1024 * 1024
PORT_RANGE = (36000, 36999)

START = "start"
HOLD = "hold"
CLOSE = "close"


@dataclass(frozen=True)
class PoolConfig:
    max_workers: int = 4
    start_floor_kb: int = 14 * GB_KB
    close_floor_kb: int = 10 * GB_KB
    est_worker_kb: int = 2 * GB_KB
    port_base: int = 36000  # game ports port_base+slot, oracle +100, rcon +200
    poll_s: float = 2.0
    close_wait_s: float = 20.0
    start_gap_s: float = 5.0

    def __post_init__(self) -> None:
        if self.close_floor_kb > self.start_floor_kb:
            raise ValueError("close_floor_kb must not exceed start_floor_kb")
        if not 1 <= self.max_workers <= 100:
            raise ValueError("max_workers out of range")
        top = self.port_base + 200 + self.max_workers
        if self.port_base < PORT_RANGE[0] or top > PORT_RANGE[1]:
            raise ValueError(f"ports {self.port_base}..{top} leave {PORT_RANGE}")

    def ports(self, slot: int) -> dict[str, int]:
        return {
            "port": self.port_base + slot,
            "oracle_port": self.port_base + 100 + slot,
            "rcon_port": self.port_base + 200 + slot,
        }


def guard(avail_kb: int, running: int, queued: int, cfg: PoolConfig) -> str:
    """START a worker, HOLD, or CLOSE the newest one, from MemAvailable alone."""
    if running > 0 and avail_kb < cfg.close_floor_kb:
        return CLOSE
    if (
        queued > 0
        and running < cfg.max_workers
        and avail_kb - cfg.est_worker_kb >= cfg.start_floor_kb
    ):
        return START
    return HOLD


def parse_mem_available_kb(meminfo: str) -> int:
    for line in meminfo.splitlines():
        if line.startswith("MemAvailable:"):
            return int(line.split()[1])
    raise ValueError("no MemAvailable in meminfo")


def read_starttime(pid: int, proc_root: str = "/proc") -> int | None:
    """Field 22 of /proc/<pid>/stat (clock ticks since boot), None if the pid is gone."""
    try:
        text = Path(proc_root, str(pid), "stat").read_text()
    except OSError:
        return None
    try:
        # the command may contain spaces and parentheses: split after the last ')'
        return int(text.rsplit(")", 1)[1].split()[19])
    except (IndexError, ValueError):
        return None


@dataclass
class Owned:
    """A process this pool started, identified by pid AND start time."""

    pid: int
    starttime: int | None
    starttime_of: object = read_starttime

    def alive(self) -> bool:
        return self.starttime is not None and self.starttime_of(self.pid) == self.starttime

    def signal(self, sig: int, kill=os.kill) -> bool:
        """Signal the process if it is still the one we started; False when it is not."""
        if not self.alive():
            return False
        try:
            kill(self.pid, sig)
        except ProcessLookupError:
            return False
        return True


@dataclass
class Job:
    id: str
    argv: list[str]  # may hold {port} {oracle_port} {rcon_port} {slot}
    workdir: Path
    meta: dict = field(default_factory=dict)

    def command(self, slot: int, ports: dict[str, int]) -> list[str]:
        return [a.format(slot=slot, **ports) for a in self.argv]


@dataclass
class Running:
    job: Job
    slot: int
    handle: object
    owned: Owned
    started: float
    closing_since: float | None = None


#: One BLAS thread per worker: with the default (all cores) an idle-spinning thread pool in a
#: worker that just ran a search starves its protocol client's heartbeats and the server
#: drops it in a skip storm (measured at game speed 4; docs/AZ-REAL.md).
SINGLE_THREAD_ENV = {
    "OMP_NUM_THREADS": "1",
    "OPENBLAS_NUM_THREADS": "1",
    "MKL_NUM_THREADS": "1",
}


def popen_spawn(argv: list[str], cwd: Path, log: Path, env: dict | None = None):
    """Start `argv` in its own session with stdout/stderr in `log` (BLAS pinned to 1 thread)."""
    env = {**os.environ, **SINGLE_THREAD_ENV, **(env or {})}
    log.parent.mkdir(parents=True, exist_ok=True)
    fh = log.open("ab")
    try:
        return subprocess.Popen(
            argv,
            cwd=cwd,
            stdin=subprocess.DEVNULL,
            stdout=fh,
            stderr=subprocess.STDOUT,
            start_new_session=True,
            env=env,
        )
    finally:
        fh.close()


class Pool:
    def __init__(
        self,
        jobs: list[Job],
        ledger: Ledger,
        cfg: PoolConfig,
        stop_file: Path,
        *,
        spawn=popen_spawn,
        meminfo=lambda: Path("/proc/meminfo").read_text(),
        now=time.monotonic,
        sleep=time.sleep,
        starttime_of=read_starttime,
        kill=os.kill,
        cwd: Path | None = None,
        log=print,
    ):
        done = ledger.done_ids()
        self.queue: deque[Job] = deque(j for j in jobs if j.id not in done)
        self.ledger = ledger
        self.cfg = cfg
        self.stop_file = Path(stop_file)
        self.spawn = spawn
        self.meminfo = meminfo
        self.now = now
        self.sleep = sleep
        self.starttime_of = starttime_of
        self.kill = kill
        self.cwd = Path(cwd) if cwd else Path.cwd()
        self.log = log
        self.running: list[Running] = []
        self.last_start = -1e18
        self.events: list[str] = []

    # -- one tick -------------------------------------------------------------------

    def _free_slot(self) -> int:
        used = {r.slot for r in self.running}
        return next(i for i in range(self.cfg.max_workers) if i not in used)

    def _start(self) -> None:
        job = self.queue.popleft()
        slot = self._free_slot()
        argv = job.command(slot, self.cfg.ports(slot))
        handle = self.spawn(argv, self.cwd, job.workdir / "worker.log")
        owned = Owned(handle.pid, self.starttime_of(handle.pid), self.starttime_of)
        self.running.append(Running(job, slot, handle, owned, self.now()))
        self.last_start = self.now()
        self.events.append(f"start {job.id} slot {slot} pid {handle.pid}")
        self.ledger.append({"id": job.id, "status": "started", "slot": slot, "pid": handle.pid})

    def _reap(self) -> None:
        for r in list(self.running):
            code = r.handle.poll()
            if code is None:
                continue
            self.running.remove(r)
            result = _read_result(r.job.workdir)
            if r.closing_since is not None:
                status = "interrupted"
            else:
                status = "ok" if code == 0 and result is not None else "failed"
            rec = {"id": r.job.id, "status": status, "exit": code, "result": result}
            rec.update({"meta": r.job.meta, "wall_s": round(self.now() - r.started, 1)})
            self.ledger.append(rec)
            self.events.append(f"{status} {r.job.id} exit {code}")
            if status == "interrupted":  # a guard or stop closed it: run it again later
                self.queue.appendleft(r.job)

    def _close(self, r: Running, why: str) -> None:
        if r.closing_since is None:
            r.closing_since = self.now()
            r.owned.signal(signal.SIGTERM, self.kill)
            self.events.append(f"close {r.job.id} ({why})")

    def _escalate(self) -> None:
        for r in self.running:
            overdue = r.closing_since is not None and (
                self.now() - r.closing_since >= self.cfg.close_wait_s
            )
            if overdue and r.owned.signal(signal.SIGKILL, self.kill):
                self.events.append(f"kill {r.job.id}")

    def tick(self) -> bool:
        """One pass; returns False when the pool has nothing left to do (or was stopped)."""
        self._reap()
        self._escalate()
        if self.stop_file.exists():
            for r in sorted(self.running, key=lambda x: -x.started):
                self._close(r, "stop file")
            return bool(self.running)
        avail = parse_mem_available_kb(self.meminfo())
        active = [r for r in self.running if r.closing_since is None]
        action = guard(avail, len(active), len(self.queue), self.cfg)
        if action == CLOSE and not any(r.closing_since for r in self.running):
            self._close(max(active, key=lambda x: x.started), f"MemAvailable {avail} kB")
        elif action == START and self.now() - self.last_start >= self.cfg.start_gap_s:
            self._start()
        return bool(self.running or (self.queue and not self.stop_file.exists()))

    def run(self) -> None:
        while self.tick():
            self.sleep(self.cfg.poll_s)


def _read_result(workdir: Path) -> dict | None:
    path = Path(workdir) / "result.json"
    try:
        data = json.loads(path.read_text())
    except (OSError, json.JSONDecodeError):
        return None
    return data if isinstance(data, dict) else None
