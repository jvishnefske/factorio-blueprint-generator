"""Process and system measurements read from /proc and /sys.

The parsers are pure functions over text; the readers do the I/O and take the
tree roots as arguments, so tests point them at a fake tree under `tmp_path`.
Stdlib only.

Every per-process reader answers `None` (or an empty list) when the process is
gone or not readable: instances come and go during a ramp, and a vanished pid is
an ordinary event, not an error.
"""

from __future__ import annotations

import os
import re
import time
from collections.abc import Callable, Iterable
from dataclasses import dataclass
from pathlib import Path

_KB_LINE = re.compile(r"^(?P<key>[^:\s]+):\s+(?P<val>-?\d+)\s+kB\s*$")
_BRACKETED = re.compile(r"\[([^\]]*)\]")
PROC_ROOT = "/proc"

#: files under /sys/kernel/mm/ksm read by `read_ksm`
KSM_FILES = (
    "run",
    "pages_shared",
    "pages_sharing",
    "pages_unshared",
    "pages_volatile",
    "sleep_millisecs",
    "pages_to_scan",
    "general_profit",
)
#: files under /sys/kernel/mm/transparent_hugepage read by `read_thp`
THP_FILES = ("enabled", "defrag", "shmem_enabled")


# ---------------------------------------------------------------- pure parsers


def parse_meminfo(text: str) -> dict[str, int]:
    """`/proc/meminfo` as {name: kB}. Lines without a kB unit (HugePages_Total) are skipped."""
    return parse_kb_fields(text)


def parse_kb_fields(text: str) -> dict[str, int]:
    """`Key:   123 kB` lines as {Key: 123}.

    Lines that do not have that shape are ignored: the address-range header line of
    smaps_rollup, `Name:` / `State:` lines of status, counters without a unit.
    """
    out: dict[str, int] = {}
    for line in text.splitlines():
        m = _KB_LINE.match(line)
        if m:
            out[m.group("key")] = int(m.group("val"))
    return out


@dataclass(frozen=True)
class StatFields:
    """The `/proc/<pid>/stat` fields this package uses. Times are clock ticks."""

    state: str
    ppid: int
    utime: int
    stime: int
    num_threads: int
    starttime: int


def parse_stat(text: str) -> StatFields:
    """Parse one `/proc/<pid>/stat` line.

    The comm field is in parentheses and may itself contain spaces and parentheses, so
    the fields are counted from the LAST closing parenthesis. Raises ValueError on a
    line that is too short or has no parenthesis.
    """
    end = text.rfind(")")
    if end < 0:
        raise ValueError("stat line has no comm field")
    rest = text[end + 1 :].split()
    # rest[0] is field 3 (state); field N is rest[N - 3]
    if len(rest) < 20:
        raise ValueError(f"stat line too short: {len(rest)} fields after comm")
    return StatFields(
        state=rest[0],
        ppid=int(rest[1]),
        utime=int(rest[11]),
        stime=int(rest[12]),
        num_threads=int(rest[17]),
        starttime=int(rest[19]),
    )


# ------------------------------------------------------------------ per process


def _read(path: Path) -> str:
    return path.read_text(encoding="utf-8", errors="replace")


def read_starttime(pid: int, proc_root: str = PROC_ROOT) -> int | None:
    """Start time of `pid` in clock ticks since boot (stat field 22); None if it is gone."""
    try:
        return parse_stat(_read(Path(proc_root) / str(pid) / "stat")).starttime
    except (OSError, ValueError):
        return None


@dataclass(frozen=True)
class ProcSample:
    """One process at one moment. Sizes in kB, times in clock ticks (jiffies)."""

    pid: int
    starttime: int
    rss_kb: int
    pss_kb: int
    shared_clean_kb: int
    shared_dirty_kb: int
    private_clean_kb: int
    private_dirty_kb: int
    anonymous_kb: int
    swap_kb: int
    vmsize_kb: int
    threads: int
    fds: int
    utime: int
    stime: int


def _count_fds(pdir: Path) -> int:
    try:
        return len(os.listdir(pdir / "fd"))
    except OSError:
        return 0


def read_proc(pid: int, proc_root: str = PROC_ROOT) -> ProcSample | None:
    """Sample one process; None if it vanished or its files cannot be read."""
    pdir = Path(proc_root) / str(pid)
    try:
        stat = parse_stat(_read(pdir / "stat"))
        smaps = parse_kb_fields(_read(pdir / "smaps_rollup"))
        status = parse_kb_fields(_read(pdir / "status"))
    except (PermissionError, FileNotFoundError, ProcessLookupError, ValueError):
        return None
    return ProcSample(
        pid=pid,
        starttime=stat.starttime,
        rss_kb=smaps.get("Rss", 0),
        pss_kb=smaps.get("Pss", 0),
        shared_clean_kb=smaps.get("Shared_Clean", 0),
        shared_dirty_kb=smaps.get("Shared_Dirty", 0),
        private_clean_kb=smaps.get("Private_Clean", 0),
        private_dirty_kb=smaps.get("Private_Dirty", 0),
        anonymous_kb=smaps.get("Anonymous", 0),
        swap_kb=smaps.get("Swap", 0),
        vmsize_kb=status.get("VmSize", 0),
        threads=stat.num_threads,
        fds=_count_fds(pdir),
        utime=stat.utime,
        stime=stat.stime,
    )


# ------------------------------------------------------------------ process tree


def _ppid_scan(pid: int, proc_root: str) -> list[int]:
    """Children of `pid` found by reading every process's stat ppid."""
    found: list[int] = []
    try:
        names = sorted((n for n in os.listdir(proc_root) if n.isdigit()), key=int)
    except OSError:
        return found
    for name in names:
        try:
            fields = parse_stat(_read(Path(proc_root) / name / "stat"))
        except (OSError, ValueError):
            continue
        if fields.ppid == pid:
            found.append(int(name))
    return found


def children(pid: int, proc_root: str = PROC_ROOT) -> list[int]:
    """Direct children of `pid`.

    Uses `/proc/<pid>/task/<tid>/children` when the kernel provides it, otherwise scans
    every process's ppid.
    """
    tasks_dir = Path(proc_root) / str(pid) / "task"
    try:
        tids = os.listdir(tasks_dir)
    except OSError:
        tids = []
    out: list[int] = []
    have_children_file = False
    for tid in tids:
        try:
            text = _read(tasks_dir / tid / "children")
        except OSError:
            continue
        have_children_file = True
        out.extend(int(tok) for tok in text.split())
    if have_children_file:
        return sorted(set(out))
    return _ppid_scan(pid, proc_root)


def descendants(pid: int, proc_root: str = PROC_ROOT) -> list[int]:
    """All descendants of `pid`, breadth first, not including `pid`. Cycle-safe."""
    seen = {pid}
    order: list[int] = []
    queue = [pid]
    while queue:
        cur = queue.pop(0)
        for child in children(cur, proc_root):
            if child not in seen:
                seen.add(child)
                order.append(child)
                queue.append(child)
    return order


# ------------------------------------------------------------------- system wide


@dataclass(frozen=True)
class SysSample:
    """System memory (kB) and load at one moment."""

    mem_available_kb: int
    cached_kb: int
    shmem_kb: int
    swap_used_kb: int
    mem_total_kb: int
    load1: float
    load5: float
    load15: float
    running: int


def read_sys(proc_root: str = PROC_ROOT) -> SysSample:
    """Read /proc/meminfo and /proc/loadavg."""
    mem = parse_meminfo(_read(Path(proc_root) / "meminfo"))
    load = _read(Path(proc_root) / "loadavg").split()
    return SysSample(
        mem_available_kb=mem.get("MemAvailable", 0),
        cached_kb=mem.get("Cached", 0),
        shmem_kb=mem.get("Shmem", 0),
        swap_used_kb=mem.get("SwapTotal", 0) - mem.get("SwapFree", 0),
        mem_total_kb=mem.get("MemTotal", 0),
        load1=float(load[0]),
        load5=float(load[1]),
        load15=float(load[2]),
        running=int(load[3].split("/")[0]),
    )


def read_ksm(sys_root: str = "/sys") -> dict[str, int]:
    """Kernel samepage merging counters; files that do not exist are omitted."""
    base = Path(sys_root) / "kernel" / "mm" / "ksm"
    out: dict[str, int] = {}
    for name in KSM_FILES:
        try:
            out[name] = int(_read(base / name).strip())
        except (OSError, ValueError):
            continue
    return out


def read_thp(sys_root: str = "/sys") -> dict[str, str]:
    """Transparent hugepage settings as the active (bracketed) value, e.g. "madvise"."""
    base = Path(sys_root) / "kernel" / "mm" / "transparent_hugepage"
    out: dict[str, str] = {}
    for name in THP_FILES:
        try:
            text = _read(base / name).strip()
        except OSError:
            continue
        m = _BRACKETED.search(text)
        out[name] = m.group(1) if m else text
    return out


# --------------------------------------------------------------------------- CPU


def cpu_ticks_per_second() -> int:
    """Clock ticks per second (`SC_CLK_TCK`), the unit of utime and stime."""
    return int(os.sysconf("SC_CLK_TCK"))


class CpuMeter:
    """CPU cores used by a group of processes between two consecutive `update` calls.

    Processes are matched by (pid, starttime), so a reused pid is a different process.
    Only processes seen in both samples count: one that vanished contributes nothing
    (its ticks are not in the new sample), one that is new has no earlier reading.
    A process's delta is clamped at zero.
    """

    def __init__(
        self,
        clock: Callable[[], float] = time.monotonic,
        clk_tck: int | None = None,
    ) -> None:
        self._clock = clock
        self._tck = clk_tck if clk_tck is not None else cpu_ticks_per_second()
        self._prev: dict[tuple[int, int], int] | None = None
        self._prev_t = 0.0

    def update(self, samples: Iterable[ProcSample]) -> float:
        """Record `samples` and return cores used since the previous call (0.0 the first time)."""
        now = self._clock()
        cur = {(s.pid, s.starttime): s.utime + s.stime for s in samples}
        prev, prev_t = self._prev, self._prev_t
        self._prev, self._prev_t = cur, now
        if prev is None or now <= prev_t:
            return 0.0
        ticks = sum(max(0, t - prev[key]) for key, t in cur.items() if key in prev)
        return ticks / self._tck / (now - prev_t)
