"""Turn one orchestrator step record into CSV rows (totals, and one row per instance)."""

from __future__ import annotations

import statistics
from collections.abc import Iterable, Sequence
from typing import Any

from live.scale import procstat

INSTANCE_FIELDS = [
    "mode",
    "n",
    "id",
    "procs",
    "rss_kb",
    "pss_kb",
    "private_kb",
    "shared_kb",
    "anon_kb",
    "vmsize_kb",
    "threads",
    "fds",
    "ups",
]


def _sum(samples: Iterable[procstat.ProcSample], attr: str) -> int:
    return sum(getattr(s, attr) for s in samples)


def instance_row(mode: str, n: int, inst: dict[str, Any]) -> dict[str, Any]:
    procs: Sequence[procstat.ProcSample] = inst["procs"]
    return {
        "mode": mode,
        "n": n,
        "id": inst["id"],
        "procs": len(procs),
        "rss_kb": _sum(procs, "rss_kb"),
        "pss_kb": _sum(procs, "pss_kb"),
        "private_kb": _sum(procs, "private_clean_kb") + _sum(procs, "private_dirty_kb"),
        "shared_kb": _sum(procs, "shared_clean_kb") + _sum(procs, "shared_dirty_kb"),
        "anon_kb": _sum(procs, "anonymous_kb"),
        "vmsize_kb": _sum(procs, "vmsize_kb"),
        "threads": _sum(procs, "threads"),
        "fds": _sum(procs, "fds"),
        "ups": inst["ups"],
    }


def step_row(
    mode: str,
    rec: dict[str, Any],
    cpu_cores: float | None,
    extra: Sequence[procstat.ProcSample] = (),
    notes: str = "",
) -> dict[str, Any]:
    """The totals row of a step. `extra` are processes that belong to the test but are not
    instances (the shared server): they count in every sum, never in `n`."""
    samples = [s for i in rec["instances"] for s in i["procs"]] + list(extra)
    sys_: procstat.SysSample = rec["sys"]
    base = rec["baseline_avail_kb"]
    ups = [i["ups"] for i in rec["instances"] if i["ups"] is not None]
    starts = rec["start_s"]
    return {
        "mode": mode,
        "n": rec["n"],
        "t_wall": round(rec["t"], 1),
        "sum_rss_kb": _sum(samples, "rss_kb"),
        "sum_pss_kb": _sum(samples, "pss_kb"),
        "sum_private_kb": _sum(samples, "private_clean_kb") + _sum(samples, "private_dirty_kb"),
        "sum_shared_kb": _sum(samples, "shared_clean_kb") + _sum(samples, "shared_dirty_kb"),
        "sum_anon_kb": _sum(samples, "anonymous_kb"),
        "sum_vmsize_kb": _sum(samples, "vmsize_kb"),
        "sum_threads": _sum(samples, "threads"),
        "sum_fds": _sum(samples, "fds"),
        "mem_available_kb": sys_.mem_available_kb,
        "baseline_available_kb": base,
        "system_used_kb": base - sys_.mem_available_kb,
        "cached_kb": sys_.cached_kb,
        "shmem_kb": sys_.shmem_kb,
        "swap_used_kb": sys_.swap_used_kb,
        "load1": sys_.load1,
        "group_cpu_cores": None if cpu_cores is None else round(cpu_cores, 2),
        "ups_min": round(min(ups), 2) if ups else None,
        "ups_median": round(statistics.median(ups), 2) if ups else None,
        "ups_mean": round(statistics.fmean(ups), 2) if ups else None,
        "start_s_mean": round(statistics.fmean(starts), 2) if starts else None,
        "notes": notes,
    }
