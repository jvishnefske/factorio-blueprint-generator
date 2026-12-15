"""Turn the capacity test's per-step measurements into the numbers the report states.

One row is one measurement per (mode, n) step, a plain dict keyed by `CSV_FIELDS`.
Everything here is a pure function of rows except `write_rows` / `read_rows`, which do
the CSV I/O for a path the caller has already confined. Stdlib only.
"""

from __future__ import annotations

import csv
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

Row = dict[str, Any]

CSV_FIELDS = [
    "mode",
    "n",
    "t_wall",
    "sum_rss_kb",
    "sum_pss_kb",
    "sum_private_kb",
    "sum_shared_kb",
    "sum_anon_kb",
    "sum_vmsize_kb",
    "sum_threads",
    "sum_fds",
    "mem_available_kb",
    "baseline_available_kb",
    "system_used_kb",
    "cached_kb",
    "shmem_kb",
    "swap_used_kb",
    "load1",
    "group_cpu_cores",
    "ups_min",
    "ups_median",
    "ups_mean",
    "start_s_mean",
    "notes",
]

_STR_FIELDS = {"mode", "notes"}
_FLOAT_FIELDS = {
    "t_wall",
    "load1",
    "group_cpu_cores",
    "ups_min",
    "ups_median",
    "ups_mean",
    "start_s_mean",
}
# every other field is an integer (n and the kB / count sums)

KB_PER_MB = 1024.0


# ------------------------------------------------------------------------- CSV


def write_rows(path: str | Path, rows: Sequence[Row]) -> None:
    """Write `rows` as CSV with the `CSV_FIELDS` header. A missing or None value is an empty cell.

    A key that is not in `CSV_FIELDS` raises ValueError rather than being dropped.
    """
    with open(path, "w", newline="", encoding="utf-8") as fh:
        writer = csv.DictWriter(fh, fieldnames=CSV_FIELDS, restval="")
        writer.writeheader()
        for row in rows:
            writer.writerow({k: ("" if v is None else v) for k, v in row.items()})


def _parse_cell(field: str, text: str) -> Any:
    if field in _STR_FIELDS:
        return text
    if text == "":
        return None
    if field in _FLOAT_FIELDS:
        return float(text)
    return int(float(text))


def read_rows(path: str | Path) -> list[Row]:
    """Read rows written by `write_rows`: ints and floats come back as numbers, empty cells as
    None (empty text for `mode` and `notes`)."""
    with open(path, newline="", encoding="utf-8") as fh:
        return [{k: _parse_cell(k, v) for k, v in rec.items()} for rec in csv.DictReader(fh)]


# ------------------------------------------------------------------------- fits


@dataclass(frozen=True)
class Fit:
    """y = intercept + slope * x, with the coefficient of determination."""

    slope: float
    intercept: float
    r2: float


def fit_linear(xs: Sequence[float], ys: Sequence[float]) -> Fit:
    """Ordinary least squares.

    Fewer than two points: slope 0, intercept ys[0] (0 if there is none), r2 0. All x equal:
    slope 0, intercept mean(y), r2 0. All y equal: r2 1 (a flat line fits exactly).
    """
    if len(xs) != len(ys):
        raise ValueError(f"xs and ys differ in length: {len(xs)} vs {len(ys)}")
    n = len(xs)
    if n < 2:
        return Fit(0.0, float(ys[0]) if ys else 0.0, 0.0)
    mx = sum(xs) / n
    my = sum(ys) / n
    sxx = sum((x - mx) ** 2 for x in xs)
    if sxx == 0:
        return Fit(0.0, my, 0.0)
    sxy = sum((x - mx) * (y - my) for x, y in zip(xs, ys, strict=True))
    slope = sxy / sxx
    intercept = my - slope * mx
    ss_tot = sum((y - my) ** 2 for y in ys)
    if ss_tot <= 1e-18 * max(1.0, my * my) * n:
        return Fit(slope, intercept, 1.0)
    ss_res = sum((y - (intercept + slope * x)) ** 2 for x, y in zip(xs, ys, strict=True))
    return Fit(slope, intercept, 1.0 - ss_res / ss_tot)


def marginal_costs(rows: Sequence[Row]) -> list[Row]:
    """Cost of each added instance between consecutive steps of ONE mode.

    Rows are taken in order of n; a step that does not add instances (delta_n <= 0) is
    skipped. Per-instance figures are the change in the sum divided by delta_n, in kB.
    """
    ordered = sorted(rows, key=lambda r: r["n"])
    out: list[Row] = []
    for prev, cur in zip(ordered, ordered[1:], strict=False):
        delta_n = cur["n"] - prev["n"]
        if delta_n <= 0:
            continue
        out.append(
            {
                "mode": cur["mode"],
                "n_from": prev["n"],
                "n": cur["n"],
                "delta_n": delta_n,
                "delta_pss_per_inst_kb": (cur["sum_pss_kb"] - prev["sum_pss_kb"]) / delta_n,
                "delta_system_per_inst_kb": (cur["system_used_kb"] - prev["system_used_kb"])
                / delta_n,
            }
        )
    return out


def sharing_factor(sum_rss_kb: float, system_delta_kb: float) -> float | None:
    """How many times the instances' summed RSS exceeds what the system really gave up.

    Above 1 means pages are shared between instances. None when the system delta is not
    positive (nothing measurable to divide by).
    """
    if system_delta_kb <= 0:
        return None
    return sum_rss_kb / system_delta_kb


def shared_vs_private(rows: Sequence[Row]) -> dict[str, Fit]:
    """Fit memory against the instance count n, for the system, PSS and RSS measures.

    The intercept is the one-time (fixed) cost in kB, the slope the cost per instance, so a
    result reads "fixed X MB + Y MB per instance". Keys: "system" (system_used_kb), "pss"
    (sum_pss_kb), "rss" (sum_rss_kb).
    """
    xs = [r["n"] for r in rows]
    return {
        "system": fit_linear(xs, [r["system_used_kb"] for r in rows]),
        "pss": fit_linear(xs, [r["sum_pss_kb"] for r in rows]),
        "rss": fit_linear(xs, [r["sum_rss_kb"] for r in rows]),
    }


def max_stable_n(rows: Sequence[Row], ups_floor: float = 55.0) -> int:
    """Largest n whose slowest instance still ran at `ups_floor` UPS or better.

    A row with no ups_min counts as stable. 0 when no row qualifies.
    """
    stable = [r["n"] for r in rows if r.get("ups_min") is None or r["ups_min"] >= ups_floor]
    return max(stable, default=0)


# ------------------------------------------------------------------------ table


def _mb(kb: float | None) -> str:
    return "-" if kb is None else f"{kb / KB_PER_MB:.1f}"


def _num(value: float | None, fmt: str) -> str:
    return "-" if value is None else format(value, fmt)


def _table_row(mode: str, rows: Sequence[Row], ups_floor: float) -> list[str]:
    if not rows:
        return [mode, "0", "0", *["-"] * 7]
    last = sorted(rows, key=lambda r: r["n"])[-1]
    n = last["n"]
    marg = marginal_costs(rows)
    marginal_system = sum(m["delta_system_per_inst_kb"] for m in marg) / len(marg) if marg else None
    fit = shared_vs_private(rows)["system"]
    return [
        mode,
        str(n),
        str(max_stable_n(rows, ups_floor)),
        _mb(last["sum_rss_kb"] / n if n > 0 else None),
        _mb(last["sum_pss_kb"] / n if n > 0 else None),
        _mb(marginal_system),
        _num(last.get("ups_min"), ".1f"),
        _mb(fit.intercept),
        _mb(fit.slope),
        _num(sharing_factor(last["sum_rss_kb"], last["system_used_kb"]), ".2f"),
    ]


_TABLE_HEADER = [
    "mode",
    "max n",
    "max stable n",
    "RSS/inst MB",
    "PSS/inst MB",
    "marginal system MB/inst",
    "UPS min at max n",
    "fixed MB",
    "per-inst MB",
    "sharing factor",
]


def markdown_table(rows_by_mode: dict[str, list[Row]], ups_floor: float = 55.0) -> str:
    """One row per mode: the largest n measured, the largest stable n, per-instance RSS and
    PSS at the largest n, the mean marginal system cost, the slowest instance's UPS at the
    largest n, the fitted fixed and per-instance system cost, and the sharing factor at the
    largest n. Memory in MB with one decimal; "-" where a value is not available."""
    lines = [
        "| " + " | ".join(_TABLE_HEADER) + " |",
        "|" + "|".join("---" for _ in _TABLE_HEADER) + "|",
    ]
    for mode, rows in rows_by_mode.items():
        lines.append("| " + " | ".join(_table_row(mode, rows, ups_floor)) + " |")
    return "\n".join(lines) + "\n"
