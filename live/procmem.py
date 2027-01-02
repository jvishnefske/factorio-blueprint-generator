"""Descriptors on ``/proc/<pid>/mem`` that a scan hands over to the sensor it builds.

The memory scans (memscan, poselock, ticksensor, state) open the game's memory read-only,
search it, and return a sensor that keeps reading through the same descriptor. The sensor
owns the descriptor from then on (its ``close()`` releases it); a scan that fails must not
leak it.
"""

from __future__ import annotations

import os
from collections.abc import Callable
from typing import Any


def scan_mem(pid: int, scan: Callable[[int], Any]) -> Any:
    """Open ``/proc/<pid>/mem`` read-only and run ``scan`` on the descriptor.

    What ``scan`` returns owns the descriptor; if ``scan`` raises (or is interrupted), the
    descriptor is closed here before the exception propagates.
    """
    mem_fd = os.open(f"/proc/{pid}/mem", os.O_RDONLY)
    try:
        return scan(mem_fd)
    except BaseException:
        os.close(mem_fd)
        raise
