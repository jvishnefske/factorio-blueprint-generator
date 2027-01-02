"""The scans that open /proc/<pid>/mem hand the descriptor to the sensor they return, and close
it themselves when the scan fails (no live game needed: the scan itself is replaced)."""

from __future__ import annotations

import os

import pytest

from live import memscan, poselock, ticksensor


class Session:
    pid = os.getpid()


def calls():
    """(owner, attribute holding the scan body, call of the public entry point)."""
    s = Session()
    return [
        (memscan.PoseSensor, "_find_on", lambda: memscan.PoseSensor.find(s)),
        (memscan.CountSensor, "_find_on", lambda: memscan.CountSensor.find(s, None, None)),
        (ticksensor.TickSensor, "_find_on", lambda: ticksensor.TickSensor.find(s)),
        (poselock, "_find_on", lambda: poselock.find(s, None, None)),
        (poselock, "_find_by_value_on", lambda: poselock.find_by_value(s, None, None, (0.0, 0.0))),
    ]


def _is_open(fd: int) -> bool:
    try:
        os.fstat(fd)
    except OSError:
        return False
    return True


@pytest.fixture
def opened(monkeypatch):
    """Every descriptor the entry point opens: copies of /dev/null instead of /proc/<pid>/mem."""
    fds: list[int] = []
    with open(os.devnull, "rb") as devnull:

        def fake_open(path, flags, *rest):
            assert path == f"/proc/{os.getpid()}/mem" and flags == os.O_RDONLY
            fds.append(os.dup(devnull.fileno()))
            return fds[-1]

        monkeypatch.setattr(os, "open", fake_open)
        yield fds


@pytest.mark.parametrize("case", range(5))
def test_a_failed_scan_closes_its_descriptor(monkeypatch, opened, case):
    owner, attr, call = calls()[case]

    def fail(*args, **kwargs):
        raise RuntimeError("scan failed")

    monkeypatch.setattr(owner, attr, fail)
    with pytest.raises(RuntimeError, match="scan failed"):
        call()
    assert len(opened) == 1 and not _is_open(opened[0])


@pytest.mark.parametrize("case", range(5))
def test_a_found_sensor_keeps_the_descriptor(monkeypatch, opened, case):
    owner, attr, call = calls()[case]
    monkeypatch.setattr(owner, attr, lambda mem_fd, **kwargs: ("sensor", mem_fd))
    result = call()
    assert result == ("sensor", opened[0]) and _is_open(opened[0])
    os.close(opened[0])
