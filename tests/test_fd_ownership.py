"""The scans that open /proc/<pid>/mem hand the descriptor to the sensor they return, and close
it themselves when the scan fails (no live game needed: the scan itself is replaced)."""

from __future__ import annotations

import json
import os
from pathlib import Path

import pytest

from live import memscan, poselock, ticksensor, walkmem
from live.elfsym import load_base, min_load_vaddr
from live.procmem import scan_mem
from live.state import State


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
            assert path == f"/proc/{os.getpid()}/mem"
            assert flags == os.O_RDONLY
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
    assert len(opened) == 1
    assert not _is_open(opened[0])


@pytest.mark.parametrize("case", range(5))
def test_a_found_sensor_keeps_the_descriptor(monkeypatch, opened, case):
    owner, attr, call = calls()[case]
    monkeypatch.setattr(owner, attr, lambda mem_fd, **kwargs: ("sensor", mem_fd))
    result = call()
    assert result == ("sensor", opened[0])
    assert _is_open(opened[0])
    os.close(opened[0])


# -- attach() of WalkMap and State on our own process: real /proc/self/mem descriptors ----------


@pytest.fixture
def real_opened(monkeypatch):
    """Every descriptor os.open hands out while the test runs: copies of our own process's
    /proc/<pid>/mem, so reads through them behave as the real ones do."""
    fds: list[int] = []
    with open(f"/proc/{os.getpid()}/mem", "rb", buffering=0) as mem:

        def mem_copy(path, flags, *rest):
            assert path == f"/proc/{os.getpid()}/mem"
            assert flags == os.O_RDONLY
            fds.append(os.dup(mem.fileno()))
            return fds[-1]

        monkeypatch.setattr(os, "open", mem_copy)
        yield fds
    for fd in fds:
        if _is_open(fd):
            os.close(fd)


def _own_exe_and_base() -> tuple[str, int, int]:
    exe = str(Path(f"/proc/{os.getpid()}/exe").resolve())
    min_vaddr = min_load_vaddr(exe)
    base = load_base(Path("/proc/self/maps").read_text(), exe, min_vaddr)
    assert base is not None
    return exe, min_vaddr, base


def test_a_walkmap_whose_masks_cannot_be_read_closes_its_descriptor(tmp_path, real_opened):
    exe, min_vaddr, base = _own_exe_and_base()
    cache = tmp_path / "walkmem-offsets.json"
    # The tile masks "live" at address 0 of our own process, which is never mapped: pread fails.
    cache.write_text(
        json.dumps(
            {
                "exe": exe,
                "min_vaddr": min_vaddr,
                "tile_masks": [-base, 8],
                "layer_index": None,
                "tileproto_index": None,
            }
        )
    )
    with pytest.raises(OSError):
        walkmem.WalkMap.attach(os.getpid(), surface=0, offsets_cache=cache)
    assert len(real_opened) == 1
    assert not _is_open(real_opened[0])


class FakeWalkMap:
    closed = False

    def close(self):
        self.closed = True


def _state_offsets_cache(tmp_path) -> Path:
    exe, min_vaddr, _ = _own_exe_and_base()
    cache = tmp_path / "state-offsets.json"
    cache.write_text(json.dumps({"exe": exe, "min_vaddr": min_vaddr, "vtables": []}))
    return cache


def test_an_attached_state_owns_its_descriptor(tmp_path, monkeypatch, real_opened):
    monkeypatch.setattr(State, "_harvest_controller", lambda self, session, log: 0x1234)
    monkeypatch.setattr(State, "read_inventory", lambda self: {})
    wm = FakeWalkMap()
    st = State.attach(Session(), wm=wm, offsets_cache=_state_offsets_cache(tmp_path))
    assert st.controller == 0x1234
    assert st.wm is wm
    assert real_opened == [st.mem_fd]
    assert _is_open(st.mem_fd)
    st.close()
    assert not _is_open(real_opened[0])
    assert not wm.closed  # a WalkMap the caller passed in stays the caller's


def test_a_state_that_cannot_be_built_closes_its_descriptor(tmp_path, monkeypatch, real_opened):
    def no_vm_reader(pid):
        raise OSError("process_vm_readv unavailable")

    monkeypatch.setattr(walkmem, "_ProcessVmReader", no_vm_reader)
    session, wm, cache = Session(), FakeWalkMap(), _state_offsets_cache(tmp_path)
    with pytest.raises(OSError, match="process_vm_readv"):
        State.attach(session, wm=wm, offsets_cache=cache)
    assert len(real_opened) == 1
    assert not _is_open(real_opened[0])


# -- live.procmem.scan_mem itself ---------------------------------------------------------------


def test_scan_mem_hands_the_descriptor_to_what_the_scan_returns(real_opened):
    seen: list[int] = []

    def scan(mem_fd: int) -> str:
        seen.append(mem_fd)
        return "sensor"

    assert scan_mem(os.getpid(), scan) == "sensor"
    assert seen == real_opened
    assert _is_open(seen[0])


@pytest.mark.parametrize("error", [RuntimeError("scan failed"), KeyboardInterrupt()])
def test_scan_mem_closes_the_descriptor_when_the_scan_raises(real_opened, error):
    def scan(mem_fd: int) -> None:
        raise error

    with pytest.raises(type(error)):
        scan_mem(os.getpid(), scan)
    assert len(real_opened) == 1
    assert not _is_open(real_opened[0])
