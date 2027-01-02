"""Unit tests for the pure logic in live/poselock.py."""

import contextlib
import os
import struct
import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from live import poselock  # noqa: E402
from live.memscan import Region  # noqa: E402
from live.poselock import NOMINAL_STEP_RAW, exactness_filter  # noqa: E402


class TestExactnessFilter:
    def test_exact_match_kept(self):
        # 24 ticks at 38 raw/tick
        v1 = np.array([1000.0, 1000.0, 1000.0])
        v2 = v1 + np.array([24 * 38.0, 24 * 38.0 + 2.0, 24 * 38.0 + 3.0])
        mask = exactness_filter(v1, v2, 24, 38.0)
        assert mask.tolist() == [True, True, False]

    def test_rounding_sequence_tolerated(self):
        # a 38.4 raw/tick walker accumulates ±1 around the real-valued product
        v1 = np.array([0.0])
        v2 = np.array([round(20 * 38.4) + 1.0])
        assert exactness_filter(v1, v2, 20, 38.4).tolist() == [True]

    def test_frame_rate_mirror_rejected(self):
        # a 30 fps mirror advances by 2 steps every other tick: same average,
        # but a snapshot mid-frame is one whole step off
        v1 = np.array([0.0])
        v2 = np.array([24 * 38.0 - 38.0])
        assert exactness_filter(v1, v2, 24, 38.0).tolist() == [False]

    def test_nan_rejected(self):
        v1 = np.array([np.nan, 0.0])
        v2 = np.array([100.0, np.nan])
        assert exactness_filter(v1, v2, 10, 38.0).tolist() == [False, False]

    def test_nominal_constant(self):
        assert NOMINAL_STEP_RAW == 0.15 * 256.0


# -- the value-prior scan, on a file standing in for process memory --------------------------


@pytest.fixture
def mem(tmp_path):
    fd = os.open(tmp_path / "mem", os.O_RDWR | os.O_CREAT, 0o600)
    os.pwrite(fd, bytes(8192), 0)
    yield fd
    os.close(fd)


def test_a_small_region_is_read_in_one_go(mem):
    os.pwrite(mem, b"\x07" * 8, 4096)
    assert poselock._read_region(mem, Region(4096, 4104)) == b"\x07" * 8


def test_a_large_region_is_read_in_chunks_up_to_the_end_of_memory(mem):
    os.pwrite(mem, b"\x05" * 4, 4096)
    data = poselock._read_region(mem, Region(4096, 4096 + poselock._CHUNK + 8))
    assert data == b"\x05" * 4 + bytes(4092)  # the chunk past the end reads nothing


def test_a_small_region_that_reads_empty_is_retried_in_chunks(mem):
    assert poselock._read_region(mem, Region(8192, 8200)) == b""


def test_a_chunked_read_stops_at_the_first_failure(tmp_path):
    fd = os.open(tmp_path, os.O_RDONLY)  # a directory: every read fails
    try:
        assert poselock._read_region(fd, Region(0, poselock._CHUNK + 1)) == b""
    finally:
        os.close(fd)


def test_pairs_in_the_box_are_found_at_their_address():
    raw = struct.pack("<6i", 0, 2560, -1280, 9, 2561, -1281)  # pairs at offsets 4 and 16
    addrs = poselock._pairs_in_box(raw, 1000, (2560, 2561), (-1281, -1280))
    assert addrs.tolist() == [1004, 1016]
    assert addrs.dtype == np.int64
    assert poselock._pairs_in_box(raw, 0, (0, 1), (0, 1)).tolist() == []
    assert poselock._pairs_in_box(b"", 0, (0, 1), (0, 1)).tolist() == []


def test_the_value_prior_scan_hands_the_pairs_near_the_expectation_to_the_lock(
    mem, monkeypatch, capsys
):
    os.pwrite(mem, struct.pack("<2i", 10 * 256, -5 * 256), 4096 + 64)
    locked: list = []

    def lock(session, xi, tick, mem_fd, addrs, verbose):
        locked.append((mem_fd, addrs.tolist(), verbose))
        return SimpleNamespace(info={})

    monkeypatch.setattr(poselock, "parse_maps", lambda text, **kw: [Region(4096, 8192)])
    monkeypatch.setattr(poselock, "stopped", lambda pid: contextlib.nullcontext())
    monkeypatch.setattr(poselock, "lock_from_candidates", lock)
    session = SimpleNamespace(pid=os.getpid())
    sensor = poselock._find_by_value_on(mem, session, None, None, (10.0, -5.0), tol_tiles=1.0)
    assert locked == [(mem, [4096 + 64], True)]
    assert sensor.info["method"] == "value-prior+tick-exact"
    assert sensor.info["scan_time"] >= 0.0
    assert "value prior: 1 candidate pairs" in capsys.readouterr().out
    with pytest.raises(RuntimeError, match="no int32 pair near the expected position"):
        poselock._find_by_value_on(mem, session, None, None, (500.0, 500.0), verbose=False)
