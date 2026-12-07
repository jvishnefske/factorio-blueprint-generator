"""Unit tests for live/memscan.py pure logic (no game needed), plus one
@pytest.mark.game test that runs the full live selftest."""

import struct
import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from live.memscan import (  # noqa: E402
    COUNT_ENCODINGS,
    ENCODINGS,
    Encoding,
    Region,
    diff_candidates,
    parse_maps,
    refine_mask,
    stable_mask,
)

ENC = {e.name: e for e in ENCODINGS}
CENC = {e.name: e for e in COUNT_ENCODINGS}

MAPS = """\
00400000-00800000 r-xp 00000000 fd:01 123 /opt/factorio/bin/factorio
01000000-01400000 rw-p 00000000 fd:01 123 /opt/factorio/bin/factorio
0200a000-0300a000 rw-p 00000000 00:00 0 [heap]
7f0000000000-7f0000001000 r--p 00000000 00:00 0
7f0000100000-7f0000900000 rw-p 00000000 00:00 0
7f0001000000-7f0001000800 rw-p 00000000 00:00 0
7f0100000000-7f8100000000 rw-p 00000000 00:00 0
7ffc0000000-7ffc0100000 rw-p 00000000 00:00 0 [stack]
7ffc0200000-7ffc0201000 r-xp 00000000 00:00 0 [vdso]
ffffffffff600000-ffffffffff601000 --xp 00000000 00:00 0 [vsyscall]
"""


class TestParseMaps:
    def test_keeps_anon_writable_private_and_heap(self):
        regions = parse_maps(MAPS)
        starts = {r.start for r in regions}
        assert 0x0200A000 in starts  # [heap]
        assert 0x7F0000100000 in starts  # anonymous rw-p
        assert len(regions) == 2

    def test_skips_file_backed_readonly_stack_small_and_huge(self):
        regions = parse_maps(MAPS)
        starts = {r.start for r in regions}
        assert 0x01000000 not in starts  # file-backed rw-p
        assert 0x7F0000000000 not in starts  # not writable
        assert 0x7F0001000000 not in starts  # below min_size (2 KB)
        assert 0x7F0100000000 not in starts  # 512 GB arena above max_size
        assert all(r.path != "[stack]" for r in regions)

    def test_size_bounds_tunable(self):
        regions = parse_maps(MAPS, min_size=1, max_size=1 << 50)
        starts = {r.start for r in regions}
        assert 0x7F0001000000 in starts
        assert 0x7F0100000000 in starts

    def test_region_size(self):
        assert Region(0x1000, 0x3000).size == 0x2000

    def test_garbage_lines_ignored(self):
        assert parse_maps("not a maps line\nxyz-abc rw-p 0 0 0\n") == []


def _pack(enc: Encoding, values):
    return b"".join(struct.pack("<" + enc.fmt, v) for v in values)


class TestDiffCandidates:
    def test_float64_finds_plausible_increase(self):
        enc = ENC["float64"]
        a = _pack(enc, [10.0, 3.5, 1e9, 500.0, -7.0])
        b = _pack(enc, [10.0, 9.5, 1e9 + 6, 400.0, -1.0])
        offs, vals = diff_candidates(a, b, enc, sign=+1)
        # idx1: +6.0 plausible; idx2 huge magnitude; idx3 decreased; idx4: +6.0
        assert offs.tolist() == [8, 32]
        assert vals.tolist() == [9.5, -1.0]

    def test_sign_negative_selects_decreases(self):
        enc = ENC["float64"]
        a = _pack(enc, [10.0, 10.0])
        b = _pack(enc, [4.0, 16.0])
        offs, _ = diff_candidates(a, b, enc, sign=-1)
        assert offs.tolist() == [0]

    def test_unchanged_values_excluded(self):
        enc = ENC["float64"]
        a = _pack(enc, [42.0] * 8)
        offs, _ = diff_candidates(a, a, enc, sign=+1)
        assert len(offs) == 0

    def test_nan_and_inf_excluded(self):
        enc = ENC["float32"]
        a = _pack(enc, [float("nan"), 1.0, 2.0])
        b = _pack(enc, [5.0, float("inf"), 8.0])
        offs, _ = diff_candidates(a, b, enc, sign=+1)
        assert offs.tolist() == [8]

    def test_int32_fixed_point_scale(self):
        enc = ENC["int32"]
        a = _pack(enc, [256 * 100, 50, 256 * 100])
        b = _pack(enc, [256 * 105, 55, 256 * 1000])  # +5 tiles, +0.02, +900
        offs, vals = diff_candidates(a, b, enc, sign=+1, lo=0.05, hi=80.0)
        assert offs.tolist() == [0]
        assert vals.tolist() == [105.0]

    def test_band_limits_respected(self):
        enc = ENC["float64"]
        a = _pack(enc, [0.0, 0.0, 0.0])
        b = _pack(enc, [0.01, 5.0, 200.0])  # below lo, in band, above hi
        offs, _ = diff_candidates(a, b, enc, sign=+1, lo=0.05, hi=80.0)
        assert offs.tolist() == [8]

    def test_empty_buffers(self):
        enc = ENC["float64"]
        offs, vals = diff_candidates(b"", b"", enc, sign=+1)
        assert len(offs) == 0 and len(vals) == 0

    def test_mismatched_lengths_use_common_prefix(self):
        enc = ENC["float32"]
        a = _pack(enc, [1.0, 1.0, 1.0])
        b = _pack(enc, [6.0, 1.0])
        offs, _ = diff_candidates(a, b, enc, sign=+1)
        assert offs.tolist() == [0]


class TestRefineAndStable:
    def test_refine_mask_direction_and_band(self):
        prev = np.array([10.0, 10.0, 10.0, 10.0])
        cur = np.array([16.0, 4.0, 10.0, np.nan])
        assert refine_mask(prev, cur, +1).tolist() == [True, False, False, False]
        assert refine_mask(prev, cur, -1).tolist() == [False, True, False, False]

    def test_refine_mask_rejects_huge_coords(self):
        prev = np.array([1.0e9])
        cur = np.array([1.0e9 + 5])
        assert refine_mask(prev, cur, +1).tolist() == [False]

    def test_stable_mask(self):
        prev = np.array([5.0, 5.0, 5.0])
        cur = np.array([5.2, 9.0, np.nan])
        assert stable_mask(prev, cur).tolist() == [True, False, False]


class TestEncoding:
    def test_decode_pair_float64(self):
        enc = ENC["float64"]
        raw = struct.pack("<dd", 12.5, -3.25)
        assert enc.decode_pair(raw) == (12.5, -3.25)

    def test_decode_pair_int32_fixed(self):
        enc = ENC["int32"]
        raw = struct.pack("<ii", 256 * 10 + 128, -256 * 2)
        assert enc.decode_pair(raw) == (10.5, -2.0)

    def test_decode_pair_ignores_trailing_bytes(self):
        enc = ENC["float32"]
        raw = struct.pack("<ff", 1.0, 2.0) + b"junk"
        assert enc.decode_pair(raw) == (1.0, 2.0)


class TestCountFilters:
    def test_int32_count_burst_band(self):
        enc = CENC["int32"]
        a = _pack(enc, [10, 7, 100000, -3, 40, 40])
        b = _pack(enc, [13, 7, 100003, 0, 46, 41])
        # +3 kept; unchanged dropped; too-big value dropped; negative (min_val)
        # dropped; +6 above band dropped; +1 kept
        offs, vals = diff_candidates(
            a, b, enc, sign=+1, lo=1.0, hi=5.0, max_coord=1.0e5, min_val=0.0
        )
        assert offs.tolist() == [0, 20]
        assert vals.tolist() == [13.0, 41.0]

    def test_int16_count_burst_band(self):
        enc = CENC["int16"]
        a = _pack(enc, [5, 5])
        b = _pack(enc, [7, 4])
        offs, vals = diff_candidates(a, b, enc, sign=+1, lo=1.0, hi=5.0, min_val=0.0)
        assert offs.tolist() == [0]
        assert vals.tolist() == [7.0]

    def test_refine_mask_min_val(self):
        prev = np.array([-10.0, 3.0])
        cur = np.array([-7.0, 6.0])
        assert refine_mask(prev, cur, +1, lo=1.0, hi=5.0).tolist() == [True, True]
        assert refine_mask(prev, cur, +1, lo=1.0, hi=5.0, min_val=0.0).tolist() == [False, True]

    def test_idle_exact_stability(self):
        prev = np.array([12.0, 12.0])
        cur = np.array([12.0, 13.0])
        assert stable_mask(prev, cur, tol=0.0).tolist() == [True, False]

    def test_count_encoding_decode(self):
        enc = CENC["int32"]
        raw = struct.pack("<i", 4242)
        (v,) = struct.unpack("<" + enc.fmt, raw)
        assert int(v * enc.scale) == 4242
        enc16 = CENC["int16"]
        raw = struct.pack("<h", -7)
        (v,) = struct.unpack("<" + enc16.fmt, raw)
        assert int(v * enc16.scale) == -7


@pytest.mark.game
def test_memscan_live_selftest():
    from live.memscan_selftest import main

    main()


@pytest.mark.game
def test_countscan_live_selftest():
    from live.countscan_selftest import main

    main()
