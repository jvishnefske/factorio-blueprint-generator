"""Unit tests for live/walkmem.py pure parts: decoding, id tables, windows.

The live parts (breakpoint harvest, real Surface walk) run in the optional
``-m game`` test, which executes the full probe against a real game.
"""

import json
import os
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from live import walkmem  # noqa: E402
from live.walkmem import (  # noqa: E402
    CHUNK_TILES_BYTES,
    ENT_BUCKETS_OFF,
    ENT_MASK_OFF,
    ENT_NODE_ENTITY_OFF,
    ENT_NODE_NEXT_OFF,
    MASK_LAYER_BITS,
    IdNameTable,
    WalkMap,
    chunk_coord,
    decode_tile_ids,
    entity_cell,
    tile_offset_in_chunk,
)
from live.walkmodel import WalkModel  # noqa: E402

# -- address math (must match the disassembled engine code) ------------------


def test_chunk_coord_matches_arithmetic_shift():
    assert chunk_coord(0) == 0
    assert chunk_coord(31) == 0
    assert chunk_coord(32) == 1
    assert chunk_coord(-1) == -1  # sar: -1 >> 5 == -1, engine behavior
    assert chunk_coord(-32) == -1
    assert chunk_coord(-33) == -2


def test_tile_offset_in_chunk():
    # tile = chunk + 96*(x&31) + 3*(y&31), from GameStateAdapter::getTile
    assert tile_offset_in_chunk(0, 0) == 0
    assert tile_offset_in_chunk(1, 0) == 96
    assert tile_offset_in_chunk(0, 1) == 3
    assert tile_offset_in_chunk(31, 31) == 96 * 31 + 3 * 31
    assert tile_offset_in_chunk(-1, -1) == 96 * 31 + 3 * 31  # &31 on negatives
    assert tile_offset_in_chunk(33, 65) == 96 * 1 + 3 * 1


def _chunk_block(id_fn) -> bytearray:
    """Synthetic 3072-byte chunk tile array: id_fn(x, y) -> u16 id."""
    buf = bytearray(CHUNK_TILES_BYTES)
    for x in range(32):
        for y in range(32):
            tid = id_fn(x, y)
            off = tile_offset_in_chunk(x, y)
            buf[off] = tid & 0xFF
            buf[off + 1] = tid >> 8
            buf[off + 2] = 0xAB  # variation byte: must be ignored
    return buf


def test_decode_tile_ids_orientation_and_reuse():
    buf = _chunk_block(lambda x, y: 1000 * y + x)
    ids = decode_tile_ids(buf)
    assert ids.shape == (32, 32) and ids.dtype == np.uint16
    assert ids[0, 0] == 0
    assert ids[0, 31] == 31  # [y][x]: x varies along columns
    assert ids[31, 0] == 31000
    assert ids[5, 7] == 5007
    out = np.zeros((32, 32), dtype=np.uint16)
    got = decode_tile_ids(buf, out=out)
    assert got is out  # in-place fill, no allocation
    assert np.array_equal(out, ids)


# -- id <-> name correlation table -------------------------------------------


def test_id_name_table_majority_and_conflicts():
    t = IdNameTable()
    for _ in range(9):
        t.add(7, "water")
    t.add(7, "grass-1")  # one bad observation (e.g. race with tile change)
    t.add(3, "dirt-2")
    assert t.table() == {7: "water", 3: "dirt-2"}
    good, total = t.agreement()
    assert (good, total) == (10, 11)
    assert set(t.conflicts()) == {7}


# -- WalkMap reads against a fake memory (a plain file via its fd) -----------


@pytest.fixture
def fake_map(tmp_path):
    """WalkMap whose 'process memory' is a temp file: chunk (0,0) at offset
    0x1000 with id pattern, chunk (1,0) at 0x4000 constant id 9."""
    mem = tmp_path / "mem"
    data = bytearray(0x8000)
    data[0x1000 : 0x1000 + CHUNK_TILES_BYTES] = _chunk_block(lambda x, y: 100 + x + 32 * y)
    data[0x4000 : 0x4000 + CHUNK_TILES_BYTES] = _chunk_block(lambda x, y: 9)
    mem.write_bytes(data)
    fd = os.open(mem, os.O_RDONLY)
    masks = np.zeros(65536, dtype=np.uint64)
    masks[9] = 0b101  # pretend id 9 collides on layers {bit0, bit2}
    wm = WalkMap(pid=0, mem_fd=fd, surface=0, masks=masks)
    wm._chunks = {(0, 0): 0x1000, (1, 0): 0x4000, (0, 1): 0, (1, 1): 0, (-1, 0): 0}
    yield wm
    os.close(fd)


def test_tile_id_and_mask(fake_map):
    assert fake_map.tile_id(0, 0) == 100
    assert fake_map.tile_id(31, 31) == 100 + 31 + 32 * 31
    assert fake_map.tile_id(33, 2) == 9  # chunk (1, 0)
    assert fake_map.tile_id(-1, 0) is None  # ungenerated chunk
    assert fake_map.tile_mask(33, 2) == 0b101
    assert fake_map.tile_mask(-1, 0) is None


def test_window_stitches_chunks_and_fills_ungenerated(fake_map):
    out = np.empty((4, 36), dtype=np.uint16)
    got = fake_map.window(28, 30, 36, 4, out=out)
    assert got is out  # preallocated buffer honored
    # rows 30-31 exist: chunk (0,0) ids then chunk (1,0) 9s
    assert out[0, 0] == 100 + 28 + 32 * 30
    assert out[1, 3] == 100 + 31 + 32 * 31
    assert np.all(out[0:2, 4:] == 9)
    # rows 32-33 are chunks (0,1)/(1,1): ungenerated -> 0xffff
    assert np.all(out[2:, :] == 0xFFFF)


def test_window_repeated_calls_reuse_buffers(fake_map):
    out = np.empty((32, 32), dtype=np.uint16)
    a = fake_map.window(0, 0, 32, 32, out=out).copy()
    b = fake_map.window(0, 0, 32, 32, out=out)
    assert np.array_equal(a, b)
    assert b is out


def test_blocked_window_mask_intersection(fake_map):
    blocked = fake_map.blocked_window(0b100, 30, 0, 8, 2)
    # chunk(0,0) ids 100.. have mask 0 -> free; chunk(1,0) id 9 mask 0b101 -> blocked
    assert not blocked[:, :2].any()
    assert blocked[:, 2:].all()
    # a mask with no shared layer does not block
    assert not fake_map.blocked_window(0b010, 30, 0, 8, 2)[:, 2:].any()
    # the flag byte (top 8 bits) never participates
    assert not fake_map.blocked_window(~MASK_LAYER_BITS & (1 << 60), 30, 0, 8, 2).any()


def test_profile_mask_from_layer_bits(fake_map):
    model = WalkModel.load(build="2.0.77")
    profile = model.default_profile()
    bits = {0: "ground_tile", 3: "player", 5: "train", 7: "is_object", 9: "water_tile"}
    assert fake_map.profile_mask(bits, profile) == (1 << 3) | (1 << 5) | (1 << 7)
    hover = profile.without_layers("player")
    assert fake_map.profile_mask(bits, hover) == (1 << 5) | (1 << 7)


# -- entity bucket grid (fake memory) -----------------------------------------


def test_entity_cell_matches_engine_fixed_point_shift():
    # engine: cell = floor(pos * 256) >> 9 (2x2-tile cells)
    assert entity_cell(0.0, 0.0) == (0, 0)
    assert entity_cell(1.99, 3.99) == (0, 1)
    assert entity_cell(2.0, 4.0) == (1, 2)
    assert entity_cell(-0.01, -2.01) == (-1, -2)
    assert entity_cell(31.9, 32.0) == (15, 16)  # chunk boundary


def test_entity_lists_walks_buckets(tmp_path):
    """Bucket grid at chunk+0xc50: nodes with next at +8, Entity* at +0x20."""
    mem = tmp_path / "mem"
    data = bytearray(0x10000)
    chunk = 0x1000

    def put_u64(addr, val):
        data[addr : addr + 8] = val.to_bytes(8, "little")

    # bucket for cell (3, 5): two chained nodes -> entities 0x9000, 0x9100
    node_a, node_b = 0x8000, 0x8040
    put_u64(chunk + ENT_BUCKETS_OFF + 3 * 128 + 5 * 8, node_a)
    put_u64(node_a + ENT_NODE_NEXT_OFF, node_b)
    put_u64(node_a + ENT_NODE_ENTITY_OFF, 0x9000)
    put_u64(node_b + ENT_NODE_ENTITY_OFF, 0x9100)
    # bucket for cell (15, 0): one node -> entity 0x9200
    node_c = 0x8080
    put_u64(chunk + ENT_BUCKETS_OFF + 15 * 128, node_c)
    put_u64(node_c + ENT_NODE_ENTITY_OFF, 0x9200)
    put_u64(0x9000 + ENT_MASK_OFF, (0xFF << 56) | 0b1010)  # flag byte stripped

    mem.write_bytes(data)
    fd = os.open(mem, os.O_RDONLY)
    wm = WalkMap(pid=0, mem_fd=fd, surface=0, masks=np.zeros(65536, dtype=np.uint64))
    wm._chunks = {(2, -1): chunk, (0, 0): 0}
    try:
        lists = wm.entity_lists(2, -1)
        assert lists == {
            (2 * 16 + 3, -1 * 16 + 5): [0x9000, 0x9100],
            (2 * 16 + 15, -16): [0x9200],
        }
        assert wm.entity_lists(0, 0) is None  # ungenerated chunk
        assert wm.entity_mask(0x9000) == 0b1010
    finally:
        os.close(fd)


# -- offsets cache: symbol-relative persistence, ms re-attach ------------------


def test_attach_from_offsets_cache_is_fast_and_symbol_relative(tmp_path):
    """attach() on OUR OWN process with a pre-seeded cache: no symtab parse,
    masks pread straight out of a live numpy array, flag byte stripped."""
    import time

    from live.elfsym import load_base, min_load_vaddr

    exe = str(Path(f"/proc/{os.getpid()}/exe").resolve())
    masks_arr = np.arange(65536, dtype=np.uint64)
    masks_arr[5] = (0xAB << 56) | 0b11
    mv = min_load_vaddr(exe)
    base = load_base(Path("/proc/self/maps").read_text(), exe, mv)
    assert base is not None
    cache = tmp_path / "walkmem-offsets.json"
    cache.write_text(
        json.dumps(
            {
                "exe": exe,
                "min_vaddr": mv,
                # symbol-relative: file-vaddr = runtime - load base, never absolute
                "tile_masks": [masks_arr.ctypes.data - base, 65536 * 8],
                "layer_index": None,
                "tileproto_index": None,
            }
        )
    )
    t0 = time.perf_counter()
    wm = WalkMap.attach(os.getpid(), surface=0, offsets_cache=cache)
    attach_ms = (time.perf_counter() - t0) * 1000
    try:
        assert wm.load_base == base
        assert wm.masks[7] == 7
        assert wm.masks[5] == 0b11  # MASK_LAYER_BITS applied
        assert wm.offsets["exe"] == exe
    finally:
        wm.close()
    assert attach_ms < 500, f"cached attach took {attach_ms:.1f} ms, expected ms-scale"


def test_attach_ignores_cache_for_different_exe(tmp_path):
    """A cache written for another binary must not be trusted."""
    cache = tmp_path / "walkmem-offsets.json"
    cache.write_text(json.dumps({"exe": "/somewhere/else", "tile_masks": [0, 8]}))
    with pytest.raises(RuntimeError, match="not in symtab"):
        # falls through to a symtab parse of OUR exe, which has no Tile symbols
        WalkMap.attach(os.getpid(), surface=0, offsets_cache=cache)


# -- optional live test: the full probe against a real game ------------------


@pytest.mark.game
def test_walkmem_probe_live(tmp_path):
    res = subprocess.run(
        [sys.executable, str(ROOT / "live" / "walkmem_probe.py"), str(tmp_path)],
        timeout=900,
        capture_output=True,
        text=True,
    )
    assert res.returncode == 0, res.stdout[-3000:] + res.stderr[-3000:]
    results = json.loads((tmp_path / "probe-results.json").read_text())
    assert results["id_name"]["agreement_pct"] >= 99.9
    assert results["id_name"]["observations"] >= 200
    assert results["water_tiles_in_region"] > 0
    best = max(v["agreement_pct"] for v in results["blocked_agreement"].values())
    assert best >= 99.9


class _KeyLog:
    """An XInput stand-in that logs which keys are down from when (fake clock)."""

    def __init__(self, clock):
        self.clock = clock
        self.log = []

    def set_keys(self, want, held):
        self.log.append((self.clock.now, frozenset(want)))
        return set(want), None


class _Clock:
    def __init__(self):
        self.now = 0.0

    def __call__(self):
        return self.now

    def sleep(self, t):
        self.now += t


class _StopAfter:
    """threading.Event-alike that is set once the fake clock reaches `at`."""

    def __init__(self, clock, at):
        self.clock, self.at = clock, at

    def is_set(self):
        return self.clock.now >= self.at

    def wait(self, t):
        self.clock.now = min(self.clock.now + t, max(self.at, self.clock.now))
        return self.is_set()


def _held_seconds(log, end):
    out = {"d": 0.0, "a": 0.0}
    for (t0, keys), (t1, _) in zip(log, [*log[1:], (end, frozenset())], strict=True):
        for k in keys:
            out[k] += t1 - t0
    return out


def test_the_harvest_wiggle_ends_where_it_started():
    """Three resumes of one M3 checkpoint woke 11-15 tiles east of the saved
    pose: the wiggle stopped half way through an east step, which at
    game.speed=10 is ~13 tiles. The east and west holds now even out."""
    clock = _Clock()
    xi = _KeyLog(clock)
    spent = walkmem.balanced_wiggle(
        xi, _StopAfter(clock, 2.5 * 0.35), half=0.35, clock=clock, sleep=clock.sleep
    )
    assert spent["d"] == pytest.approx(spent["a"])
    held = _held_seconds(xi.log, clock.now)
    assert held["d"] == pytest.approx(held["a"])
    assert held["d"] == pytest.approx(0.35 + 0.175)
    assert xi.log[-1][1] == frozenset()  # nothing left held


def test_a_wiggle_stopped_on_a_west_step_finishes_it():
    clock = _Clock()
    xi = _KeyLog(clock)
    spent = walkmem.balanced_wiggle(
        xi, _StopAfter(clock, 1.2 * 0.35), half=0.35, clock=clock, sleep=clock.sleep
    )
    assert spent["d"] == pytest.approx(spent["a"]) == pytest.approx(0.35)
    keys = [k for _, k in xi.log]
    assert keys == [frozenset("d"), frozenset("a"), frozenset("a"), frozenset()]


def test_a_wiggle_stopped_between_steps_adds_nothing():
    clock = _Clock()
    xi = _KeyLog(clock)
    spent = walkmem.balanced_wiggle(
        xi, _StopAfter(clock, 2 * 0.35), half=0.35, clock=clock, sleep=clock.sleep
    )
    assert spent == {"d": pytest.approx(0.35), "a": pytest.approx(0.35)}
    assert [keys for _, keys in xi.log] == [frozenset("d"), frozenset("a"), frozenset()]
