"""Read the game's own tile/walkability model straight from live memory.

The engine keeps exactly the representation we want (evidence: capstone
disassembly of the 2.0.77 binary, see live/WALKMEM.md):

- ``Surface+0x18`` is an ``InfiniteVector<InfiniteVector<Chunk*>>``: outer
  indexed by chunk x, inner by chunk y. Each level is ``{data*, int32 size,
  int32 offset}`` (16 bytes inline per inner element); index = coord+offset,
  valid while ``0 <= index < size`` (decoded from
  ``GameStateAdapter::getTile(Surface const&, TilePosition)``).
- A ``Chunk`` (0x1638 bytes) STARTS with its ChunkTiles: a 32x32 array of
  3-byte tiles, ``tile = chunk + 96*(x&31) + 3*(y&31)``; the tile prototype
  id is the u16 at tile+0 (byte 2 holds variation/flags).
- ``Tile::collisionMasks`` is a STATIC 512 KiB table (65536 ids x u64
  CollisionMask); the engine's own tile-collision test is
  ``collisionMasks[id] & (mask & 0x00ffffffffffffff)`` (decoded from
  ``Surface::collideWithTileWithTransitions`` / ``checkTileCollisions``).
- ``PrototypeList<CollisionLayerPrototype>::indexToPrototype`` (static) maps
  CollisionMask bit index -> layer prototype, whose name we can read, which
  ties live mask bits to the data-dump layer names in live/walkmodel.py.

Everything here is strictly read-only `/proc/<pid>/mem` access to our own
child process. The one heap pointer needed — the live ``Surface*`` — is
harvested once per session by a one-shot hardware EXECUTE breakpoint on a
Surface collision method (live/hwwatch.py watch_exec: rdi = this).

"Without memcopy" cross-process means: the kernel always copies once from
the game's pages into ours (``/proc/pid/mem`` cannot be mmap'ed); what we
avoid is every copy after that, by pread/preadv-ing into PREALLOCATED
buffers viewed by numpy. True zero-copy would require code inside the game
process (injection/LD_PRELOAD) — excluded as invasive.
"""

from __future__ import annotations

import ctypes
import json
import os
import struct
import sys
import time
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from live.walkmodel import MovementProfile  # noqa: E402

# ELF symbols (file-relative vaddr; PIE base 0, so runtime = load_base + value)
SYM_TILE_MASKS = "_ZN4Tile14collisionMasksE"
SYM_SUM_MASKS = "_ZN4Tile22sumOfAllCollisionMasksE.0"
SYM_TILEPROTO_INDEX = "_ZN13PrototypeListI13TilePrototypeE16indexToPrototypeE"
SYM_LAYERPROTO_INDEX = "_ZN13PrototypeListI23CollisionLayerPrototypeE16indexToPrototypeE"
# Collision methods whose `this` (rdi at entry) is the live Surface*, with the
# register holding the CollisionMask argument (System V AMD64 order).
SURFACE_BREAK_SYMS = (
    ("_ZN7Surface21collideWithTileCommonERK11BoundingBoxS2_13CollisionMask", "rcx"),
    ("_ZN7Surface32collideBBWithTileWithTransitionsERK11BoundingBoxS2_13CollisionMask", "rcx"),
    ("_ZN7Surface30collideWithTileWithTransitionsE11MapPosition13CollisionMask", "rdx"),
    (
        "_ZNK7Surface19checkTileCollisionsERK11BoundingBoxS2_13CollisionMaskRK7ForceID9"
        "BuildModePSt3mapI12TilePositionbSt4lessIS9_ESaISt4pairIKS9_bEEEPK21"
        "TemporaryStateAdapterPK6Entity",
        "rcx",
    ),
)

# Surface layout (from GameStateAdapter::getTile disassembly)
OUTER_DATA_OFF = 0x18
OUTER_SIZE_OFF = 0x20
OUTER_OFFSET_OFF = 0x24
INNER_STRIDE = 16  # inner InfiniteVector element: {data*, int32 size, int32 offset}
CHUNK_SIZE_BYTES = 0x1638  # from operator new in Surface::getChunk
TILE_BYTES = 3
CHUNK_N = 32
CHUNK_TILES_BYTES = CHUNK_N * CHUNK_N * TILE_BYTES  # 3072, at offset 0 of Chunk
# The engine masks the top CollisionMask byte off before testing (flag bits).
MASK_LAYER_BITS = 0x00FF_FFFF_FFFF_FFFF

# Entity side (decoded from Surface::collideWithEntity, see live/WALKMEM.md):
# each Chunk holds a 16x16 grid of entity-list heads at +0xc50, one bucket per
# 2x2-tile cell (x-stride 128 bytes, y-stride 8). Buckets are intrusive
# singly-linked nodes: next* at +8, Entity* at +0x20. The entity's u64
# CollisionMask sits at Entity+0x70 (same bit algebra as the tile table).
ENT_BUCKETS_OFF = 0xC50
ENT_CELLS = 16  # per chunk axis; one cell covers 2x2 tiles
ENT_NODE_NEXT_OFF = 8
ENT_NODE_ENTITY_OFF = 0x20
ENT_MASK_OFF = 0x70


def tile_offset_in_chunk(x: int, y: int) -> int:
    """Byte offset of tile (x, y) inside its chunk's tile array."""
    return 96 * (x & 31) + 3 * (y & 31)


def chunk_coord(t: int) -> int:
    """Tile coordinate -> chunk coordinate (arithmetic shift, as the engine does)."""
    return t >> 5


def entity_cell(x: float, y: float) -> tuple[int, int]:
    """Global 2x2-tile entity-grid cell for a map position.

    The engine converts the fixed-point (<<8) coordinate with sar 9, i.e.
    floor(x * 256) >> 9 (from Surface::collideWithEntity).
    """
    import math

    return (math.floor(x * 256) >> 9, math.floor(y * 256) >> 9)


def decode_tile_ids(buf: bytes | bytearray | memoryview, out: np.ndarray | None = None):
    """3072-byte chunk tile block -> (32, 32) uint16 id array indexed [y][x].

    The chunk stores tiles x-major ([x][y], 3 bytes each); this returns the
    conventional row-major [y][x] view. With `out` given, fills it in place
    (no allocation) and returns it.
    """
    a = np.frombuffer(buf, dtype=np.uint8, count=CHUNK_TILES_BYTES).reshape(
        CHUNK_N, CHUNK_N, TILE_BYTES
    )
    if out is None:
        out = np.empty((CHUNK_N, CHUNK_N), dtype=np.uint16)
    # id = lo | hi<<8, transposed to [y][x]; widen to u16 BEFORE shifting
    out[:] = a[:, :, 1].T
    np.left_shift(out, 8, out=out)
    np.bitwise_or(out, a[:, :, 0].T, out=out)
    return out


class IdNameTable:
    """Accumulates (tile id, tile name) observations into a consistent table.

    The id<->name assignment is per-save (prototype migrations), so it must be
    learned by correlating live ids with oracle names at the same positions.
    """

    def __init__(self) -> None:
        self.votes: dict[int, dict[str, int]] = {}

    def add(self, tile_id: int, name: str) -> None:
        self.votes.setdefault(tile_id, {}).setdefault(name, 0)
        self.votes[tile_id][name] += 1

    def table(self) -> dict[int, str]:
        """Majority name per id."""
        return {i: max(v, key=v.get) for i, v in self.votes.items()}

    def agreement(self) -> tuple[int, int]:
        """(observations agreeing with the majority mapping, total observations)."""
        good = total = 0
        for v in self.votes.values():
            n = sum(v.values())
            good += max(v.values())
            total += n
        return good, total

    def conflicts(self) -> dict[int, dict[str, int]]:
        return {i: v for i, v in self.votes.items() if len(v) > 1}


@dataclass
class _ProcessVmReader:
    """ctypes process_vm_readv: scatter-gather read, one syscall, into our buffer."""

    pid: int
    _libc: ctypes.CDLL = field(default_factory=lambda: ctypes.CDLL("libc.so.6", use_errno=True))

    class IoVec(ctypes.Structure):
        _fields_ = [("iov_base", ctypes.c_void_p), ("iov_len", ctypes.c_size_t)]

    def read_into(self, remote: list[tuple[int, int]], local_buf) -> int:
        """Read [(remote_addr, len), ...] into consecutive bytes of local_buf."""
        n = len(remote)
        liov = (self.IoVec * 1)()
        addr = ctypes.addressof(ctypes.c_char.from_buffer(local_buf))
        liov[0].iov_base = addr
        liov[0].iov_len = sum(ln for _, ln in remote)
        riov = (self.IoVec * n)()
        for i, (ra, ln) in enumerate(remote):
            riov[i].iov_base = ra
            riov[i].iov_len = ln
        got = self._libc.process_vm_readv(self.pid, liov, 1, riov, n, 0)
        if got < 0:
            raise OSError(ctypes.get_errno(), "process_vm_readv")
        return got


class WalkMap:
    """Live view of the game's tile grid + collision-mask table.

    attach() resolves the static tables through the binary's load base (cached
    offsets re-resolve in microseconds per session) and takes the Surface*
    harvested by the hardware breakpoint. Reads are one pread per chunk into
    preallocated buffers.
    """

    def __init__(self, pid: int, mem_fd: int, surface: int, masks: np.ndarray):
        self.pid = pid
        self.mem_fd = mem_fd
        self.surface = surface
        self.masks = masks  # (65536,) uint64, layer bits only
        self._chunks: dict[tuple[int, int], int] = {}  # (cx,cy) -> chunk ptr (0 = absent)
        self._chunk_buf = bytearray(CHUNK_TILES_BYTES)
        self._chunk_view = memoryview(self._chunk_buf)
        self._ids_scratch = np.empty((CHUNK_N, CHUNK_N), dtype=np.uint16)
        self._vm = _ProcessVmReader(pid)

    # -- construction --------------------------------------------------------

    @classmethod
    def attach(
        cls,
        pid: int,
        surface: int,
        exe_path: str | None = None,
        offsets_cache: Path | None = None,
    ) -> WalkMap:
        """Attach to the live tables; `surface` is the harvested Surface*.

        Static offsets (symbol values) are file-relative and stable for one
        binary build; with `offsets_cache` they persist to a small json so
        re-attaching skips the ~2 s symtab parse. Only the Surface* itself is
        per-session (heap, breakpoint-harvested).
        """
        from live.elfsym import SymTab, load_base, min_load_vaddr

        exe = exe_path or str(Path(f"/proc/{pid}/exe").resolve())
        maps_text = Path(f"/proc/{pid}/maps").read_text()
        offs = None
        if offsets_cache is not None and Path(offsets_cache).exists():
            cached = json.loads(Path(offsets_cache).read_text())
            if cached.get("exe") == exe:
                offs = cached
        st = None
        if offs is None:
            st = SymTab.load(exe)
            offs = {"exe": exe, "min_vaddr": min_load_vaddr(exe)}
            for key, name in (
                ("tile_masks", SYM_TILE_MASKS),
                ("layer_index", SYM_LAYERPROTO_INDEX),
                ("tileproto_index", SYM_TILEPROTO_INDEX),
            ):
                sym = st.lookup(name)
                if sym is None and key == "tile_masks":
                    raise RuntimeError(f"{name} not in symtab")
                offs[key] = [sym.value, sym.size] if sym else None
            if offsets_cache is not None:
                Path(offsets_cache).write_text(json.dumps(offs))
        base = load_base(maps_text, exe, offs["min_vaddr"])
        if base is None:
            raise RuntimeError("binary not found in /proc/<pid>/maps")
        mem_fd = os.open(f"/proc/{pid}/mem", os.O_RDONLY)
        try:
            masks_val, masks_size = offs["tile_masks"]
            raw = os.pread(mem_fd, masks_size, base + masks_val)
            masks = np.frombuffer(raw, dtype="<u8").copy()
            masks &= MASK_LAYER_BITS
            wm = cls(pid=pid, mem_fd=mem_fd, surface=surface, masks=masks)
            wm.load_base = base
            wm.offsets = offs
            return wm
        except BaseException:
            os.close(mem_fd)  # the descriptor is the caller's only once this returns
            raise

    def close(self) -> None:
        os.close(self.mem_fd)

    # -- chunk resolution ----------------------------------------------------

    def _read(self, addr: int, size: int) -> bytes:
        return os.pread(self.mem_fd, size, addr)

    def chunk_ptr(self, cx: int, cy: int) -> int:
        """Chunk* for chunk (cx, cy), 0 if ungenerated; cached per session."""
        key = (cx, cy)
        hit = self._chunks.get(key)
        if hit is not None:
            return hit
        data, size, off = struct.unpack("<qii", self._read(self.surface + OUTER_DATA_OFF, 16))
        ptr = 0
        ix = cx + off
        if data and 0 <= ix < size:
            idata, isize, ioff = struct.unpack("<qii", self._read(data + INNER_STRIDE * ix, 16))
            iy = cy + ioff
            if idata and 0 <= iy < isize:
                (ptr,) = struct.unpack("<q", self._read(idata + 8 * iy, 8))
        self._chunks[key] = ptr
        return ptr

    def invalidate(self) -> None:
        """Drop cached chunk pointers (e.g. after long play: new chunks)."""
        self._chunks.clear()

    # -- queries ---------------------------------------------------------------

    def tile_id(self, x: int, y: int) -> int | None:
        """Tile prototype id at tile (x, y); None if the chunk is not generated."""
        chunk = self.chunk_ptr(chunk_coord(x), chunk_coord(y))
        if not chunk:
            return None
        raw = self._read(chunk + tile_offset_in_chunk(x, y), 2)
        return raw[0] | (raw[1] << 8)

    def tile_mask(self, x: int, y: int) -> int | None:
        tid = self.tile_id(x, y)
        return None if tid is None else int(self.masks[tid])

    def window(self, x0: int, y0: int, w: int, h: int, out: np.ndarray | None = None) -> np.ndarray:
        """(h, w) uint16 tile-id array for tiles [x0, x0+w) x [y0, y0+h).

        One pread (into a reused buffer) per intersecting chunk; ungenerated
        chunks fill with 0xffff. `out` may be a preallocated (h, w) uint16
        array to avoid any allocation in steady state.
        """
        if out is None:
            out = np.empty((h, w), dtype=np.uint16)
        for ccx in range(chunk_coord(x0), chunk_coord(x0 + w - 1) + 1):
            for ccy in range(chunk_coord(y0), chunk_coord(y0 + h - 1) + 1):
                tx0, ty0 = ccx * 32, ccy * 32
                sx0, sx1 = max(x0, tx0), min(x0 + w, tx0 + 32)
                sy0, sy1 = max(y0, ty0), min(y0 + h, ty0 + 32)
                dst = out[sy0 - y0 : sy1 - y0, sx0 - x0 : sx1 - x0]
                chunk = self.chunk_ptr(ccx, ccy)
                if not chunk:
                    dst[:] = 0xFFFF
                    continue
                n = os.preadv(self.mem_fd, [self._chunk_view], chunk)
                if n != CHUNK_TILES_BYTES:
                    dst[:] = 0xFFFF
                    continue
                ids = decode_tile_ids(self._chunk_view, out=self._ids_scratch)
                dst[:] = ids[sy0 - ty0 : sy1 - ty0, sx0 - tx0 : sx1 - tx0]
        return out

    def blocked_window(
        self,
        mask: int,
        x0: int,
        y0: int,
        w: int,
        h: int,
        ids_out: np.ndarray | None = None,
    ) -> np.ndarray:
        """(h, w) bool array: does each tile's collision mask intersect `mask`?

        `mask` is a raw CollisionMask layer-bit word — e.g. the character's
        mask harvested from the collision breakpoint, or one built from named
        layers via profile_mask(). Ungenerated chunks read as blocked.
        """
        ids = self.window(x0, y0, w, h, out=ids_out)
        return (self.masks[ids] & np.uint64(mask & MASK_LAYER_BITS)) != 0

    # -- entities (chunk bucket grid; see ENT_* constants) ---------------------

    def entity_lists(self, cx: int, cy: int, max_nodes: int = 4096) -> dict | None:
        """{(global cellx, celly): [Entity*, ...]} for chunk (cx, cy).

        Walks the chunk's 16x16 entity-bucket grid (one pread for the 256
        heads, then one pread per list node). None if the chunk is not
        generated. An entity whose box spans several cells appears in each,
        exactly as the engine's own collision query sees it. The walk is
        unsynchronized with the sim thread: a list can mutate mid-read, so
        results are a snapshot, bounded by `max_nodes` hops per bucket.
        """
        chunk = self.chunk_ptr(cx, cy)
        if not chunk:
            return None
        heads = struct.unpack("<256Q", self._read(chunk + ENT_BUCKETS_OFF, 256 * 8))
        out: dict[tuple[int, int], list[int]] = {}
        for i, head in enumerate(heads):
            if not head:
                continue
            ents: list[int] = []
            node, hops = head, 0
            while node and hops < max_nodes:
                try:
                    raw = self._read(node, ENT_NODE_ENTITY_OFF + 8)
                except OSError:
                    break  # racing the sim thread: stale pointer
                (nxt,) = struct.unpack_from("<q", raw, ENT_NODE_NEXT_OFF)
                (ent,) = struct.unpack_from("<q", raw, ENT_NODE_ENTITY_OFF)
                if ent:
                    ents.append(ent)
                node, hops = nxt, hops + 1
            if ents:
                # bucket index i = (cellx & 15) * 16 + (celly & 15)
                out[(cx * ENT_CELLS + i // ENT_CELLS, cy * ENT_CELLS + i % ENT_CELLS)] = ents
        return out

    def entity_mask(self, entity_ptr: int) -> int:
        """The entity's CollisionMask layer bits (u64 at Entity+0x70)."""
        (m,) = struct.unpack("<Q", self._read(entity_ptr + ENT_MASK_OFF, 8))
        return m & MASK_LAYER_BITS

    # -- tying mask bits to walkmodel layer names ------------------------------

    def layer_names(self, max_layers: int = 56) -> dict[int, str]:
        """array index -> collision layer name, read from the live PrototypeList.

        ``PrototypeList<CollisionLayerPrototype>::indexToPrototype`` is a
        static pointer to an array of prototype pointers in ID order. The
        prototype's std::string name is found by probing the object for a
        plausible string field (layout, not symbols). How array indices map
        to CollisionMask BIT indices (shift 0 or 1) is established
        empirically by bit_names(): decoded tile masks must reproduce the
        data-dump layer sets.
        """
        entry = self.offsets.get("layer_index")
        if entry is None:
            return {}
        (arr,) = struct.unpack("<q", self._read(self.load_base + entry[0], 8))
        if not arr:
            return {}
        out: dict[int, str] = {}
        ptrs = struct.unpack(f"<{max_layers}q", self._read(arr, 8 * max_layers))
        for idx, p in enumerate(ptrs):
            if not p:
                continue
            name = self._proto_name(p)
            if name:
                out[idx] = name
        return out

    def bit_names(self, tile_truth: dict[str, tuple[int, set[str]]]) -> tuple[dict[int, str], int]:
        """(mask bit -> layer name, chosen shift), validated against known tiles.

        `tile_truth` maps tile name -> (live tile id, layer set from the data
        dump). Tries shift 0 and 1 between PrototypeList array index and mask
        bit index and returns whichever reproduces more tiles' layer sets.
        """
        idx_names = self.layer_names()
        best: tuple[int, dict[int, str], int] = (-1, {}, 0)
        for shift in (0, 1):
            bits = {i - shift: n for i, n in idx_names.items() if i - shift >= 0}
            score = 0
            for _name, (tid, layers) in tile_truth.items():
                mask = int(self.masks[tid])
                decoded = {bits[b] for b in range(56) if (mask >> b) & 1 and b in bits}
                if decoded == layers:
                    score += 1
            if score > best[0]:
                best = (score, bits, shift)
        return best[1], best[2]

    def _proto_name(self, proto_ptr: int, probe_range: range = range(0x8, 0x80, 8)):
        """Best-effort std::string field read from a prototype object."""
        try:
            raw = self._read(proto_ptr, probe_range.stop + 32)
        except OSError:
            return None
        for off in probe_range:
            sptr, slen = struct.unpack_from("<qq", raw, off)
            if not (0 < slen <= 64):
                continue
            try:
                s = (
                    raw[off + 16 : off + 16 + slen]
                    if sptr == proto_ptr + off + 16  # SSO: buffer is inline
                    else self._read(sptr, slen)
                )
            except OSError:
                continue
            # prototype names are lowercase + digits + dash/underscore and
            # always contain a letter ("tree-04", "crash-site-...-1"; a
            # digit-less filter silently dropped those — live/STATE.md M0)
            if (
                len(s) == slen
                and all(97 <= c <= 122 or 48 <= c <= 57 or c in (45, 95) for c in s)
                and any(97 <= c <= 122 for c in s)
            ):
                return s.decode()
        return None

    def profile_mask(self, bit_names: dict[int, str], profile: MovementProfile) -> int:
        """CollisionMask word for a MovementProfile given the bit->name map."""
        mask = 0
        for bit, name in bit_names.items():
            if name in profile.layers:
                mask |= 1 << bit
        return mask


WIGGLE_S = 0.35  # seconds per direction while harvesting the Surface*


def balanced_wiggle(xi, done, half: float = WIGGLE_S, clock=None, sleep=None) -> dict[str, float]:
    """Step east and west in turn until `done` is set, then even them out.

    The harvest ends whenever the breakpoint hits, usually in the middle of
    a step. Stopping there left the character up to a whole step east: at
    game.speed=10 one 0.35 s step is ~13 tiles, and three resumes of the same
    checkpoint woke 11-15 tiles east of the saved pose (run-20261214-025002:
    x 39.49 for a saved 24.80), out of reach of the ore the next step mined.
    So the time each key was held is summed, and the side that is behind is
    held for the difference before letting go. Wall time, so this only
    brings the character back to within a few frames' walk; the engine
    re-walks to the mission's pose on a resume (engine.Engine.run).
    Returns the seconds each key was held.
    """
    clock = clock or time.monotonic
    sleep = sleep or time.sleep
    held: set[str] = set()
    spent = {"d": 0.0, "a": 0.0}
    key = "d"
    try:
        while not done.is_set():
            held, _ = xi.set_keys({key}, held)
            t0 = clock()
            done.wait(half)
            spent[key] += clock() - t0
            key = "a" if key == "d" else "d"
        owe = spent["d"] - spent["a"]
        if owe:
            key = "a" if owe > 0 else "d"
            held, _ = xi.set_keys({key}, held)
            t0 = clock()
            sleep(abs(owe))
            spent[key] += clock() - t0
    finally:
        xi.set_keys(set(), held)
    return spent


def harvest_surface_ptr(
    pid: int, exe_path: str | None = None, timeout_s: float = 8.0, log=print, max_hits: int = 3
) -> tuple[int, dict]:
    """One-shot hardware EXECUTE breakpoint on a Surface collision method.

    Returns (surface_ptr, info). The caller must be making the game call the
    method (hold a movement key against/near anything — tile collision runs
    every tick the character moves).
    """
    from live.elfsym import SymTab, load_base, min_load_vaddr
    from live.hwwatch import watch_exec

    exe = exe_path or str(Path(f"/proc/{pid}/exe").resolve())
    st = SymTab.load(exe)
    maps_text = Path(f"/proc/{pid}/maps").read_text()
    base = load_base(maps_text, exe, min_load_vaddr(exe))
    for sym_name, mask_reg in SURFACE_BREAK_SYMS:
        sym = st.lookup(sym_name)
        if sym is None:
            continue
        hits = watch_exec(pid, base + sym.value, max_hits=max_hits, timeout_s=timeout_s, log=log)
        if hits:
            ptrs = [h.regs["rdi"] for h in hits]
            info = {
                "symbol": sym_name,
                "hits": len(hits),
                "stop_us": [h.stop_ns / 1000.0 for h in hits],
                "rdi": ptrs,
                "masks": [h.regs[mask_reg] for h in hits],
                "tids": [h.tid for h in hits],
            }
            return ptrs[0], info
    raise RuntimeError("no breakpoint hit: was the character walking?")


def attach_session(session, xi, pose=None, offsets_cache=None, log=print) -> WalkMap:
    """One call: walk briefly, harvest the Surface*, attach, sanity-check.

    Holds a movement key during the harvest so the collision method runs.
    `pose` (a PoseSensor), when given, verifies the chunk under the character
    resolves to a plausible tile id. The harvest details (symbol, stop times,
    observed CollisionMask values) land in ``wm.harvest_info``.
    """
    import math
    import threading

    # The collision method only runs while the character moves, so something
    # has to walk during the harvest - but holding one key for the whole of it
    # (symbol table load plus the breakpoint wait) marched the character 75
    # tiles east of spawn on a live run. Stepping east and west in turn keeps
    # the method firing and the character where it started.
    done = threading.Event()

    walker = threading.Thread(target=balanced_wiggle, args=(xi, done), daemon=True)
    walker.start()
    try:
        # One hit is enough for the pointer; asking for more only waits out
        # the timeout, because the breakpoint is one-shot per thread.
        surface, info = harvest_surface_ptr(session.pid, log=log, max_hits=1)
    finally:
        done.set()
        walker.join(timeout=5.0)
    wm = WalkMap.attach(session.pid, surface, offsets_cache=offsets_cache)
    wm.harvest_info = info
    if pose is not None:
        x, y = pose.read()
        tid = wm.tile_id(math.floor(x), math.floor(y))
        if tid is None or tid > 4096:
            raise RuntimeError(f"implausible tile id {tid} under the character")
    return wm
