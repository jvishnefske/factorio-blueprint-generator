"""World-state snapshots of a headless Factorio *server* process (the LAN bot's eyes).

`live.state.State` reads a GUI client; its two heap anchors come from hardware
breakpoints fired by key presses (CharacterController* from getMainInventory,
Surface* from a collision method). A headless server has no GUI, no controller
and no keyboard, so :class:`ServerState` finds the same two things from memory
alone and then reuses ``State``'s decoders unchanged (same binary, same
layouts: live/STATE.md, live/WALKMEM.md):

- ``Character*``: the vtable scan of live/servermem.py (``_ZTV9Character + 16``),
  re-validated on every read (a freed Character loses its first qword to the
  allocator) and re-scanned when it vanishes.
- ``Surface*``: **``Character+0x78``**. Found by scanning the Character's first
  0x800 bytes for pointers whose pointee carries a ``_ZTV7Surface`` vptr and
  whose ``+0x18`` decodes as the chunk grid with the character's own chunk
  non-null; exactly one cell qualifies, and that is the entity's ``surface``
  field. No breakpoint, no input, no ptrace. (:func:`locate_surface` still does
  the scan, not a hardcoded offset, when the cell has moved.)
- the main inventory, entity buckets, names, directions, recipes, fuel and
  contents are ``State``'s own code.

The tick is :attr:`NetClient.last_server_tick` (the newest tick closure the
client processed), supplied as ``tick=ClientTick(client)``; the tick is not
located in server memory (see live/NETSTATE.md).

Reads are ``/proc/<pid>/mem`` O_RDONLY; the server must be a child of the
reading process (Yama ptrace_scope=1), as with live/servermem.py.
"""

from __future__ import annotations

import json
import math
import struct
import time
from pathlib import Path

from live.elfsym import load_base
from live.servermem import ServerMemory, _proto_name
from live.state import (
    CHARACTER_CURSOR_STACK_OFF,
    CHARACTER_MAIN_INV_OFF,
    INV_SLOTS_OFF,
    MAX_SLOTS,
    SLOT_BYTES,
    Snapshot,
    State,
    VTableIndex,
    _plausible_ptr,
    aggregate_inventory,
    decode_slots,
    decode_stacks,
    load_offsets,
    resolve_offsets,
)
from live.walkmem import INNER_STRIDE, OUTER_DATA_OFF

SURFACE_CLASS = "Surface"
CHARACTER_CLASS = "Character"
CHARACTER_SURFACE_OFF = 0x78  # Entity+0x78 = Surface* (measured, live/NETSTATE.md)
CHARACTER_SCAN_BYTES = 0x800  # window searched for the Surface* when the cell moved
GRID_MAX = 1 << 20  # sanity bound on the chunk grid's per-axis size
# The same torn-read family LiveBackend._snapshot retries, plus the RuntimeErrors
# State raises for an implausible slot count (a Character freed mid-read).
TORN = (OverflowError, struct.error, ValueError, OSError, RuntimeError)


def chunk_of(x: float, y: float) -> tuple[int, int]:
    """Chunk coordinate of a map position (tile >> 5, as the engine does)."""
    return math.floor(x) >> 5, math.floor(y) >> 5


def chunk_from_grid(read, surface: int, cx: int, cy: int) -> int:
    """``Chunk*`` for chunk (cx, cy) of `surface` (0 = ungenerated or not a surface).

    `read(addr, size) -> bytes` is any memory reader. Mirrors WalkMap.chunk_ptr
    (the InfiniteVector<InfiniteVector<Chunk*>> at Surface+0x18) with sanity
    bounds, so a wrong candidate pointer yields 0 instead of garbage.
    """
    data, size, off = struct.unpack("<qii", read(surface + OUTER_DATA_OFF, 16))
    ix = cx + off
    if not (_plausible_ptr(data) and 0 <= ix < size <= GRID_MAX):
        return 0
    idata, isize, ioff = struct.unpack("<qii", read(data + INNER_STRIDE * ix, 16))
    iy = cy + ioff
    if not (_plausible_ptr(idata) and 0 <= iy < isize <= GRID_MAX):
        return 0
    (ptr,) = struct.unpack("<q", read(idata + 8 * iy, 8))
    return ptr if _plausible_ptr(ptr) else 0


def locate_surface(read, character: int, class_at, cx: int, cy: int) -> int | None:
    """The ``Surface*`` held inside a Character entity, or None.

    Tries the measured cell first, then every pointer in the first
    CHARACTER_SCAN_BYTES. A candidate must (a) point at an object whose vtable
    is ``Surface`` and (b) resolve the character's own chunk (cx, cy) through
    the chunk grid. `class_at(ptr) -> str | None` names an object by vtable.
    """
    try:
        blob = read(character, CHARACTER_SCAN_BYTES)
    except OSError:
        return None
    order = [
        CHARACTER_SURFACE_OFF,
        *(o for o in range(0, CHARACTER_SCAN_BYTES, 8) if o != CHARACTER_SURFACE_OFF),
    ]
    for off in order:
        if off + 8 > len(blob):  # a short read (the entity ends at a region boundary)
            continue
        (cand,) = struct.unpack_from("<Q", blob, off)
        if not _plausible_ptr(cand):
            continue
        try:
            if class_at(cand) != SURFACE_CLASS:
                continue
            if chunk_from_grid(read, cand, cx, cy):
                return cand
        except (OSError, struct.error, OverflowError):
            continue
    return None


class ClientTick:
    """``tick.read()`` over a NetClient: the newest server tick it has processed."""

    def __init__(self, client):
        self.client = client

    def read(self) -> int | None:
        return self.client.last_server_tick


class _CallableTick:
    def __init__(self, fn):
        self.fn = fn

    def read(self):
        return self.fn()


class SurfaceMap:
    """The two things ``State`` needs from its ``wm``: chunk pointers and a name probe.

    Unlike live.walkmem.WalkMap this never caches an *absent* chunk (a server
    keeps generating chunks as the character walks) and drops its cache when
    the Surface* changes. ``WalkMap.attach(pid, surface)`` works on the same
    pointer when tile queries are wanted.
    """

    def __init__(self, mem: ServerMemory):
        self.mem = mem
        self.surface = 0
        self._chunks: dict[tuple[int, int], int] = {}

    def set_surface(self, surface: int) -> None:
        if surface != self.surface:
            self.surface = surface
            self._chunks.clear()

    def chunk_ptr(self, cx: int, cy: int) -> int:
        hit = self._chunks.get((cx, cy))
        if hit:
            return hit
        ptr = chunk_from_grid(self.mem.read, self.surface, cx, cy) if self.surface else 0
        if ptr:
            self._chunks[(cx, cy)] = ptr
        return ptr

    def _proto_name(self, proto_ptr: int) -> str | None:
        return _proto_name(self.mem, proto_ptr)


class _Pose:
    """``state.pose.read()``: the Character's position, as the GUI PoseSensor gives it."""

    def __init__(self, state: ServerState):
        self.state = state

    def read(self) -> tuple[float, float]:
        pos = self.state.character_position()
        if pos is None:
            raise RuntimeError("no character on the server")
        return pos


class ServerState(State):
    """`State` for a headless server process: same API, no GUI, no input.

    Build with :meth:`attach`. ``snapshot()`` returns None when the player's
    Character does not exist (not joined yet, died, left); everything else is
    ``State``'s own API with the Character found from memory instead of a
    CharacterController.
    """

    def __init__(
        self,
        pid: int,
        mem: ServerMemory,
        base: int,
        offsets: dict,
        vtables: VTableIndex,
        tick=None,
        sleep=time.sleep,
        hint: tuple[float, float] | None = None,
    ):
        self.mem = mem
        self.surface_map = SurfaceMap(mem)
        super().__init__(
            pid=pid,
            mem_fd=mem.fd,
            base=base,
            offsets=offsets,
            vtables=vtables,
            controller=0,  # there is no CharacterController on a server
            wm=self.surface_map,
            pose=_Pose(self),
            tick=tick,
        )
        self.sleep = sleep
        self._char = 0
        #: Where this player's Character is expected (its spawn). With several players on
        #: the server (live/race.py) the heap scan holds several Characters; the one nearest
        #: the last known position is ours, and `hint` is the position before the first read.
        self._last_pos: tuple[float, float] | None = hint

    # -- construction ------------------------------------------------------------

    @classmethod
    def attach(
        cls,
        pid: int,
        tick=None,
        offsets_cache: Path | None = None,
        log=print,
        sleep=time.sleep,
        hint: tuple[float, float] | None = None,
    ) -> ServerState:
        """Attach to a running server (our child). `tick` is a sensor with
        ``read()`` (see :class:`ClientTick`) or a plain callable."""
        exe = str(Path(f"/proc/{pid}/exe").resolve())
        offs = load_offsets(exe, offsets_cache)
        if offs is None:
            log(f"[netstate] parsing symtab of {exe}")
            offs = resolve_offsets(exe)
            if offsets_cache is not None:
                Path(offsets_cache).write_text(json.dumps(offs))
        base = load_base(Path(f"/proc/{pid}/maps").read_text(), exe, offs["min_vaddr"])
        if base is None:
            raise RuntimeError("game binary not found in /proc/<pid>/maps")
        mem = ServerMemory(pid)
        if tick is not None and not hasattr(tick, "read"):
            tick = _CallableTick(tick)
        st = cls(pid, mem, base, offs, VTableIndex.from_json(offs["vtables"]), tick, sleep, hint)
        try:
            if st._character() is None:
                raise RuntimeError("no Character on the server (has the player joined?)")
            st.read_inventory()  # fail fast if the layout does not decode
        except Exception:
            st.close()
            raise
        return st

    def close(self) -> None:
        self.mem.close()  # owns the fd State would close

    # -- the Character -------------------------------------------------------------

    def _head(self, addr: int) -> tuple[float, float] | None:
        """Position of the Character at `addr`, or None if it no longer is one."""
        try:
            return self.mem.position(addr)
        except OSError:
            return None

    def _find_character(self) -> int | None:
        """Heap-scan for live Characters; the one nearest the last known position."""
        found = []
        for addr, x, y in self.mem.characters():
            if self._surface_of(addr, x, y) is not None:
                found.append((addr, x, y))
        if not found:
            return None
        if self._last_pos is not None:
            lx, ly = self._last_pos
            found.sort(key=lambda c: (c[1] - lx) ** 2 + (c[2] - ly) ** 2)
        return found[0][0]

    def _surface_of(self, addr: int, x: float, y: float) -> int | None:
        cx, cy = chunk_of(x, y)
        return locate_surface(self.mem.read, addr, self._class_at, cx, cy)

    def _character(self) -> int | None:
        """Address of the player's live Character, or None (re-scans when it moved)."""
        if self._char:
            pos = self._head(self._char)
            if pos is not None:
                self._last_pos = pos
                self._sync_surface(self._char, pos)
                return self._char
            self._char = 0
        addr = self._find_character()
        if addr is None:
            return None
        pos = self._head(addr)
        if pos is None:
            return None
        self._char = addr
        self._last_pos = pos
        self._sync_surface(addr, pos)
        return addr

    def _sync_surface(self, addr: int, pos: tuple[float, float]) -> None:
        """Follow the Character's Surface* (one 8-byte read; scan only if it is not one)."""
        (cell,) = struct.unpack("<Q", self._read(addr + CHARACTER_SURFACE_OFF, 8))
        if cell != self.surface_map.surface:
            if _plausible_ptr(cell) and self._class_at(cell) == SURFACE_CLASS:
                self.surface_map.set_surface(cell)
            else:
                found = self._surface_of(addr, *pos)
                if found is not None:
                    self.surface_map.set_surface(found)

    @property
    def surface(self) -> int:
        return self.surface_map.surface

    def character_position(self) -> tuple[float, float] | None:
        """Where the Character is (tiles), or None if it does not exist."""
        addr = self._character()
        return None if addr is None else self._last_pos

    # -- inventory (Character-based overrides of State's controller-based reads) --

    def _need_character(self) -> int:
        addr = self._character()
        if addr is None:
            raise RuntimeError("no character on the server")
        return addr

    def read_inventory_raw(self) -> list[tuple[int, int, int]]:
        return decode_stacks(self._main_inventory_bytes())

    def _main_inventory_bytes(self) -> bytes:
        char = self._need_character()
        arr = self._read_u64(char + CHARACTER_MAIN_INV_OFF + INV_SLOTS_OFF)
        if not arr:
            return b""
        n = self._read_u64(arr - 8)
        if not 0 < n <= MAX_SLOTS:
            raise RuntimeError(f"implausible inventory slot count {n}")
        return self._read(arr, n * SLOT_BYTES)

    def read_slots(self) -> dict[int, tuple[str, int]]:
        out: dict[int, tuple[str, int]] = {}
        for index, item_id, count, _quality in decode_slots(self._main_inventory_bytes()):
            out[index] = (self.item_name(item_id) or f"item#{item_id}", count)
        return out

    def slot_extra_id(self, slot: int) -> int:
        """The id of a slot's extra-data object (a science pack's durability), 0 if it has none.

        A ClientItemStackLocation names a stack of that kind by this id (live: a pick-up of
        automation science packs with 0 did nothing; with the id it put the stack on the
        cursor). ItemStack+8 points at the object, whose +0x20 holds the id."""
        raw = self._main_inventory_bytes()
        off = slot * SLOT_BYTES
        if off + SLOT_BYTES > len(raw):
            return 0
        (extra,) = struct.unpack_from("<Q", raw, off + 8)
        if not extra:
            return 0
        return self._read_u64(extra + 0x20)

    def cursor_stack(self) -> tuple[str, int] | None:
        char = self._need_character()
        stacks = decode_stacks(self._read(char + CHARACTER_CURSOR_STACK_OFF, SLOT_BYTES))
        if not stacks:
            return None
        item_id, count, _quality = stacks[0]
        return (self.item_name(item_id) or f"item#{item_id}", count)

    def read_inventory(self) -> dict[str, int]:
        return aggregate_inventory(self.read_inventory_raw(), self.item_name)

    def gui_type(self) -> int:
        raise NotImplementedError("a headless server has no GUI")

    def gui_class(self) -> str | None:
        raise NotImplementedError("a headless server has no GUI")

    # -- the snapshot --------------------------------------------------------------

    def snapshot(
        self,
        radius: float = 32.0,
        center: tuple[float, float] | None = None,
        contents: bool = False,
        tries: int = 3,
    ) -> Snapshot | None:
        """Inventory + entities within `radius` + position + tick; None without a Character.

        Torn reads (the sim thread writing what we read: a building placed a
        moment ago, a Character freed mid-read) are retried like
        LiveBackend._snapshot, then re-raised unless the Character is gone,
        which is the answer None.
        """
        attempt = 0
        while True:
            attempt += 1
            try:
                return self._snapshot_once(radius, center, contents)
            except TORN:
                if self._character() is None:
                    return None
                if attempt >= tries:
                    raise
                self.sleep(0.05)

    def _snapshot_once(self, radius, center, contents) -> Snapshot | None:
        tick = self.tick.read() if self.tick is not None else None
        pos = self.character_position()
        if pos is None:
            return None
        x, y = pos if center is None else center  # State's convention: x, y echo the center
        inventory = self.read_inventory()
        entities = self.entities_near(x, y, radius, contents=contents)
        return Snapshot(tick=tick, x=x, y=y, inventory=inventory, entities=entities)
