"""M0 read-only world-state snapshot from live memory (the R1 + R2 readers).

One State object per game session bundles the validated memory readers:

- inventory (R1): ``CharacterController+0x170`` -> ``Character*``; the main
  inventory is an ``InventoryWithFilters`` embedded at ``Character+0x3c0``;
  ``Inventory+8`` -> heap ItemStack array whose u64 slot count sits at
  ``array-8``; ItemStacks are 24 bytes (+0 u32 count, +4 u16 item prototype
  id, 0 = empty slot, +6 u8 quality id). The ``CharacterController*`` is
  harvested once per session by a one-shot hardware EXECUTE breakpoint on
  ``CharacterController::getMainInventory`` (live/hwwatch.py watch_exec:
  rdi = this); the slot array is re-resolved on EVERY read because crafting
  (any inventory sort) reallocates it.
- entities (R2): enumerated through the chunk entity-bucket grid
  (live/walkmem.py). Per entity: class from the vtable symbol (``Entity+0``
  vptr points into a ``_ZTV...``), name from the ``EntityPrototype*`` at
  ``Entity+0x48``, center from the MapPosition at ``Entity+0x50`` (2 x int32
  fixed-point, tiles x 256), direction from a per-class byte offset recovered
  by pattern-matching the class's ``getDirection`` override (vtable slot
  ``+0x4d8``: ``movzx eax, byte [rdi+OFF]`` or ``xor eax, eax``), and the
  current recipe from the u16 id at ``CraftingMachine+0x216`` (valid only for
  crafting-machine classes). Entity *status* is computed code, not a stored
  field — it is deliberately absent here (use the oracle).
- position and tick come from the already-locked sensors passed to
  ``attach()`` (live/poselock.py, live/ticksensor.py).

Static file-relative addresses (symbol values, the ``_ZTV`` table) are cached
per game build in a small json, like walkmem's offsets cache; only the heap
pointers (``Surface*``, ``CharacterController*``) need the live process. All
memory access is strictly read-only ``/proc/<pid>/mem`` of our own child.

Layout evidence and validation data: live/STATE.md, live/runs/m0/.
"""

from __future__ import annotations

import json
import math
import os
import struct
from bisect import bisect_right
from dataclasses import dataclass, field
from pathlib import Path

from live.elfsym import SymTab, load_base, min_load_vaddr
from live.hwwatch import watch_exec

SYM_GET_MAIN_INVENTORY = "_ZNK19CharacterController16getMainInventoryEv"
SYM_ITEM_INDEX = "_ZN13PrototypeListI13ItemPrototypeE16indexToPrototypeE"
SYM_QUALITY_INDEX = "_ZN13PrototypeListI16QualityPrototypeE16indexToPrototypeE"
SYM_RECIPE_INDEX = "_ZN13PrototypeListI15RecipePrototypeE16indexToPrototypeE"

CONTROLLER_CHARACTER_OFF = 0x170  # CharacterController+0x170 = Character*
CHARACTER_MAIN_INV_OFF = 0x3C0  # Inventory embedded in Character (not a pointer)
# The stack on the cursor ("in hand") is one ItemStack embedded in the
# Character, in the same 24-byte layout as an inventory slot, and the slot it
# was picked from sits next to the main inventory (0xFFFF = none). Measured
# live 2026-12-12 with three different items (live/runs/m2/gui-memory.json).
CHARACTER_CURSOR_STACK_OFF = 0x4D8
CHARACTER_CURSOR_SLOT_OFF = 0x3E0
# What GUI the player has open, as the game itself records it:
# CharacterController+0x48 points at a cell holding `defines.gui_type`
# (0 none, 1 entity, 3 controller = the character screen, 4 production, ...),
# and CharacterController+0x8 is the player's Targeter, whose +0x58 points at
# the open GUI object (ControllerGui, MiningDrillGui, ...; null when none).
# The game menu and the technology screen are not "opened" GUIs: both read 0
# here, and both freeze the tick - that is how they are told apart from the
# world view (live/gui.py).
CONTROLLER_GUI_TYPE_PTR_OFF = 0x48
CONTROLLER_TARGETER_OFF = 0x8
TARGETER_OPENED_GUI_OFF = 0x58
GUI_TYPE_NONE = 0
GUI_TYPE_ENTITY = 1
GUI_TYPE_CONTROLLER = 3
GUI_TYPE_MAX = 64  # anything above is not a gui_type: the layout does not hold
INV_SLOTS_OFF = 8  # Inventory+8 = ItemStack array (heap, length-prefixed)
SLOT_BYTES = 24
MAX_SLOTS = 1024  # sanity bound on the u64 slot count at array-8
# Canonical x86-64 user-space addresses: a cell outside is not a pointer.
USER_PTR_MIN = 0x1000
USER_PTR_END = 1 << 47

ENT_PROTO_OFF = 0x48  # Entity+0x48 = EntityPrototype*
ENT_POS_OFF = 0x50  # Entity+0x50 = MapPosition (2 x int32, tiles x 256)
ENT_HEAD_BYTES = 0x58  # one pread covers vptr .. position
# Chunk entity-bucket grid (decoded in live/WALKMEM.md, mirrored from
# live/walkmem.py): 16x16 list heads at Chunk+0xc50, intrusive nodes with
# next* at +8 and Entity* at +0x20.
ENT_BUCKETS_OFF = 0xC50
ENT_NODE_NEXT_OFF = 8
ENT_NODE_ENTITY_OFF = 0x20
ENT_NODE_BYTES = 0x28
BATCH_IOV = 256  # remote iovecs per process_vm_readv call
GETDIR_VTABLE_SLOT = 0x4D8  # vtable slot of the per-class getDirection override
RECIPE_ID_OFF = 0x216  # CraftingMachine+0x216 = u16 recipe id (0 = none)
# +0x216 holds garbage outside CraftingMachine subclasses; gate on the class.
# Only these two are validated against the oracle (live/STATE.md R2).
RECIPE_CLASSES = frozenset({"Furnace", "AssemblingMachine"})

# Entity inventories are embedded Inventory objects, found by their vtable:
# every one of them has a vptr into a _ZTV...Inventory... table, the heap
# ItemStack array at +8 with its u64 slot count at array-8, exactly like the
# character's main inventory (R1). Scanning the first ENT_SCAN_BYTES of an
# entity for those vptrs locates them without knowing each class's layout.
ENT_SCAN_BYTES = 0x400
# A burner machine's fuel is not embedded in the entity: the entity points at
# a heap ``Burner`` (energy source) object, and that embeds the inventories.
BURNER_CLASSES = frozenset({"Burner"})
BURNER_SCAN_BYTES = 0x100
INVENTORY_VTABLE_HINT = "Inventory"
FUEL_SLOTS_MAX = 3  # a burner's fuel inventory is one or two slots

FIXED_SCALE = 256.0  # MapPosition fixed-point: tiles x 256
PTR_MAX = 1 << 47  # canonical user-space pointers; anything above is garbage


def _plausible_ptr(p: int) -> bool:
    return 0x10000 < p < PTR_MAX


# -- pure decoding helpers (unit-tested without a game) -----------------------


def fixed_to_tiles(raw: int) -> float:
    """int32 fixed-point map coordinate -> tiles."""
    return raw / FIXED_SCALE


def decode_stacks(raw: bytes) -> list[tuple[int, int, int]]:
    """Raw ItemStack array bytes -> [(item id, count, quality id)] of occupied slots."""
    out = []
    for off in range(0, len(raw) - SLOT_BYTES + 1, SLOT_BYTES):
        count, item_id, quality = struct.unpack_from("<IHB", raw, off)
        if item_id:
            out.append((item_id, count, quality))
    return out


def decode_slots(raw: bytes) -> list[tuple[int, int, int, int]]:
    """Raw ItemStack array bytes -> [(slot index, item id, count, quality)].

    Keeping the slot index is what lets the bot click a *known* item in the
    inventory GUI: the index is the slot's position in the grid, so a decoded
    index maps straight to a pixel (DESIGN.md lesson 4 - crafted items merge
    into existing stacks, so slot bookkeeping by hand is a lie).
    """
    out = []
    for index, off in enumerate(range(0, len(raw) - SLOT_BYTES + 1, SLOT_BYTES)):
        count, item_id, quality = struct.unpack_from("<IHB", raw, off)
        if item_id:
            out.append((index, item_id, count, quality))
    return out


def scan_inventory_offsets(blob: bytes, class_of, base: int) -> list[int]:
    """Byte offsets in an entity that hold an embedded Inventory object.

    `class_of` maps a file-relative vtable address to a class name (the
    VTableIndex lookup); anything whose class name contains "Inventory"
    counts. Pure, so it is unit-testable without a game.
    """
    offsets = []
    for off in range(0, max(0, len(blob) - 8), 8):
        (vptr,) = struct.unpack_from("<Q", blob, off)
        if not _plausible_ptr(vptr):
            continue
        name = class_of(vptr - base)
        if name and INVENTORY_VTABLE_HINT in name:
            offsets.append(off)
    return offsets


def scan_pointer_offsets(blob: bytes, pointee_class, wanted: frozenset[str]) -> list[int]:
    """Byte offsets in an entity holding a pointer to an object of a `wanted` class.

    `pointee_class(ptr) -> str | None` names the class of whatever a pointer
    points at (by its vtable). This is how the *fuel* of a burner machine is
    found: the entity does not embed that inventory, it points at a separate
    ``Burner`` object which does (live: ``MiningDrill+0x298 -> Burner``,
    ``Burner+0x20`` = the fuel ``InventoryWithFilters``).
    """
    offsets = []
    for off in range(0, max(0, len(blob) - 7), 8):
        (ptr,) = struct.unpack_from("<Q", blob, off)
        if not _plausible_ptr(ptr):
            continue
        if pointee_class(ptr) in wanted:
            offsets.append(off)
    return offsets


def aggregate_inventory(stacks: list[tuple[int, int, int]], name_of) -> dict[str, int]:
    """Occupied slots -> name -> total count. Unknown ids keep a synthetic name
    (``item#<id>``) so their counts are never silently dropped."""
    inv: dict[str, int] = {}
    for item_id, count, _quality in stacks:
        name = name_of(item_id) or f"item#{item_id}"
        inv[name] = inv.get(name, 0) + count
    return inv


def vtable_class(symbol: str) -> str | None:
    """``_ZTV15ContainerEntity`` -> ``ContainerEntity``.

    Plain (length-prefixed) class names only; anything else (nested or
    template names) is returned as the raw mangled tail, which is still a
    stable per-class key.
    """
    if not symbol.startswith("_ZTV"):
        return None
    rest = symbol[4:]
    i = 0
    while i < len(rest) and rest[i].isdigit():
        i += 1
    if i == 0:
        return rest or None
    n = int(rest[:i])
    name = rest[i : i + n]
    return name if len(name) == n else None


def parse_direction_getter(code: bytes) -> int | None:
    """Byte offset of the direction u8 from a getDirection override's prologue.

    Every override on this build is ``movzx eax, byte [rdi(+disp)]`` or
    ``xor eax, eax`` (no stored direction -> None), optionally behind an
    endbr64 and/or a frame-pointer prologue (``push rbp; mov rbp, rsp``) —
    both seen live (live/STATE.md R2). Raises ValueError on anything else so
    the caller can refuse to guess.
    """
    i = 4 if code[:4] == b"\xf3\x0f\x1e\xfa" else 0
    if code[i : i + 4] == b"\x55\x48\x89\xe5":  # push rbp; mov rbp, rsp
        i += 4
    c = code[i:]
    if c[:2] == b"\x0f\xb6":
        modrm = c[2]
        if modrm == 0x07:  # movzx eax, byte [rdi]
            return 0
        if modrm == 0x47:  # disp8
            disp = struct.unpack_from("<b", c, 3)[0]
            if disp >= 0:
                return disp
        elif modrm == 0x87:  # disp32
            disp = struct.unpack_from("<i", c, 3)[0]
            if 0 <= disp < 1 << 16:
                return disp
    elif c[:2] == b"\x31\xc0" or c[:3] == b"\x48\x31\xc0":
        return None
    raise ValueError(f"unrecognized getDirection prologue: {code[:8].hex()}")


def chunk_range(x: float, y: float, radius: float) -> tuple[range, range]:
    """Chunk-coordinate ranges covering the square box of `radius` around (x, y).

    Chunk coord = tile >> 5, the engine's own arithmetic shift
    (walkmem.chunk_coord).
    """
    cx0 = math.floor(x - radius) >> 5
    cx1 = math.floor(x + radius) >> 5
    cy0 = math.floor(y - radius) >> 5
    cy1 = math.floor(y + radius) >> 5
    return range(cx0, cx1 + 1), range(cy0, cy1 + 1)


class VTableIndex:
    """Sorted (file-relative addr, size, class name) index of _ZTV symbols.

    A vptr points 16 bytes into its primary vtable (and further into secondary
    vtables under multiple inheritance), so lookup is by containment, not by
    exact address.
    """

    def __init__(self, entries: list[tuple[int, int, str]]):
        self.entries = sorted(entries)
        self._addrs = [e[0] for e in self.entries]

    @classmethod
    def from_symtab(cls, st: SymTab) -> VTableIndex:
        entries = []
        for sym in st.search("_ZTV"):
            name = vtable_class(sym.name)
            if sym.name.startswith("_ZTV") and name and sym.size:
                entries.append((sym.value, sym.size, name))
        return cls(entries)

    def lookup(self, rel_addr: int) -> str | None:
        i = bisect_right(self._addrs, rel_addr) - 1
        if i < 0:
            return None
        addr, size, name = self.entries[i]
        return name if addr <= rel_addr < addr + size else None

    def to_json(self) -> list[list]:
        return [[a, s, n] for a, s, n in self.entries]

    @classmethod
    def from_json(cls, data: list[list]) -> VTableIndex:
        return cls([(int(a), int(s), str(n)) for a, s, n in data])


# -- per-build offsets cache ---------------------------------------------------


def resolve_offsets(exe: str) -> dict:
    """Parse the binary's .symtab once; everything here is file-relative."""
    st = SymTab.load(exe)
    syms = {}
    for key, name in (
        ("get_main_inventory", SYM_GET_MAIN_INVENTORY),
        ("item_index", SYM_ITEM_INDEX),
        ("quality_index", SYM_QUALITY_INDEX),
        ("recipe_index", SYM_RECIPE_INDEX),
    ):
        sym = st.lookup(name)
        if sym is None:
            raise RuntimeError(f"{name} not in symtab of {exe}")
        syms[key] = sym.value
    return {
        "exe": exe,
        "min_vaddr": min_load_vaddr(exe),
        "syms": syms,
        "vtables": VTableIndex.from_symtab(st).to_json(),
    }


def load_offsets(exe: str, cache: Path | None) -> dict | None:
    """Cached offsets for this exact binary, or None (wrong build, no cache)."""
    if cache is None or not Path(cache).exists():
        return None
    data = json.loads(Path(cache).read_text())
    return data if data.get("exe") == exe else None


# -- snapshot types ------------------------------------------------------------


@dataclass
class EntityView:
    """One decoded entity. `cls` is the engine class (entity type); `direction`
    is the 16-step direction (N=0 E=4 S=8 W=12) or None when the class stores
    none; `recipe` is set only for crafting machines with a current recipe."""

    ptr: int
    cls: str
    name: str
    x: float
    y: float
    direction: int | None = None
    recipe: str | None = None
    # name -> count across the entity's own inventories; None when they were
    # not read (snapshot(contents=False)) or could not be decoded.
    contents: dict[str, int] | None = None
    fuel: dict[str, int] | None = None

    def as_dict(self) -> dict:
        return {
            "cls": self.cls,
            "name": self.name,
            "x": self.x,
            "y": self.y,
            "direction": self.direction,
            "recipe": self.recipe,
            "contents": self.contents,
            "fuel": self.fuel,
        }


@dataclass
class Snapshot:
    tick: int | None
    x: float
    y: float
    inventory: dict[str, int]
    entities: list[EntityView] = field(default_factory=list)

    def as_dict(self) -> dict:
        return {
            "tick": self.tick,
            "x": self.x,
            "y": self.y,
            "inventory": self.inventory,
            "entities": [e.as_dict() for e in self.entities],
        }


# -- the live reader -----------------------------------------------------------


class State:
    """Read-only world state of one live game session (M0).

    Build with :meth:`attach`. ``snapshot(radius)`` returns inventory
    (name -> count), entities within `radius` tiles of the character,
    position and tick — all from single preads, no input, no pauses.
    """

    def __init__(
        self,
        pid: int,
        mem_fd: int,
        base: int,
        offsets: dict,
        vtables: VTableIndex,
        controller: int,
        wm,
        pose=None,
        tick=None,
    ):
        from live.walkmem import _ProcessVmReader

        self.pid = pid
        self.mem_fd = mem_fd
        self.base = base
        self.offsets = offsets
        self.vtables = vtables
        self.controller = controller
        self.wm = wm  # live.walkmem.WalkMap (chunk pointers + string probe)
        self.pose = pose
        self.tick = tick
        self._vm = _ProcessVmReader(pid)
        self._batch_buf = bytearray(BATCH_IOV * ENT_HEAD_BYTES)
        self._owned = []  # resources attach() created and close() must release
        self._proto_arrays: dict[str, int] = {}
        self._item_names: dict[int, str | None] = {}
        self._recipe_names: dict[int, str | None] = {}
        self._proto_name_cache: dict[int, str | None] = {}
        # class vptr -> (class name, direction byte offset | None, unknown-getter flag)
        self._class_cache: dict[int, tuple[str, int | None, bool]] = {}
        self._inv_offsets: dict[int, list[int]] = {}
        # (class vptr, prototype ptr) -> offsets of Burner* in the entity. Keyed
        # by prototype too: a stone furnace and an electric furnace share a
        # class, and only one of them burns anything.
        self._burner_ptr_offsets: dict[tuple[int, int], list[int]] = {}
        self._burner_inv_offsets: list[int] | None = None
        self._fuels: frozenset[str] | None = None

    # -- construction ----------------------------------------------------------

    @classmethod
    def attach(
        cls,
        session,
        pose=None,
        tick=None,
        wm=None,
        xi=None,
        offsets_cache: Path | None = None,
        log=print,
    ) -> State:
        """Attach to a live session; harvests the CharacterController* (one
        hardware exec breakpoint) and reuses/creates a WalkMap for entities.

        `pose` and `tick` are the locked sensors; without them snapshot()
        falls back to tick=None and requires an explicit center. `wm` (a
        WalkMap) is reused when given; otherwise one is attached here, which
        briefly holds a movement key (walkmem.attach_session).
        """
        pid = session.pid
        exe = str(Path(f"/proc/{pid}/exe").resolve())
        offs = load_offsets(exe, offsets_cache)
        if offs is None:
            log(f"[state] parsing symtab of {exe}")
            offs = resolve_offsets(exe)
            if offsets_cache is not None:
                Path(offsets_cache).write_text(json.dumps(offs))
        vtables = VTableIndex.from_json(offs["vtables"])
        maps_text = Path(f"/proc/{pid}/maps").read_text()
        base = load_base(maps_text, exe, offs["min_vaddr"])
        if base is None:
            raise RuntimeError("game binary not found in /proc/<pid>/maps")

        owned = []
        if wm is None:
            from live.walkmem import attach_session

            if xi is None:
                from live.fastinput import XInput

                xi = XInput(session.display)
                owned.append(xi)
            wm_cache = (
                Path(offsets_cache).with_name("walkmem-offsets.json") if offsets_cache else None
            )
            wm = attach_session(session, xi, pose=pose, offsets_cache=wm_cache, log=log)
            owned.append(wm)

        mem_fd = os.open(f"/proc/{pid}/mem", os.O_RDONLY)
        try:
            st = cls(
                pid=pid,
                mem_fd=mem_fd,
                base=base,
                offsets=offs,
                vtables=vtables,
                controller=0,
                wm=wm,
                pose=pose,
                tick=tick,
            )
        except BaseException:
            os.close(
                mem_fd
            )  # st owns the descriptor once it is built; st.close() closes it after that
            raise
        st._owned = owned
        try:
            st.controller = st._harvest_controller(session, log=log)
            st.read_inventory()  # fail fast if the layout does not decode
        except Exception:
            st.close()
            raise
        return st

    def _harvest_controller(self, session, attempts: int = 3, log=print) -> int:
        """One-shot exec breakpoint on getMainInventory; rdi = CharacterController*.

        HUD logic sometimes calls it on its own, but not reliably right after
        boot, so each attempt opens the character inventory (E) mid-window to
        force a call, and closes it again after the harvest.
        """
        import threading

        addr = self.base + self.offsets["syms"]["get_main_inventory"]
        for attempt in range(attempts):
            fired: list[bool] = []

            def trigger(record: list[bool] = fired) -> None:
                record.append(True)
                session.key("e")

            timer = threading.Timer(1.5, trigger)
            timer.start()
            try:
                hits = watch_exec(self.pid, addr, max_hits=1, timeout_s=8.0, log=log)
            finally:
                timer.cancel()
                if fired:
                    session.key("e")  # close the inventory we opened
            for hit in hits:
                controller = hit.regs["rdi"]
                try:
                    if self._read_u64(controller + CONTROLLER_CHARACTER_OFF):
                        return controller
                except OSError:
                    continue
            log(f"[state] controller harvest attempt {attempt + 1} failed")
        raise RuntimeError("could not harvest CharacterController*")

    def close(self) -> None:
        os.close(self.mem_fd)
        for res in self._owned:
            res.close()

    # -- low-level reads --------------------------------------------------------

    def _read(self, addr: int, size: int) -> bytes:
        return os.pread(self.mem_fd, size, addr)

    def _read_u64(self, addr: int) -> int:
        (v,) = struct.unpack("<Q", self._read(addr, 8))
        return v

    # -- prototype id -> name tables --------------------------------------------

    def _proto_array(self, key: str) -> int:
        """Pointer to the PrototypeList index array (prototype ptr per id)."""
        arr = self._proto_arrays.get(key)
        if arr is None:
            arr = self._read_u64(self.base + self.offsets["syms"][key])
            self._proto_arrays[key] = arr
        return arr

    def _proto_name(self, proto_ptr: int) -> str | None:
        name = self._proto_name_cache.get(proto_ptr)
        if name is None and proto_ptr not in self._proto_name_cache:
            name = self.wm._proto_name(proto_ptr)  # WalkMap's shared string probe
            self._proto_name_cache[proto_ptr] = name
        return name

    def _indexed_name(self, key: str, cache: dict[int, str | None], idx: int) -> str | None:
        if idx in cache:
            return cache[idx]
        name = None
        try:
            ptr = self._read_u64(self._proto_array(key) + 8 * idx)
            if ptr:
                name = self._proto_name(ptr)
        except (OSError, OverflowError, struct.error, ValueError):
            # An id read while the game was writing the slot (a lab placed a
            # moment ago, live 2026-12-12) can be anything: past the end of
            # the address space, even. That is an unknown item, not a crash.
            name = None
        cache[idx] = name
        return name

    def item_name(self, item_id: int) -> str | None:
        return self._indexed_name("item_index", self._item_names, item_id)

    def recipe_name(self, recipe_id: int) -> str | None:
        return self._indexed_name("recipe_index", self._recipe_names, recipe_id)

    # -- R1: inventory -----------------------------------------------------------

    def read_inventory_raw(self) -> list[tuple[int, int, int]]:
        """Occupied slots as (item id, count, quality id). Re-resolves the slot
        array every call: crafting reallocates it."""
        char = self._read_u64(self.controller + CONTROLLER_CHARACTER_OFF)
        if not char:
            raise RuntimeError("no character (controller holds a null Character*)")
        arr = self._read_u64(char + CHARACTER_MAIN_INV_OFF + INV_SLOTS_OFF)
        if not arr:
            return []
        n = self._read_u64(arr - 8)
        if not 0 < n <= MAX_SLOTS:
            raise RuntimeError(f"implausible inventory slot count {n}")
        return decode_stacks(self._read(arr, n * SLOT_BYTES))

    def read_inventory(self) -> dict[str, int]:
        """Main inventory as name -> total count."""
        return aggregate_inventory(self.read_inventory_raw(), self.item_name)

    def read_slots(self) -> dict[int, tuple[str, int]]:
        """Occupied main-inventory slots as index -> (item name, count).

        The index is the slot's place in the GUI grid, which is how an action
        can pick a *known* item instead of guessing which slot it landed in.
        """
        char = self._read_u64(self.controller + CONTROLLER_CHARACTER_OFF)
        if not char:
            raise RuntimeError("no character (controller holds a null Character*)")
        arr = self._read_u64(char + CHARACTER_MAIN_INV_OFF + INV_SLOTS_OFF)
        if not arr:
            return {}
        n = self._read_u64(arr - 8)
        if not 0 < n <= MAX_SLOTS:
            raise RuntimeError(f"implausible inventory slot count {n}")
        slots = decode_slots(self._read(arr, n * SLOT_BYTES))
        out: dict[int, tuple[str, int]] = {}
        for index, item_id, count, _quality in slots:
            name = self.item_name(item_id) or f"item#{item_id}"
            out[index] = (name, count)
        return out

    def cursor_stack(self) -> tuple[str, int] | None:
        """What the player holds on the cursor, as (item name, count), or None.

        A stack that is "in hand" is not in the inventory array, so without
        this a held item looks like a missing one ("no stone-furnace in the
        inventory", live run 2026-12-11) and an empty hand cannot be told
        from a full one - which is why the bot used to press Q blindly.
        """
        char = self._read_u64(self.controller + CONTROLLER_CHARACTER_OFF)
        if not char:
            raise RuntimeError("no character (controller holds a null Character*)")
        stacks = decode_stacks(self._read(char + CHARACTER_CURSOR_STACK_OFF, SLOT_BYTES))
        if not stacks:
            return None
        item_id, count, _quality = stacks[0]
        return (self.item_name(item_id) or f"item#{item_id}", count)

    def gui_type(self) -> int:
        """The game's own ``gui_type`` of the GUI the player has open (0 = none).

        Raises RuntimeError when the cell does not hold a plausible value, so
        a layout that has moved is an error and never a silent "no GUI".
        """
        cell = self._read_u64(self.controller + CONTROLLER_GUI_TYPE_PTR_OFF)
        if not _plausible_ptr(cell):
            raise RuntimeError(f"gui-type pointer is not a pointer ({cell:#x})")
        value = self._read(cell, 1)[0]
        if value > GUI_TYPE_MAX:
            raise RuntimeError(f"implausible gui_type {value}")
        return value

    def gui_class(self) -> str | None:
        """Class name of the open GUI object (``ControllerGui``, ...), or None."""
        targeter = self._read_u64(self.controller + CONTROLLER_TARGETER_OFF)
        if not _plausible_ptr(targeter):
            return None
        gui = self._read_u64(targeter + TARGETER_OPENED_GUI_OFF)
        if not _plausible_ptr(gui):
            return None
        try:
            return self._class_at(gui)
        except OSError:
            return None

    def slot_of(self, item: str) -> int | None:
        """Lowest main-inventory slot index holding `item` (None if absent)."""
        for index, (name, count) in sorted(self.read_slots().items()):
            if name == item and count > 0:
                return index
        return None

    # -- entity inventories (insert/take/fuel read-back) ----------------------

    def inventory_offsets(self, ptr: int, vptr: int) -> list[int]:
        """Embedded-Inventory offsets for this entity's class, cached per class."""
        cached = self._inv_offsets.get(vptr)
        if cached is not None:
            return cached
        try:
            blob = self._read(ptr, ENT_SCAN_BYTES)
        except OSError:
            return []
        offsets = scan_inventory_offsets(blob, self.vtables.lookup, self.base)
        self._inv_offsets[vptr] = offsets
        return offsets

    def read_entity_inventories(self, ptr: int, vptr: int) -> list[tuple[int, dict[str, int]]]:
        """[(offset, name -> count)] for every inventory this entity holds."""
        out: list[tuple[int, dict[str, int]]] = []
        for off in self.inventory_offsets(ptr, vptr):
            try:
                arr = self._read_u64(ptr + off + INV_SLOTS_OFF)
                if not arr:
                    out.append((off, {}))
                    continue
                n = self._read_u64(arr - 8)
                if not 0 < n <= MAX_SLOTS:
                    continue
                stacks = decode_stacks(self._read(arr, n * SLOT_BYTES))
            except OSError:
                continue
            out.append((off, aggregate_inventory(stacks, self.item_name)))
        return out

    def _class_at(self, ptr: int) -> str | None:
        """Class of the object `ptr` points at, by its vtable (None if unreadable)."""
        try:
            vptr = self._read_u64(ptr)
        except OSError:
            return None
        return self.vtables.lookup(vptr - self.base) if _plausible_ptr(vptr) else None

    def burner_pointer_offsets(self, ptr: int, vptr: int) -> list[int]:
        """Offsets of ``Burner*`` fields in this entity, cached per prototype."""
        try:
            proto = self._read_u64(ptr + ENT_PROTO_OFF)
        except OSError:
            return []
        key = (vptr, proto)
        cached = self._burner_ptr_offsets.get(key)
        if cached is not None:
            return cached
        try:
            blob = self._read(ptr, ENT_SCAN_BYTES)
        except OSError:
            return []
        offsets = scan_pointer_offsets(blob, self._class_at, BURNER_CLASSES)
        self._burner_ptr_offsets[key] = offsets
        return offsets

    def burner_inventories(self, ptr: int, vptr: int) -> list[dict[str, int]]:
        """What the entity's burner(s) hold, one dict per inventory.

        A Burner that lives *inside* the entity (a boiler's, live 2026-12-15:
        ``Boiler+0x318`` points at ``Boiler+0x360``) puts its fuel inventory at
        an address the embedded-inventory scan already covers; those are
        skipped here or the fuel is counted twice (9 wood read as 18).
        """
        out: list[dict[str, int]] = []
        embedded = {ptr + o for o in self.inventory_offsets(ptr, vptr)}
        for off in self.burner_pointer_offsets(ptr, vptr):
            try:
                burner = self._read_u64(ptr + off)
                if not _plausible_ptr(burner):
                    continue
                if self._burner_inv_offsets is None:
                    blob = self._read(burner, BURNER_SCAN_BYTES)
                    self._burner_inv_offsets = scan_inventory_offsets(
                        blob, self.vtables.lookup, self.base
                    )
            except OSError:
                continue
            for inv_off in self._burner_inv_offsets:
                if burner + inv_off in embedded:
                    continue
                items = self._inventory_items(burner + inv_off)
                if items is not None:
                    out.append(items[1])
        return out

    def _inventory_items(self, inv_addr: int) -> tuple[int, dict[str, int]] | None:
        """(slot count, name -> count) of the Inventory object at `inv_addr`."""
        try:
            arr = self._read_u64(inv_addr + INV_SLOTS_OFF)
            if not USER_PTR_MIN <= arr < USER_PTR_END:
                # Null, or not a pointer at all: live (run-20261214-051756,
                # m5-0617, an assembler just fed copper cable) one cell read
                # >= 2**63 three times running; pread raised OverflowError and
                # the run died. Not an inventory, like a bad slot count.
                return None
            n = self._read_u64(arr - 8)
            if not 0 < n <= MAX_SLOTS:
                return None
            stacks = decode_stacks(self._read(arr, n * SLOT_BYTES))
        except OSError:
            return None
        return n, aggregate_inventory(stacks, self.item_name)

    def entity_contents(self, ptr: int, vptr: int) -> tuple[dict[str, int], dict[str, int]]:
        """(everything the entity holds, just its fuel).

        Two places hold items. Inventories embedded in the entity itself
        (ore, plates, a chest's slots) - there the fuel inventory is not
        labelled, so it is identified the way the layout implies: a one- to
        three-slot inventory whose items all have a fuel value. And the
        ``Burner`` object the entity points at, whose inventory is fuel by
        construction; a burner drill keeps its coal only there, which is why
        a live insert into one read back as "holds coal=0" with five coal
        visibly inside.
        """
        contents: dict[str, int] = {}
        fuel: dict[str, int] = {}
        for off in self.inventory_offsets(ptr, vptr):
            got = self._inventory_items(ptr + off)
            if got is None:
                continue
            n, items = got
            for name, count in items.items():
                contents[name] = contents.get(name, 0) + count
            if n <= FUEL_SLOTS_MAX and items and all(self.is_fuel(i) for i in items):
                for name, count in items.items():
                    fuel[name] = fuel.get(name, 0) + count
        for items in self.burner_inventories(ptr, vptr):
            for name, count in items.items():
                contents[name] = contents.get(name, 0) + count
                if self.is_fuel(name):
                    fuel[name] = fuel.get(name, 0) + count
        return contents, fuel

    def is_fuel(self, item: str) -> bool:
        if self._fuels is None:
            from factorio_bot import gamedata

            self._fuels = frozenset(gamedata.load().fuels)
        return item in self._fuels

    # -- R2: entities ------------------------------------------------------------

    def _class_of(self, vptr: int) -> tuple[str, int | None, bool]:
        """(class name, direction byte offset or None, direction-unknown flag)."""
        hit = self._class_cache.get(vptr)
        if hit is not None:
            return hit
        name = self.vtables.lookup(vptr - self.base) or f"vtable@{vptr - self.base:#x}"
        dir_off: int | None = None
        unknown = False
        try:
            getter = self._read_u64(vptr + GETDIR_VTABLE_SLOT)
            dir_off = parse_direction_getter(self._read(getter, 16))
        except (OSError, ValueError, struct.error):
            unknown = True
        entry = (name, dir_off, unknown)
        self._class_cache[vptr] = entry
        return entry

    def decode_entity(self, ptr: int, contents_too: bool = False) -> EntityView | None:
        """Decode one entity; None when the read smells like a stale pointer."""
        try:
            head = self._read(ptr, ENT_HEAD_BYTES)
        except OSError:
            return None
        (vptr,) = struct.unpack_from("<Q", head, 0)
        (proto,) = struct.unpack_from("<Q", head, ENT_PROTO_OFF)
        rx, ry = struct.unpack_from("<ii", head, ENT_POS_OFF)
        if not _plausible_ptr(vptr) or not _plausible_ptr(proto):
            return None
        name = self._proto_name(proto)
        if not name:
            return None
        cls_name, dir_off, dir_unknown = self._class_of(vptr)
        direction = None
        if dir_off is not None and not dir_unknown:
            try:
                direction = self._read(ptr + dir_off, 1)[0]
            except OSError:
                return None
        recipe = None
        if cls_name in RECIPE_CLASSES:
            try:
                (rid,) = struct.unpack("<H", self._read(ptr + RECIPE_ID_OFF, 2))
            except OSError:
                return None
            if rid:
                recipe = self.recipe_name(rid)
        contents = fuel = None
        if contents_too:
            contents, fuel = self.entity_contents(ptr, vptr)
        return EntityView(
            ptr=ptr,
            cls=cls_name,
            name=name,
            x=fixed_to_tiles(rx),
            y=fixed_to_tiles(ry),
            direction=direction,
            recipe=recipe,
            contents=contents,
            fuel=fuel,
        )

    def _read_many(self, reqs: list[tuple[int, int]]) -> list[bytes | None]:
        """Batched scatter-gather reads: one process_vm_readv per BATCH_IOV
        requests, falling back to per-request preads when a batch faults
        (stale pointers while racing the sim thread)."""
        out: list[bytes | None] = [None] * len(reqs)
        for i0 in range(0, len(reqs), BATCH_IOV):
            batch = reqs[i0 : i0 + BATCH_IOV]
            total = sum(size for _, size in batch)
            buf = self._batch_buf if total <= len(self._batch_buf) else bytearray(total)
            try:
                got = self._vm.read_into(batch, buf)
            except OSError:
                got = -1
            if got == total:
                off = 0
                for j, (_, size) in enumerate(batch):
                    out[i0 + j] = bytes(buf[off : off + size])
                    off += size
            else:
                for j, (addr, size) in enumerate(batch):
                    try:
                        out[i0 + j] = self._read(addr, size)
                    except OSError:
                        out[i0 + j] = None
        return out

    def _collect_entity_ptrs(self, xs: range, ys: range) -> set[int]:
        """Unique Entity* from the bucket grids of the given chunk range.

        The intrusive lists are walked level by level so each level is one
        batched read instead of one pread per node. Unsynchronized with the
        sim thread: a snapshot, exact for static entities, best-effort for
        movers (identical caveat to walkmem.entity_lists).
        """
        frontier: list[int] = []
        for cx in xs:
            for cy in ys:
                chunk = self.wm.chunk_ptr(cx, cy)
                if not chunk:
                    continue
                try:
                    heads = struct.unpack("<256Q", self._read(chunk + ENT_BUCKETS_OFF, 256 * 8))
                except OSError:
                    continue
                frontier.extend(h for h in heads if h)
        seen_nodes: set[int] = set()
        entities: set[int] = set()
        rounds = 0
        while frontier and rounds < 4096:
            rounds += 1
            fresh = [n for n in dict.fromkeys(frontier) if n not in seen_nodes]
            seen_nodes.update(fresh)
            nxt: list[int] = []
            for blob in self._read_many([(n, ENT_NODE_BYTES) for n in fresh]):
                if blob is None or len(blob) < ENT_NODE_BYTES:
                    continue
                (node_next,) = struct.unpack_from("<Q", blob, ENT_NODE_NEXT_OFF)
                (ent,) = struct.unpack_from("<Q", blob, ENT_NODE_ENTITY_OFF)
                if ent:
                    entities.add(ent)
                if node_next:
                    nxt.append(node_next)
            frontier = nxt
        return entities

    def entities_near(
        self, x: float, y: float, radius: float, contents: bool = False
    ) -> list[EntityView]:
        """Entities whose center lies within `radius` tiles of (x, y).

        With `contents`, each entity's own inventories are decoded too, which
        is what makes an insert/take/fuel action verifiable by read-back.
        """
        xs, ys = chunk_range(x, y, radius)
        ptrs = sorted(self._collect_entity_ptrs(xs, ys))
        heads = self._read_many([(p, ENT_HEAD_BYTES) for p in ptrs])

        r2 = radius * radius
        kept: list[tuple[int, int, int, float, float]] = []
        dir_reqs: list[tuple[int, int]] = []
        unpack_from = struct.unpack_from
        for ptr, head in zip(ptrs, heads, strict=True):
            if head is None or len(head) < ENT_HEAD_BYTES:
                continue
            (vptr,) = unpack_from("<Q", head, 0)
            (proto,) = unpack_from("<Q", head, ENT_PROTO_OFF)
            rx, ry = unpack_from("<ii", head, ENT_POS_OFF)
            if not _plausible_ptr(vptr) or not _plausible_ptr(proto):
                continue
            ex, ey = rx / FIXED_SCALE, ry / FIXED_SCALE
            dx, dy = ex - x, ey - y
            if dx * dx + dy * dy > r2:
                continue
            kept.append((ptr, vptr, proto, ex, ey))
            _cls, dir_off, dir_unknown = self._class_of(vptr)
            want_dir = dir_off is not None and not dir_unknown
            dir_reqs.append((ptr + dir_off, 1) if want_dir else (0, 0))

        dir_blobs = self._read_many([r for r in dir_reqs if r[0]])
        dir_iter = iter(dir_blobs)
        out: list[EntityView] = []
        for (ptr, vptr, proto, ex, ey), dir_req in zip(kept, dir_reqs, strict=True):
            name = self._proto_name(proto)
            if not name:
                continue
            cls_name, _dir_off, _unknown = self._class_of(vptr)
            direction = None
            if dir_req[0]:
                blob = next(dir_iter)
                direction = blob[0] if blob else None
            recipe = None
            if cls_name in RECIPE_CLASSES:
                try:
                    (rid,) = struct.unpack("<H", self._read(ptr + RECIPE_ID_OFF, 2))
                except OSError:
                    rid = 0
                if rid:
                    recipe = self.recipe_name(rid)
            held = held_fuel = None
            if contents:
                held, held_fuel = self.entity_contents(ptr, vptr)
            out.append(
                EntityView(
                    ptr=ptr,
                    cls=cls_name,
                    name=name,
                    x=ex,
                    y=ey,
                    direction=direction,
                    recipe=recipe,
                    contents=held,
                    fuel=held_fuel,
                )
            )
        return out

    # -- the M0 call -------------------------------------------------------------

    def snapshot(
        self,
        radius: float = 32.0,
        center: tuple[float, float] | None = None,
        contents: bool = False,
    ):
        """Inventory + entities within `radius` + position + tick, in one call."""
        tick = self.tick.read() if self.tick is not None else None
        if center is None:
            if self.pose is None:
                raise RuntimeError("snapshot needs a pose sensor or an explicit center")
            x, y = self.pose.read()
        else:
            x, y = center
        return Snapshot(
            tick=tick,
            x=x,
            y=y,
            inventory=self.read_inventory(),
            entities=self.entities_near(x, y, radius, contents=contents),
        )
