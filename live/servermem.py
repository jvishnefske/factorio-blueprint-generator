"""Read-only character positions from a running Factorio *server* process.

The GUI-side readers (live/state.py, live/walkmem.py) find the player's
CharacterController with a hardware breakpoint and keyboard input, which a
headless server has neither of. This module only needs the binary's symbols:

- every ``Character`` entity starts with the vtable pointer
  ``load_base + _ZTV9Character + 16`` (Itanium ABI: offset-to-top and RTTI precede
  the first virtual slot);
- ``Entity+0x48`` is the ``EntityPrototype*`` and ``Entity+0x50`` the MapPosition
  (2 x int32, tiles x 256), as verified for the GUI game in live/STATE.md (same binary).

So: scan the server's private writable mappings for that vtable pointer, keep the
hits whose prototype pointer and position are plausible, then re-read positions
cheaply by address. All access is ``/proc/<pid>/mem`` opened O_RDONLY.
"""

from __future__ import annotations

import os
import struct
from dataclasses import dataclass
from pathlib import Path

from live.elfsym import SymTab, load_base, min_load_vaddr

CHARACTER_VTABLE = "_ZTV9Character"
TREE_VTABLE = "_ZTV4Tree"
VPTR_ADJUST = 16
ENT_PROTO_OFF = 0x48
ENT_POS_OFF = 0x50
FIXED_SCALE = 256.0
_CHUNK = 16 << 20


@dataclass(frozen=True)
class Region:
    start: int
    end: int


def writable_private_regions(maps_text: str) -> list[Region]:
    """Anonymous/heap ``rw-p`` mappings: where game objects live."""
    out = []
    for line in maps_text.splitlines():
        parts = line.split()
        if len(parts) < 5 or parts[1] != "rw-p":
            continue
        path = parts[5] if len(parts) > 5 else ""
        if path and not path.startswith("[heap]") and not path.startswith("[anon"):
            continue  # file-backed data (the binary's .data/.bss, libraries)
        lo, hi = (int(x, 16) for x in parts[0].split("-"))
        out.append(Region(lo, hi))
    return out


def find_qword(blob: bytes, value: int, base: int) -> list[int]:
    """Addresses of 8-byte-aligned occurrences of `value` in `blob` (mapped at `base`)."""
    needle = struct.pack("<Q", value)
    hits = []
    i = blob.find(needle)
    while i != -1:
        if (base + i) % 8 == 0:
            hits.append(base + i)
        i = blob.find(needle, i + 1)
    return hits


def plausible_position(rx: int, ry: int) -> bool:
    return abs(rx) < (1 << 30) and abs(ry) < (1 << 30)


def vtable_ptr(pid: int, vtable_symbol: str) -> int:
    """Runtime value of the vtable pointer objects of a class carry in process `pid`."""
    exe = str(Path(f"/proc/{pid}/exe").resolve())
    base = load_base(Path(f"/proc/{pid}/maps").read_text(), exe, min_load_vaddr(exe))
    if base is None:
        raise RuntimeError(f"cannot find the game binary in /proc/{pid}/maps")
    sym = SymTab.load(exe).lookup(vtable_symbol)
    if sym is None:
        raise RuntimeError(f"{vtable_symbol} not in the symbol table of {exe}")
    return base + sym.value + VPTR_ADJUST


def character_vptr(pid: int) -> int:
    return vtable_ptr(pid, CHARACTER_VTABLE)


class ServerMemory:
    def __init__(self, pid: int, vptr: int | None = None):
        self.pid = pid
        self.character_vptr = character_vptr(pid) if vptr is None else vptr
        self.fd = os.open(f"/proc/{pid}/mem", os.O_RDONLY)

    def close(self) -> None:
        os.close(self.fd)

    def __enter__(self) -> ServerMemory:
        return self

    def __exit__(self, *exc) -> None:
        self.close()

    def read(self, addr: int, size: int) -> bytes:
        return os.pread(self.fd, size, addr)

    def _scan(self, value: int) -> list[int]:
        hits: list[int] = []
        for reg in writable_private_regions(Path(f"/proc/{self.pid}/maps").read_text()):
            pos = reg.start
            while pos < reg.end:
                n = min(_CHUNK, reg.end - pos)
                try:
                    blob = self.read(pos, n)
                except OSError:
                    break
                hits.extend(find_qword(blob, value, pos))
                pos += n
        return hits

    def characters(self) -> list[tuple[int, float, float]]:
        """``(address, x, y)`` of every plausible Character entity, in tiles."""
        return self.entities(self.character_vptr)

    def entities(self, vptr: int) -> list[tuple[int, float, float]]:
        """``(address, x, y)`` of every plausible entity whose vtable pointer is `vptr`."""
        out = []
        for addr in self._scan(vptr):
            try:
                head = self.read(addr, ENT_POS_OFF + 8)
            except OSError:
                continue
            (proto,) = struct.unpack_from("<Q", head, ENT_PROTO_OFF)
            rx, ry = struct.unpack_from("<ii", head, ENT_POS_OFF)
            if not (0x10000 <= proto < (1 << 47)) or not plausible_position(rx, ry):
                continue
            out.append((addr, rx / FIXED_SCALE, ry / FIXED_SCALE))
        return out

    def position(self, addr: int, vptr: int | None = None) -> tuple[float, float] | None:
        """Re-read one entity's position; None if it no longer carries `vptr`
        (default: the Character vtable)."""
        head = self.read(addr, ENT_POS_OFF + 8)
        (got,) = struct.unpack_from("<Q", head, 0)
        if got != (self.character_vptr if vptr is None else vptr):
            return None
        rx, ry = struct.unpack_from("<ii", head, ENT_POS_OFF)
        return rx / FIXED_SCALE, ry / FIXED_SCALE


# --- inventory and prototype names (layouts from live/STATE.md R1, same binary) ---------

CHARACTER_MAIN_INV_OFF = 0x3C0  # InventoryWithFilters embedded in Character
INV_SLOTS_OFF = 0x8  # Inventory+8 -> ItemStack[]; u64 slot count at array-8
ITEM_STACK_BYTES = 24  # +0 u32 count, +4 u16 item id
SYM_ITEM_INDEX = "_ZN13PrototypeListI13ItemPrototypeE16indexToPrototypeE"
SYM_RECIPE_INDEX = "_ZN13PrototypeListI15RecipePrototypeE16indexToPrototypeE"
_NAME_CHARS = frozenset(b"abcdefghijklmnopqrstuvwxyz0123456789-_")


def decode_item_stacks(raw: bytes) -> dict[int, int]:
    """item id -> total count over a packed ItemStack array."""
    out: dict[int, int] = {}
    for off in range(0, len(raw) - ITEM_STACK_BYTES + 1, ITEM_STACK_BYTES):
        count, item = struct.unpack_from("<IH", raw, off)
        if item and count:
            out[item] = out.get(item, 0) + count
    return out


def plausible_name(b: bytes) -> bool:
    return 0 < len(b) <= 64 and set(b) <= _NAME_CHARS and any(97 <= c <= 122 for c in b)


def _proto_name(mem: ServerMemory, ptr: int) -> str | None:
    """std::string name field of a prototype: probe the first fields (as walkmem does)."""
    try:
        raw = mem.read(ptr, 0x80 + 32)
    except OSError:
        return None
    for off in range(0x8, 0x80, 8):
        sptr, slen = struct.unpack_from("<qq", raw, off)
        if not 0 < slen <= 64:
            continue
        try:
            s = raw[off + 16 : off + 16 + slen] if sptr == ptr + off + 16 else mem.read(sptr, slen)
        except (OSError, OverflowError, ValueError):
            continue
        if plausible_name(s):
            return s.decode()
    return None


def prototype_ids(mem: ServerMemory, symbol: str, limit: int = 4096) -> dict[str, int]:
    """name -> id for one prototype kind (index 0 is the empty id)."""
    exe = str(Path(f"/proc/{mem.pid}/exe").resolve())
    base = load_base(Path(f"/proc/{mem.pid}/maps").read_text(), exe, min_load_vaddr(exe))
    sym = SymTab.load(exe).lookup(symbol)
    if base is None or sym is None:
        raise RuntimeError(f"cannot resolve {symbol}")
    (arr,) = struct.unpack("<Q", mem.read(base + sym.value, 8))
    out: dict[str, int] = {}
    blob = mem.read(arr, 8 * limit)
    for i in range(1, limit):
        (ptr,) = struct.unpack_from("<Q", blob, 8 * i)
        if not ptr:
            break
        name = _proto_name(mem, ptr)
        if name is None:
            break
        out.setdefault(name, i)
    return out


def character_inventory(mem: ServerMemory, character: int) -> dict[int, int]:
    """item id -> count in a Character's main inventory."""
    inv = character + CHARACTER_MAIN_INV_OFF
    (arr,) = struct.unpack("<Q", mem.read(inv + INV_SLOTS_OFF, 8))
    (slots,) = struct.unpack("<Q", mem.read(arr - 8, 8))
    if not 0 < slots <= 1000:
        raise RuntimeError(f"implausible inventory size {slots}")
    return decode_item_stacks(mem.read(arr, slots * ITEM_STACK_BYTES))
