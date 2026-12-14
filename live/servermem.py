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


def character_vptr(pid: int) -> int:
    """Runtime value of a Character's vtable pointer in process `pid`."""
    exe = str(Path(f"/proc/{pid}/exe").resolve())
    base = load_base(Path(f"/proc/{pid}/maps").read_text(), exe, min_load_vaddr(exe))
    if base is None:
        raise RuntimeError(f"cannot find the game binary in /proc/{pid}/maps")
    sym = SymTab.load(exe).lookup(CHARACTER_VTABLE)
    if sym is None:
        raise RuntimeError(f"{CHARACTER_VTABLE} not in the symbol table of {exe}")
    return base + sym.value + VPTR_ADJUST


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
        out = []
        for addr in self._scan(self.character_vptr):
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

    def position(self, addr: int) -> tuple[float, float] | None:
        """Re-read one character's position; None if it no longer looks like one."""
        head = self.read(addr, ENT_POS_OFF + 8)
        (vptr,) = struct.unpack_from("<Q", head, 0)
        if vptr != self.character_vptr:
            return None
        rx, ry = struct.unpack_from("<ii", head, ENT_POS_OFF)
        return rx / FIXED_SCALE, ry / FIXED_SCALE
