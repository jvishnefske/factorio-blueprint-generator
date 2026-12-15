"""Recover an enum's id -> name table by emulating its ``Enum::str()`` in the binary.

Factorio's ``XxxType::str() const`` functions build a std::string from inline
immediates per switch case, so the names are not in a string table. This runs
the function under unicorn for each id (rdi = sret std::string, sil = enum value)
with ``operator new``/``memcpy`` stubbed, and reads the string back. Any other
call or a fault ends that id (logged as None: invalid id, the function aborts).

Dev tool, not part of the test suite. Needs unicorn (not in the devshell):

    nix-shell -p 'python3.withPackages (p: [p.unicorn])' --run \
        'python tools/ghidra/enumstr.py <elf> _ZNK22SynchronizerActionType3strB5cxx11Ev 64'
"""

from __future__ import annotations

import struct
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from unicorn import UC_ARCH_X86, UC_HOOK_CODE, UC_MODE_64, Uc, UcError  # noqa: E402
from unicorn.x86_const import (  # noqa: E402
    UC_X86_REG_FS_BASE,
    UC_X86_REG_RAX,
    UC_X86_REG_RDI,
    UC_X86_REG_RDX,
    UC_X86_REG_RIP,
    UC_X86_REG_RSI,
    UC_X86_REG_RSP,
)

from live.elfsym import SymTab  # noqa: E402

STACK, STACK_SZ = 0x7FF000000000, 0x100000
HEAP, HEAP_SZ = 0x600000000000, 0x1000000
TLS, TLS_SZ = 0x500000000000, 0x10000
RET_MAGIC = 0x400000000000
OUT = 0x700000000000


def load_segments(uc: Uc, elf: bytes) -> None:
    (e_phoff,) = struct.unpack_from("<Q", elf, 0x20)
    e_phentsize, e_phnum = struct.unpack_from("<HH", elf, 0x36)
    for i in range(e_phnum):
        p_type, _flags, off, vaddr, _pa, filesz, memsz, _al = struct.unpack_from(
            "<IIQQQQQQ", elf, e_phoff + i * e_phentsize
        )
        if p_type != 1:  # PT_LOAD
            continue
        start = vaddr & ~0xFFF
        end = (vaddr + memsz + 0xFFF) & ~0xFFF
        uc.mem_map(start, end - start)
        uc.mem_write(vaddr, elf[off : off + filesz])


def emulate(elf_path: str, func: str, count: int) -> dict[int, str | None]:
    elf = Path(elf_path).read_bytes()
    syms = SymTab.load(elf_path)
    fn = syms.lookup(func)
    if fn is None:
        raise SystemExit(f"no symbol {func}")
    stubs = {}
    for name in ("_Znwm", "memcpy", "memmove"):
        s = syms.lookup(name)
        if s is not None:
            stubs[s.value] = name
    uc = Uc(UC_ARCH_X86, UC_MODE_64)
    load_segments(uc, elf)
    for base, size in (
        (STACK, STACK_SZ),
        (HEAP, HEAP_SZ),
        (TLS, TLS_SZ),
        (OUT, 0x1000),
        (RET_MAGIC, 0x1000),
    ):
        uc.mem_map(base, size)
    uc.reg_write(UC_X86_REG_FS_BASE, TLS + TLS_SZ // 2)
    heap = [HEAP]
    lo, hi = fn.value, fn.value + max(fn.size, 1)
    escaped = []

    def hook(uc: Uc, addr: int, size: int, _ud) -> None:
        if addr in stubs:
            name = stubs[addr]
            rsp = uc.reg_read(UC_X86_REG_RSP)
            (ret,) = struct.unpack("<Q", uc.mem_read(rsp, 8))
            if name == "_Znwm":
                n = uc.reg_read(UC_X86_REG_RDI)
                p = heap[0]
                heap[0] += (n + 15) & ~15
                uc.reg_write(UC_X86_REG_RAX, p)
            else:
                dst, src, n = (
                    uc.reg_read(r) for r in (UC_X86_REG_RDI, UC_X86_REG_RSI, UC_X86_REG_RDX)
                )
                uc.mem_write(dst, bytes(uc.mem_read(src, n)))
                uc.reg_write(UC_X86_REG_RAX, dst)
            uc.reg_write(UC_X86_REG_RSP, rsp + 8)
            uc.reg_write(UC_X86_REG_RIP, ret)
        elif not (lo <= addr < hi) and addr != RET_MAGIC:
            escaped.append(addr)
            uc.emu_stop()

    uc.hook_add(UC_HOOK_CODE, hook)
    out: dict[int, str | None] = {}
    for v in range(count):
        escaped.clear()
        uc.mem_write(OUT, b"\0" * 64)
        rsp = STACK + STACK_SZ - 0x1000
        uc.mem_write(rsp, struct.pack("<Q", RET_MAGIC))
        uc.reg_write(UC_X86_REG_RSP, rsp)
        uc.reg_write(UC_X86_REG_RDI, OUT)
        uc.reg_write(UC_X86_REG_RSI, v)
        try:
            uc.emu_start(fn.value, RET_MAGIC, count=200000)
        except UcError:
            out[v] = None
            continue
        if escaped:
            out[v] = None
            continue
        ptr, n = struct.unpack("<QQ", uc.mem_read(OUT, 16))
        out[v] = bytes(uc.mem_read(ptr, n)).decode(errors="replace") if n < 4096 else None
    return out


def main(argv: list[str]) -> int:
    from factorio_bot.safepath import NIX_STORE, confine

    elf, func = confine(argv[1], NIX_STORE), argv[2]  # the game binary: repo, cwd or Nix store
    count = int(argv[3]) if len(argv) > 3 else 64
    for k, v in emulate(elf, func, count).items():
        if v is not None:
            print(k, v)
    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv))
