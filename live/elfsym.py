"""Pure-Python ELF .symtab reader for annotating addresses in a live Factorio process.

The game binary ships with a full (non-stripped) .symtab of ~190k entries, which
is a goldmine for memscan: instead of blindly diffing 10 GB of heap we can ask
"what symbol covers this address" or "where does GameState live". This host has
no gdb/binutils, so we parse the ELF ourselves: 64-bit little-endian headers,
section table, .symtab + its linked .strtab (falling back to .dynsym), reading
only the two sections we need with seek+read rather than slurping the 78 MB file.

The binary is PIE (ET_DYN), so file-relative symbol values must be rebased by
the process load base, recovered from /proc/<pid>/maps (`load_base`) minus the
smallest PT_LOAD p_vaddr (`min_load_vaddr`).

CLI for human grepping of the symbol table:
    python live/elfsym.py <elf-path> <substring> [--objects-only]
"""

from __future__ import annotations

import re
import struct
import sys
from bisect import bisect_right
from dataclasses import dataclass
from pathlib import Path

ELF_MAGIC = b"\x7fELF"
ELFCLASS64 = 2
ELFDATA2LSB = 1

PT_LOAD = 1
SHT_SYMTAB = 2
SHT_DYNSYM = 11

STT_OBJECT = 1
STT_FUNC = 2

_EHDR = struct.Struct("<16sHHIQQQIHHHHHH")
_PHDR = struct.Struct("<IIQQQQQQ")
_SHDR = struct.Struct("<IIQQQQIIQQ")
_SYM = struct.Struct("<IBBHQQ")

# A maps line starts "<start>-<end>" in lowercase hex. Anything else is not a
# mapping line (int(x, 16) alone would also take "0x", "_" and non-ASCII digits).
_MAPS_START = re.compile(r"([0-9a-f]+)-[0-9a-f]+")


class ElfError(ValueError):
    """Raised when the file is not a 64-bit little-endian ELF we can parse."""


@dataclass(frozen=True)
class Sym:
    name: str
    value: int
    size: int
    info: int
    shndx: int

    @property
    def is_object(self) -> bool:
        return self.info & 0xF == STT_OBJECT

    @property
    def is_func(self) -> bool:
        return self.info & 0xF == STT_FUNC


@dataclass(frozen=True)
class _Shdr:
    sh_type: int
    offset: int
    size: int
    link: int
    entsize: int


def _file_size(f) -> int:
    pos = f.tell()
    size = f.seek(0, 2)
    f.seek(pos)
    return size


def _read_exact(f, offset: int, size: int, what: str) -> bytes:
    """Read exactly `size` bytes at `offset`, or raise ElfError.

    Offsets and sizes come from the (untrusted) headers, so the range is checked
    against the file length before reading: a corrupt header can neither make
    us allocate gigabytes nor hand back a short buffer to unpack.
    """
    if offset < 0 or size < 0 or offset + size > _file_size(f):
        raise ElfError(f"{what} ({size} bytes at offset {offset}) lies outside the file")
    f.seek(offset)
    return f.read(size)


def _read_ehdr(f) -> tuple:
    f.seek(0)
    raw = f.read(_EHDR.size)
    if len(raw) < _EHDR.size:
        raise ElfError("file too short for ELF header")
    fields = _EHDR.unpack(raw)
    ident = fields[0]
    if ident[:4] != ELF_MAGIC:
        raise ElfError("bad ELF magic")
    if ident[4] != ELFCLASS64 or ident[5] != ELFDATA2LSB:
        raise ElfError("only 64-bit little-endian ELF is supported")
    return fields


def _read_table(f, offset: int, entsize: int, count: int, entry: struct.Struct, what: str):
    """Unpack `count` fixed-size entries of a header table, `entsize` bytes apart."""
    if count and entsize < entry.size:
        raise ElfError(f"{what} entry size {entsize} is smaller than {entry.size}")
    raw = _read_exact(f, offset, entsize * count, what)
    return [entry.unpack_from(raw, i * entsize) for i in range(count)]


def _read_shdrs(f, ehdr: tuple) -> list[_Shdr]:
    (_, _, _, _, _, _, e_shoff, _, _, _, _, e_shentsize, e_shnum, _) = ehdr
    return [
        _Shdr(sh_type, sh_offset, sh_size, sh_link, sh_entsize)
        for (_, sh_type, _, _, sh_offset, sh_size, sh_link, _, _, sh_entsize) in _read_table(
            f, e_shoff, e_shentsize, e_shnum, _SHDR, "section header table"
        )
    ]


def _name_at(strtab: bytes, off: int) -> str:
    end = strtab.find(b"\x00", off)
    if off >= len(strtab) or end < 0:
        raise ElfError(f"symbol name offset {off} is not a terminated string in .strtab")
    return strtab[off:end].decode("utf-8", "replace")


class SymTab:
    """Symbol table of one ELF file: exact lookup, substring search, addr->symbol."""

    def __init__(self, syms: list[Sym]) -> None:
        self._by_value = sorted(syms, key=lambda s: s.value)
        self._values = [s.value for s in self._by_value]
        self._by_name = {s.name: s for s in self._by_value}

    @classmethod
    def load(cls, path: str | Path) -> SymTab:
        with open(path, "rb") as f:
            return cls.from_file(f)

    @classmethod
    def from_file(cls, f) -> SymTab:
        """Parse an ELF from a seekable binary file object (e.g. io.BytesIO).

        Raises ElfError for anything that is not a well-formed 64-bit LE ELF
        with a .symtab or .dynsym section.
        """
        ehdr = _read_ehdr(f)
        shdrs = _read_shdrs(f, ehdr)
        sh = next((s for s in shdrs if s.sh_type == SHT_SYMTAB), None)
        if sh is None:
            sh = next((s for s in shdrs if s.sh_type == SHT_DYNSYM), None)
        if sh is None or sh.entsize == 0:
            raise ElfError("no .symtab or .dynsym section")
        if sh.entsize < _SYM.size:
            raise ElfError(f"symbol entry size {sh.entsize} is smaller than {_SYM.size}")
        if sh.link >= len(shdrs):
            raise ElfError(f"symbol table links to missing section {sh.link}")
        strhdr = shdrs[sh.link]
        symdata = _read_exact(f, sh.offset, sh.size, "symbol table")
        strtab = _read_exact(f, strhdr.offset, strhdr.size, "string table")
        syms: list[Sym] = []
        for i in range(sh.size // sh.entsize):
            st_name, st_info, _other, st_shndx, st_value, st_size = _SYM.unpack_from(
                symdata, i * sh.entsize
            )
            if st_name == 0 or st_value == 0:
                continue
            name = _name_at(strtab, st_name)
            if not name:
                continue
            syms.append(Sym(name, st_value, st_size, st_info, st_shndx))
        return cls(syms)

    def __len__(self) -> int:
        return len(self._by_value)

    def lookup(self, name: str) -> Sym | None:
        return self._by_name.get(name)

    def search(self, substr: str) -> list[Sym]:
        return [s for s in self._by_value if substr in s.name]

    def addr_to_sym(self, vaddr: int) -> tuple[Sym, int] | None:
        """Symbol covering/preceding an unrelocated vaddr, with offset into it.

        If the preceding symbol has a size and vaddr falls beyond value+size we
        still return it with the (large) offset — the caller decides relevance.
        """
        i = bisect_right(self._values, vaddr) - 1
        if i < 0:
            return None
        sym = self._by_value[i]
        return sym, vaddr - sym.value


def min_load_vaddr(path_or_file) -> int:
    """Smallest p_vaddr of PT_LOAD program headers (PIE base computation).

    Accepts a path or a seekable binary file object.
    """
    if hasattr(path_or_file, "read"):
        return _min_load_vaddr(path_or_file)
    with open(path_or_file, "rb") as f:
        return _min_load_vaddr(f)


def _min_load_vaddr(f) -> int:
    ehdr = _read_ehdr(f)
    e_phoff, e_phentsize, e_phnum = ehdr[5], ehdr[9], ehdr[10]
    vaddrs = [
        p_vaddr
        for p_type, _flags, _off, p_vaddr, *_ in _read_table(
            f, e_phoff, e_phentsize, e_phnum, _PHDR, "program header table"
        )
        if p_type == PT_LOAD
    ]
    if not vaddrs:
        raise ElfError("no PT_LOAD program headers")
    return min(vaddrs)


def load_base(maps_text: str, exe_path: str, min_vaddr: int = 0) -> int | None:
    """Load base of exe_path from /proc/<pid>/maps text, or None if unmapped.

    Pure function: lowest start address among file-backed mappings whose path
    matches exe_path (full path if equal, else same basename), minus min_vaddr.
    Lines that are not mapping lines are skipped.
    """
    base_name = Path(exe_path).name
    starts = []
    for line in maps_text.splitlines():
        parts = line.split(maxsplit=5)
        if len(parts) < 6:
            continue
        path = parts[5]
        start = _MAPS_START.fullmatch(parts[0])
        if start and (path == exe_path or Path(path).name == base_name):
            starts.append(int(start.group(1), 16))
    if not starts:
        return None
    return min(starts) - min_vaddr


def resolve_addr(pid: int, symtab: SymTab, name: str) -> int | None:
    """Runtime address of symbol `name` in process `pid`, or None."""
    sym = symtab.lookup(name)
    if sym is None:
        return None
    exe = str(Path(f"/proc/{pid}/exe").resolve())
    maps_text = Path(f"/proc/{pid}/maps").read_text()
    base = load_base(maps_text, exe, min_load_vaddr(exe))
    if base is None:
        return None
    return base + sym.value


def _type_name(info: int) -> str:
    return {0: "NOTYPE", 1: "OBJECT", 2: "FUNC", 3: "SECTION", 4: "FILE"}.get(
        info & 0xF, str(info & 0xF)
    )


def _main(argv: list[str]) -> int:
    args = [a for a in argv if a != "--objects-only"]
    if len(args) != 2:
        print("usage: elfsym.py <elf-path> <substring> [--objects-only]", file=sys.stderr)
        return 2
    objects_only = "--objects-only" in argv
    root = str(Path(__file__).resolve().parent.parent)
    if root not in sys.path:
        sys.path.insert(0, root)
    from factorio_bot.safepath import NIX_STORE, confine

    symtab = SymTab.load(confine(args[0], NIX_STORE))  # the game binary: repo, cwd or the Nix store
    hits = symtab.search(args[1])
    if objects_only:
        hits = [s for s in hits if s.is_object]
    for s in sorted(hits, key=lambda s: s.name):
        print(f"{s.value:#014x} {s.size:8d} {_type_name(s.info):7s} {s.name}")
    return 0


if __name__ == "__main__":
    sys.exit(_main(sys.argv[1:]))
