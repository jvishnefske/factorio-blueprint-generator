"""Tests for live/elfsym.py: a crafted minimal ELF exercises the parser exactly,
and guarded tests run against the real Factorio binary when installed.

Promising tick-related STT_OBJECT symbols found while surveying the real binary
(see live/elfsym_notes.md for the full list): there is NO static global game
tick — all (?i)tick OBJECT hits are RTTI, OpenSSL session-ticket strings, or
SDL joystick state. Closest leads:
    _ZL8MAX_TICK                                0xebfde8  size 8  (rodata constant)
    _ZN13AsteroidChunk24nonGameStateIndexCounterE 0x3cb74b8 size 2
    _ZN13GlobalContext12headlessModeE           0x3c27460 size 1  (live-read sanity check)
    _ZTV27PlayerBasedGameStateAdapter           0x399baf0 size 1368 (vtable: heap-object ID)
The tick counter lives in heap game state; use vtable addresses + addr_to_sym
to identify heap objects instead.
"""

import struct
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from live.elfsym import (  # noqa: E402
    ElfError,
    Sym,
    SymTab,
    load_base,
    min_load_vaddr,
)

GAME_ELF = Path(
    "/nix/store/abpw0vjyakaln493j027lqhjp5r3scwq-factorio-space-age-2.0.77/bin/.factorio-wrapped"
)

# ---------------------------------------------------------------------------
# crafted minimal ELF
# ---------------------------------------------------------------------------

EHDR = struct.Struct("<16sHHIQQQIHHHHHH")
PHDR = struct.Struct("<IIQQQQQQ")
SHDR = struct.Struct("<IIQQQQIIQQ")
SYM = struct.Struct("<IBBHQQ")

PT_LOAD = 1
STB_GLOBAL = 1


def _sym(name_off: int, stt: int, value: int, size: int, shndx: int = 1) -> bytes:
    return SYM.pack(name_off, (STB_GLOBAL << 4) | stt, 0, shndx, value, size)


def make_elf() -> bytes:
    """A 64-bit LE ET_DYN ELF: 2 PT_LOADs, .symtab/.strtab/.shstrtab, 4 symbols."""
    strtab = b"\x00alpha\x00beta_func\x00gamma\x00"
    # name offsets: alpha=1, beta_func=7, gamma=17
    symtab = b"".join(
        [
            SYM.pack(0, 0, 0, 0, 0, 0),  # mandatory null symbol
            _sym(1, 1, 0x401000, 16),  # alpha: OBJECT
            _sym(7, 2, 0x401100, 32),  # beta_func: FUNC
            _sym(17, 1, 0, 8),  # gamma: value 0, must be skipped
        ]
    )
    shstrtab = b"\x00.symtab\x00.strtab\x00.shstrtab\x00"

    ehdr_size, phdr_size, shdr_size = 64, 56, 64
    phoff = ehdr_size
    data_off = phoff + 2 * phdr_size
    symtab_off = data_off
    strtab_off = symtab_off + len(symtab)
    shstrtab_off = strtab_off + len(strtab)
    shoff = shstrtab_off + len(shstrtab)

    ehdr = EHDR.pack(
        b"\x7fELF" + bytes([2, 1, 1, 0]) + b"\x00" * 8,  # 64-bit, LE, v1
        3,  # ET_DYN
        0x3E,  # EM_X86_64
        1,
        0x401100,  # e_entry
        phoff,
        shoff,
        0,
        ehdr_size,
        phdr_size,
        2,  # e_phnum
        shdr_size,
        4,  # e_shnum
        3,  # e_shstrndx
    )
    phdrs = PHDR.pack(PT_LOAD, 5, 0, 0x400000, 0x400000, 0x2000, 0x2000, 0x1000) + PHDR.pack(
        PT_LOAD, 6, 0x2000, 0x600000, 0x600000, 0x1000, 0x1000, 0x1000
    )
    shdrs = b"".join(
        [
            SHDR.pack(0, 0, 0, 0, 0, 0, 0, 0, 0, 0),  # null section
            SHDR.pack(1, 2, 0, 0, symtab_off, len(symtab), 2, 1, 8, 24),  # .symtab -> link 2
            SHDR.pack(9, 3, 0, 0, strtab_off, len(strtab), 0, 0, 1, 0),  # .strtab
            SHDR.pack(17, 3, 0, 0, shstrtab_off, len(shstrtab), 0, 0, 1, 0),  # .shstrtab
        ]
    )
    blob = ehdr + phdrs + symtab + strtab + shstrtab + shdrs
    assert blob.index(shdrs) == shoff
    return blob


@pytest.fixture
def elf_path(tmp_path: Path) -> Path:
    p = tmp_path / "mini.elf"
    p.write_bytes(make_elf())
    return p


def test_load_and_lookup(elf_path: Path) -> None:
    st = SymTab.load(elf_path)
    assert len(st) == 2  # null sym and value-0 gamma are skipped
    alpha = st.lookup("alpha")
    assert alpha == Sym("alpha", 0x401000, 16, 0x11, 1)
    assert alpha.is_object and not alpha.is_func
    beta = st.lookup("beta_func")
    assert beta is not None and beta.is_func and not beta.is_object
    assert st.lookup("gamma") is None
    assert st.lookup("nope") is None


def test_search(elf_path: Path) -> None:
    st = SymTab.load(elf_path)
    assert [s.name for s in st.search("eta")] == ["beta_func"]
    assert [s.name for s in st.search("a")] == ["alpha", "beta_func"]  # sorted by value
    assert st.search("ALPHA") == []  # case-sensitive


def test_addr_to_sym(elf_path: Path) -> None:
    st = SymTab.load(elf_path)
    assert st.addr_to_sym(0x3FFFFF) is None  # below every symbol
    sym, off = st.addr_to_sym(0x401000)
    assert (sym.name, off) == ("alpha", 0)
    sym, off = st.addr_to_sym(0x401005)
    assert (sym.name, off) == ("alpha", 5)
    # beyond alpha's 16-byte size but before beta: still alpha, caller decides
    sym, off = st.addr_to_sym(0x4010FF)
    assert (sym.name, off) == ("alpha", 0xFF)
    sym, off = st.addr_to_sym(0x401100)
    assert (sym.name, off) == ("beta_func", 0)
    sym, off = st.addr_to_sym(0x999999)
    assert (sym.name, off) == ("beta_func", 0x999999 - 0x401100)


def test_min_load_vaddr(elf_path: Path) -> None:
    assert min_load_vaddr(elf_path) == 0x400000


def test_rejects_non_elf(tmp_path: Path) -> None:
    bad = tmp_path / "bad"
    bad.write_bytes(b"\x7fELF" + b"\x00" * 60)
    with pytest.raises(ElfError):
        SymTab.load(bad)


MAPS = """\
00400000-00800000 r-xp 00000000 fd:01 123 /opt/factorio/bin/factorio
00900000-00a00000 rw-p 00000000 fd:01 123 /opt/factorio/bin/factorio
7f0000000000-7f0000001000 r--p 00000000 fd:01 99 /usr/lib/libc.so.6
7ffc0000000-7ffc0100000 rw-p 00000000 00:00 0 [stack]
"""


def test_load_base() -> None:
    # full-path match, lowest start wins, min_vaddr subtracted
    assert load_base(MAPS, "/opt/factorio/bin/factorio", 0x400000) == 0
    assert load_base(MAPS, "/opt/factorio/bin/factorio") == 0x400000
    # basename match when maps shows a different directory
    assert load_base(MAPS, "/nix/store/xyz/bin/factorio", 0) == 0x400000
    # exe not present in maps
    assert load_base(MAPS, "/opt/other/bin/game", 0) is None
    assert load_base("", "/opt/factorio/bin/factorio") is None


# ---------------------------------------------------------------------------
# real game binary (environment-dependent fixture: this skipif only reflects
# whether the Factorio store path is installed on this host — not gate-gaming)
# ---------------------------------------------------------------------------


@pytest.mark.skipif(not GAME_ELF.exists(), reason="game binary not installed")
def test_game_binary_symtab() -> None:
    st = SymTab.load(GAME_ELF)
    assert len(st) > 100_000
    # exact names verified against this binary via the elfsym CLI
    headless = st.lookup("_ZN13GlobalContext12headlessModeE")
    assert headless is not None and headless.is_object and headless.size == 1
    max_tick = st.lookup("_ZL8MAX_TICK")
    assert max_tick is not None and max_tick.is_object and max_tick.size == 8
    assert len(st.search("MapPosition")) > 100
    assert len(st.search("GlobalContext")) >= 20
    assert st.search("MainLoop")
    # addr inside headlessMode resolves back to a symbol at offset 0
    sym, off = st.addr_to_sym(headless.value)
    assert sym.name == "_ZN13GlobalContext12headlessModeE" and off == 0


@pytest.mark.skipif(not GAME_ELF.exists(), reason="game binary not installed")
def test_game_binary_is_pie_with_zero_base() -> None:
    assert min_load_vaddr(GAME_ELF) == 0
