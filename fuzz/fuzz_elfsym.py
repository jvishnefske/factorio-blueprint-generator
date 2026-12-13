"""Fuzz the pure-Python ELF reader (live/elfsym.py) on arbitrary bytes.

Oracles: SymTab.from_file and min_load_vaddr raise only ElfError; a parsed
table answers lookup/search/addr_to_sym consistently.
"""

import contextlib
import io
import sys

import _common
import atheris

_common.setup_environment()

with atheris.instrument_imports(include=["live"]):
    from live.elfsym import ElfError, SymTab, min_load_vaddr


def TestOneInput(data: bytes) -> None:
    with contextlib.suppress(ElfError):
        min_load_vaddr(io.BytesIO(data))
    try:
        table = SymTab.from_file(io.BytesIO(data))
    except ElfError:
        return
    for sym in table.search(""):
        if table.lookup(sym.name) is None:
            raise AssertionError(f"{sym.name!r} listed but not found")
        hit = table.addr_to_sym(sym.value)
        if hit is None or hit[0].value != sym.value or hit[1] != 0:
            raise AssertionError(f"addr_to_sym({sym.value:#x}) -> {hit}")


def main() -> None:
    atheris.Setup(sys.argv, TestOneInput)
    atheris.Fuzz()


if __name__ == "__main__":
    main()
