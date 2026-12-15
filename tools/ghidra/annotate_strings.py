"""Inline string literals into DecompileNamed.java output.

Ghidra names the binary's local string labels ``.L.str.N`` as ``_L_str_N``. This
rewrites every ``_L_str_N`` (and ``_L_str_N_M``) in the given .c files to
``_L_str_N/*"text"*/`` using the ELF symbol table, so log/error strings can be
read in place. Labels that occur more than once in the symbol table (one per
translation unit) get every candidate, separated by `` | ``.

    python tools/ghidra/annotate_strings.py <elf> <decomp-dir>...
"""

from __future__ import annotations

import mmap
import re
import sys
from collections import defaultdict
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from live.elfsym import SymTab  # noqa: E402

LABEL = re.compile(r"\b_L_str_(\d+)(?:_(\d+))?\b(?!/\*)")


def main(argv: list[str]) -> int:
    from factorio_bot.safepath import NIX_STORE, confine, confined

    elf = confine(argv[1], NIX_STORE)  # the game binary: repo, cwd or the Nix store
    st = SymTab.load(elf)
    with open(elf, "rb") as f:
        m = mmap.mmap(f.fileno(), 0, access=mmap.ACCESS_READ)
        by_name: dict[str, list[str]] = defaultdict(list)
        for s in st.search(".L.str"):
            end = m.find(b"\0", s.value)
            text = m[s.value : min(end, s.value + 160)].decode(errors="replace")
            by_name[s.name].append(text.replace("*/", "*\\/").replace("\n", "\\n"))

    def sub(mo: re.Match) -> str:
        name = ".L.str." + mo.group(1) if not mo.group(2) else f".L.str.{mo.group(1)}"
        cands = by_name.get(name, [])
        if not cands:
            return mo.group(0)
        return f'{mo.group(0)}/*"{" | ".join(cands[:3])}"*/'

    for d in argv[2:]:
        for p in confined(d).glob("*.c"):
            src = p.read_text()
            p.write_text(LABEL.sub(sub, src))
    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv))
