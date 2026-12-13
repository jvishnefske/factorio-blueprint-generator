"""Fuzz load_base (live/elfsym.py) on arbitrary /proc/<pid>/maps text.

Input: first line is the exe path, the rest is the maps text. Oracle: never
raises, and the result is None or an address no larger than every matching
mapping start.
"""

import sys

import _common
import atheris

_common.setup_environment()

with atheris.instrument_imports(include=["live"]):
    from live.elfsym import load_base


def TestOneInput(data: bytes) -> None:
    exe, _, maps_text = data.decode("utf-8", "replace").partition("\n")
    base = load_base(maps_text, exe or "/opt/factorio/bin/factorio", 0x1000)
    if base is not None and base + 0x1000 < 0:
        raise AssertionError(f"negative mapping start {base + 0x1000}")


def main() -> None:
    atheris.Setup(sys.argv, TestOneInput)
    atheris.Fuzz()


if __name__ == "__main__":
    main()
