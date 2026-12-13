"""Fuzz the energy-string parsers: factorio_bot.solver.parse_energy and
tools/extract.py's _watts/_joules.

Oracles: only ValueError escapes and every returned value is a finite float.
"""

import math
import sys

import _common
import atheris

_common.setup_environment()

with atheris.instrument_imports(include=["factorio_bot", "extract"]):
    import extract

    from factorio_bot.solver import parse_energy


def TestOneInput(data: bytes) -> None:
    text = data.decode("utf-8", "replace")
    for parse in (parse_energy, extract._watts, extract._joules):
        try:
            value = parse(text)
        except ValueError:
            continue
        if not math.isfinite(value):
            raise AssertionError(f"{parse.__name__}({text!r}) -> {value}")


def main() -> None:
    atheris.Setup(sys.argv, TestOneInput)
    atheris.Fuzz()


if __name__ == "__main__":
    main()
