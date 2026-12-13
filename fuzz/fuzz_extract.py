"""Fuzz tools/extract.py extract() on arbitrary JSON data-raw dumps.

Oracle: only ValueError (ExtractError for a mis-shaped dump, ValueError for a
bad energy string) escapes; the result is a dict.
"""

import json
import sys

import _common
import atheris

_common.setup_environment()

with atheris.instrument_imports(include=["extract"]):
    import extract


def TestOneInput(data: bytes) -> None:
    try:
        raw = json.loads(data.decode("utf-8", "replace"))
    except (ValueError, RecursionError):
        return
    if not isinstance(raw, dict):
        return
    try:
        out = extract.extract(raw)
    except ValueError:
        return
    if not isinstance(out, dict):
        raise AssertionError("extract() did not return a dict")


def main() -> None:
    atheris.Setup(sys.argv, TestOneInput)
    atheris.Fuzz()


if __name__ == "__main__":
    main()
