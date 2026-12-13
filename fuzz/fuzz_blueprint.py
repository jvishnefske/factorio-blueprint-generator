"""Fuzz the blueprint string codec and live.bpimport.blueprint_entities.

Byte 0 picks the mode: even -> the rest is a blueprint string as typed;
odd -> the rest is the JSON payload, wrapped as "0" + base64(zlib(...)) so
the fuzzer reaches the JSON and entity handling. Oracles: decode() and
blueprint_entities() raise only ValueError; decode returns a dict that
round-trips through encode().
"""

import base64
import contextlib
import json
import sys
import zlib

import _common
import atheris

_common.setup_environment()

with atheris.instrument_imports(include=["factorio_bot", "live"]):
    from factorio_bot import blueprint
    from live.bpimport import blueprint_entities


def TestOneInput(data: bytes) -> None:
    if not data:
        return
    if data[0] & 1:
        text = "0" + base64.b64encode(zlib.compress(data[1:])).decode()
    else:
        text = data[1:].decode("utf-8", "replace")
    try:
        decoded = blueprint.decode(text)
    except ValueError:
        return
    if not isinstance(decoded, dict):
        raise AssertionError(f"decode returned {type(decoded).__name__}")
    again = blueprint.decode(blueprint.encode(decoded))
    # Compare serialised forms: NaN (which json accepts) is never == itself.
    if json.dumps(again, sort_keys=True) != json.dumps(decoded, sort_keys=True):
        raise AssertionError("encode/decode round trip changed the JSON")
    with contextlib.suppress(ValueError):
        blueprint_entities(text)


def main() -> None:
    atheris.Setup(sys.argv, TestOneInput)
    atheris.Fuzz()


if __name__ == "__main__":
    main()
