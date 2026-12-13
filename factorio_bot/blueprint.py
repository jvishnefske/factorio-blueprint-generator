"""Factorio blueprint string codec and blueprint JSON assembly.

A blueprint string is '0' + base64(zlib(json)). Entity positions are entity
*centers* in tiles; a 3x3 machine whose top-left tile is (tx, ty) sits at
(tx + 1.5, ty + 1.5). Directions use the 2.0 sixteen-direction scale:
0=N, 4=E, 8=S, 12=W.
"""

from __future__ import annotations

import base64
import json
import zlib
from dataclasses import dataclass, field
from typing import Any

MAP_VERSION = (2 << 48) | (0 << 32) | (77 << 16)  # 2.0.77

N, E, S, W = 0, 4, 8, 12


@dataclass
class Entity:
    name: str
    x: float  # center, tiles
    y: float
    direction: int = 0
    recipe: str | None = None
    extra: dict[str, Any] = field(default_factory=dict)

    def to_json(self, number: int) -> dict:
        obj: dict[str, Any] = {
            "entity_number": number,
            "name": self.name,
            "position": {"x": self.x, "y": self.y},
        }
        if self.direction:
            obj["direction"] = self.direction
        if self.recipe:
            obj["recipe"] = self.recipe
            obj["recipe_quality"] = "normal"
        obj.update(self.extra)
        return obj


def module_request(modules: list[str]) -> dict:
    """'items' blueprint field requesting these modules into the machine's module slots."""
    by_name: dict[str, list[int]] = {}
    for slot, mod in enumerate(modules):
        by_name.setdefault(mod, []).append(slot)
    return {
        "items": [
            {
                "id": {"name": name},
                "items": {
                    "in_inventory": [{"inventory": 4, "stack": slot, "count": 1} for slot in slots]
                },
            }
            for name, slots in by_name.items()
        ]
    }


def assemble(entities: list[Entity], label: str, icons: list[str]) -> dict:
    return {
        "blueprint": {
            "item": "blueprint",
            "label": label,
            "icons": [
                {"signal": {"name": name}, "index": i + 1} for i, name in enumerate(icons[:4])
            ],
            "entities": [e.to_json(i + 1) for i, e in enumerate(entities)],
            "version": MAP_VERSION,
        }
    }


def assemble_book(blueprints: list[dict], label: str) -> dict:
    """Wrap assembled blueprint dicts (from assemble()) into a blueprint book."""
    return {
        "blueprint_book": {
            "item": "blueprint-book",
            "label": label,
            "blueprints": [{"index": i, **bp} for i, bp in enumerate(blueprints)],
            "active_index": 0,
            "version": MAP_VERSION,
        }
    }


def encode(bp_json: dict) -> str:
    payload = json.dumps(bp_json, separators=(",", ":")).encode()
    return "0" + base64.b64encode(zlib.compress(payload, 9)).decode()


# Largest decompressed blueprint JSON accepted. Real blueprint books are a few
# MB; the bound keeps a small hostile string (a zlib bomb) from inflating to
# gigabytes in memory.
MAX_JSON_BYTES = 64 * 1024 * 1024


def decode(bp_string: str) -> dict:
    """Decode a blueprint string to its JSON object.

    Raises ValueError for anything that is not a version-0 blueprint string
    holding a JSON object, including corrupt base64/zlib data, JSON deeper
    than the interpreter can parse, and JSON larger than MAX_JSON_BYTES.
    """
    if not bp_string or bp_string[0] != "0":
        raise ValueError("unsupported blueprint string version")
    try:
        compressed = base64.b64decode(bp_string[1:])
        inflater = zlib.decompressobj()
        payload = inflater.decompress(compressed, MAX_JSON_BYTES)
    except zlib.error as exc:
        raise ValueError(f"corrupt blueprint string: {exc}") from exc
    if inflater.unconsumed_tail:
        raise ValueError(f"blueprint JSON exceeds {MAX_JSON_BYTES} bytes")
    if not inflater.eof:
        raise ValueError("corrupt blueprint string: truncated zlib stream")
    try:
        data = json.loads(payload)
    except RecursionError as exc:
        raise ValueError("blueprint JSON is nested too deeply") from exc
    if not isinstance(data, dict):
        raise ValueError(f"blueprint JSON is a {type(data).__name__}, not an object")
    return data
