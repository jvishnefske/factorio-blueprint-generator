"""The real seed-424242 map and the fresh-game start, as the AZ harness uses them.

The map is the oracle fixture the compiler tests use (tests/data), so the
harness trains and evaluates on exactly the ground the live runs start on.
"""

from __future__ import annotations

import gzip
import json
from pathlib import Path

from live.simworld import SimMap

ROOT = Path(__file__).resolve().parent.parent
FIXTURE = ROOT / "tests" / "data" / "map-424242-r200.json.gz"
#: Per-tile solid ore on the same fresh map (the oracle's ``amount``, tick 32).
ORE_FIXTURE = ROOT / "tests" / "data" / "map-424242-r200-ore.json.gz"
#: What the character really holds on a fresh --create map (read from memory).
START = {"burner-mining-drill": 1, "stone-furnace": 1, "wood": 1}


def real_map(finite: bool = True) -> SimMap:
    """The real map; `finite` adds its per-tile ore (unbounded without it)."""
    raw = json.loads(gzip.decompress(FIXTURE.read_bytes()))
    amounts = {}
    if finite:
        ore = json.loads(gzip.decompress(ORE_FIXTURE.read_bytes()))
        amounts = {(x, y): amount for _name, x, y, amount in ore["amounts"]}
    return SimMap(
        resources={(x, y): name for name, x, y in raw["resources"]},
        water={(x, y) for x, y in raw["water"]},
        trees={(x, y): "tree-01" for x, y in raw["trees"]},
        rocks={(x, y): name for name, x, y in raw["rocks"]},
        amounts=amounts,
    )


#: Game seconds the compiler's own mission (``Compiler(...).compile(through="M3")``, run by
#: SimWorld on this map with finite ore from the fresh-game start kit) needs to finish
#: both M3 technologies (the second finishes at 1999.9 s, the mission ends at 2001.1 s): the
#: baseline every learned plan is compared with.
COMPILER_M3_S = 1999.9
