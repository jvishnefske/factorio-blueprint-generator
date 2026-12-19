"""Race mode: N bots on N mirrored spawns of one map, outcome = relative (who wins).

`live/scenarios/race/control.lua` is a plain scenario (no mod, no console); this module
renders it for N / goal / time limit, boots a pristine server on it, and parses its result
line. See docs/RACE.md for the design and the audit.
"""

from __future__ import annotations

import json
import re
from pathlib import Path

SCENARIO_DIR = Path(__file__).parent / "scenarios" / "race"
SPACING = 1024  # keep equal to the Lua constant
RESULT_RE = re.compile(r"RACE_RESULT (\{.*\})")
MIRROR_RE = re.compile(r"RACE_MIRROR (\{.*\})")


def spawn_pos(slot: int) -> tuple[float, float]:
    """Where slot `slot` (1-based) spawns; also the ServerState character hint."""
    return ((slot - 1) * SPACING, 0.0)


def render_scenario(dest: Path, n: int, goal: str = "automation", limit_ticks: int = 216000) -> Path:
    """Write the scenario into `dest` (a ``<write-data>/scenarios/race`` dir)."""
    if n < 2:
        raise ValueError("a race needs at least two spawns")
    if not re.fullmatch(r"[a-z0-9-]+", goal):
        raise ValueError(f"bad technology name {goal!r}")
    dest.mkdir(parents=True, exist_ok=True)
    src = (SCENARIO_DIR / "control.lua").read_text()
    for key, val in (("N", str(n)), ("GOAL", f'"{goal}"'), ("LIMIT", str(int(limit_ticks)))):
        src, hit = re.subn(rf"^(local {key} = ).*?( -- @{key})$", rf"\g<1>{val}\g<2>", src, flags=re.M)
        if hit != 1:
            raise RuntimeError(f"scenario template lost its @{key} line")
    (dest / "control.lua").write_text(src)
    (dest / "description.json").write_text((SCENARIO_DIR / "description.json").read_text())
    return dest


def parse_result(log_text: str) -> dict | None:
    """The race result from server stdout, or None while the race runs."""
    m = RESULT_RE.search(log_text)
    return json.loads(m.group(1)) if m else None


def mirror_ok(log_text: str) -> bool:
    """True when the scenario verified every spawn holds the same resource totals."""
    m = MIRROR_RE.search(log_text)
    return bool(m and json.loads(m.group(1)).get("ok"))


def outcome(result: dict, slot: int) -> float:
    """Relative outcome for `slot`: +1 win, -1 loss, 0 draw (value target for self-play)."""
    w = result.get("winner")
    return 0.0 if w is None else (1.0 if w == slot else -1.0)
