"""Determinism evidence: compare what two runs of the same job left behind.

``compare(job_dir_a, job_dir_b)`` diffs the final world (tick, every entity with
its position, direction, recipe and contents, the character's inventory and
position, research) and every step's journal outcome (status, verdict and the
game ticks at its first and last look). An empty list means the two runs are
identical by every measure the engine records. ``python -m live.orch.verify A B``.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

#: Journal fields that must agree step by step (wall time `t`/`duration` may not).
STEP_FIELDS = ("status", "verdict", "tick0", "tick1", "attempts", "delta")


def _final(job_dir: Path) -> dict:
    return json.loads((Path(job_dir) / "final.json").read_text())


def _journal(job_dir: Path) -> dict[str, dict]:
    out: dict[str, dict] = {}
    path = Path(job_dir) / "journal.jsonl"
    for line in path.read_text().splitlines() if path.exists() else []:
        try:
            entry = json.loads(line)
        except json.JSONDecodeError:
            continue
        out[entry["step"]] = entry
    return out


def _entity_key(e: dict) -> tuple:
    return (e.get("name"), e.get("x"), e.get("y"))


def compare(a: Path | str, b: Path | str) -> list[str]:
    """Differences between two job directories' final worlds and journals."""
    diffs: list[str] = []
    fa, fb = _final(Path(a)), _final(Path(b))
    for key in sorted(set(fa) | set(fb)):
        if key == "entities":
            continue
        if fa.get(key) != fb.get(key):
            diffs.append(f"final.{key}: {fa.get(key)!r} != {fb.get(key)!r}")
    ea = {_entity_key(e): e for e in fa.get("entities", [])}
    eb = {_entity_key(e): e for e in fb.get("entities", [])}
    for k in sorted(ea.keys() - eb.keys(), key=str):
        diffs.append(f"entity only in A: {k}")
    for k in sorted(eb.keys() - ea.keys(), key=str):
        diffs.append(f"entity only in B: {k}")
    for k in sorted(ea.keys() & eb.keys(), key=str):
        if ea[k] != eb[k]:
            diffs.append(f"entity {k}: {ea[k]} != {eb[k]}")
    ja, jb = _journal(Path(a)), _journal(Path(b))
    for sid in sorted(ja.keys() ^ jb.keys()):
        diffs.append(f"step {sid} only in {'A' if sid in ja else 'B'}")
    for sid in sorted(ja.keys() & jb.keys()):
        for f in STEP_FIELDS:
            if ja[sid].get(f) != jb[sid].get(f):
                diffs.append(f"step {sid}.{f}: {ja[sid].get(f)!r} != {jb[sid].get(f)!r}")
    return diffs


def summary(job_dir: Path | str) -> dict:
    """Final tick, entity count, inventory size and step-status counts of a job."""
    final = _final(Path(job_dir))
    statuses: dict[str, int] = {}
    for entry in _journal(Path(job_dir)).values():
        statuses[entry["status"]] = statuses.get(entry["status"], 0) + 1
    return {
        "tick": final.get("tick"),
        "entities": len(final.get("entities", [])),
        "inventory_items": sum((final.get("inventory") or {}).values()),
        "steps": statuses,
    }


def main(argv: list[str] | None = None) -> int:
    import tempfile

    from factorio_bot.safepath import SCRATCH_ROOT, confined

    argv = sys.argv[1:] if argv is None else argv
    if len(argv) != 2:
        print("usage: python -m live.orch.verify JOB_DIR_A JOB_DIR_B", file=sys.stderr)
        return 2
    dir_a = confined(argv[0], SCRATCH_ROOT, tempfile.gettempdir())
    dir_b = confined(argv[1], SCRATCH_ROOT, tempfile.gettempdir())
    diffs = compare(dir_a, dir_b)
    print(json.dumps({"a": summary(dir_a), "b": summary(dir_b)}, indent=1))
    if not diffs:
        print("IDENTICAL")
        return 0
    print(f"{len(diffs)} differences:")
    for d in diffs[:200]:
        print("  " + d)
    return 1


if __name__ == "__main__":
    sys.exit(main())
