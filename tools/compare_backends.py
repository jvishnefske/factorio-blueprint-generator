"""Diff the outcomes of one mission on SimWorld, the headless backend and a GUI run.

Inputs are the files the runs leave behind:

- ``--sim`` / ``--headless``: ``{"report": RunReport.as_dict(), "final": WorldView.as_dict(),
  "game_seconds": ...}`` as written by ``python live/headless_run.py --out``
  (see live/HEADLESSBACKEND.md), one per backend;
- ``--journal``: a GUI run's ``journal.jsonl`` (one JSON line per verified step).

For every step it compares status and the observed inventory delta (what was
crafted, mined, placed, consumed), and for a pair of final worlds the research,
the entities and the production statistics. Differences are the finding: each
one is a place where the idealised model and the real engine disagree.

Usage::

    python tools/compare_backends.py --sim s.json --headless h.json [--journal j.jsonl]
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path


def load_report(path: str) -> dict:
    return json.loads(Path(path).read_text())


def load_journal(path: str) -> dict[str, dict]:
    """The last journal entry per step id."""
    steps: dict[str, dict] = {}
    for line in Path(path).read_text().splitlines():
        line = line.strip()
        if line:
            entry = json.loads(line)
            steps[entry["step"]] = entry
    return steps


def steps_of(report: dict) -> dict[str, dict]:
    return {s["step"]: s for s in report["report"]["steps"]}


def inv_delta(step: dict) -> dict[str, int]:
    return dict(step.get("delta", {}).get("inventory", {}))


def entity_delta_names(step: dict) -> dict[str, list[str]]:
    out = {}
    for kind, ents in step.get("delta", {}).get("entities", {}).items():
        out[kind] = sorted(e["name"] for e in ents)
    return out


def diff_steps(a: dict[str, dict], b: dict[str, dict], names=("a", "b")) -> list[dict]:
    """Per-step differences in status, inventory delta and entity delta."""
    rows = []
    for step_id in a:
        if step_id not in b:
            continue
        sa, sb = a[step_id], b[step_id]
        problems = {}
        if sa["status"] != sb["status"]:
            problems["status"] = (sa["status"], sb["status"])
        if inv_delta(sa) != inv_delta(sb):
            problems["inventory"] = (inv_delta(sa), inv_delta(sb))
        if entity_delta_names(sa) != entity_delta_names(sb):
            problems["entities"] = (entity_delta_names(sa), entity_delta_names(sb))
        if problems:
            rows.append({"step": step_id, "kind": sa["kind"], **problems})
    return rows


def final_diff(sim: dict, headless: dict) -> dict:
    a, b = sim["final"], headless["final"]
    out: dict = {}
    for key in ("inventory",):
        if a[key] != b[key]:
            out[key] = {
                k: (a[key].get(k, 0), b[key].get(k, 0))
                for k in sorted(set(a[key]) | set(b[key]))
                if a[key].get(k, 0) != b[key].get(k, 0)
            }
    ra, rb = set(a["researched"] or []), set(b["researched"] or [])
    if ra != rb:
        out["researched"] = {"only_sim": sorted(ra - rb), "only_headless": sorted(rb - ra)}
    for key in ("researching", "rockets_launched"):
        if a[key] != b[key]:
            out[key] = (a[key], b[key])

    def built(world: dict) -> dict[tuple, dict]:
        return {
            (e["name"], round(e["x"], 1), round(e["y"], 1)): e
            for e in world["entities"]
            if e.get("status") != "natural" and not e["name"].endswith("-ghost")
        }

    ea, eb = built(a), built(b)
    if set(ea) != set(eb):
        out["entities"] = {
            "only_sim": sorted(set(ea) - set(eb)),
            "only_headless": sorted(set(eb) - set(ea)),
        }
    machines = {}
    for key in sorted(set(ea) & set(eb)):
        if ea[key].get("recipe") != eb[key].get("recipe"):
            machines[str(key)] = ("recipe", ea[key].get("recipe"), eb[key].get("recipe"))
    if machines:
        out["entity_recipes"] = machines
    pa, pb = a.get("production") or {}, b.get("production") or {}
    prod = {
        k: (round(pa.get(k, 0.0), 1), round(pb.get(k, 0.0), 1))
        for k in sorted(set(pa) | set(pb))
        if abs(pa.get(k, 0.0) - pb.get(k, 0.0)) > 0.5
    }
    if prod:
        out["production"] = prod
    return out


def timing(sim: dict, headless: dict) -> list[tuple]:
    """Game seconds per step on both backends, biggest disagreements first."""
    a, b = steps_of(sim), steps_of(headless)
    rows = [(sid, a[sid]["kind"], a[sid]["duration"], b[sid]["duration"]) for sid in a if sid in b]
    return sorted(rows, key=lambda r: -abs(r[2] - r[3]))


def main(argv: list[str] | None = None) -> int:
    import tempfile

    from factorio_bot.safepath import SCRATCH_ROOT, confined

    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--sim", required=True)
    ap.add_argument("--headless", required=True)
    ap.add_argument("--journal", help="a GUI run's journal.jsonl")
    ap.add_argument("--top", type=int, default=12, help="timing rows to show")
    args = ap.parse_args(argv)

    sim_path = confined(args.sim, SCRATCH_ROOT, tempfile.gettempdir())
    head_path = confined(args.headless, SCRATCH_ROOT, tempfile.gettempdir())
    sim, head = load_report(str(sim_path)), load_report(str(head_path))
    ss, hs = steps_of(sim), steps_of(head)
    print(f"sim:      {sim['report']['counts']} game {sim.get('game_seconds', 0):.0f}s")
    print(f"headless: {head['report']['counts']} game {head.get('game_seconds', 0):.0f}s")

    print("\n== per-step status / inventory / entity differences: sim vs headless ==")
    rows = diff_steps(ss, hs)
    for row in rows:
        print(json.dumps(row))
    print(f"({len(rows)} of {len(set(ss) & set(hs))} compared steps differ)")

    print("\n== final worlds ==")
    print(json.dumps(final_diff(sim, head), indent=1, default=str))

    print(f"\n== the {args.top} steps whose game time differs most (sim s, headless s) ==")
    for sid, kind, a, b in timing(sim, head)[: args.top]:
        print(f"{sid:36s} {kind:14s} {a:9.1f} {b:9.1f}")

    if args.journal:
        journal_path = confined(args.journal, SCRATCH_ROOT, tempfile.gettempdir())
        gui = load_journal(str(journal_path))
        print("\n== headless vs the GUI run's journal (what was crafted / placed / consumed) ==")
        rows = diff_steps(hs, gui)
        for row in rows:
            print(json.dumps(row))
        print(f"({len(rows)} of {len(set(hs) & set(gui))} compared steps differ)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
