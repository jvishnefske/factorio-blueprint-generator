"""Compare the build-order front-ends in the simulator, same map: default vs LP.

    python live/bench_planner.py [--through M10] [--out DIR] [--ore iron-ore=600,...]

Runs ``speedrun.py sim`` once per planner (in parallel, one process each),
then prints the table live/PROGRESS.md records: game time at M3/M5/M8 and at
the rocket, walking seconds and hand-craft seconds, and whether every step
verified. ``--ore`` gives the model map finite ore (per-tile base amounts).
"""

from __future__ import annotations

import argparse
import json
import re
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
PLANNERS = ("default", "lp")
#: Where the bench writes when no --out is given (git-ignored).
DEFAULT_OUT = ROOT / "live" / "runs" / "bench-planner"
#: The resource patches of the model map (SimMap.nauvis_like); --ore names one.
MODEL_RESOURCES = ("iron-ore", "copper-ore", "coal", "stone", "crude-oil")
_MILESTONE_RE = re.compile(r"M(\d{1,2})")
_ORE_PART_RE = re.compile(r"\s*([a-z-]+)\s*=\s*(\d{1,9})\s*")


def milestone_arg(through: str) -> str:
    """A milestone name (M1..M10) rebuilt from its number; ValueError otherwise."""
    m = _MILESTONE_RE.fullmatch(through.strip())
    if m is None or not 1 <= int(m.group(1)) <= 10:
        raise ValueError(f"--through must be a milestone M1..M10, not {through!r}")
    return f"M{int(m.group(1))}"


def ore_arg(spec: str) -> str:
    """An --ore spec rebuilt from the model map's resource names and integers.

    Every name must be one of `MODEL_RESOURCES` (any other had no effect on
    the model map anyway); the result holds only those names and numbers.
    """
    parts = []
    for part in spec.split(","):
        m = _ORE_PART_RE.fullmatch(part)
        if m is None:
            raise ValueError(f"--ore parts look like iron-ore=600, not {part!r}")
        name = next((r for r in MODEL_RESOURCES if r == m.group(1)), None)
        if name is None:
            raise ValueError(f"--ore: {m.group(1)!r} is not one of {', '.join(MODEL_RESOURCES)}")
        parts.append(f"{name}={int(m.group(2))}")
    return ",".join(parts)


def report_name(planner: str) -> str:
    """The report file a planner's sim writes, relative to the output directory."""
    if planner not in PLANNERS:
        raise ValueError(f"unknown planner {planner!r}")
    return f"{PLANNERS[PLANNERS.index(planner)]}.json"


def sim_command(planner: str, through: str, ore: str | None, calibrated: bool = False) -> list[str]:
    """The child's argv.

    The child runs with the output directory as its working directory, so the report argument
    is a bare file name built from the planner allowlist, never a path from the command line.
    """
    name = report_name(planner)
    cmd = [
        sys.executable,
        str(ROOT / "live" / "speedrun.py"),
        "sim",
        "--through",
        milestone_arg(through),
        "--planner",
        PLANNERS[PLANNERS.index(planner)],
        "--report",
        name,
    ]
    if ore:
        cmd += ["--ore", ore_arg(ore)]
    if calibrated:
        cmd += ["--calibrated"]
    return cmd


def checkpoint_times(steps: list[dict]) -> dict[str, float]:
    """Game time at each milestone's last verified checkpoint.

    The engine's step durations are on the world's clock and nothing runs
    between steps, so their running sum is the game time. A checkpoint, not
    "the last step tagged M8", is the milestone: the default compiler keeps
    tagging the mall M8 after blue science is automated, the LP front-end
    does not, and a failed run's last step is just where it stopped.
    """
    clock = 0.0
    out: dict[str, float] = {}
    for step in steps:
        clock += float(step.get("duration", 0.0))
        if step.get("kind") == "checkpoint" and step.get("status") == "verified":
            out[step.get("milestone", "")] = round(clock, 1)
    return out


def row(planner: str, report: dict) -> dict:
    stats = report.get("stats", {})
    ends = checkpoint_times(report["report"].get("steps", []))
    counts = report["report"]["counts"]
    return {
        "planner": planner,
        "M3": ends.get("M3"),
        "M5": ends.get("M5"),
        "M8": ends.get("M8"),
        "rocket": ends.get("M10") if report.get("rockets_launched") else None,
        "walk_s": stats.get("walk_s"),
        "hand_craft_s": stats.get("hand_craft_s"),
        "verified": counts.get("verified", 0),
        "failed": counts.get("failed", 0),
        "aborted_at": report["report"].get("aborted_at"),
    }


def table(rows: list[dict]) -> str:
    def fmt(v):
        return "-" if v is None else (f"{v:.0f}" if isinstance(v, float) else str(v))

    cols = [
        "planner",
        "M3",
        "M5",
        "M8",
        "rocket",
        "walk_s",
        "hand_craft_s",
        "verified",
        "failed",
        "aborted_at",
    ]
    out = ["| " + " | ".join(cols) + " |", "|" + "---|" * len(cols)]
    out += ["| " + " | ".join(fmt(r[c]) for c in cols) + " |" for r in rows]
    return "\n".join(out)


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--through", default="M10")
    ap.add_argument("--out", default=str(DEFAULT_OUT), help="output directory (repo or cwd)")
    ap.add_argument("--ore", help="finite ore on the model map, e.g. iron-ore=600,copper-ore=600")
    ap.add_argument(
        "--calibrated", action="store_true", help="live-calibrated timings (live/CALIBRATION.md)"
    )
    args = ap.parse_args(argv)
    from factorio_bot.safepath import confined

    out = confined(args.out)
    through = milestone_arg(args.through)
    ore = ore_arg(args.ore) if args.ore else None
    out.mkdir(parents=True, exist_ok=True)
    procs = {}
    for planner in PLANNERS:
        report = out / report_name(planner)
        log = (out / f"{planner}.log").open("w")
        procs[planner] = (
            subprocess.Popen(
                sim_command(planner, through, ore, args.calibrated),
                cwd=out,
                stdout=log,
                stderr=subprocess.STDOUT,
            ),
            report,
        )
    rows = []
    for planner, (proc, report) in procs.items():
        proc.wait()
        if report.exists():
            rows.append(row(planner, json.loads(report.read_text())))
        else:
            rows.append({"planner": planner, "aborted_at": f"no report (exit {proc.returncode})"})
            for key in ("M3", "M5", "M8", "rocket", "walk_s", "hand_craft_s", "verified", "failed"):
                rows[-1][key] = None
    text = table(rows)
    print(text)
    (out / "table.md").write_text(text + "\n")
    return 0


if __name__ == "__main__":
    sys.exit(main())
