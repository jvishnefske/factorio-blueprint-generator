"""Correlate, calibrate and validate the simulator against live runs.

    python -m live.calibrate                  # recompute the tables from the run dirs
    python -m live.calibrate --fit            # refit on the training runs, rewrite the constants
    python -m live.calibrate --runs DIR ...   # other run roots

Every planning decision is made in the simulator (live/simworld.py), so how far
its clock is from the game's is measured here, not assumed:

1. **Data.** A live run directory has the mission it executed (``mission.json``),
   the map it ran on (``map.json``), the starting inventory and pose
   (``run.log``), one journal line per step (kind, params, wall ``duration``,
   attempts, verdict; game ticks ``tick0``/``tick1`` since commit 82ca9a9) and
   the milestone ticks (``report.json``). Older journals have no ticks: the
   game time of a step is then interpolated inside the ten-step blocks whose
   end ticks ``run.log``'s progress lines give (:func:`live_game_seconds`).
2. **Pairing.** The run's *own* mission is replayed through the simulator on the
   run's own map (:func:`replay`), so every step pairs by id even though the
   compiler has changed between runs.
3. **Correlation** per action kind and per milestone (:func:`kind_table`,
   :func:`milestone_table`).
4. **Calibration** (:func:`fit`): the live game time of a step is modelled as
   ``b * physics + S * a (+ c)``. ``physics`` is the simulator's idealised game
   time for the action (straight-line walk, recipe mining/crafting time),
   ``S`` the run's game speed (1, or about 9 in ``--fast 10``), ``a`` the wall
   seconds of clicks and read-backs per step and ``c`` a game-time latency
   (the autosave a research step waits for). Fitted on the training runs only;
   the held-out runs are split by run, never by step (:data:`SPLIT`).
5. **Validation.** The calibrated simulator replays every run again, and the
   held-out error is reported against stated tolerances
   (live/data/sim-calibration.json ``tolerances``; tests/test_calibration.py).
"""

from __future__ import annotations

import argparse
import ast
import copy
import dataclasses
import gzip
import json
import math
import re
import subprocess
import sys
from collections import defaultdict
from dataclasses import dataclass, field
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:  # pragma: no cover - only when run as a script
    sys.path.insert(0, str(ROOT))

from live.engine import VERIFIED, Engine  # noqa: E402
from live.mission import Mission  # noqa: E402
from live.simworld import CALIBRATION_FILE, Calibration, SimMap, SimWorld  # noqa: E402

#: The scratch tree live runs are recorded under; --runs/--lp-report may point into it.
SCRATCH_ROOT = Path.home() / ".hermes" / "cache" / "scratch"
RUN_ROOTS = (
    SCRATCH_ROOT / "fbot" / "runs",
    SCRATCH_ROOT / "fbot-stream-runs",
)
OUT_DIR = ROOT / "live" / "runs" / "calibration"
DATASET = OUT_DIR / "dataset.json.gz"

#: Which runs train the constants and which validate them. By run, never by
#: step: steps of one run share a map, a code revision and a host load, so a
#: step split would leak. Both splits hold speed-1 and --fast 10 runs.
SPLIT: dict[str, str] = {
    "run-20261212-095604": "train",
    "run-20261212-102914": "train",
    "run-20261212-112517": "train",
    "run-20261212-201444": "train",
    "run-20261212-204422": "train",
    "run-20261212-205503": "train",
    "run-20261212-204425": "heldout",
    "run-20261212-202530": "heldout",
    "run-20261213-185048": "heldout",
}

#: Runs in SPLIT whose directory and archive are both gone (their rows were in
#: earlier commits of the dataset; the constants are fitted without them).
LOST: dict[str, str] = {
    "run-20261212-194009": "the stream run's directory (~/.hermes/cache/scratch/fbot-stream-runs) "
    "was deleted outside this work on 2026-12-13, before the archive existed",
}

#: Runs left out, and why (anything not in SPLIT or here is reported as unknown).
EXCLUDED: dict[str, str] = {
    "run-20261211-142736": "no journal",
    "run-20261211-143212": "no journal",
    "run-20261211-144236": "old GUI pauses (before 2130308); aborted at step 1",
    "run-20261211-145154": "old GUI pauses (before 2130308); aborted in M1",
    "run-20261211-152500": "old GUI pauses (before 2130308)",
    "run-20261211-154901": "old GUI pauses (before 2130308); xdotool 15 s pointer stall",
    "run-20261212-003245": "old GUI pauses (before 2130308); aborted in M1",
    "run-20261212-010025": "old GUI pauses (before 2130308)",
    "run-20261212-011923": "old GUI pauses (before 2130308); --vision-check",
    "run-20261212-081851": "old GUI pauses (before 2130308)",
    "run-20261212-165128": "resumed from an autosave: no start state to replay from",
    "run-20261212-193710": "no journal",
    "run-20261212-193756": "fast mode, aborted in M1 on the drop-key bug (fixed in 8e1e851)",
    "run-20261212-200208": "fast mode, aborted in M1 on the recipe race (fixed in 70b19f2)",
}

#: Model terms per step kind (see the module docstring). ``phys``: the
#: simulator's physics seconds, fitted factor (kinds without it keep the
#: simulator's own action time at factor 1); ``S``: wall overhead at game
#: speed S; ``one``: a game-time latency.
#: Every kind is fitted twice, on speed-1 runs and on --fast runs (a fast run's
#: actions spend more wall time each), except research (too few steps: its
#: latency and GUI time are fitted on both modes at once).
TERMS: dict[str, tuple[str, ...]] = {
    "walk": ("phys", "S"),
    "mine_resource": ("phys", "S"),
    "craft": ("phys", "S"),
    "mine": ("S",),
    "place": ("S",),
    "rotate": ("S",),
    "take": ("S",),
    "checkpoint": ("S",),
    "set_recipe": ("S",),
    "insert": ("S",),
    "research": ("S", "one"),
}
#: Kinds whose time comes out of the factory model (not fitted per step).
ENDOGENOUS = ("wait",)
#: What the simulator does not model at all, listed in every report.
NOT_MODELLED = (
    "belts, inserters and pipes: logistics are an ideal shared pool (live/SPEEDRUN.md); "
    "nothing past M3 has a live run with a mission that ran to its end, so M5+ is unvalidated",
    "retries and supervisor recoveries: only their average cost per kind is in the constants",
    "game freezes (autosaves, the technology screen): wall time with no game ticks",
    "the boot and sensor locks before the first step (game ticks before step 1)",
    "set_recipe, stamp and launch: no live data (no run got past M3 with one); "
    "they keep the default 0.2 s overhead",
)
GAME_SPEED_KEY = "fast"
CALIBRATION_MD = ROOT / "live" / "CALIBRATION.md"
TABLES_BEGIN = "<!-- calibrate:tables:begin (python -m live.calibrate rewrites this) -->"
TABLES_END = "<!-- calibrate:tables:end -->"

#: The gate (tests/test_calibration.py), on the held-out runs and the calibrated
#: simulator. Set 2026-12-13 from the first held-out errors (M1 +6..+8 % at
#: speed 1 and -11 % at --fast 10, M2 within 3.1 %, M3 -5.1..+1.5 %, all steps
#: -0.7 %) with a margin for run-to-run spread; a refit keeps them.
DEFAULT_TOLERANCES = {
    "milestone_err_pct": {"M1": 15.0, "M2": 10.0, "M3": 10.0},
    "step_total_err_pct": 5.0,
    "kind_total_err_pct": {
        "walk": 10.0,
        "mine_resource": 10.0,
        "craft": 10.0,
        "insert": 15.0,
        "place": 15.0,
        "take": 15.0,
        "wait": 15.0,
    },
}


# -- 1. live data -----------------------------------------------------------


@dataclass
class LiveRun:
    run_id: str
    path: Path
    speed: float  # effective game speed: 1, or achieved UPS / 60 in fast mode
    fast: int | None
    commit: str | None
    milestone_ticks: dict[str, int]
    entries: list[dict]  # journal lines, in order
    anchors: list[tuple[int, int]]  # (verified steps so far, game tick)
    start_inventory: dict[str, int]
    start_pose: tuple[float, float]
    has_ticks: bool = False
    mission_ids: frozenset[str] | None = None  # None: every journal line is a mission step
    start_tick: float | None = None  # game tick at the first step's first look
    game_s: list[float] = field(default_factory=list)  # per entry


PROGRESS_RE = re.compile(r"\[progress\] (?:MILESTONE )?.*?(\d+)/\d+ steps verified.*tick (\d+)")
INVENTORY_RE = re.compile(r"starting inventory, from memory: (\{.*\})")
POSE_RE = re.compile(r"pose from the character entity: \(([-\d.e]+), ([-\d.e]+)\)")


def parse_anchors(log_text: str) -> list[tuple[int, int]]:
    """(verified step count, tick) from run.log's progress lines, in order."""
    out: list[tuple[int, int]] = []
    for line in log_text.splitlines():
        m = PROGRESS_RE.search(line)
        if m and "MILESTONE" not in line:
            pair = (int(m.group(1)), int(m.group(2)))
            if not out or pair != out[-1]:
                out.append(pair)
    return out


def load_run(path: Path, mission_ids=None) -> LiveRun:
    """A run from its directory, or from its archive in the repo (:func:`archive_run`).

    `mission_ids`: the mission's step ids, so supervisor repair steps (journaled
    under other ids, never counted in run.log's progress) stay out of the count.
    """
    if path.is_file():
        raw = json.loads(gzip.decompress(path.read_bytes()))
        return build_run(
            raw["run"], path, raw["report"], raw["run_log"], raw["journal"], mission_ids
        )
    report = json.loads((path / "report.json").read_text())
    log_text = (path / "run.log").read_text() if (path / "run.log").exists() else ""
    entries = []
    for line in (path / "journal.jsonl").read_text().splitlines():
        try:
            entries.append(json.loads(line))
        except json.JSONDecodeError:  # a half-written last line
            continue
    return build_run(path.name, path, report, log_text, entries, mission_ids)


def build_run(
    run_id: str,
    path: Path,
    report: dict,
    log_text: str,
    entries: list,
    mission_ids=None,
) -> LiveRun:
    fast = report.get(GAME_SPEED_KEY)
    speed = 1.0
    if fast:
        ups = (report.get("fast_mode") or {}).get("achieved_ups")
        speed = float(ups) / 60.0 if ups else float(fast)
    inv = INVENTORY_RE.search(log_text)
    pose = POSE_RE.search(log_text)
    run = LiveRun(
        run_id=run_id,
        path=path,
        speed=speed,
        fast=fast,
        commit=report.get("git_commit"),
        milestone_ticks={k: int(v) for k, v in (report.get("milestone_ticks") or {}).items()},
        entries=entries,
        anchors=parse_anchors(log_text),
        start_inventory=ast.literal_eval(inv.group(1)) if inv else {},
        start_pose=(float(pose.group(1)), float(pose.group(2))) if pose else (0.0, 0.0),
        # A step the supervisor accepted without running it has no ticks;
        # one such line must not turn the whole run into a block estimate.
        has_ticks=any("tick0" in e for e in entries),
        mission_ids=None if mission_ids is None else frozenset(mission_ids),
    )
    run.game_s, run.start_tick = live_game_seconds(run)
    return run


#: What an archived run keeps of its journal lines (the deltas list every tree).
ARCHIVE_KEYS = ("step", "kind", "status", "attempts", "duration", "milestone", "tick0", "tick1")
ARCHIVE_REPORT_KEYS = ("fast", "fast_mode", "git_commit", "milestone_ticks", "wall_seconds")


def archive_run(path: Path, dest: Path) -> Path:
    """What calibration needs of a run directory, small enough for the repo.

    Run directories are scratch and do get deleted (the stream run of
    2026-12-12 vanished during this work); the archive keeps the dataset
    reproducible. The map is not kept: the seed-424242 fixture
    (tests/data/map-424242-r200.json.gz) replays every archived run's steps
    identically to its own map.json (checked for all ten, both clocks).
    """
    run = load_run(path)
    report = json.loads((path / "report.json").read_text())
    log_lines = [
        line
        for line in (path / "run.log").read_text().splitlines()
        if PROGRESS_RE.search(line) or INVENTORY_RE.search(line) or POSE_RE.search(line)
    ]
    dest.mkdir(parents=True, exist_ok=True)
    out = dest / f"{run.run_id}.json.gz"
    out.write_bytes(
        gzip.compress(
            json.dumps(
                {
                    "run": run.run_id,
                    "report": {k: report[k] for k in ARCHIVE_REPORT_KEYS if k in report},
                    "run_log": "\n".join(log_lines),
                    "journal": [{k: e[k] for k in ARCHIVE_KEYS if k in e} for e in run.entries],
                    "last_step": last_live_step(run, Mission.load(path / "mission.json")),
                    "mission": json.loads((path / "mission.json").read_text()),
                }
            ).encode(),
            mtime=0,
        )
    )
    return out


def live_game_seconds(run: LiveRun) -> tuple[list[float], float | None]:
    """Game seconds per journal entry, and the game tick the mission started at.

    With journal ticks: from one step's first look to the next one's (the gap
    between steps belongs to the step before it). Without: each ten-step block
    between two progress lines gets its exact tick count, shared out over its
    steps in proportion to their wall durations; steps before the first line
    and after the last get the nearest block's ticks per wall second.
    """
    entries = run.entries
    if not entries:
        return [], None
    if run.has_ticks:
        # a line without ticks (an accepted step) starts where the last one ended
        t0: list[float | None] = [e.get("tick0") for e in entries]
        t1: list[float | None] = [e.get("tick1") for e in entries]
        for i in range(len(entries)):
            if t0[i] is None and i > 0:
                t0[i] = t1[i - 1] if t1[i - 1] is not None else t0[i - 1]
        for i in range(len(entries) - 1, -1, -1):
            if t0[i] is None:
                t0[i] = t0[i + 1] if i + 1 < len(entries) else None
            if t1[i] is None:
                t1[i] = t0[i]
        if t0[0] is None:  # pragma: no cover - has_ticks guarantees one tick
            return [0.0] * len(entries), None
        out = []
        for i in range(len(entries)):
            end = t0[i + 1] if i + 1 < len(entries) else t1[i]
            out.append(max(0.0, (end - t0[i]) / 60.0))
        return out, float(t0[0])
    # block interpolation
    verified = 0
    marks: list[tuple[int, int]] = []  # (entry index the block ends at, tick)
    want = dict(run.anchors)
    counted: set[str] = set()
    for i, e in enumerate(entries):
        # run.log counts each mission step once, when it verifies
        if (
            e.get("status") == VERIFIED
            and e["step"] not in counted
            and (run.mission_ids is None or e["step"] in run.mission_ids)
        ):
            counted.add(e["step"])
            verified += 1
            if verified in want and (not marks or marks[-1][1] != want[verified]):
                marks.append((i, want[verified]))
    durations = [float(e.get("duration", 0.0)) for e in entries]
    rates: list[tuple[int, int, float]] = []  # (first, last entry, ticks per wall s)
    prev_i, prev_tick = None, None
    for i, tick in marks:
        if prev_i is not None:
            wall = sum(durations[prev_i + 1 : i + 1])
            rates.append((prev_i + 1, i, (tick - prev_tick) / wall if wall > 0 else 0.0))
        prev_i, prev_tick = i, tick
    if not rates:
        default = 60.0 * run.speed
        return [d * default / 60.0 for d in durations], None
    out = [0.0] * len(entries)
    for first, last, rate in rates:
        for j in range(first, last + 1):
            out[j] = durations[j] * rate / 60.0
    head_rate, tail_rate = rates[0][2], rates[-1][2]
    first_mark = marks[0][0]
    for j in range(0, first_mark + 1):
        out[j] = durations[j] * head_rate / 60.0
    for j in range(marks[-1][0] + 1, len(entries)):
        out[j] = durations[j] * tail_rate / 60.0
    start_tick = marks[0][1] - 60.0 * sum(out[: first_mark + 1])
    return out, start_tick


def run_id_of(path: Path) -> str:
    """A run's id from its directory or its archive file."""
    return path.name.removesuffix(".json.gz")


def discover(roots=RUN_ROOTS, archive: Path | None = None) -> dict[str, Path]:
    """run id -> its directory (journal, report, mission and map), or else its
    archive in the repo (:func:`archive_run`)."""
    found = {}
    if archive is not None and Path(archive).is_dir():
        for path in sorted(Path(archive).glob("run-*.json.gz")):
            found[run_id_of(path)] = path
    for root in roots:
        root = Path(root)
        if not root.is_dir():
            continue
        for path in sorted(root.glob("run-*")):
            need = ("journal.jsonl", "report.json", "mission.json", "map.json")
            if path.is_dir() and all((path / n).exists() for n in need):
                found[path.name] = path
    return found


# -- 2. the simulator side --------------------------------------------------


@dataclass
class SimStep:
    step: str
    kind: str
    milestone: str
    status: str
    game_s: float  # the step's whole duration on the world's clock
    phys_s: float  # the action proper, without the settle/overhead


def load_map(path: Path) -> SimMap:
    raw = path.read_bytes()
    if path.suffix == ".gz":
        raw = gzip.decompress(raw)
    return SimMap.from_oracle(json.loads(raw))


def replay(
    mission: Mission,
    sim_map: SimMap,
    inventory: dict[str, int],
    start: tuple[float, float],
    calibration: Calibration | None = None,
    speed: float = 1.0,
    stop_after: str | None = None,
    fast: bool | None = None,
) -> list[SimStep]:
    """Execute a mission in the simulator, timing each step and its physics.

    `fast` picks the calibration's fast-mode block (a --fast run, whatever its
    achieved speed), the same choice :func:`predict` makes; None leaves it to
    the speed.
    """
    if calibration is not None and fast is not None:
        block = calibration.fast if (fast and calibration.fast is not None) else calibration
        calibration = dataclasses.replace(block, fast=None)
    world = SimWorld(
        sim_map=copy.deepcopy(sim_map),  # a replay chops trees and spends ore
        inventory=dict(inventory),
        start=start,
        calibration=calibration,
        speed=speed,
    )
    settled: dict[str, float] = {}

    def timed(hook):
        def run(step):
            t0 = world.time
            hook(step)
            settled[step.id] = settled.get(step.id, 0.0) + world.time - t0

        return run

    world.settle = timed(world.settle)
    world.prepare = timed(world.prepare)
    engine = Engine(world, clock=lambda: world.time, sleep=world.advance, log=lambda *_: None)
    out: list[SimStep] = []
    for step in mission.steps:
        res = engine.run_step(step)
        overhead = settled.get(step.id, 0.0)
        out.append(
            SimStep(
                step=step.id,
                kind=step.kind,
                milestone=step.milestone,
                status=res.status,
                game_s=res.duration,
                phys_s=max(0.0, res.duration - overhead),
            )
        )
        if res.status != VERIFIED and step.on_fail == "abort":
            break
        if stop_after is not None and step.id == stop_after:
            break
    return out


# -- pairing ------------------------------------------------------------------


def last_entries(run: LiveRun) -> dict[str, tuple[dict, float]]:
    """step id -> (its last journal line, the game seconds of all its lines)."""
    out: dict[str, tuple[dict, float]] = {}
    pending = 0.0  # repair steps' time goes to the mission step they served
    for e, g in zip(run.entries, run.game_s, strict=True):
        if run.mission_ids is not None and e["step"] not in run.mission_ids:
            pending += g
            continue
        prev = out.get(e["step"])
        out[e["step"]] = (e, g + pending + (prev[1] if prev else 0.0))
        pending = 0.0
    return out


def pair_run(run: LiveRun, sim_steps: list[SimStep], split: str) -> list[dict]:
    """One record per step both the run and the simulator verified."""
    live = last_entries(run)
    walls: dict[str, float] = defaultdict(float)
    for e in run.entries:
        walls[e["step"]] += float(e.get("duration", 0.0))
    rows = []
    for s in sim_steps:
        hit = live.get(s.step)
        if hit is None or s.status != VERIFIED or hit[0].get("status") != VERIFIED:
            continue
        e, game = hit
        rows.append(
            {
                "run": run.run_id,
                "split": split,
                "step": s.step,
                "kind": s.kind,
                "milestone": s.milestone,
                "speed": round(run.speed, 4),
                "fast": 1 if run.fast else 0,
                "attempts": int(e.get("attempts", 1)),
                "live_wall_s": round(walls[s.step], 3),
                "live_game_s": round(game, 3),
                "exact_ticks": run.has_ticks,
                "sim_game_s": round(s.game_s, 3),
                "sim_phys_s": round(s.phys_s, 3),
            }
        )
    return rows


def milestone_rows(run: LiveRun, sim_steps: list[SimStep], key: str) -> dict[str, dict]:
    """Mission-relative game seconds at the end of each milestone, live and sim."""
    sim_end: dict[str, float] = {}
    clock = 0.0
    verified_through: dict[str, bool] = {}
    for s in sim_steps:
        clock += s.game_s
        sim_end[s.milestone] = clock
        verified_through[s.milestone] = verified_through.get(s.milestone, True) and (
            s.status == VERIFIED
        )
    out = {}
    for ms, tick in run.milestone_ticks.items():
        if ms not in sim_end or run.start_tick is None:
            continue
        out[ms] = {
            "live_game_s": round((tick - run.start_tick) / 60.0, 1),
            key: round(sim_end[ms], 1) if verified_through.get(ms) else None,
        }
    return out


# -- 3. correlation ------------------------------------------------------------


def spearman(xs: list[float], ys: list[float]) -> float | None:
    """Rank correlation (average ranks for ties); None for fewer than 3 pairs."""
    if len(xs) < 3:
        return None

    def ranks(v):
        order = sorted(range(len(v)), key=lambda i: v[i])
        r = [0.0] * len(v)
        i = 0
        while i < len(order):
            j = i
            while j + 1 < len(order) and v[order[j + 1]] == v[order[i]]:
                j += 1
            for k in range(i, j + 1):
                r[order[k]] = (i + j) / 2.0
            i = j + 1
        return r

    rx, ry = ranks(xs), ranks(ys)
    mx, my = sum(rx) / len(rx), sum(ry) / len(ry)
    cov = sum((a - mx) * (b - my) for a, b in zip(rx, ry, strict=True))
    vx = sum((a - mx) ** 2 for a in rx)
    vy = sum((b - my) ** 2 for b in ry)
    if vx == 0 or vy == 0:
        return None
    return cov / math.sqrt(vx * vy)


def stats(live: list[float], sim: list[float]) -> dict:
    n = len(live)
    if n == 0:
        return {"n": 0}
    tl, ts = sum(live), sum(sim)
    return {
        "n": n,
        "live_mean_s": round(tl / n, 2),
        "sim_mean_s": round(ts / n, 2),
        "bias_s": round((ts - tl) / n, 2),
        "total_err_pct": round(100.0 * (ts - tl) / tl, 1) if tl else None,
        "mae_s": round(sum(abs(a - b) for a, b in zip(live, sim, strict=True)) / n, 2),
        "spearman": None if (r := spearman(sim, live)) is None else round(r, 3),
    }


def kind_table(rows: list[dict], sim_key: str, live_key: str = "live_game_s") -> dict:
    by: dict[str, list[dict]] = defaultdict(list)
    for r in rows:
        by[r["kind"]].append(r)
    out = {k: stats([r[live_key] for r in v], [r[sim_key] for r in v]) for k, v in by.items()}
    out["ALL"] = stats([r[live_key] for r in rows], [r[sim_key] for r in rows])
    return dict(sorted(out.items(), key=lambda kv: -(kv[1].get("live_mean_s", 0) * kv[1]["n"])))


# -- 4. calibration -----------------------------------------------------------


def _design(row: dict, terms: tuple[str, ...]) -> tuple[list[float], float]:
    """Feature vector for the fitted terms, and the fixed part of the target."""
    x, fixed = [], 0.0
    if "phys" not in terms:  # the simulator's own action time stays, at factor 1
        fixed += row["sim_phys_s"]
    for t in terms:
        if t == "phys":
            x.append(row["sim_phys_s"])
        elif t == "S":
            x.append(row["speed"])
        elif t == "one":
            x.append(1.0)
    return x, fixed


def fit_kind(rows: list[dict], terms: tuple[str, ...]) -> list[float] | None:
    """Non-negative least squares of live game seconds on the kind's terms."""
    import numpy as np
    from scipy.optimize import nnls

    xs, ys = [], []
    for r in rows:
        x, fixed = _design(r, terms)
        if not x:
            continue
        xs.append(x)
        ys.append(r["live_game_s"] - fixed)
    if not xs:
        return None
    a = np.array(xs, dtype=float)
    keep = [j for j in range(a.shape[1]) if np.any(a[:, j])]
    coef = np.zeros(a.shape[1])
    if keep:
        sol, _ = nnls(a[:, keep], np.array(ys, dtype=float))
        coef[keep] = sol
    return [float(c) for c in coef]


def _fit_mode(rows: list[dict]) -> tuple[dict, dict]:
    by: dict[str, list[dict]] = defaultdict(list)
    for r in rows:
        by[r["kind"]].append(r)
    params: dict = {
        "walk_detour": 1.0,
        "mine_factor": 1.0,
        "craft_factor": 1.0,
        "overhead_wall_s": {},
        "research_confirm_game_s": 0.0,
        "research_seen_after_game_s": 0.0,
        "default_overhead_wall_s": 0.2,
    }
    factor_key = {"walk": "walk_detour", "mine_resource": "mine_factor", "craft": "craft_factor"}
    counts = {}
    for kind, terms in TERMS.items():
        if kind == "research":
            continue
        counts[kind] = len(by.get(kind, []))
        coef = fit_kind(by.get(kind, []), terms)
        if coef is None or counts[kind] == 0:
            continue
        values = dict(zip(terms, coef, strict=True))
        if "phys" in values:
            params[factor_key[kind]] = round(max(values["phys"], 0.0), 4)
        params["overhead_wall_s"][kind] = round(values.get("S", 0.0), 3)
    return params, counts


def fit(rows: list[dict]) -> dict:
    """The simulator's free parameters from paired training rows.

    Speed-1 rows give the top-level terms, --fast rows the ``fast`` block;
    research is fitted on both at once (its GUI time scales with the speed,
    its autosave latency does not, so the two modes separate the terms).
    """
    params, counts = _fit_mode([r for r in rows if not r["fast"]])
    fast_rows = [r for r in rows if r["fast"]]
    if fast_rows:
        fast, fast_counts = _fit_mode(fast_rows)
        params["fast"] = fast
        counts.update({f"fast:{k}": v for k, v in fast_counts.items()})
    research = [r for r in rows if r["kind"] == "research"]
    counts["research"] = len(research)
    coef = fit_kind(research, TERMS["research"])
    if coef is not None and research:
        for block in (params, params.get("fast")):
            if block is not None:
                block["overhead_wall_s"]["research"] = round(coef[0], 3)
                block["research_confirm_game_s"] = round(coef[1], 1)
    return {"params": params, "fit_counts": counts}


def predict(row: dict, params: dict) -> float:
    """The calibrated model's game seconds for one paired step (no re-run)."""
    kind = row["kind"]
    if kind in ENDOGENOUS:
        return row["sim_game_s"]
    cal = Calibration.from_dict(params)
    cal = cal.fast if (row["fast"] and cal.fast is not None) else cal
    phys = row["sim_phys_s"]
    factor = {
        "walk": cal.walk_detour,
        "mine_resource": cal.mine_factor,
        "craft": cal.craft_factor,
    }.get(kind, 1.0)
    out = factor * phys + row["speed"] * cal.overhead(kind)
    if kind == "research":
        out += cal.research_confirm_game_s
    return out


def fit_research_lag(rows: list[dict]) -> float:
    """Autosave latency on research waits: the mean of what the calibrated
    replay still misses on the waits that end on a technology."""
    resid = [
        r["live_game_s"] - r["sim_cal_game_s"]
        for r in rows
        if r.get("research_wait") and r.get("sim_cal_game_s") is not None
    ]
    if not resid:
        return 0.0
    return round(max(0.0, sum(resid) / len(resid)), 1)


# -- the whole pipeline -------------------------------------------------------


@dataclass
class RunData:
    run: LiveRun
    mission: Mission
    sim_map: SimMap


def research_waits(mission: Mission) -> set[str]:
    return {
        s.id
        for s in mission.steps
        if s.kind == "wait" and any(c.kind in ("researched",) for c in s.expect)
    }


def last_live_step(run: LiveRun, mission: Mission) -> str | None:
    """The mission step furthest along that the live run reached (replay no further)."""
    seen = {e["step"] for e in run.entries}
    last = None
    for step in mission.steps:
        if step.id in seen:
            last = step.id
    return last


def evaluate_one(d: RunData, params: dict | None, split: str) -> tuple[list[dict], dict]:
    """Replay one run uncalibrated and (if params) calibrated; pair the steps."""
    run = d.run
    stop = last_live_step(run, d.mission)
    plain = replay(d.mission, d.sim_map, run.start_inventory, run.start_pose, stop_after=stop)
    paired = pair_run(run, plain, split)
    ms = milestone_rows(run, plain, "sim_game_s")
    if params is not None:
        tuned = replay(
            d.mission,
            d.sim_map,
            run.start_inventory,
            run.start_pose,
            calibration=Calibration.from_dict(params),
            speed=run.speed,
            stop_after=stop,
            fast=bool(run.fast),
        )
        by_id = {s.step: s for s in tuned if s.status == VERIFIED}
        for r in paired:
            hit = by_id.get(r["step"])
            r["sim_cal_game_s"] = round(hit.game_s, 3) if hit else None
        for k, v in milestone_rows(run, tuned, "sim_cal_game_s").items():
            ms.setdefault(k, {}).update(v)
    rw = research_waits(d.mission)
    for r in paired:
        r["research_wait"] = r["step"] in rw
    info = {
        "split": split,
        "speed": round(run.speed, 3),
        "fast": run.fast,
        "commit": run.commit,
        "exact_ticks": run.has_ticks,
        "start_tick": None if run.start_tick is None else round(run.start_tick),
        "live_steps": len(run.entries),
        "milestones": ms,
    }
    return paired, info


def _evaluate_path(path: str, params: dict | None, split: str) -> tuple[str, list[dict], dict]:
    d = load_data(Path(path))
    rows, info = evaluate_one(d, params, split)
    return d.run.run_id, rows, info


def evaluate(
    paths: list[Path],
    params: dict | None,
    log=print,
    jobs: int = 1,
    split: dict[str, str] | None = None,
) -> tuple[list[dict], dict]:
    """Every run's paired rows and milestone table (runs in parallel when jobs > 1)."""
    rows: list[dict] = []
    milestones: dict = {}
    split = SPLIT if split is None else split
    names = [split.get(run_id_of(p), "unknown") for p in paths]
    if jobs > 1 and len(paths) > 1:
        import multiprocessing
        from concurrent.futures import ProcessPoolExecutor

        # spawn, not fork: the caller may have threads (pytest-xdist, numpy)
        ctx = multiprocessing.get_context("spawn")
        with ProcessPoolExecutor(max_workers=min(jobs, len(paths)), mp_context=ctx) as pool:
            results = list(
                pool.map(_evaluate_path, [str(p) for p in paths], [params] * len(paths), names)
            )
    else:
        results = [_evaluate_path(str(p), params, n) for p, n in zip(paths, names, strict=True)]
    for run_id, paired, info in results:
        log(f"[calibrate] {run_id} ({info['split']}): {len(paired)} steps paired")
        rows += paired
        milestones[run_id] = info
    return rows, milestones


FIXTURE_MAP = ROOT / "tests" / "data" / "map-424242-r200.json.gz"


def fixture_map() -> SimMap:
    """The seed-424242 map every live run starts on (resources, water, trees, rocks)."""
    raw = json.loads(gzip.decompress(FIXTURE_MAP.read_bytes()))
    return SimMap(
        resources={(x, y): name for name, x, y in raw["resources"]},
        water={(x, y) for x, y in raw["water"]},
        trees={(x, y): "tree-01" for x, y in raw["trees"]},
        rocks={(x, y): name for name, x, y in raw["rocks"]},
    )


def load_data(path: Path) -> RunData:
    if path.is_file():
        raw = json.loads(gzip.decompress(path.read_bytes()))
        mission = Mission.from_dict(raw["mission"])
        sim_map = fixture_map()
    else:
        mission = Mission.load(path / "mission.json")
        sim_map = load_map(path / "map.json")
    return RunData(
        run=load_run(path, mission_ids=[s.id for s in mission.steps]),
        mission=mission,
        sim_map=sim_map,
    )


def error_summary(rows: list[dict], milestones: dict, sim_key: str) -> dict:
    """Per split: per-kind table and per-milestone errors for one simulator variant."""
    out = {}
    for split in ("train", "heldout"):
        sel = [r for r in rows if r["split"] == split and r.get(sim_key) is not None]
        ms_err = {}
        for run_id, info in milestones.items():
            if info["split"] != split:
                continue
            for ms, v in info["milestones"].items():
                if v.get(sim_key) is None:
                    continue
                ms_err.setdefault(ms, []).append(
                    {
                        "run": run_id,
                        "live_game_s": v["live_game_s"],
                        "sim_s": v[sim_key],
                        "err_pct": round(
                            100.0 * (v[sim_key] - v["live_game_s"]) / v["live_game_s"], 1
                        ),
                    }
                )
        by_ms = defaultdict(list)
        for r in sel:
            by_ms[r["milestone"]].append(r)
        steps_by_ms = {
            ms: stats([r["live_game_s"] for r in v], [r[sim_key] for r in v])
            for ms, v in sorted(by_ms.items())
        }
        out[split] = {
            "kinds": kind_table(sel, sim_key),
            "milestones": ms_err,
            "steps_by_milestone": steps_by_ms,
        }
    return out


def block_check(run: LiveRun) -> dict | None:
    """How far the ten-step block estimate is from a run's exact journal ticks.

    The older runs have no journal ticks, so their per-step game time is
    interpolated (:func:`live_game_seconds`); a run with ticks measures that
    estimator on the same steps.
    """
    if not run.has_ticks or not run.anchors:
        return None
    blind = copy.copy(run)
    blind.has_ticks = False
    estimate, start = live_game_seconds(blind)
    by: dict[str, list[tuple[float, float]]] = defaultdict(list)
    for e, exact, est in zip(run.entries, run.game_s, estimate, strict=True):
        by[e["kind"]].append((exact, est))
    kinds = {
        k: round(100.0 * (sum(b for _, b in v) - sum(a for a, _ in v)) / sum(a for a, _ in v), 1)
        for k, v in by.items()
        if sum(a for a, _ in v) > 0
    }
    pairs = [p for v in by.values() for p in v]
    return {
        "steps": len(pairs),
        "mae_s": round(sum(abs(a - b) for a, b in pairs) / len(pairs), 2),
        "kind_total_err_pct": kinds,
        "start_tick_exact": run.start_tick,
        "start_tick_estimate": None if start is None else round(start, 1),
    }


def git_head() -> str:
    try:
        return subprocess.run(
            ["git", "-C", str(ROOT), "rev-parse", "--short", "HEAD"],
            capture_output=True,
            text=True,
            check=True,
        ).stdout.strip()
    except (OSError, subprocess.CalledProcessError):  # pragma: no cover
        return "unknown"


def run_pipeline(
    roots=RUN_ROOTS,
    refit: bool = False,
    out_dir: Path = OUT_DIR,
    calibration_file: Path = CALIBRATION_FILE,
    log=print,
    jobs: int = 8,
    make_plots: bool = True,
    markdown_path: Path | None = CALIBRATION_MD,
    lp_reports: dict[str, Path] | None = None,
    split: dict[str, str] | None = None,
) -> dict:
    split = SPLIT if split is None else split
    found = discover(roots, archive=Path(out_dir) / "live")
    unknown = sorted(set(found) - set(split) - set(EXCLUDED))
    paths = [p for run_id, p in found.items() if run_id in split]
    train_paths = [p for p in paths if split[run_id_of(p)] == "train"]
    missing = sorted(set(split) - {run_id_of(p) for p in paths})
    calibration_file = Path(calibration_file)
    old = json.loads(calibration_file.read_text()) if calibration_file.exists() else {}
    if refit or not old:
        # stage 1: per-kind terms, on the training runs only
        rows, _ = evaluate(train_paths, None, log=log, jobs=jobs, split=split)
        fitted = fit(rows)
        params = fitted["params"]
        # stage 2: the research-wait latency, on the training runs only
        rows_cal, _ = evaluate(train_paths, params, log=log, jobs=jobs, split=split)
        lag = fit_research_lag(rows_cal)
        for block in (params, params.get("fast")):
            if block is not None:
                block["research_seen_after_game_s"] = lag
        old = {
            "params": params,
            "provenance": {
                "fitted_by": "python -m live.calibrate --fit",
                "code_commit": git_head(),
                "train_runs": sorted(run_id_of(p) for p in train_paths),
                "heldout_runs": sorted(k for k, v in split.items() if v == "heldout"),
                "fit_counts": fitted["fit_counts"],
                "method": "per-kind non-negative least squares of live game seconds on "
                "(sim physics seconds, game speed, constant), speed-1 and --fast runs "
                "apart; then the "
                "research-wait autosave latency as the mean residual of the calibrated "
                "replay on the training runs' research waits",
            },
            "tolerances": old.get("tolerances") or DEFAULT_TOLERANCES,
        }
        calibration_file.write_text(json.dumps(old, indent=1) + "\n")
        log(f"[calibrate] wrote {calibration_file}")
    params = old["params"]
    rows, milestones = evaluate(paths, params, log=log, jobs=jobs, split=split)
    for r in rows:
        r["model_game_s"] = round(predict(r, params), 3)
    result = {
        "code_commit": git_head(),
        "runs_found": sorted(found),
        "runs_unknown": unknown,
        "runs_missing": missing,
        "excluded": {**EXCLUDED, **{k: f"lost: {v}" for k, v in LOST.items()}},
        "not_modelled": list(NOT_MODELLED),
        "params": params,
        "tolerances": old.get("tolerances", {}),
        "uncalibrated": error_summary(rows, milestones, "sim_game_s"),
        "calibrated": error_summary(rows, milestones, "sim_cal_game_s"),
        "milestones": milestones,
        "block_check": {
            run_id_of(p): chk for p in paths if (chk := block_check(load_run(p))) is not None
        },
        "lp_forecast": {},
    }
    out_dir = Path(out_dir)
    # The LP runs take an hour each, so their forecast tables are kept beside
    # the dataset and reused until new reports are given.
    lp_file = out_dir / "lp-forecast.json"
    if lp_reports:
        result["lp_forecast"] = {
            label: lp_forecast(json.loads(Path(path).read_text()))
            for label, path in lp_reports.items()
            if Path(path).exists()
        }
        if result["lp_forecast"]:
            out_dir.mkdir(parents=True, exist_ok=True)
            lp_file.write_text(json.dumps(result["lp_forecast"], indent=1) + "\n")
    elif lp_file.exists():
        result["lp_forecast"] = json.loads(lp_file.read_text())
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "dataset.json.gz").write_bytes(
        gzip.compress(json.dumps({"rows": rows, "milestones": milestones}).encode(), mtime=0)
    )
    (out_dir / "report.json").write_text(json.dumps(result, indent=1) + "\n")
    log(f"[calibrate] wrote {out_dir}/dataset.json.gz and report.json")
    for p in paths:
        if p.is_dir():  # refresh the archive from the run directory
            archive_run(p, out_dir / "live")
    if make_plots:
        for path in plots(rows, milestones, out_dir):
            log(f"[calibrate] wrote {path}")
    if markdown_path is not None:
        write_markdown(result, Path(markdown_path))
        log(f"[calibrate] updated the tables in {markdown_path}")
    return result


def lp_forecast(report: dict) -> dict:
    """The LP planner's own forecast against what the simulator then did.

    `report` is a ``speedrun.py sim --planner lp --report`` file. The MILP's
    goal times count from the step named in ``meta.plan_starts_after`` (the end
    of the M5 head); a milestone's simulated time is its checkpoint's
    (live/bench_planner.checkpoint_times).
    """
    from live.bench_planner import checkpoint_times

    meta = report.get("meta", {})
    plan = meta.get("build_plan") or {}
    steps = report.get("report", {}).get("steps", [])
    start, clock = None, 0.0
    for step in steps:
        clock += float(step.get("duration", 0.0))
        if step.get("step") == meta.get("plan_starts_after"):
            start = clock
            break
    ends = checkpoint_times(steps)
    rows = {}
    for goal, t in (plan.get("goal_times_s") or {}).items():
        sim = ends.get(goal)
        forecast = None if (t is None or start is None) else start + t
        rows[goal] = {
            "forecast_s": None if forecast is None else round(forecast, 1),
            "sim_s": sim,
            "err_pct": None
            if (forecast is None or not sim)
            else round(100.0 * (forecast - sim) / sim, 1),
        }
    return {"plan_start_s": None if start is None else round(start, 1), "goals": rows}


def _fmt(v, pct=False) -> str:
    if v is None:
        return "-"
    if isinstance(v, float):
        return f"{v:+.1f}%" if pct else f"{v:.2f}"
    return str(v)


def markdown(result: dict) -> str:
    """The tables CALIBRATION.md carries, from a pipeline result."""
    out = [f"Generated by `python -m live.calibrate` at code {result['code_commit']}.", ""]
    out += ["### Per action kind (game seconds per step)", ""]
    for split in ("train", "heldout"):
        plain = result["uncalibrated"][split]["kinds"]
        tuned = result["calibrated"][split]["kinds"]
        out += [
            f"**{split}** (uncalibrated -> calibrated):",
            "",
            (
                "| kind | n | live mean s | sim mean s | sim err | cal mean s | cal err | "
                "cal bias s | cal MAE s | rank corr sim / cal |"
            ),
            "|---|---|---|---|---|---|---|---|---|---|",
        ]
        for kind, p in plain.items():
            t = tuned.get(kind, {})
            out.append(
                f"| {kind} | {p['n']} | {_fmt(p.get('live_mean_s'))} | {_fmt(p.get('sim_mean_s'))} "
                f"| {_fmt(p.get('total_err_pct'), True)} | {_fmt(t.get('sim_mean_s'))} "
                f"| {_fmt(t.get('total_err_pct'), True)} | {_fmt(t.get('bias_s'))} "
                f"| {_fmt(t.get('mae_s'))} "
                f"| {_fmt(p.get('spearman'))} / {_fmt(t.get('spearman'))} |"
            )
        out.append("")
    out += [
        (
            "### Paired step totals per milestone (all paired steps, M5 is run-20261212-112517's "
            "first 149 M5 steps)"
        ),
        "",
        "| split | milestone | n | live total s | sim err | cal err | rank corr sim / cal |",
        "|---|---|---|---|---|---|---|",
    ]
    for split in ("train", "heldout"):
        plain = result["uncalibrated"][split].get("steps_by_milestone", {})
        tuned = result["calibrated"][split].get("steps_by_milestone", {})
        for ms, p in plain.items():
            t = tuned.get(ms, {})
            out.append(
                f"| {split} | {ms} | {p['n']} | {p['live_mean_s'] * p['n']:.0f} "
                f"| {_fmt(p.get('total_err_pct'), True)} | {_fmt(t.get('total_err_pct'), True)} "
                f"| {_fmt(p.get('spearman'))} / {_fmt(t.get('spearman'))} |"
            )
    for run_id, chk in (result.get("block_check") or {}).items():
        kinds = ", ".join(f"{k} {v:+.1f}%" for k, v in sorted(chk["kind_total_err_pct"].items()))
        out += [
            "",
            f"Block estimate vs exact journal ticks ({run_id}, {chk['steps']} steps): "
            f"MAE {chk['mae_s']} s per step; per-kind totals {kinds}; start tick "
            f"{chk['start_tick_estimate']} estimated vs {chk['start_tick_exact']} exact.",
        ]
    out += [
        "",
        "### Per milestone (game seconds from the first step, live ticks / 60)",
        "",
        "| run | split | speed | ticks | milestone | live s | sim s | sim err | cal s | cal err |",
        "|---|---|---|---|---|---|---|---|---|---|",
    ]
    for run_id, info in sorted(
        result["milestones"].items(), key=lambda kv: (kv[1]["split"], kv[0])
    ):
        for ms, v in info["milestones"].items():
            live = v["live_game_s"]
            sim, cal = v.get("sim_game_s"), v.get("sim_cal_game_s")
            out.append(
                f"| {run_id} | {info['split']} | {info['speed']:.2f} "
                f"| {'exact' if info['exact_ticks'] else 'blocks'} | {ms} | {live:.0f} "
                f"| {_fmt(sim) if sim is None else f'{sim:.0f}'} "
                f"| {_fmt(None if sim is None else 100 * (sim - live) / live, True)} "
                f"| {_fmt(cal) if cal is None else f'{cal:.0f}'} "
                f"| {_fmt(None if cal is None else 100 * (cal - live) / live, True)} |"
            )
    out += ["", "### Fitted constants (live/data/sim-calibration.json)", ""]
    params = result["params"]
    fast = params.get("fast") or {}
    out += [
        "| term | speed 1 | --fast | unit |",
        "|---|---|---|---|",
        f"| walk detour | {params['walk_detour']} | {fast.get('walk_detour', '-')} "
        "| x straight line |",
        f"| hand mining | {params['mine_factor']} | {fast.get('mine_factor', '-')} "
        "| x recipe time |",
        f"| hand crafting | {params['craft_factor']} | {fast.get('craft_factor', '-')} "
        "| x recipe time |",
    ]
    for kind in sorted(set(params["overhead_wall_s"]) | set(fast.get("overhead_wall_s", {}))):
        out.append(
            f"| overhead: {kind} | {params['overhead_wall_s'].get(kind, '-')} "
            f"| {fast.get('overhead_wall_s', {}).get(kind, '-')} | wall s per step |"
        )
    out += [
        f"| research confirmation | {params['research_confirm_game_s']} "
        f"| {fast.get('research_confirm_game_s', '-')} | game s per research step |",
        f"| research seen after | {params['research_seen_after_game_s']} "
        f"| {fast.get('research_seen_after_game_s', '-')} | game s after a tech finishes |",
        "",
        "### Not modelled",
        "",
    ]
    out += [f"- {item}" for item in result["not_modelled"]]
    out += ["", "### Runs left out", ""]
    out += [f"- {k}: {v}" for k, v in sorted(result["excluded"].items())]
    for label, lp in (result.get("lp_forecast") or {}).items():
        out += [
            "",
            f"### LP planner forecast vs its own simulated run ({label})",
            "",
            f"The MILP's clock starts {lp['plan_start_s']} s into the run (end of the M5 head); "
            "its goal times are 30-minute period ends.",
            "",
            "| milestone | MILP forecast s | simulated s | forecast error |",
            "|---|---|---|---|",
        ]
        for goal, v in lp["goals"].items():
            out.append(
                f"| {goal} | {_fmt(v['forecast_s'])} | {_fmt(v['sim_s'])} "
                f"| {_fmt(v['err_pct'], True)} |"
            )
    if result.get("runs_missing"):
        out += ["", "Runs in the split but not found: " + ", ".join(result["runs_missing"])]
    return "\n".join(out) + "\n"


def write_markdown(result: dict, path: Path = CALIBRATION_MD) -> None:
    """Replace the generated block of CALIBRATION.md (or append one)."""
    block = f"{TABLES_BEGIN}\n{markdown(result)}{TABLES_END}"
    text = path.read_text() if path.exists() else ""
    if TABLES_BEGIN in text and TABLES_END in text:
        head, rest = text.split(TABLES_BEGIN, 1)
        tail = rest.split(TABLES_END, 1)[1]
        text = head + block + tail
    else:
        text = text + ("\n" if text else "") + block + "\n"
    path.write_text(text)


BLUE, ORANGE = "#257de0", "#f47230"  # categorical slots 1 and 2 (light mode)


def plots(rows: list[dict], milestones: dict, out_dir: Path) -> list[Path]:
    """Scatter of live vs simulated step time per kind, and milestone errors."""
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    written = []
    kinds = ["walk", "mine_resource", "craft", "insert", "place", "take", "wait", "research"]
    fig, axes = plt.subplots(2, 4, figsize=(16, 8.5), constrained_layout=True)
    for ax, kind in zip(axes.flat, kinds, strict=True):
        sel = [r for r in rows if r["kind"] == kind and r.get("sim_cal_game_s") is not None]
        live = [max(r["live_game_s"], 0.05) for r in sel]
        ax.scatter(
            [max(r["sim_game_s"], 0.05) for r in sel],
            live,
            s=10,
            c=ORANGE,
            alpha=0.6,
            label="simulator as it was",
            edgecolors="white",
            linewidths=0.4,
        )
        ax.scatter(
            [max(r["sim_cal_game_s"], 0.05) for r in sel],
            live,
            s=10,
            c=BLUE,
            alpha=0.6,
            label="calibrated",
            edgecolors="white",
            linewidths=0.4,
        )
        lo = 0.05
        hi = max(live + [max(r["sim_cal_game_s"], r["sim_game_s"]) for r in sel] + [1.0]) * 1.3
        ax.plot([lo, hi], [lo, hi], color="#9c9c9c", lw=1, zorder=0)
        ax.set_xscale("log")
        ax.set_yscale("log")
        ax.set_xlim(lo, hi)
        ax.set_ylim(lo, hi)
        ax.set_title(f"{kind} (n={len(sel)})", fontsize=11)
        ax.set_xlabel("simulator, game s", fontsize=9)
        ax.set_ylabel("live, game s", fontsize=9)
        ax.grid(True, color="#e6e6e6", lw=0.6)
        for side in ("top", "right"):
            ax.spines[side].set_visible(False)
    axes.flat[0].legend(loc="upper left", fontsize=9, frameon=False)
    fig.suptitle("Step time, live vs simulator, every paired step (grey: perfect agreement)")
    path = out_dir / "steps-by-kind.png"
    fig.savefig(path, dpi=110)
    plt.close(fig)
    written.append(path)

    labels, plain, tuned, held = [], [], [], []
    for run_id, info in sorted(milestones.items(), key=lambda kv: (kv[1]["split"], kv[0])):
        for ms, v in info["milestones"].items():
            if v.get("sim_cal_game_s") is None:
                continue
            live = v["live_game_s"]
            speed = "x1" if not info["fast"] else f"x{info['fast']}"
            labels.append(f"{run_id[4:]} {speed} {ms}")
            plain.append(100 * (v["sim_game_s"] - live) / live)
            tuned.append(100 * (v["sim_cal_game_s"] - live) / live)
            held.append(info["split"] == "heldout")
    fig, ax = plt.subplots(figsize=(10, 0.32 * len(labels) + 1.5), constrained_layout=True)
    ys = list(range(len(labels)))
    ax.barh([y + 0.2 for y in ys], plain, height=0.38, color=ORANGE, label="simulator as it was")
    ax.barh([y - 0.2 for y in ys], tuned, height=0.38, color=BLUE, label="calibrated")
    ax.axvline(0, color="#4d4d4d", lw=1)
    ax.set_yticks(ys)
    ax.set_yticklabels(
        [lab + ("  [held out]" if h else "") for lab, h in zip(labels, held, strict=True)],
        fontsize=8,
    )
    ax.invert_yaxis()
    ax.set_xlabel("milestone time error, % of live (game ticks from the first step)")
    ax.grid(True, axis="x", color="#e6e6e6", lw=0.6)
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    ax.legend(loc="lower left", fontsize=9, frameon=False)
    path = out_dir / "milestones.png"
    fig.savefig(path, dpi=110)
    plt.close(fig)
    written.append(path)
    return written


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--runs", nargs="*", help="run roots (default: the scratch run dirs)")
    ap.add_argument("--fit", action="store_true", help="refit on the training runs")
    ap.add_argument("--out", default=str(OUT_DIR))
    ap.add_argument("--constants", default=str(CALIBRATION_FILE))
    ap.add_argument("--jobs", type=int, default=8)
    ap.add_argument("--no-plots", action="store_true")
    ap.add_argument(
        "--lp-report",
        action="append",
        default=[],
        metavar="LABEL=PATH",
        help="a `speedrun.py sim --planner lp --report` file to show the MILP's forecast "
        "error against (repeatable)",
    )
    ap.add_argument("--markdown", default=str(CALIBRATION_MD), help="'' to skip")
    args = ap.parse_args(argv)
    from factorio_bot.safepath import confined

    # Every path is resolved and kept to the checkout, the cwd or the scratch
    # tree the runs are recorded in; what reaches the pipeline is the resolved one.
    lp_reports = {}
    for item in args.lp_report:
        label, _, path = item.partition("=")
        lp_reports[label] = confined(path, SCRATCH_ROOT)
    result = run_pipeline(
        roots=[confined(p, SCRATCH_ROOT) for p in args.runs] if args.runs else RUN_ROOTS,
        refit=args.fit,
        out_dir=confined(args.out),
        calibration_file=confined(args.constants),
        jobs=args.jobs,
        make_plots=not args.no_plots,
        markdown_path=confined(args.markdown) if args.markdown else None,
        lp_reports=lp_reports,
    )
    for variant in ("uncalibrated", "calibrated"):
        for split in ("train", "heldout"):
            allrow = result[variant][split]["kinds"].get("ALL", {})
            err = allrow.get("total_err_pct")
            print(f"{variant:12s} {split:8s} steps={allrow.get('n')} total err={err}%")
    return 0


if __name__ == "__main__":
    sys.exit(main())
