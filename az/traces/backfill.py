"""Backfill: turn finished live GUI runs into traces (the format of az/traces/gui.py).

A run that was played before the recorder existed left, at best, four things: the engine's
journal (or the copy of it inside ``report.json``: one record per step with the verify result,
game ticks and the observed delta), the run log, the compiled mission, and the run video with
its subtitles (one line per step, stamped with the video time). That is enough for the steps and
their video offsets, and for a *reconstruction* of the world at each step boundary:

* inventory: the sum of the observed inventory deltas, re-based whenever the character itself
  shows up in a delta (its ``contents`` are the whole inventory at that look);
* entities: the entities the deltas added minus the ones they removed. A delta only holds what
  changed between two looks, so what was already in view when the run (or a resumed part of
  it) started is NOT in the reconstruction;
* research: the technologies a ``researched`` check of the run itself saw as done.

Every reconstructed snapshot says ``"source": "reconstructed"`` and the header's
``recorder.capabilities.snapshots`` is ``"reconstructed"``; ``final.backfill`` counts how often
the deltas and a re-base disagreed. Nothing is invented: a run without per-step ticks and
deltas (the slim calibration archives) is reported unusable, not converted.

    python -m az.traces.backfill --runs ~/.cache/factorio-bot/runs \\
        --videos ~/Videos/factorio-speedrun --archives live/runs/calibration/live \\
        --out OUT --report OUT/backfill.json
"""

from __future__ import annotations

import argparse
import ast
import gzip
import json
import re
import statistics
from dataclasses import dataclass, field
from pathlib import Path

from az.traces import format as fmt
from az.traces import gui
from az.traces.record import MAX_RESOURCE_TILES, slim_delta
from factorio_bot.safepath import SCRATCH_ROOT, confined

#: The project's cache tree (runs and traces live under it by default).
CACHE_ROOT = Path.home() / ".cache" / "factorio-bot"
#: The user's video tree (``~/Videos/factorio-speedrun`` sits directly inside it).
VIDEOS_ROOT = Path.home() / "Videos"

RECORDER = "az.traces.backfill"
#: Statuses of a report's step list that were not played by the run itself.
CARRIED = ("verified-earlier", "skipped")
_SRT_TIME = re.compile(r"(\d+):(\d\d):(\d\d)[,.](\d{1,3})\s*-->")
_STEP_ID = re.compile(r"\b(m\d+-\d{3,}-[A-Za-z0-9_.-]+)\s+(\w+\(.*)$")
_LOG_STEP = re.compile(r"\[engine\] (m\d+-\d{3,}-[A-Za-z0-9_.-]+) (\w+\(.*\))\s*$")
_START_INV = re.compile(r"starting inventory, from memory: (\{.*\})\s*$")


@dataclass
class RunSource:
    """Everything found for one run id."""

    run_id: str
    entries: list[dict] = field(default_factory=list)  # step records (journal / report)
    entries_from: str = ""
    report: dict = field(default_factory=dict)
    mission: dict | None = None
    log_text: str = ""
    srt_text: str = ""
    video: dict | None = None  # {"file", "fps", "frames", "duration_s"}
    found: dict = field(default_factory=dict)


# -- reading what a run left ------------------------------------------------------------------


def _json(path: Path):
    try:
        if path.suffix == ".gz":
            with gzip.open(path, "rt") as fh:
                return json.load(fh)
        return json.loads(path.read_text())
    except (OSError, ValueError, EOFError):
        return None


def _jsonl(path: Path) -> list[dict]:
    out = []
    try:
        lines = path.read_text().splitlines()
    except OSError:
        return out
    for line in lines:
        try:
            rec = json.loads(line)
        except ValueError:
            continue  # the torn last line of a crashed run
        if isinstance(rec, dict):
            out.append(rec)
    return out


def _video_info(report: dict, video_dir: Path | None) -> dict | None:
    parts = ((report.get("video") or {}).get("parts")) or []
    part = next((p for p in parts if p.get("ok") and p.get("frames")), None)
    mp4 = (video_dir / "run.mp4") if video_dir is not None else None
    if mp4 is None or not mp4.exists() or mp4.stat().st_size == 0:
        return None
    fps = 10.0
    frames = duration = None
    if part is not None and part.get("duration_s"):
        frames, duration = int(part["frames"]), float(part["duration_s"])
        fps = round(frames / duration, 3)
    return {
        "file": f"{video_dir.name}/run.mp4",
        "fps": fps,
        "frames": frames,
        "duration_s": duration,
    }


def load_source(run_id: str, run_dir: Path | None, video_dir: Path | None) -> RunSource:
    """Read a run's files from its work directory and/or its video directory."""
    src = RunSource(run_id)
    report = None
    for d in (run_dir, video_dir):
        if d is not None and report is None:
            report = _json(d / "report.json")
    src.report = report if isinstance(report, dict) else {}
    if run_dir is not None:
        src.entries = _jsonl(run_dir / "journal.jsonl")
        src.entries_from = "journal" if src.entries else ""
        mission = _json(run_dir / "mission.json")
        src.mission = mission if isinstance(mission, dict) else None
        log = run_dir / "run.log"
        src.log_text = log.read_text(errors="replace") if log.exists() else ""
    if not src.entries and isinstance(src.report.get("steps"), list):
        src.entries = [e for e in src.report["steps"] if isinstance(e, dict)]
        src.entries_from = "report" if src.entries else ""
    if video_dir is not None:
        srt = video_dir / "run.srt"
        src.srt_text = srt.read_text(errors="replace") if srt.exists() else ""
        src.video = _video_info(src.report, video_dir)
    src.found = {
        "run_dir": run_dir is not None,
        "video_dir": video_dir is not None,
        "report": bool(src.report),
        "journal": src.entries_from == "journal",
        "steps_in_report": isinstance(src.report.get("steps"), list),
        "mission": src.mission is not None,
        "run_log": bool(src.log_text),
        "subtitles": bool(src.srt_text),
        "video": src.video is not None,
    }
    return src


def load_archive(path: Path) -> RunSource:
    """A calibration archive (live/calibrate.archive_run): a slim journal, no ticks or deltas."""
    data = _json(path) or {}
    run_id = str(data.get("run") or path.name.split(".")[0])
    src = RunSource(run_id)
    src.entries = [e for e in data.get("journal") or [] if isinstance(e, dict)]
    src.entries_from = "archive" if src.entries else ""
    src.report = data.get("report") if isinstance(data.get("report"), dict) else {}
    src.mission = data.get("mission") if isinstance(data.get("mission"), dict) else None
    src.log_text = str(data.get("run_log") or "")
    src.found = {
        "archive": True,
        "report": bool(src.report),
        "journal": bool(src.entries),
        "mission": src.mission is not None,
        "run_log": bool(src.log_text),
        "subtitles": False,
        "video": False,
    }
    return src


def discover(runs: list[Path], videos: list[Path]) -> dict[str, tuple[Path | None, Path | None]]:
    """run id -> (work directory, video directory) for every ``run-*`` directory found."""
    out: dict[str, list[Path | None]] = {}
    for slot, roots in ((0, runs), (1, videos)):
        for root in roots:
            if not Path(root).is_dir():
                continue
            for d in sorted(Path(root).iterdir()):
                if d.is_dir() and d.name.startswith("run-"):
                    out.setdefault(d.name, [None, None])[slot] = d
    return {k: (v[0], v[1]) for k, v in sorted(out.items())}


# -- what was played, and when ------------------------------------------------------------------


def played(entries: list[dict]) -> list[dict]:
    """The step records the run itself played (not the ones a checkpoint or a resumed journal
    vouched for), in the order they were played: a report lists steps in mission order, and a
    step the supervisor played again later sits at its old place with its new ticks."""
    out = []
    for e in entries:
        detail = str(e.get("detail") or "")
        if e.get("status") in CARRIED or detail.startswith("from checkpoint"):
            continue
        if e.get("tick0") is None and e.get("tick1") is None:
            continue
        out.append(e)
    out.sort(key=lambda e: e["tick0"] if e.get("tick0") is not None else e["tick1"])
    return out


def usable(src: RunSource) -> tuple[bool, str]:
    """Can this run become a trace? (yes/no, why)."""
    if not src.entries:
        return False, "no journal and no step list in a report"
    steps = played(src.entries)
    if not steps:
        if any("tick0" in e or "delta" in e for e in src.entries):
            return False, "no step played by this run (everything carried from a checkpoint)"
        return False, "slim journal only: no game ticks and no observed deltas per step"
    if not any("delta" in e for e in steps):
        return False, "slim journal only: game ticks but no observed deltas per step"
    return True, f"{len(steps)} played steps from the {src.entries_from}"


def parse_call(text: str) -> tuple[str, dict] | None:
    """``walk(x=1.5, y=-2)`` -> ("walk", {"x": 1.5, "y": -2}); None when it does not parse (a
    subtitle line is cut at 90 characters)."""
    try:
        node = ast.parse(text.strip(), mode="eval").body
    except SyntaxError:
        return None
    if not isinstance(node, ast.Call) or not isinstance(node.func, ast.Name) or node.args:
        return None
    params = {}
    for kw in node.keywords:
        if kw.arg is None:
            return None
        try:
            params[kw.arg] = ast.literal_eval(kw.value)
        except ValueError:
            return None
    return node.func.id, params


def params_by_step(src: RunSource) -> tuple[dict[str, dict], dict[str, str]]:
    """step id -> params, and where each came from (mission / run log / subtitles)."""
    params: dict[str, dict] = {}
    origin: dict[str, str] = {}
    for s in (src.mission or {}).get("steps") or []:
        if isinstance(s, dict) and s.get("id"):
            params[s["id"]] = dict(s.get("params") or {})
            origin[s["id"]] = "mission"
    for line in src.log_text.splitlines():
        m = _LOG_STEP.search(line)
        if m and m.group(1) not in params:
            call = parse_call(m.group(2))
            if call is not None:
                params[m.group(1)], origin[m.group(1)] = call[1], "run log"
    for _t, step_id, call_text in subtitles(src.srt_text):
        if step_id not in params:
            call = parse_call(call_text)
            if call is not None:
                params[step_id], origin[step_id] = call[1], "subtitles"
    return params, origin


def subtitles(srt_text: str) -> list[tuple[float, str, str]]:
    """(video seconds, step id, the step's call text) for every subtitle that names a step."""
    out = []
    t = None
    for line in srt_text.splitlines():
        m = _SRT_TIME.match(line.strip())
        if m:
            h, mi, s, ms = (int(g) for g in m.groups())
            t = h * 3600 + mi * 60 + s + ms / 1000.0
            continue
        hit = _STEP_ID.search(line)
        if hit and t is not None:
            out.append((t, hit.group(1), hit.group(2)))
            t = None
    return out


def video_times(src: RunSource, steps: list[dict]) -> list[tuple[float | None, float | None]]:
    """(t0, t1) in video seconds for each played step: the subtitle that first names the step,
    and the next subtitle after it (a step the subtitles never named gets None)."""
    subs = subtitles(src.srt_text)
    first: dict[str, int] = {}
    for n, (_t, step_id, _c) in enumerate(subs):
        first.setdefault(step_id, n)
    out: list[tuple[float | None, float | None]] = []
    seen: set[str] = set()
    for e in steps:
        sid = str(e.get("step"))
        n = first.get(sid)
        if n is None or sid in seen:  # a retried step keeps its one subtitle: no second time
            out.append((None, None))
            continue
        seen.add(sid)
        t1 = subs[n + 1][0] if n + 1 < len(subs) else None
        out.append((subs[n][0], t1))
    return out


def video_start_wall(steps: list[dict], times: list[tuple[float | None, float | None]]):
    """The wall clock of the video's first frame, from journal stamps: a step's record is
    written when the next step's subtitle appears, so ``t - t1`` is the same for every step."""
    diffs = [
        float(e["t"]) - t1
        for e, (_t0, t1) in zip(steps, times, strict=True)
        if e.get("t") is not None and t1 is not None
    ]
    return statistics.median(diffs) if diffs else None


def start_inventory(log_text: str) -> dict[str, int] | None:
    for line in log_text.splitlines():
        m = _START_INV.search(line)
        if m:
            try:
                inv = ast.literal_eval(m.group(1))
            except (ValueError, SyntaxError):
                return None
            if isinstance(inv, dict):
                return {str(k): int(v) for k, v in inv.items()}
    return None


# -- the reconstruction -------------------------------------------------------------------------


class World:
    """The world as the run's own deltas describe it (see the module docstring)."""

    def __init__(self, names: gui.Names, inventory: dict[str, int] | None):
        self.names = names
        self.inventory: dict[str, int] = dict(inventory or {})
        self.inventory_known = inventory is not None
        self.entities: dict[tuple, dict] = {}
        self.pos: tuple[float, float] | None = None
        self.researched: set[str] = set()
        self.rebases = 0
        self.rebase_mismatches = 0
        self.remove_misses = 0
        self.negative_items = 0

    @staticmethod
    def _key(row: dict) -> tuple:
        return (
            row.get("name"),
            round(float(row.get("x", 0.0)), 3),
            round(float(row.get("y", 0.0)), 3),
        )

    def apply(self, entry: dict) -> None:
        delta = entry.get("delta") or {}
        for item, d in (delta.get("inventory") or {}).items():
            n = self.inventory.get(item, 0) + int(d)
            if n < 0:
                self.negative_items += int(self.inventory_known)
                n = 0
            if n:
                self.inventory[item] = n
            else:
                self.inventory.pop(item, None)
        ents = delta.get("entities") or {}
        for row in ents.get("removed") or []:
            if row.get("name") == "character":
                continue
            if self.entities.pop(self._key(row), None) is None:
                self.remove_misses += 1
        for kind in ("added", "changed"):
            for row in ents.get(kind) or []:
                if row.get("name") == "character":
                    if kind == "added":
                        self._rebase(row)
                    continue
                self.entities[self._key(row)] = row
        for c in entry.get("checks") or []:
            cond = c.get("cond") or {}
            if cond.get("kind") == "researched" and c.get("verdict") == "pass":
                tech = (cond.get("args") or {}).get("tech")
                if tech:
                    self.researched.add(str(tech))

    def _rebase(self, row: dict) -> None:
        self.pos = (float(row.get("x", 0.0)), float(row.get("y", 0.0)))
        contents = row.get("contents")
        if not isinstance(contents, dict):
            return
        seen = {str(k): int(v) for k, v in contents.items() if int(v)}
        self.rebases += 1
        if self.inventory_known and seen != self.inventory:
            self.rebase_mismatches += 1
        self.inventory = seen
        self.inventory_known = True

    def snapshot(self, tick, after_step: int, radius: float) -> dict:
        px, py = self.pos if self.pos is not None else (0.0, 0.0)
        built, natural, resources, tiles = [], {}, {}, []
        for row in self.entities.values():
            name = row.get("name")
            if name in self.names.resources:
                resources[name] = resources.get(name, 0) + 1
                x, y = float(row["x"]), float(row["y"])
                tiles.append(((x - px) ** 2 + (y - py) ** 2, [name, round(x, 2), round(y, 2)]))
            elif name in self.names.built:
                built.append(
                    {
                        "name": name,
                        "cls": None,
                        "x": round(float(row["x"]), 3),
                        "y": round(float(row["y"]), 3),
                        "dir": row.get("direction"),
                        "recipe": row.get("recipe"),
                        "contents": dict(row["contents"]) if row.get("contents") else None,
                        "fuel": dict(row["fuel"]) if row.get("fuel") else None,
                    }
                )
            else:
                natural[name] = natural.get(name, 0) + 1
        built.sort(key=lambda r: (r["name"], r["x"], r["y"]))
        tiles.sort(key=lambda t: t[0])
        return {
            "tick": tick,
            "wall": None,
            "after_step": after_step,
            "pos": [round(px, 3), round(py, 3)] if self.pos is not None else None,
            "inventory": dict(self.inventory),
            "cursor": None,
            "entities": built,
            "natural": natural,
            "resources": resources,
            "resource_tiles": [t[1] for t in tiles[:MAX_RESOURCE_TILES]],
            "research": {
                "researched": sorted(self.researched),
                "current": None,
                "queue": [],
                "progress": None,
                "production": {},
                "finished": None,
                "autosave_tick": None,
                "age_s": None,
            },
            "radius": radius,
            "source": "reconstructed",
            "known": {"inventory": self.inventory_known, "pos": self.pos is not None},
        }


# -- one run -> one trace -----------------------------------------------------------------------


def _speed(report: dict) -> float:
    fast = report.get("fast")
    return float(fast) if fast else 1.0


def _header(src: RunSource, n_steps: int, radius: float) -> dict:
    report = src.report
    header = gui.make_header(
        trace_id=src.run_id,
        seed=report.get("seed") if isinstance(report.get("seed"), int) else None,
        speed=_speed(report),
        pristine=bool(report.get("pristine")),
        mission_name=str(report.get("mission") or (src.mission or {}).get("name") or ""),
        n_steps=int(report.get("total_steps") or n_steps),
        through=str(report.get("through") or "")
        or str((report.get("plan") or {}).get("asked_through") or ""),
        radius=radius,
        video=src.video is not None,
        source="backfill",
        resumed_from=report.get("from_checkpoint"),
        code={"git_sha": report.get("git_commit"), "dirty": report.get("git_dirty")},
        host={},
        recorder=RECORDER,
    )
    header["recorder"]["capabilities"]["snapshots"] = "reconstructed"
    header["recorder"]["capabilities"]["positions"] = "character sightings in deltas"
    header["recorder"]["sources"] = dict(src.found, steps=src.entries_from)
    header["video"] = src.video
    return header


def _step_record(e, params, origin, snaps, times, v0, video, names) -> dict:
    sid = str(e.get("step"))
    t0, t1 = times
    wall1 = float(e["t"]) if e.get("t") is not None else None
    if t1 is None and wall1 is not None and v0 is not None:
        t1 = round(wall1 - v0, 3)
    link = None
    if video is not None and t0 is not None:
        fps = float(video["fps"])
        link = {
            "file": video["file"],
            "t0": round(t0, 3),
            "t1": None if t1 is None else round(t1, 3),
            "frame0": int(t0 * fps),
            "frame1": None if t1 is None else int(t1 * fps),
        }
    status = str(e.get("status"))
    attempts = int(e.get("attempts") or 0)
    return {
        "step": sid,
        "kind": e.get("kind"),
        "params": params.get(sid, {}),
        "params_from": origin.get(sid),
        "milestone": e.get("milestone") or "",
        "status": status,
        "outcome": fmt.outcome_of(status, attempts),
        "attempts": attempts,
        "verdict": e.get("verdict"),
        "checks": gui.slim_checks(e.get("checks") or []),
        "wall_s": None if t0 is None or t1 is None else round(max(0.0, t1 - t0), 3),
        "wall0": None if v0 is None or t0 is None else round(v0 + t0, 3),
        "game_s": e.get("duration"),
        "tick0": e.get("tick0"),
        "tick1": e.get("tick1"),
        "detail": e.get("detail") or "",
        "delta": slim_delta(e.get("delta"), names.is_built),
        "snap_before": snaps[0],
        "snap_after": snaps[1],
        "deviations": 0,
        "macro": None,
        "video": link,
    }


def convert(src: RunSource, out_dir: Path, names: gui.Names, radius: float = 24.0) -> dict:
    """Write the trace of one usable run into `out_dir`; returns what was written."""
    steps = played(src.entries)
    params, origin = params_by_step(src)
    times = video_times(src, steps)
    v0 = video_start_wall(steps, times)
    mine = {id(e) for e in steps}
    carried = [e for e in src.entries if id(e) not in mine]
    fresh = not (src.report.get("from_checkpoint") or carried)
    world = World(names, start_inventory(src.log_text) if fresh else None)
    for e in carried:  # a checkpoint's own journal entries: what the earlier run had built
        world.apply(e)
    writer = fmt.TraceWriter(out_dir, _header(src, len(steps), radius))
    last = writer.add_snapshot(world.snapshot(steps[0].get("tick0"), -1, radius))
    with_video = 0
    for n, e in enumerate(steps):
        before = last
        world.apply(e)
        last = writer.add_snapshot(world.snapshot(e.get("tick1"), n, radius))
        rec = _step_record(e, params, origin, (before, last), times[n], v0, src.video, names)
        with_video += int(rec["video"] is not None)
        writer.add_step(rec)
        if world.pos is not None and e.get("tick1") is not None:
            writer.pos(int(e["tick1"]), world.pos[0], world.pos[1])
        if e.get("milestone") and e.get("status") == "verified":
            writer.add_event(e.get("tick1"), "step-in-milestone", {"step": e.get("step")})
    final = gui.final_from_report(src.report)
    quality = {
        "steps_from": src.entries_from,
        "steps": len(steps),
        "steps_with_video_offset": with_video,
        "steps_with_params": sum(1 for e in steps if str(e.get("step")) in params),
        "carried_entries_replayed": len(carried),
        "inventory_rebases": world.rebases,
        "inventory_rebase_mismatches": world.rebase_mismatches,
        "inventory_went_negative": world.negative_items,
        "entity_removals_of_unknown": world.remove_misses,
        "video_start_wall": None if v0 is None else round(v0, 3),
    }
    final.update(
        backfill=quality,
        steps_recorded=writer.n_steps,
        snapshots_recorded=writer.n_snapshots,
        recorder_errors=[],
        recorder_error_count=0,
        video=src.video,
    )
    writer.close(final)
    problems = fmt.validate(out_dir)
    return {
        "run": src.run_id,
        "usable": True,
        "dir": Path(out_dir).name,
        **quality,
        "milestones": final["milestones_reached"],
        "validation": problems,
    }


def backfill(
    runs: list[Path],
    videos: list[Path],
    archives: list[Path],
    out: Path,
    names: gui.Names | None = None,
) -> dict:
    """Convert every usable run; returns the report (per run: usable or why not)."""
    names = names or gui.Names.load()
    rows = []
    for run_id, (run_dir, video_dir) in discover(runs, videos).items():
        src = load_source(run_id, run_dir, video_dir)
        ok, why = usable(src)
        if not ok:
            rows.append({"run": run_id, "usable": False, "why": why, "found": src.found})
            continue
        row = convert(src, Path(out) / fmt.plain_name(run_id), names)
        rows.append({**row, "why": why, "found": src.found})
    seen = {r["run"] for r in rows}
    for root in archives:
        for path in sorted(Path(root).glob("*.json.gz")) if Path(root).is_dir() else []:
            src = load_archive(path)
            if src.run_id in seen:
                continue
            ok, why = usable(src)
            rows.append({"run": src.run_id, "usable": ok, "why": why, "found": src.found})
    good = [r for r in rows if r["usable"]]
    return {
        "runs_found": len(rows),
        "runs_usable": len(good),
        "steps_usable": sum(r["steps"] for r in good),
        "steps_with_video_offset": sum(r["steps_with_video_offset"] for r in good),
        "runs": rows,
    }


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=(__doc__ or "").splitlines()[0])
    ap.add_argument("--runs", type=Path, action="append", default=[], help="run work dirs root")
    ap.add_argument("--videos", type=Path, action="append", default=[], help="run videos root")
    ap.add_argument("--archives", type=Path, action="append", default=[])
    ap.add_argument("--out", type=Path, required=True, help="where the traces go")
    ap.add_argument("--report", type=Path, help="write the per-run report (json) here")
    args = ap.parse_args(argv)
    roots = (SCRATCH_ROOT, CACHE_ROOT)
    runs = [confined(p, *roots) for p in args.runs]
    videos = [confined(p, *roots, VIDEOS_ROOT) for p in args.videos]
    archives = [confined(p, *roots) for p in args.archives]
    out = confined(args.out, *roots)
    report_path = confined(args.report, *roots) if args.report is not None else None
    report = backfill(runs, videos, archives, out)
    text = json.dumps(fmt.scrub_obj(report), indent=1, sort_keys=True)
    if report_path is not None:
        report_path.parent.mkdir(parents=True, exist_ok=True)
        report_path.write_text(text + "\n")
    for r in report["runs"]:
        what = f"{r['steps']} steps -> {r['dir']}" if r["usable"] else f"unusable: {r['why']}"
        print(f"{r['run']}: {what}")
    print(
        f"{report['runs_usable']} of {report['runs_found']} runs usable, "
        f"{report['steps_usable']} steps ({report['steps_with_video_offset']} with a video offset)"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
