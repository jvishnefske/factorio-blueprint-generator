"""Record a live GUI run (live/speedrun.py, LiveBackend on a real Factorio window) as a trace.

The LAN recorder (az/traces/record.py) reads the server's memory itself at every step boundary.
A GUI run cannot afford that: at ``--fast 10`` one wall millisecond is six tenths of a game tick,
and the memory readers belong to the bot's thread. So this recorder reads NOTHING. It is an
engine observer (``on_step_start`` / ``on_observe`` / ``on_step_end``, live/engine.py) and is
shown the very :class:`~live.mission.WorldView` objects the engine acts on: the first look of a
step is its ``snap_before``, the last one its ``snap_after``. On the bot's thread an event costs
a reference assignment and a queue put (measured per run: ``final.json`` ->
``recorder_overhead``); turning views into snapshot records and writing them happens on the
recorder's own thread.

What a GUI trace has that a LAN trace has not: ``header.backend = "gui"``, the game speed of a
fast run, and per step the offset into the run video (``video.t0`` / ``video.t1`` in seconds from
the first frame, ``frame0`` / ``frame1`` at the capture's frame rate), so frames can be paired
with states later. What it has not: the per-tick CRC and the action echo (there is no protocol
client), a cursor read, research progress between autosaves. Positions in ``ticks.npz`` are the
ones the engine looked at (step boundaries and the polls of a wait), not a fixed-rate sample.
``header.recorder.unavailable`` says so in every trace.

The same observer methods are the ``subscribe`` surface of the common game backend
(live/backend.py), so the recorder attaches to any backend that shows its views.
"""

from __future__ import annotations

import queue
import threading
import time
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from az.traces import format as fmt
from az.traces.record import MAX_RESOURCE_TILES, host_load, slim_delta

BACKEND = "gui"

#: What a GUI trace cannot hold (written to every header).
UNAVAILABLE = {
    "crc": "no protocol client: the GUI game has no per-tick state hash",
    "echo": "no protocol client: the actions are the mission steps (kind, params, detail)",
    "cursor": "not read: the recorder takes only the views the engine already read",
    "positions": "only at the engine's own looks (step boundaries, wait polls), not every N ticks",
    "crafting_progress": "not decoded from game memory (no verified offset)",
    "resource_amount": "ResourceEntity amounts are not decoded; tile positions only",
    "pole_groups": "derived offline from pole positions (az/traces/features.py)",
    "research_progress": "only from the newest autosave (oracle read), up to ~2 game minutes old",
    "entity_class": "a WorldView entity has a name, no class: built / natural / resource are "
    "told apart by the game data's names",
}

#: Entities converted between two yields of the recorder thread (keeps its GIL slices short).
YIELD_EVERY = 256


@dataclass(frozen=True)
class Names:
    """Which entity names are built things and which are resources (from the game data)."""

    built: frozenset[str]
    resources: frozenset[str]

    @classmethod
    def load(cls) -> Names:
        from factorio_bot import gamedata

        gd = gamedata.load()
        built = frozenset(n for n, info in gd.entities.items() if info.item)
        return cls(built, frozenset(gd.resources))

    def is_built(self, name: str) -> bool:
        return name in self.built


@dataclass(frozen=True)
class VideoLink:
    """Where the run video is and when its first frame was taken (wall clock)."""

    file: str
    fps: float
    started_wall: float

    def at(self, wall: float) -> tuple[float, int]:
        """(seconds into the video, frame index) of a wall-clock instant; never negative."""
        t = max(0.0, wall - self.started_wall)
        return round(t, 3), int(t * self.fps)

    def header(self) -> dict:
        return {"file": self.file, "fps": self.fps, "started_wall": round(self.started_wall, 3)}


def video_link(recorder) -> VideoLink | None:
    """The link of a live.video.RunRecorder, or None while it records nothing: before it
    started, or when its capture process has already ended (a capture that died leaves no
    frames to point at)."""
    video = getattr(recorder, "video", None)
    started = float(getattr(recorder, "started", 0.0) or 0.0)
    if video is None or started <= 0.0:
        return None
    proc = getattr(recorder, "proc", None)
    if proc is not None and proc.poll() is not None:
        return None
    path = Path(video)
    return VideoLink(f"{path.parent.name}/{path.name}", float(recorder.fps), started)


def entity_row(e) -> dict:
    return {
        "name": e.name,
        "cls": None,
        "x": round(float(e.x), 3),
        "y": round(float(e.y), 3),
        "dir": e.direction,
        "recipe": e.recipe,
        "contents": dict(e.contents) if e.contents else None,
        "fuel": dict(e.fuel) if e.fuel else None,
    }


def view_snapshot(
    view, names: Names, *, wall: float, after_step: int, radius: float, pause=None
) -> dict:
    """A raw snapshot record (the format of record.build_snapshot) from one WorldView."""
    px, py = float(view.x), float(view.y)
    built: list[dict] = []
    natural: dict[str, int] = {}
    resources: dict[str, int] = {}
    tiles: list[tuple[float, list]] = []
    for n, e in enumerate(view.entities):
        if pause is not None and n % YIELD_EVERY == YIELD_EVERY - 1:
            pause()
        name = e.name
        if name == "character":
            continue
        if name in names.resources:
            resources[name] = resources.get(name, 0) + 1
            d2 = (e.x - px) ** 2 + (e.y - py) ** 2
            tiles.append((d2, [name, round(float(e.x), 2), round(float(e.y), 2)]))
        elif name in names.built:
            built.append(entity_row(e))
        else:
            natural[name] = natural.get(name, 0) + 1
    built.sort(key=lambda r: (r["name"], r["x"], r["y"]))
    tiles.sort(key=lambda t: t[0])
    research = None
    if view.researched is not None:
        research = {
            "researched": sorted(view.researched),
            "current": view.researching,
            "queue": list(view.research_queue),
            "progress": None,
            "production": dict(view.production or {}),
            "finished": None,
            "autosave_tick": None,
            "age_s": None,
        }
    return {
        "tick": view.tick,
        "wall": round(wall, 3),
        "after_step": after_step,
        "pos": [round(px, 3), round(py, 3)],
        "inventory": dict(view.inventory),
        "cursor": None,
        "entities": built,
        "natural": natural,
        "resources": resources,
        "resource_tiles": [t[1] for t in tiles[:MAX_RESOURCE_TILES]],
        "research": research,
        "radius": radius,
        "source": "observed",
    }


def slim_checks(checks: list[dict]) -> list[dict]:
    """The engine's verify result per condition: what was asked, the verdict, what was seen."""
    out = []
    for c in checks or []:
        cond = c.get("cond") or {}
        row = {
            "kind": cond.get("kind"),
            "args": cond.get("args"),
            "verdict": c.get("verdict"),
            "detail": c.get("detail"),
        }
        if c.get("phase"):
            row["phase"] = c["phase"]
        out.append(row)
    return out


@dataclass
class _StepItem:
    step: Any
    result: Any
    before: Any
    after: Any
    wall0: float
    wall1: float
    looks: list[tuple[int | None, float, float]]


class GuiTraceObserver:
    """The engine observer that writes one GUI trace; ``close(final)`` finishes it.

    Nothing here may raise into the run: the engine already catches what an observer raises,
    and the recorder thread records its own errors in ``final.recorder_errors``.
    """

    def __init__(
        self,
        writer: fmt.TraceWriter,
        names: Names,
        *,
        radius: float,
        video: Callable[[], VideoLink | None] | None = None,
        wall: Callable[[], float] = time.time,
        perf: Callable[[], int] = time.perf_counter_ns,
        cpu: Callable[[], int] = time.thread_time_ns,
        threaded: bool = True,
    ):
        self.writer = writer
        self.names = names
        self.radius = radius
        self.video = video
        self.wall = wall
        self.perf = perf
        self.cpu = cpu  # CPU time of the calling thread: the recorder thread's own work
        self.errors: list[str] = []
        self._step = None
        self._before = None
        self._after = None
        self._wall0 = 0.0
        self._looks: list[tuple[int | None, float, float]] = []
        self._tick: int | None = None
        self._last_snap: tuple[object, int] | None = None  # (view, snapshot index)
        self._queue: queue.SimpleQueue = queue.SimpleQueue()
        self._thread: threading.Thread | None = None
        self._closed = False
        self._link: VideoLink | None = None
        # the cost on the bot's thread, measured by the recorder itself
        self.hot_ns = 0
        self.hot_calls = 0
        self.hot_max_ns = 0
        self.worker_ns = 0
        if threaded:
            self._thread = threading.Thread(target=self._drain, name="gui-trace", daemon=True)
            self._thread.start()

    # -- the bot's thread: references and one queue put, nothing else ---------------------

    def _spent(self, t0: int) -> None:
        dt = self.perf() - t0
        self.hot_ns += dt
        self.hot_calls += 1
        if dt > self.hot_max_ns:
            self.hot_max_ns = dt

    def on_step_start(self, step) -> None:
        t0 = self.perf()
        self._step = step
        self._before = None
        self._after = None
        self._looks = []
        self._wall0 = self.wall()
        self._spent(t0)

    def on_observe(self, view) -> None:
        t0 = self.perf()
        self._tick = view.tick
        if self._step is not None:
            if self._before is None:
                self._before = view
            self._after = view
            self._looks.append((view.tick, view.x, view.y))
        self._spent(t0)

    def on_step_end(self, step, result) -> None:
        t0 = self.perf()
        item = _StepItem(
            step, result, self._before, self._after, self._wall0, self.wall(), self._looks
        )
        self._step = None
        self._before = None
        self._after = None
        self._looks = []
        self._put(item)
        self._spent(t0)

    def on_supervisor(self, event: str, step, result=None) -> None:
        """The supervisor's observer signature: milestone events go to ``events.jsonl``."""
        if event == "milestone":
            self._put(("event", self._tick, "milestone", {"step": step.id, "tag": step.milestone}))

    def event(self, kind: str, data: dict | None = None) -> None:
        self._put(("event", self._tick, kind, data or {}))

    def _put(self, item) -> None:
        if self._closed:
            return
        if self._thread is None:
            self._handle(item)
        else:
            self._queue.put(item)

    # -- the recorder's thread ------------------------------------------------------------

    def _drain(self) -> None:
        while True:
            item = self._queue.get()
            if item is None:
                return
            self._handle(item)

    def _handle(self, item) -> None:
        t0 = self.cpu()
        try:
            if isinstance(item, _StepItem):
                self._write_step(item)
            else:
                _kind, tick, name, data = item
                self.writer.add_event(tick, name, data)
        except Exception as exc:  # the observer must never stop the run it watches
            if len(self.errors) < 200:
                self.errors.append(f"{type(exc).__name__}: {exc}")
        self.worker_ns += self.cpu() - t0

    def _snapshot(self, view, wall: float, after_step: int) -> int | None:
        if view is None:
            return None
        if self._last_snap is not None and self._last_snap[0] is view:
            return self._last_snap[1]
        pause = (lambda: time.sleep(0)) if self._thread is not None else None
        snap = view_snapshot(
            view, self.names, wall=wall, after_step=after_step, radius=self.radius, pause=pause
        )
        k = self.writer.add_snapshot(snap)
        self._last_snap = (view, k)
        return k

    def _write_step(self, it: _StepItem) -> None:
        step, result = it.step, it.result
        index = self.writer.n_steps
        snap_before = self._snapshot(it.before, it.wall0, index - 1)
        snap_after = self._snapshot(it.after, it.wall1, index)
        for tick, x, y in it.looks:
            if tick is not None:
                self.writer.pos(tick, x, y)
        tick1 = result.tick1 if result.tick1 is not None else getattr(it.after, "tick", None)
        rec = {
            "step": step.id,
            "kind": step.kind,
            "params": dict(step.params),
            "milestone": step.milestone or "",
            "status": result.status,
            "outcome": fmt.outcome_of(result.status, result.attempts),
            "attempts": result.attempts,
            "verdict": result.verdict,
            "checks": slim_checks(result.checks),
            "wall_s": round(it.wall1 - it.wall0, 3),
            "wall0": round(it.wall0, 3),
            "game_s": round(float(result.duration), 3),
            "tick0": result.tick0 if result.tick0 is not None else getattr(it.before, "tick", None),
            "tick1": tick1,
            "detail": result.detail,
            "delta": slim_delta(result.delta, self.names.is_built),
            "snap_before": snap_before,
            "snap_after": snap_after,
            "deviations": 0,
            "looks": len(it.looks),
            "macro": None,
            "video": self._video(it.wall0, it.wall1),
        }
        self.writer.add_step(rec)
        if step.milestone and result.status == "verified":
            self.writer.add_event(tick1, "step-in-milestone", {"step": step.id})

    def _video(self, wall0: float, wall1: float) -> dict | None:
        link = self.video() if self.video is not None else None
        if link is None:
            return None
        self._link = link
        t0, f0 = link.at(wall0)
        t1, f1 = link.at(wall1)
        return {"file": link.file, "t0": t0, "t1": t1, "frame0": f0, "frame1": f1}

    # -- the end --------------------------------------------------------------------------

    def overhead(self) -> dict:
        return {
            "bot_thread_calls": self.hot_calls,
            "bot_thread_s": round(self.hot_ns / 1e9, 6),
            "bot_thread_max_call_ms": round(self.hot_max_ns / 1e6, 4),
            "bot_thread_mean_call_us": round(self.hot_ns / 1e3 / max(1, self.hot_calls), 3),
            "recorder_thread_cpu_s": round(self.worker_ns / 1e9, 3),
        }

    def close(self, final: dict | None = None, timeout: float = 120.0) -> None:
        if self._closed:
            return
        self._closed = True
        if self._thread is not None:
            self._queue.put(None)
            self._thread.join(timeout=timeout)
            if self._thread.is_alive():
                self.errors.append("the recorder thread did not finish in time")
        link = self._link  # the video the steps point into (its capture has ended by now)
        final = dict(final or {})
        final["recorder_errors"] = self.errors[:50]
        final["recorder_error_count"] = len(self.errors)
        final["steps_recorded"] = self.writer.n_steps
        final["snapshots_recorded"] = self.writer.n_snapshots
        final["recorder_overhead"] = self.overhead()
        final["video"] = link.header() if link is not None else None
        self.writer.close(final)


# -- header and final record of a speedrun -----------------------------------------------------


def make_header(
    *,
    trace_id: str,
    seed: int | None,
    speed: float,
    pristine: bool,
    mission_name: str,
    n_steps: int,
    through: str,
    radius: float,
    video: bool,
    role: str = "train",
    source: str = "live",
    resumed_from: dict | None = None,
    code: dict | None = None,
    host: dict | None = None,
    recorder: str = "az.traces.gui",
) -> dict:
    """The header of a GUI trace. ``seed`` None: the map's seed is not known (a run on a
    caller's own save), written as -1 with ``map_gen.seed_known = false``."""
    from az.traces.collect import GAME

    known = seed is not None
    seed_value = int(seed) if seed is not None else -1
    return {
        "trace_id": trace_id,
        "backend": BACKEND,
        "seed": seed_value,
        "map_gen": {
            "seed": seed_value if known else None,
            "seed_known": known,
            "settings": "default (factorio --create)",
        },
        "game": GAME,
        "pristine": bool(pristine),
        "speed": float(speed),
        "plan": {
            "id": f"compiler-{seed_value}-gui",
            "kind": "compiler",
            "name": mission_name,
            "through": through,
            "n_steps": int(n_steps),
            "perturbation": None,
        },
        "code": code or {},
        "host": host if host is not None else host_load(None),
        "recorder": {
            "name": recorder,
            "source": source,
            "radius": radius,
            "capabilities": {
                "crc": False,
                "echo": False,
                "snapshots": True,
                "positions": "engine-looks",
                "video": bool(video),
            },
            "unavailable": UNAVAILABLE,
        },
        "role": role,
        "epoch": None,
        "resumed_from": resumed_from,
        "started_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
    }


def final_from_report(report: dict) -> dict:
    """``final.json`` of a GUI trace from the speedrun's report (per-step list and paths out)."""
    keep = {k: v for k, v in report.items() if k not in ("steps", "workdir", "argv", "video")}
    ticks = {k: int(v) for k, v in (report.get("milestone_ticks") or {}).items() if v is not None}
    complete = bool(report.get("complete"))
    return {
        "kind": "compiler",
        "backend": BACKEND,
        "complete": complete,
        "outcome": "complete" if complete else "incomplete",
        "milestone_ticks": ticks,
        "milestones_reached": list(report.get("milestones_reached") or []),
        "furthest_milestone": report.get("furthest_milestone"),
        "stopped_at": report.get("stopped_at"),
        "stop_reason": report.get("stop_reason"),
        "recoveries": report.get("recoveries") or [],
        "pristine": report.get("pristine"),
        "fast": report.get("fast"),
        "report": keep,
    }


def traces_root() -> Path:
    """Where live GUI runs put their traces: ``$FBOT_TRACES`` or the cache tree."""
    import os

    env = os.environ.get("FBOT_TRACES")
    return Path(env) if env else Path.home() / ".cache" / "factorio-bot" / "traces"


def open_trace(
    trace_dir: Path,
    *,
    run_id: str,
    seed: int | None,
    speed: float,
    pristine: bool,
    mission,
    through: str,
    radius: float,
    video: Callable[[], VideoLink | None] | None = None,
    resumed_from: dict | None = None,
    names: Names | None = None,
    code: dict | None = None,
    threaded: bool = True,
) -> GuiTraceObserver:
    """Start recording one live GUI run into `trace_dir` (a resumed run gets a new part)."""
    from az.traces.collect import code_info, count_factorio

    header = make_header(
        trace_id=run_id,
        seed=seed,
        speed=speed,
        pristine=pristine,
        mission_name=mission.name,
        n_steps=len(mission.steps),
        through=through,
        radius=radius,
        video=video is not None,
        resumed_from=resumed_from,
        code=code if code is not None else code_info(),
        host=host_load(count_factorio()),
    )
    return GuiTraceObserver(
        fmt.TraceWriter(trace_dir, header),
        names or Names.load(),
        radius=radius,
        video=video,
        threaded=threaded,
    )


def next_part(root: Path, run_id: str) -> Path:
    """`root/run_id`, or `root/run_id-partN` when an earlier process of the run left a trace
    (a trace directory is one process of a run; a resumed run makes a new one)."""
    run_id = fmt.plain_name(run_id)
    first = Path(root) / run_id
    if not (first / fmt.HEADER).exists():
        return first
    n = 2
    while (Path(root) / f"{run_id}-part{n}" / fmt.HEADER).exists():
        n += 1
    return Path(root) / f"{run_id}-part{n}"


# -- how much the recorder costs the bot: a benchmark without a game ----------------------------


def bench(
    trace_dir: Path, entities: int = 1200, steps: int = 300, rounds: int = 5, built_every: int = 25
) -> dict:
    """The recorder's cost on the engine's thread, measured on a fake backend whose every look
    is a view of `entities` entities (one in `built_every` a built one, the rest trees: a
    snapshot lists built entities and only counts the others): the same `steps`-step mission
    is run `rounds` times with no observer and `rounds` times recorded (alternating), and the
    medians are compared. The fake engine never waits, so its thread and the recorder's
    compete for the interpreter all the time: the worst case for the engine.

    ``added_us_per_step`` is the difference of the two medians per step, so it includes the
    time the recorder's thread takes the interpreter away from the engine's; it is noisy on a
    busy machine, which is what ``spread_us_per_step`` (the range of the unrecorded rounds)
    says. ``bot_thread_us_per_step`` is what the observer's own calls took.
    """
    import statistics

    from live.engine import Engine
    from live.mission import EntitySpec, Step, WorldView, has_item

    class Backend:
        def __init__(self):
            self.tick = 0
            self.base = [
                EntitySpec(
                    "tree-01" if n % built_every else "stone-furnace", float(n % 50), float(n // 50)
                )
                for n in range(entities)
            ]

        def observe(self) -> WorldView:
            self.tick += 30
            return WorldView(tick=self.tick, inventory={"coal": 5}, entities=list(self.base))

        def do_walk(self, step):
            return "walked"

    mission = [
        Step(f"m1-{n:04d}-walk", "walk", {"x": 1.0, "y": 2.0}, expect=[has_item("coal", 1)])
        for n in range(steps)
    ]
    names = Names(frozenset({"stone-furnace"}), frozenset())

    def run(observer) -> float:
        engine = Engine(Backend(), log=lambda m: None, observer=observer)
        t0 = time.perf_counter()
        for step in mission:
            engine.run_step(step)
        return time.perf_counter() - t0

    plain, recorded, hot, cpu = [], [], [], []
    for r in range(rounds):
        plain.append(run(None))
        header = make_header(
            trace_id=f"bench-{r}",
            seed=0,
            speed=1.0,
            pristine=True,
            mission_name="bench",
            n_steps=steps,
            through="M1",
            radius=24.0,
            video=False,
            code={},
            host={},
        )
        obs = GuiTraceObserver(
            fmt.TraceWriter(Path(trace_dir) / f"bench-{r}", header), names, radius=24.0
        )
        recorded.append(run(obs))
        obs.close({"complete": True})
        hot.append(obs.hot_ns / 1e3 / steps)
        cpu.append(obs.worker_ns / 1e3 / steps)
    per = 1e6 / steps
    return {
        "entities_per_view": entities,
        "built_per_view": len(range(0, entities, built_every)),
        "steps": steps,
        "rounds": rounds,
        "plain_us_per_step": round(statistics.median(plain) * per, 1),
        "recorded_us_per_step": round(statistics.median(recorded) * per, 1),
        "added_us_per_step": round(
            (statistics.median(recorded) - statistics.median(plain)) * per, 1
        ),
        "spread_us_per_step": round((max(plain) - min(plain)) * per, 1),
        "bot_thread_us_per_step": round(statistics.median(hot), 1),
        "recorder_thread_cpu_us_per_step": round(statistics.median(cpu), 1),
    }


def main(argv: list[str] | None = None) -> int:
    import argparse
    import json
    import tempfile

    ap = argparse.ArgumentParser(description="the GUI trace recorder's cost on the bot's thread")
    ap.add_argument("command", choices=("bench",))
    ap.add_argument("--entities", type=int, default=1200)
    ap.add_argument("--steps", type=int, default=300)
    ap.add_argument("--rounds", type=int, default=5)
    ap.add_argument("--built-every", type=int, default=25, help="one entity in N is a built one")
    args = ap.parse_args(argv)
    with tempfile.TemporaryDirectory(prefix="gui-trace-bench-") as tmp:
        out = bench(Path(tmp), args.entities, args.steps, args.rounds, args.built_every)
        print(json.dumps(out, indent=1))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
