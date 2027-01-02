"""The recorder: turns what a live run sees into a trace (az/traces/format.py).

``Recorder`` only OBSERVES. It owns a :class:`~az.traces.format.TraceWriter` and is told about
three things by az/traces/hook.py (which wraps the bot's engine and session from outside, so the
bot's own code is untouched):

* the engine is about to run / has run a mission step (``step_begin`` / ``step_end``): a world
  snapshot is read from the server's memory at every step boundary and the engine's own result
  becomes one ``steps.jsonl`` record;
* the protocol client saw the server's state hash of a tick (``crc``): one ``uint32`` per tick;
* a sampler thread (``Sampler``) reads the character's position every few ticks and copies the
  action echo (every input action the server ran, all players) out of the client's statistics.

Every reader is an injected callable, so the whole module runs against fakes in the fast suite.
The live parts are exercised by the ``-m game`` test and the real runs.
"""

from __future__ import annotations

import os
import threading
import time
from collections.abc import Callable
from dataclasses import dataclass, field
from pathlib import Path

from az.traces import format as fmt

#: Resource entities in a snapshot's ``resource_tiles`` list are limited to this many (nearest).
MAX_RESOURCE_TILES = 64

#: What this recorder can and cannot read from the server's memory (written to every header).
UNAVAILABLE = {
    "crafting_progress": "not decoded from server memory (no verified offset)",
    "resource_amount": "ResourceEntity amounts are not decoded; tile positions only",
    "pole_groups": "derived offline from pole positions (az/traces/features.py), not the "
    "game's electric network ids",
    "research_progress": "only from the newest autosave (oracle read), up to ~2 game minutes old",
}


@dataclass
class RecorderConfig:
    pos_every_ticks: int = 6  # character position sampling period (10 Hz at 60 UPS)
    radius: float = 48.0  # tiles around the character a snapshot covers
    resource_radius: float = 20.0
    sampler_wall_s: float = 0.04  # sampler thread wake-up (wall)
    flush_every_s: float = 300.0  # array streams are written out this often (crash tolerance)


def _no_entities(x: float, y: float, r: float) -> list:
    """No entity reader: nothing around (x, y) within r."""
    return []


@dataclass
class Readers:
    """Everything the recorder reads, as callables (fakes in tests, memory readers live)."""

    tick: Callable[[], int | None]
    position: Callable[[], tuple[float, float] | None]
    inventory: Callable[[], dict[str, int]]
    cursor: Callable[[], tuple[str, int] | None] = lambda: None
    entities: Callable[[float, float, float], list] = field(default=_no_entities)  # EntityView-like
    research: Callable[[], dict | None] = lambda: None  # oracle progress dump, or None
    research_age_s: Callable[[], float | None] = lambda: None
    is_built: Callable[[str], bool] = lambda name: True
    echo: Callable[[], list] = lambda: []  # the client's echoed_actions list (may change object)
    deviations: Callable[[], int] = lambda: 0  # backend deviation counter (power top-ups, ...)
    wall: Callable[[], float] = time.time


def entity_row(e) -> dict:
    return {
        "name": e.name,
        "cls": e.cls,
        "x": round(float(e.x), 3),
        "y": round(float(e.y), 3),
        "dir": e.direction,
        "recipe": e.recipe,
        "contents": dict(e.contents) if e.contents else None,
        "fuel": dict(e.fuel) if e.fuel else None,
    }


def _classify_entities(
    ents, pos: tuple[float, float], cfg: RecorderConfig, is_built: Callable[[str], bool]
) -> tuple[list[dict], dict[str, int], dict[str, int], list[tuple[float, list]]]:
    built, natural, resources, tiles = [], {}, {}, []
    r2 = cfg.resource_radius**2
    for e in ents:
        if e.cls == "Character":
            continue
        if e.cls == "ResourceEntity":
            resources[e.name] = resources.get(e.name, 0) + 1
            d2 = (e.x - pos[0]) ** 2 + (e.y - pos[1]) ** 2
            if d2 <= r2:
                tiles.append((d2, [e.name, round(float(e.x), 2), round(float(e.y), 2)]))
        elif is_built(e.name):
            built.append(entity_row(e))
        else:
            natural[e.name] = natural.get(e.name, 0) + 1
    built.sort(key=lambda r: (r["name"], r["x"], r["y"]))
    tiles.sort(key=lambda t: t[0])
    return built, natural, resources, tiles


def _format_research(prog: dict | None, age_s: float | None) -> dict | None:
    if prog is None:
        return None
    return {
        "researched": sorted(prog.get("researched") or []),
        "current": prog.get("current"),
        "queue": list(prog.get("queue") or []),
        "progress": prog.get("progress"),
        "production": prog.get("production") or {},
        "finished": prog.get("finished"),
        "autosave_tick": prog.get("ticks"),
        "age_s": age_s,
    }


def build_snapshot(readers: Readers, cfg: RecorderConfig, after_step: int) -> dict | None:
    """One raw world snapshot, or None when the character cannot be read."""
    pos = readers.position()
    if pos is None:
        return None
    tick = readers.tick()
    ents = readers.entities(pos[0], pos[1], cfg.radius)
    built, natural, resources, tiles = _classify_entities(ents, pos, cfg, readers.is_built)
    cursor = readers.cursor()
    prog = readers.research()
    research = _format_research(prog, readers.research_age_s() if prog is not None else None)
    return {
        "tick": tick,
        "wall": round(readers.wall(), 3),
        "after_step": after_step,
        "pos": [round(float(pos[0]), 3), round(float(pos[1]), 3)],
        "inventory": dict(readers.inventory()),
        "cursor": list(cursor) if cursor else None,
        "entities": built,
        "natural": natural,
        "resources": resources,
        "resource_tiles": [t[1] for t in tiles[:MAX_RESOURCE_TILES]],
        "research": research,
        "radius": cfg.radius,
    }


def slim_delta(delta: dict | None, is_built: Callable[[str], bool]) -> dict:
    """The engine's observed delta without the natural entities that merely came into view:
    the inventory change in full, built entities as rows, natural ones as counts per name."""
    out: dict = {}
    if not delta:
        return out
    if delta.get("inventory"):
        out["inventory"] = dict(delta["inventory"])
    ents = delta.get("entities") or {}
    slim: dict = {}
    for key in ("added", "removed", "changed"):
        rows = ents.get(key) or []
        built = [r for r in rows if is_built(r.get("name", ""))]
        natural: dict[str, int] = {}
        for r in rows:
            if not is_built(r.get("name", "")):
                natural[r.get("name", "?")] = natural.get(r.get("name", "?"), 0) + 1
        if built:
            slim[key] = built
        if natural:
            slim[f"{key}_natural"] = natural
    if slim:
        out["entities"] = slim
    return out


def host_load(factorio_count: int | None = None) -> dict:
    """Host state at the start of a recording (load average, memory, our neighbours)."""
    try:
        load = list(os.getloadavg())
    except OSError:
        load = []
    avail = None
    try:
        for line in Path("/proc/meminfo").read_text().splitlines():
            if line.startswith("MemAvailable:"):
                avail = round(int(line.split()[1]) / 1024 / 1024, 1)
    except OSError:
        pass  # no /proc/meminfo here: the trace leaves available memory unset
    return {
        "loadavg": load,
        "mem_available_gb": avail,
        "cpu_count": os.cpu_count(),
        "concurrent_factorio": factorio_count,
    }


class Recorder:
    """Observes one episode; ``close(final)`` finishes the trace."""

    def __init__(
        self, writer: fmt.TraceWriter, readers: Readers, cfg: RecorderConfig | None = None
    ):
        self.writer = writer
        self.readers = readers
        self.cfg = cfg or RecorderConfig()
        self.errors: list[str] = []
        self._begin: dict[str, tuple[int | None, int | None, float, int]] = {}
        self._last_snap = -1  # index of the newest snapshot (the "after" of the previous step)
        self._echo_i = 0
        self._echo_src: int | None = None
        self._lock = threading.Lock()
        self.macro_index: int | None = None  # set by a macro-plan driver
        self.macro_meta: dict | None = None
        self.steps_seen = 0

    # -- helpers ------------------------------------------------------------------------

    def _safe_snapshot(self, after_step: int) -> int | None:
        """Take a snapshot; a read failure is recorded and the step goes on without one."""
        try:
            snap = build_snapshot(self.readers, self.cfg, after_step)
        except Exception as exc:  # the observer must never stop the run it watches
            self.errors.append(f"snapshot after step {after_step}: {type(exc).__name__}: {exc}")
            return None
        return None if snap is None else self.writer.add_snapshot(snap)

    # -- engine events ------------------------------------------------------------------

    def step_begin(self, step) -> None:
        """Called just before the engine runs `step` (reuses the previous step's closing
        snapshot as this step's opening one, so each boundary is read once)."""
        if self._last_snap < 0:
            first = self._safe_snapshot(-1)
            if first is not None:
                self._last_snap = first
        self._begin[step.id] = (
            self._last_snap if self._last_snap >= 0 else None,
            self.readers.tick(),
            time.monotonic(),
            self.readers.deviations(),
        )

    def step_end(self, step, result) -> int:
        """Called with the engine's StepResult: writes the step record and the closing snapshot."""
        snap_before, tick0, mono0, dev0 = self._begin.pop(
            step.id, (None, None, time.monotonic(), 0)
        )
        index = self.writer.n_steps
        snap_after = self._safe_snapshot(index)
        deviations = max(0, self.readers.deviations() - dev0)
        rec = {
            "step": step.id,
            "kind": step.kind,
            "params": dict(step.params),
            "milestone": step.milestone or "",
            "status": result.status,
            "outcome": fmt.outcome_of(result.status, result.attempts, deviations),
            "attempts": result.attempts,
            "wall_s": round(time.monotonic() - mono0, 3),
            "tick0": result.tick0 if result.tick0 is not None else tick0,
            "tick1": result.tick1 if result.tick1 is not None else self.readers.tick(),
            "detail": result.detail,
            "delta": slim_delta(result.delta, self.readers.is_built),
            "snap_before": snap_before,
            "snap_after": snap_after,
            "deviations": deviations,
            "macro": self.macro_meta,
        }
        self.writer.add_step(rec)
        self.steps_seen += 1
        if snap_after is not None:
            self._last_snap = snap_after
        if step.milestone and result.status == "verified":
            self.writer.add_event(rec["tick1"], "step-in-milestone", {"step": step.id})
        return index

    # -- streams ------------------------------------------------------------------------------

    def crc(self, tick: int, value: int) -> None:
        self.writer.crc(tick, value)

    def sample(self, last_pos_tick: int | None) -> int | None:
        """One sampler pass: the position if `pos_every_ticks` ticks have passed, then any new
        echoed actions. Returns the tick of the newest position sample."""
        try:
            tick = self.readers.tick()
            if tick is not None and (
                last_pos_tick is None or tick - last_pos_tick >= self.cfg.pos_every_ticks
            ):
                pos = self.readers.position()
                if pos is not None:
                    self.writer.pos(tick, pos[0], pos[1])
                    last_pos_tick = tick
            self._drain_echo()
        except Exception as exc:  # torn memory read, client replaced mid-read, ...
            if len(self.errors) < 200:
                self.errors.append(f"sample: {type(exc).__name__}: {exc}")
        return last_pos_tick

    def _drain_echo(self) -> None:
        actions = self.readers.echo()
        src = id(actions)
        if src != self._echo_src:  # a rejoin gives a new client: its list starts again
            self._echo_src, self._echo_i = src, 0
            self.writer.add_event(self.readers.tick(), "echo-source-changed")
        new = list(actions[self._echo_i :])
        self._echo_i += len(new)
        for tick, player, name, data in new:
            self.writer.add_echo(tick, player, name, _plain(data))

    # -- events and the end ----------------------------------------------------------------------

    def event(self, kind: str, data: dict | None = None) -> None:
        self.writer.add_event(self.readers.tick(), kind, data)

    def close(self, final: dict | None = None) -> None:
        final = dict(final or {})
        final["recorder_errors"] = self.errors[:50]
        final["recorder_error_count"] = len(self.errors)
        final["steps_recorded"] = self.writer.n_steps
        final["snapshots_recorded"] = self.writer.n_snapshots
        self.writer.close(final)


def _plain(data):
    """Echo action data as JSON-friendly values (tuples, bytes, enums)."""
    if isinstance(data, (list, tuple)):
        return [_plain(d) for d in data]
    if isinstance(data, (bytes, bytearray)):
        return data.hex()
    if isinstance(data, (int, float, str, bool)) or data is None:
        return data
    if isinstance(data, dict):
        return {str(k): _plain(v) for k, v in data.items()}
    return str(data)


@dataclass
class Sampler:
    """A thread that calls ``recorder.sample`` until stopped and flushes the arrays now and then."""

    recorder: Recorder
    clock: Callable[[], float] = time.monotonic
    sleep: Callable[[float], None] = time.sleep
    _stop: threading.Event = field(default_factory=threading.Event)
    _thread: threading.Thread | None = None

    def start(self) -> None:
        self._thread = threading.Thread(target=self._run, name="trace-sampler", daemon=True)
        self._thread.start()

    def _run(self) -> None:
        last: int | None = None
        flushed = self.clock()
        while not self._stop.is_set():
            last = self.recorder.sample(last)
            if self.clock() - flushed >= self.recorder.cfg.flush_every_s:
                flushed = self.clock()
                try:
                    self.recorder.writer.flush_arrays()
                except OSError as exc:
                    self.recorder.errors.append(f"flush: {exc}")
            self._stop.wait(self.recorder.cfg.sampler_wall_s)

    def stop(self) -> None:
        self._stop.set()
        if self._thread is not None:
            self._thread.join(timeout=5.0)
