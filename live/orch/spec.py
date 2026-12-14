"""Job specs and the orchestrator's config.

A job spec is JSON. Common keys::

    {"kind": "mission" | "trace" | "rollout",
     "name": "m3-a",                      optional; default <kind>-<n>
     "priority": 5,                       0 (lowest) .. 9 (highest)
     "seed": 424242,                      the map (headless backend template)
     "budget": {"ticks": 216000, "wall": 3600},   either, both or neither
     "max_preemptions": 20,               then the job is no longer a victim
     "checkpoint_every_ticks": 36000,     overrides the config
     "start_from": "/path/to/checkpoint"} start from a checkpoint (any job's)

``mission`` / ``trace``: exactly one of
    "mission": "/path/to/compiled.json"
    "compile": {"through": "M3", "oracle": "/path/to/map.json", ...speedrun flags}
  and optionally "milestones": ["M1", "M2"] (run only those) or "through": "M2"
  (run up to and including that milestone). ``trace`` additionally records a
  per-tick trace (live/orch/trace.py) next to the journal.

``rollout``:
    "entry": "package.module:function"     called as function(backend, budget)
    "args": {...}                           passed as budget.args

``live`` is reserved for the GUI bot (one at a time, needs a display); it is
rejected until a live runner exists (see ORCHESTRATOR.md).
"""

from __future__ import annotations

import json
import os
from dataclasses import asdict, dataclass, field, fields
from pathlib import Path

KINDS = ("mission", "trace", "rollout")
RESERVED_KINDS = ("live",)
DEFAULT_PRIORITY = 5
DEFAULT_MAX_PREEMPTIONS = 1000


class SpecError(ValueError):
    pass


def validate(spec: dict) -> dict:
    """A normalised copy of `spec`, or SpecError naming the first problem."""
    if not isinstance(spec, dict):
        raise SpecError("a job spec is a JSON object")
    spec = json.loads(json.dumps(spec))  # deep copy, and proof it is JSON
    kind = spec.get("kind")
    if kind in RESERVED_KINDS:
        raise SpecError(f"kind {kind!r} is reserved: no runner implements it yet")
    if kind not in KINDS:
        raise SpecError(f"kind must be one of {', '.join(KINDS)} (got {kind!r})")
    prio = spec.setdefault("priority", DEFAULT_PRIORITY)
    if not isinstance(prio, int) or isinstance(prio, bool) or not 0 <= prio <= 9:
        raise SpecError(f"priority must be an integer 0-9 (got {prio!r})")
    mp = spec.setdefault("max_preemptions", DEFAULT_MAX_PREEMPTIONS)
    if not isinstance(mp, int) or mp < 0:
        raise SpecError(f"max_preemptions must be a non-negative integer (got {mp!r})")
    budget = spec.setdefault("budget", {})
    if not isinstance(budget, dict) or set(budget) - {"ticks", "wall"}:
        raise SpecError("budget is {'ticks': N, 'wall': seconds}")
    for key, val in budget.items():
        if val is not None and (not isinstance(val, (int, float)) or val <= 0):
            raise SpecError(f"budget.{key} must be positive (got {val!r})")
    every = spec.get("checkpoint_every_ticks")
    if every is not None and (not isinstance(every, int) or every <= 0):
        raise SpecError("checkpoint_every_ticks must be a positive integer")
    seed = spec.setdefault("seed", 424242)
    if not isinstance(seed, int):
        raise SpecError("seed must be an integer")
    if kind in ("mission", "trace"):
        has = [k for k in ("mission", "compile") if spec.get(k)]
        if len(has) != 1:
            raise SpecError("a mission job needs exactly one of 'mission' (a path) or 'compile'")
        if "mission" in has:
            path = Path(spec["mission"]).expanduser()
            if not path.is_file():
                raise SpecError(f"no mission file {path}")
            spec["mission"] = str(path.resolve())
        else:
            comp = spec["compile"]
            if not isinstance(comp, dict) or not comp.get("through"):
                raise SpecError("compile needs at least {'through': 'M<n>'}")
        if spec.get("milestones") is not None and spec.get("through") is not None:
            raise SpecError("give 'milestones' or 'through', not both")
        ms = spec.get("milestones")
        if ms is not None and (not isinstance(ms, list) or not all(isinstance(m, str) for m in ms)):
            raise SpecError("milestones is a list of milestone tags")
    else:
        entry = spec.get("entry")
        if not isinstance(entry, str) or ":" not in entry:
            raise SpecError("a rollout needs 'entry': 'module:function'")
        if not isinstance(spec.setdefault("args", {}), dict):
            raise SpecError("rollout args is an object")
    start = spec.get("start_from")
    if start is not None:
        path = Path(start).expanduser()
        if not (path / "manifest.json").is_file():
            raise SpecError(f"start_from {path} is not a checkpoint (no manifest.json)")
        spec["start_from"] = str(path.resolve())
    return spec


def default_slots() -> int:
    """CPU slots: one game per slot, cores minus four (the owner's rule), at least one."""
    return max(1, (os.cpu_count() or 1) - 4)


@dataclass
class Config:
    """Orchestrator settings: ``<root>/config.json`` over these defaults, CLI over both."""

    #: Games run at once. Capped by CPU, never by memory (the owner's call).
    slots: int = field(default_factory=default_slots)
    #: A periodic checkpoint at the first step boundary this many game ticks
    #: after the last checkpoint (36000 = 10 game minutes). 0 turns it off.
    checkpoint_every_ticks: int = 36000
    #: Checkpoint at each milestone completed.
    checkpoint_milestones: bool = True
    #: Rotation: keep this many newest checkpoints per job, plus every milestone one.
    keep_checkpoints: int = 3
    #: Starvation protection: a waiting job gains one priority level per this
    #: many seconds in the queue (capped at 9). 0 turns aging off.
    aging_seconds: float = 900.0
    #: A running job is not preempted before it has run this long (anti-thrash).
    min_run_seconds: float = 20.0
    #: How long the daemon waits for a preempted/paused worker to checkpoint and
    #: exit before it logs a warning (it never kills one for being slow).
    preempt_warn_seconds: float = 300.0
    #: Daemon loop period (seconds).
    poll_seconds: float = 0.5
    #: Least wall time between two progress events of a worker (seconds).
    progress_seconds: float = 1.0
    #: Root of the headless backend's confinement (game saves live here).
    #: Empty: the orchestrator root itself.
    headless_root: str = ""

    @classmethod
    def load(cls, root: Path | str, **overrides) -> Config:
        cfg = cls()
        path = Path(root) / "config.json"
        if path.exists():
            data = json.loads(path.read_text())
            known = {f.name for f in fields(cls)}
            unknown = set(data) - known
            if unknown:
                raise SpecError(f"{path}: unknown keys {sorted(unknown)}")
            for key, val in data.items():
                setattr(cfg, key, val)
        for key, val in overrides.items():
            if val is not None:
                setattr(cfg, key, val)
        if cfg.slots < 1:
            raise SpecError("slots must be >= 1")
        return cfg

    def as_dict(self) -> dict:
        return asdict(self)


def orch_root() -> Path:
    """``$FBOT_ORCH_ROOT``, else inside the headless backend's own (tainted) tree."""
    env = os.environ.get("FBOT_ORCH_ROOT")
    if env:
        return Path(env).expanduser().resolve()
    from live.headless_server import default_root

    return default_root() / "orch"
