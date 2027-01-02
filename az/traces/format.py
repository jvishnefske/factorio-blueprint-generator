"""The trace format (version 1): raw, wide records of one live episode.

One directory per episode. The streams are RAW: what the bot saw and did, with no feature
extraction and no labels. Features and labels are derived offline (az/traces/features.py,
labels.py), so a signal nobody thought of can be tried later on old traces without playing
the game again. docs/AZ-TRACES.md has the field-by-field description.

    header.json      who/what/where: seed, map settings, game version, pristine flag, plan, git
                     sha, host load at start, what the recorder could and could not read
    steps.jsonl      one record per mission step the engine ran (primitive, arguments, outcome,
                     attempts, wall seconds, game ticks, the engine's observed delta)
    snapshots.jsonl  (.xz once closed) the world at step boundaries, from server memory:
                     inventory, every built entity with its raw decoded fields, research state
    ticks.npz        the per-tick stream: server tick, the server's state hash (CRC) of every
                     tick, the character's position every few ticks, the action echo
    events.jsonl     milestones, joins and rejoins, anything else with a tick
    macro.npz        (macro plans only) the 172-float macro-world vector and mask before each
                     macro action, the action ids and their real start/end seconds
    final.json       how the episode ended, the supervisor's report (paths made relative)

Compact: JSON lines, xz for the snapshots, deflate for the arrays. No usernames, tokens or
absolute paths are written (`scrub`); `validate` checks for them.
"""

from __future__ import annotations

import json
import lzma
import os
import re
import threading
from collections.abc import Iterator
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

FORMAT_VERSION = 1

HEADER = "header.json"
STEPS = "steps.jsonl"
SNAPSHOTS = "snapshots.jsonl"
SNAPSHOTS_XZ = "snapshots.jsonl.xz"
TICKS = "ticks.npz"
EVENTS = "events.jsonl"
MACRO = "macro.npz"
FINAL = "final.json"
ECHO = "echo.jsonl"
ECHO_XZ = "echo.jsonl.xz"

#: Header keys every trace has.
REQUIRED_HEADER = (
    "format_version",
    "trace_id",
    "seed",
    "map_gen",
    "game",
    "pristine",
    "speed",
    "plan",
    "code",
    "host",
    "recorder",
)
#: Plan kinds the recorder knows (``plan.kind``).
PLAN_KINDS = ("compiler", "scripted", "perturbed")
#: Step outcomes (``steps.jsonl`` ``outcome``).
OUTCOMES = ("accepted", "recovered", "failed", "deviation")
#: Strings that must never reach a trace file.
FORBIDDEN = ("/home/", "jvishnefske", "@gmail", "password", "token=", "rcon_password")


_PLAIN_NAME = re.compile(r"[A-Za-z0-9][A-Za-z0-9._-]*")


def plain_name(name: object) -> str:
    """`name` if it is one plain path component (letters, digits, ``._-``; no separators, no
    ``..``), else a TraceError. Names that come from a file or the command line go through here
    before they are joined onto a directory."""
    text = str(name)
    if _PLAIN_NAME.fullmatch(text) is None or ".." in text:
        raise TraceError(f"not a plain file name: {text!r}")
    return text


class TraceError(ValueError):
    """A trace directory that cannot be read or fails validation."""


def scrub(text: str, home: str | None = None) -> str:
    """Replace this machine's home and scratch paths so no username/path is stored."""
    if "/" not in text:  # no path in it: most strings of a trace are names (and a recorder
        return text  # writes hundreds per snapshot, on a thread next to the bot's)
    home = home or os.path.expanduser("~")
    out = text.replace(str(Path(home) / ".hermes" / "cache" / "scratch"), "$SCRATCH")
    out = out.replace(home, "$HOME")
    return re.sub(r"/home/[A-Za-z0-9_.-]+", "$HOME", out)


def scrub_obj(obj, home: str | None = None):
    """`scrub` applied to every string inside nested dict/list values."""
    if isinstance(obj, str):
        return scrub(obj, home)
    if isinstance(obj, dict):
        return {scrub(str(k), home): scrub_obj(v, home) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [scrub_obj(v, home) for v in obj]
    return obj


def outcome_of(status: str, attempts: int, deviations: int = 0) -> str:
    """accepted / recovered / failed / deviation, from the engine's status and attempt count."""
    if status != "verified":
        return "failed"
    if deviations:
        return "deviation"
    return "recovered" if attempts > 1 else "accepted"


def _dump(obj) -> str:
    return json.dumps(obj, separators=(",", ":"), sort_keys=True, default=_default)


def _default(o):
    if isinstance(o, (np.integer,)):
        return int(o)
    if isinstance(o, (np.floating,)):
        return float(o)
    if isinstance(o, (set, frozenset)):
        return sorted(o)
    raise TypeError(f"not JSON serialisable: {type(o).__name__}")


# --------------------------------------------------------------------------------------------
# writing


#: Every file a recording writes into its directory, the temporary ones included.
TRACE_FILES = (
    HEADER,
    STEPS,
    SNAPSHOTS,
    SNAPSHOTS_XZ,
    SNAPSHOTS_XZ + ".tmp",
    TICKS,
    "ticks.tmp.npz",
    EVENTS,
    MACRO,
    FINAL,
    ECHO,
    ECHO_XZ,
    ECHO_XZ + ".tmp",
)


def clear_trace(directory: Path | str) -> list[str]:
    """Remove what an earlier recording left in `directory`; the names removed.

    A recording is one episode from its first step, so a job that is run again (interrupted,
    preempted, retried) must not add to the files of the attempt before it: the old steps would
    sit in front of the new ones. Only the trace's own files go; anything else stays."""
    d = Path(directory)
    gone = []
    for name in TRACE_FILES:
        p = d / name
        if p.is_file() or p.is_symlink():
            p.unlink()
            gone.append(name)
    return gone


class TraceWriter:
    """Writes one trace directory incrementally (a crash leaves a readable partial trace).

    Always a fresh trace: what an earlier recording left in the directory is removed first.

    Thread-safe: the recorder's sampler thread writes ticks while the engine's thread writes
    steps and snapshots."""

    def __init__(self, directory: Path | str, header: dict):
        self.dir = Path(directory)
        self.dir.mkdir(parents=True, exist_ok=True)
        header = {"format_version": FORMAT_VERSION, **header}
        missing = [k for k in REQUIRED_HEADER if k not in header]
        if missing:
            raise TraceError(f"header lacks {missing}")
        self.header = scrub_obj(header)
        self.replaced = clear_trace(self.dir)
        (self.dir / HEADER).write_text(json.dumps(self.header, indent=1, sort_keys=True))
        self._lock = threading.Lock()
        self._steps = (self.dir / STEPS).open("w")
        self._snaps = (self.dir / SNAPSHOTS).open("w")
        self._events = (self.dir / EVENTS).open("w")
        self._echo = (self.dir / ECHO).open("w")
        self.n_steps = 0
        self.n_snapshots = 0
        self._crc_tick: list[int] = []
        self._crc: list[int] = []
        self._crc_last = -1
        self._pos: list[tuple[int, float, float]] = []
        self._macro: list[dict] = []
        self.closed = False

    # per-record streams ------------------------------------------------------------------

    def add_step(self, rec: dict) -> int:
        with self._lock:
            rec = {"i": self.n_steps, **scrub_obj(rec)}
            self._steps.write(_dump(rec) + "\n")
            self._steps.flush()
            self.n_steps += 1
            return rec["i"]

    def add_snapshot(self, snap: dict) -> int:
        with self._lock:
            rec = {"k": self.n_snapshots, **scrub_obj(snap)}
            self._snaps.write(_dump(rec) + "\n")
            self._snaps.flush()
            self.n_snapshots += 1
            return rec["k"]

    def add_event(self, tick: int | None, kind: str, data: dict | None = None) -> None:
        with self._lock:
            self._events.write(_dump({"tick": tick, "type": kind, "data": scrub_obj(data or {})}))
            self._events.write("\n")
            self._events.flush()

    def add_echo(self, tick: int, player: int, name: str, data) -> None:
        with self._lock:
            self._echo.write(_dump([int(tick), int(player), name, scrub_obj(data)]) + "\n")

    # array streams -------------------------------------------------------------------------

    def crc(self, tick: int, value: int) -> None:
        """The server's state hash for `tick`; ticks seen again are ignored."""
        with self._lock:
            if tick <= self._crc_last:
                return
            self._crc_last = tick
            self._crc_tick.append(int(tick))
            self._crc.append(int(value) & 0xFFFFFFFF)

    def pos(self, tick: int, x: float, y: float) -> None:
        with self._lock:
            self._pos.append((int(tick), float(x), float(y)))

    def macro_step(self, rec: dict) -> None:
        """One macro action: ``features`` (172 floats, the state before it), ``mask`` (bool),
        ``action``, ``label``, ``t0``/``t1`` (game seconds), ``ok``."""
        with self._lock:
            self._macro.append(rec)

    # finishing -------------------------------------------------------------------------------

    def flush_arrays(self) -> None:
        """Write the array streams so far (atomic): a crash keeps at most the last interval."""
        with self._lock:
            self._write_arrays()

    def _write_arrays(self) -> None:
        pos = np.array(self._pos, dtype=np.float64).reshape(-1, 3)
        tmp = self.dir / "ticks.tmp.npz"
        np.savez_compressed(
            tmp,
            crc_tick=np.array(self._crc_tick, dtype=np.uint32),
            crc=np.array(self._crc, dtype=np.uint32),
            pos_tick=pos[:, 0].astype(np.uint32),
            pos_x=pos[:, 1].astype(np.float32),
            pos_y=pos[:, 2].astype(np.float32),
        )
        tmp.replace(self.dir / TICKS)

    def close(self, final: dict | None = None) -> None:
        with self._lock:
            if self.closed:
                return
            self.closed = True
            for fh in (self._steps, self._snaps, self._events, self._echo):
                fh.close()
            self._write_arrays()
            if self._macro:
                feats = np.array([m["features"] for m in self._macro], dtype=np.float32)
                masks = np.array([m["mask"] for m in self._macro], dtype=bool)
                np.savez_compressed(
                    self.dir / MACRO,
                    features=feats,
                    mask=masks,
                    action=np.array([m["action"] for m in self._macro], dtype=np.int16),
                    t0=np.array([m["t0"] for m in self._macro], dtype=np.float32),
                    t1=np.array([m["t1"] for m in self._macro], dtype=np.float32),
                    ok=np.array([bool(m["ok"]) for m in self._macro]),
                    label=np.array([m["label"] for m in self._macro]),
                )
            _xz(self.dir / SNAPSHOTS, self.dir / SNAPSHOTS_XZ)
            _xz(self.dir / ECHO, self.dir / ECHO_XZ)
            (self.dir / FINAL).write_text(
                json.dumps(scrub_obj(final or {}), indent=1, sort_keys=True, default=_default)
            )

    def __enter__(self) -> TraceWriter:
        return self

    def __exit__(self, *exc) -> None:
        self.close()


def _xz(src: Path, dst: Path) -> None:
    """Compress `src` into `dst` (xz) and remove it; an empty or missing source is dropped."""
    if not src.exists():
        return
    if src.stat().st_size == 0:
        src.unlink()
        return
    tmp = dst.with_suffix(dst.suffix + ".tmp")
    with src.open("rb") as fin, lzma.open(tmp, "wb", preset=6) as fout:
        while chunk := fin.read(1 << 20):
            fout.write(chunk)
    tmp.replace(dst)
    src.unlink()


# --------------------------------------------------------------------------------------------
# reading


def _lines(path: Path) -> Iterator[dict]:
    opener = lzma.open if path.suffix == ".xz" else open
    with opener(path, "rt") as fh:
        for line in fh:
            line = line.strip()
            if not line:
                continue
            try:
                yield json.loads(line)
            except json.JSONDecodeError:
                continue  # a torn last line of a crashed recording


def _first_existing(directory: Path, *names: str) -> Path | None:
    for n in names:
        if (directory / n).exists():
            return directory / n
    return None


@dataclass
class Trace:
    """A trace read from disk. Streams are loaded lazily and cached."""

    dir: Path
    header: dict
    _cache: dict = field(default_factory=dict, repr=False)

    @classmethod
    def open(cls, directory: Path | str) -> Trace:
        d = Path(directory)
        hp = d / HEADER
        if not hp.exists():
            raise TraceError(f"{d}: no {HEADER}")
        header = json.loads(hp.read_text())
        if header.get("format_version") != FORMAT_VERSION:
            raise TraceError(
                f"{d}: format version {header.get('format_version')!r}, reader is {FORMAT_VERSION}"
            )
        return cls(d, header)

    # identity ------------------------------------------------------------------------------

    @property
    def id(self) -> str:
        return str(self.header["trace_id"])

    @property
    def seed(self) -> int:
        return int(self.header["seed"])

    @property
    def plan_kind(self) -> str:
        return str(self.header["plan"].get("kind"))

    @property
    def closed(self) -> bool:
        return (self.dir / FINAL).exists()

    # streams -----------------------------------------------------------------------------------

    def _memo(self, key: str, make):
        if key not in self._cache:
            self._cache[key] = make()
        return self._cache[key]

    @property
    def steps(self) -> list[dict]:
        return self._memo(
            "steps", lambda: list(_lines(self.dir / STEPS)) if (self.dir / STEPS).exists() else []
        )

    def iter_snapshots(self) -> Iterator[dict]:
        path = _first_existing(self.dir, SNAPSHOTS_XZ, SNAPSHOTS)
        if path is not None:
            yield from _lines(path)

    @property
    def snapshots(self) -> list[dict]:
        return self._memo("snaps", lambda: list(self.iter_snapshots()))

    @property
    def events(self) -> list[dict]:
        return self._memo(
            "events",
            lambda: list(_lines(self.dir / EVENTS)) if (self.dir / EVENTS).exists() else [],
        )

    @property
    def echo(self) -> list[list]:
        """The action echo: ``[tick, player id, action name, data]`` for every input action the
        server ran (all players; the server's own CRC broadcasts are not listed)."""
        path = _first_existing(self.dir, ECHO_XZ, ECHO)
        return self._memo("echo", lambda: list(_lines(path)) if path else [])

    @property
    def ticks(self) -> dict[str, np.ndarray]:
        def load():
            p = self.dir / TICKS
            if not p.exists():
                return {}
            with np.load(p) as z:
                return {k: z[k] for k in z.files}

        return self._memo("ticks", load)

    @property
    def macro(self) -> dict[str, np.ndarray] | None:
        def load():
            p = self.dir / MACRO
            if not p.exists():
                return None
            with np.load(p, allow_pickle=False) as z:
                return {k: z[k] for k in z.files}

        return self._memo("macro", load)

    @property
    def final(self) -> dict:
        return self._memo(
            "final",
            lambda: json.loads((self.dir / FINAL).read_text()) if self.closed else {},
        )

    # convenience ---------------------------------------------------------------------------------

    @property
    def milestones(self) -> dict[str, int]:
        """Milestone name -> game tick (as the supervisor stamped it), from the final report."""
        return {k: int(v) for k, v in (self.final.get("milestone_ticks") or {}).items()}

    def snapshot_for(self, step: dict, after: bool = False) -> dict | None:
        key = "snap_after" if after else "snap_before"
        k = step.get(key)
        snaps = self.snapshots
        return snaps[k] if k is not None and 0 <= k < len(snaps) else None

    def size_bytes(self) -> int:
        return sum(p.stat().st_size for p in self.dir.iterdir() if p.is_file())


# --------------------------------------------------------------------------------------------
# validation


def _validate_header(h: dict, d: Path) -> list[str]:
    problems = [f"header lacks {key!r}" for key in REQUIRED_HEADER if key not in h]
    kind = (h.get("plan") or {}).get("kind")
    if kind not in PLAN_KINDS:
        problems.append(f"plan.kind {kind!r} is not one of {PLAN_KINDS}")
    if not isinstance(h.get("seed"), int):
        problems.append("seed is not an integer")
    if not (d / FINAL).exists():
        problems.append("no final.json: the recording did not close")
    return problems


def _validate_steps(steps: list[dict], n_snaps: int) -> list[str]:
    problems: list[str] = []
    for n, s in enumerate(steps):
        if s.get("i") != n:
            problems.append(f"steps: record {n} has index {s.get('i')}")
            break
    for s in steps:
        if s.get("outcome") not in OUTCOMES:
            problems.append(f"step {s.get('i')}: outcome {s.get('outcome')!r}")
            break
    for s in steps:
        for key in ("snap_before", "snap_after"):
            k = s.get(key)
            if k is not None and not 0 <= k < n_snaps:
                problems.append(f"step {s['i']}: {key} {k} is out of range ({n_snaps})")
    return problems


def _validate_snapshots(snaps: list[dict]) -> list[str]:
    problems: list[str] = []
    for n, k in enumerate(snaps):
        if k.get("k") != n:
            problems.append(f"snapshots: record {n} has index {k.get('k')}")
            break
    t_prev = None
    for k in snaps:
        t = k.get("tick")
        if t is None:
            continue
        if t_prev is not None and t < t_prev:
            problems.append(f"snapshot {k['k']}: tick {t} goes back from {t_prev}")
            break
        t_prev = t
    return problems


def _validate_ticks(ticks: dict) -> list[str]:
    if not ticks:
        return []
    problems: list[str] = []
    ct = ticks.get("crc_tick")
    if ct is not None and len(ct) > 1 and not np.all(np.diff(ct.astype(np.int64)) > 0):
        problems.append("ticks: crc_tick is not strictly increasing")
    if len(ticks.get("crc", ())) != len(ct if ct is not None else ()):
        problems.append("ticks: crc and crc_tick differ in length")
    if len(ticks.get("pos_x", ())) != len(ticks.get("pos_tick", ())):
        problems.append("ticks: pos arrays differ in length")
    return problems


def _validate_macro(macro: dict | None) -> list[str]:
    if macro is None:
        return []
    n = len(macro["action"])
    return [
        f"macro: {key} has {len(macro[key])} rows, expected {n}"
        for key in ("features", "mask", "t0", "t1", "ok", "label")
        if len(macro[key]) != n
    ]


def validate(directory: Path | str) -> list[str]:
    """Every problem found in a trace directory (empty list: valid). Never raises on a bad
    trace: a corrupt file is a finding, not a crash."""
    d = Path(directory)
    try:
        trace = Trace.open(d)
    except (TraceError, json.JSONDecodeError, OSError) as exc:
        return [f"header: {exc}"]
    problems = _validate_header(trace.header, d)
    try:
        steps = trace.steps
        snaps = trace.snapshots
        ticks = trace.ticks
        _ = trace.events, trace.echo, trace.macro, trace.final
    except Exception as exc:  # corrupt compressed file, bad npz
        return [*problems, f"unreadable stream: {type(exc).__name__}: {exc}"]
    problems.extend(_validate_steps(steps, len(snaps)))
    problems.extend(_validate_snapshots(snaps))
    problems.extend(_validate_ticks(ticks))
    problems.extend(_validate_macro(trace.macro))
    problems.extend(_forbidden(d))
    return problems


def _forbidden(d: Path) -> list[str]:
    found = []
    for p in sorted(d.iterdir()):
        if not p.is_file():
            continue
        try:
            if p.suffix == ".xz":
                with lzma.open(p, "rt") as fh:
                    text = fh.read()
            elif p.suffix == ".npz":
                continue  # numeric arrays; the label strings are checked through the header
            else:
                text = p.read_text()
        except (OSError, lzma.LZMAError, UnicodeDecodeError):
            continue
        low = text.lower()
        for bad in FORBIDDEN:
            if bad.lower() in low:
                found.append(f"{p.name}: contains {bad!r}")
                break
    return found
