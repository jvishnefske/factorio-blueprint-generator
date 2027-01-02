"""One interface over every way the bot plays Factorio: :class:`GameBackend`.

The bot has four ways to play, each built for its own job and each with its own owner
object:

=========  =====================================  ==========================  ===========
kind       what plays                             who owns the game           engine seam
=========  =====================================  ==========================  ===========
headless   the real game, Lua console, stepped    ``HeadlessBackend``         itself
gui        the real GUI client, XTEST + memory    ``live.rig.LiveRig``        ``LiveBackend``
lan        a pristine server + protocol client    ``az.real.rig.GameRig``     ``NetBackend``
sim        the offline model (no game)            ``live.simworld.SimWorld``  itself
=========  =====================================  ==========================  ===========

They already share the *engine seam* (``observe() -> WorldView`` plus one ``do_<kind>`` per
step kind, live/engine.py). What they did not share is everything round it that a caller
needs to run a game without knowing which one it is: the tick, the cheap reads (position,
inventory, the entities at a spot, research), letting game time pass, an ``Engine`` on the
right clock, a checkpoint, the pristine audit and ``close``. So the real self-play
environment (az/real/env.py) was written against the LAN rig's attributes and could run on
nothing else, and the mission runner (live/headless_run.py) against the headless backend's.

:class:`GameBackend` is that surface as a ``typing.Protocol``. The adapters here wrap the
four owners without changing them (``HeadlessGame``, ``GuiGame``, ``LanGame``, ``SimGame``);
``az.real.env.RealEnv`` and the mission runner take any of them, and
tests/test_backend_conformance.py holds every one to the same contract. ``SimGame`` is the
stand-in for the fast tests: no result about the game may come from it.

What the interface does **not** make equal, and ``info`` says so per backend:

- ``pristine``: the headless backend drives the game through console commands (tainted by
  design); GUI and LAN send none unless a speed is set.
- ``sensing``: Lua reads are exact; process-memory reads can be torn and research lags an
  autosave. ``None`` from :meth:`GameBackend.research` means "cannot say", never "nothing".
- ``clock``: ``stepped`` backends run game time only when asked (``advance``); ``realtime``
  ones keep playing while the caller thinks.

Reactive hooks follow the observer/actor design of live/lan.py (``Observer``) and
live/events.py: :meth:`GameBackend.subscribe` takes any object with some of
``on_step_start(step)``, ``on_step_end(step, result)``, ``on_observe(view)``,
``on_tick(tick, crc)`` and ``on_session_event(event, payload)``; what an observer raises is
logged and never reaches the run. :func:`world_stream` is the ReactiveX view of the same
backend (live/tickstream.py).

Opening a game is :func:`open_backend`; loading a checkpoint is opening on its ``save``.
"""

from __future__ import annotations

import math
import shutil
import time
from collections.abc import Callable
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, Protocol, runtime_checkable

from live.engine import Engine
from live.mission import STEP_KINDS, WorldView

#: The backends :func:`open_backend` knows.
KINDS = ("headless", "gui", "lan", "sim")
#: Step kinds a backend acts out itself (``wait`` is the engine's own polling loop).
VERBS = tuple(kind for kind in STEP_KINDS if kind != "wait")
#: The optional hooks of the engine seam, passed through to the wrapped backend.
SEAM_HOOKS = ("prepare", "settle", "recover", "before_wait")
#: What an observer may implement (see the module docstring).
OBSERVER_EVENTS = ("on_step_start", "on_step_end", "on_observe", "on_tick", "on_session_event")
TICKS_PER_SECOND = 60


@dataclass(frozen=True)
class BackendInfo:
    """What a backend is, for every record made with it."""

    kind: str  # one of KINDS
    real: bool  # the Factorio engine itself (False: the offline model)
    pristine: bool | None  # no console command reaches the game; None: not applicable
    sensing: str  # "lua-console" | "process-memory" | "server-memory" | "model"
    clock: str  # "stepped" | "realtime"
    speed: float | None = None  # game.speed when one was set (always non-pristine)

    def as_dict(self) -> dict:
        return asdict(self)


@dataclass
class BackendConfig:
    """What :func:`open_backend` needs; every backend reads the fields it uses."""

    workdir: Path
    seed: int = 424242
    save: Path | None = None  # open on this save (a checkpoint) instead of a fresh map
    state: dict | None = None  # headless: the backend state saved beside `save`
    speed: float | None = None  # game.speed: marks GUI and LAN games non-pristine
    root: Path | None = None  # headless: its tainted root; lan: base/, map/, offsets
    start_kit: dict[str, int] | None = None  # headless: make the main inventory exactly this
    port: int | None = None  # lan
    oracle_port: int | None = None  # lan
    rcon_port: int | None = None  # lan, with `speed`
    display: str | None = None  # gui: X display of the private Xvfb (default: a free one)
    research: bool = True  # gui: read research from autosaves
    log: Callable[[str], Any] = print
    extra: dict = field(default_factory=dict)  # sim: keyword arguments of SimWorld


@runtime_checkable
class GameBackend(Protocol):
    """The common surface of a running game (see the module docstring).

    Besides these members every backend answers ``do_<kind>(step)`` for the kinds
    :meth:`supports` names, which is what :class:`live.engine.Engine` calls.
    """

    info: BackendInfo
    #: The tick game time is counted from (the episode clock's zero).
    start_tick: int
    #: Seconds each phase of opening the game took.
    timings: dict
    #: ``exact_research(tech) -> bool`` when research can be read exactly, else ``None``.
    exact_research: Callable[[str], bool] | None

    # -- observe --
    def observe(self) -> WorldView:
        """The engine's read of the game now (the engine seam)."""

    def tick(self) -> int:
        """The game tick now."""

    def game_seconds(self) -> float:
        """Game seconds since :attr:`start_tick`."""

    def position(self) -> tuple[float, float]:
        """The character's position, in tiles."""

    def inventory(self) -> dict[str, int]:
        """The character's inventory, item name to count."""

    def entities_near(self, x: float, y: float, radius: float) -> list:
        """The entities within `radius` tiles of (x, y)."""

    def research(self) -> tuple[frozenset[str], str | None] | None:
        """(researched techs, the one under way), or ``None`` when research cannot be read."""

    def research_progress(self) -> dict:
        """The research reading's own detail (``ticks``, ``progress``, ``queue``), if any."""

    # -- act --
    def supports(self, kind: str) -> bool:
        """Whether this backend acts out steps of `kind` (it answers ``do_<kind>``)."""

    def engine(self, journal=None, log=None, factory=None) -> Engine:
        """An Engine on this backend's own clock, reporting steps to the subscribers."""

    # -- time --
    def advance(self, seconds: float) -> None:
        """Let `seconds` of game time pass (the only way a stepped backend's clock moves)."""

    # -- checkpoint, audit, lifecycle --
    def save(self, name: str) -> Path | None:
        """A save of the game now, or ``None`` when this backend cannot make one."""

    def audit(self) -> dict:
        """The pristine audit: whether the run stayed pristine, and why not."""

    def close(self) -> None:
        """Release the game and everything opened for it."""

    # -- reactive hooks --
    def subscribe(self, observer: object) -> Callable[[], None]:
        """Add an observer; the returned callable removes it again."""


class Observers:
    """Fan-out of the observer callbacks; itself a valid ``Engine`` observer."""

    def __init__(self, log: Callable[[str], Any] | None = None):
        self.log = log
        # Replaced, never mutated: an emit walks the tuple it started with, so a callback may
        # subscribe or unsubscribe without changing who that emit reaches.
        self._subscribers: tuple[object, ...] = ()

    def __len__(self) -> int:
        return len(self._subscribers)

    def subscribe(self, observer: object) -> Callable[[], None]:
        """Add `observer`; the returned callable removes it again (safe to call twice)."""
        self._subscribers = (*self._subscribers, observer)

        def unsubscribe() -> None:
            subscribers = self._subscribers
            if observer in subscribers:
                i = subscribers.index(observer)
                self._subscribers = subscribers[:i] + subscribers[i + 1 :]

        return unsubscribe

    def emit(self, method: str, *args) -> None:
        """Call `method` on every subscriber that has it; `method` is one of OBSERVER_EVENTS."""
        if method not in OBSERVER_EVENTS:
            raise ValueError(f"{method!r} is not an observer event ({', '.join(OBSERVER_EVENTS)})")
        for observer in self._subscribers:
            fn = getattr(observer, method, None)
            if fn is None:
                continue
            try:
                fn(*args)
            except Exception as exc:  # observation never perturbs the run
                if self.log is not None:
                    self.log(f"[observer] {method} raised {type(exc).__name__}: {exc}")

    def on_step_start(self, step) -> None:
        self.emit("on_step_start", step)

    def on_step_end(self, step, result) -> None:
        self.emit("on_step_end", step, result)

    def on_observe(self, view) -> None:
        self.emit("on_observe", view)

    def on_tick(self, tick: int, crc: int) -> None:
        self.emit("on_tick", tick, crc)

    def on_session_event(self, event: str, payload: dict) -> None:
        self.emit("on_session_event", event, payload)


class BackendAdapter:
    """What the adapters share: observers, the engine seam pass-through, the slow reads.

    A subclass names its wrapped engine backend in :attr:`raw` and overrides the reads it
    has a cheaper or more exact source for; the defaults here answer from ``observe()``.
    """

    info: BackendInfo

    def __init__(self, info: BackendInfo, log: Callable[[str], Any] = print):
        self.info = info
        self.log = log
        self.observers = Observers(log)
        self.timings: dict = {}
        self.exact_research: Callable[[str], bool] | None = None
        self.closed = False

    # -- the wrapped engine backend --

    @property
    def raw(self):
        """The object with ``observe`` and the ``do_<kind>`` verbs."""
        raise NotImplementedError

    def __getattr__(self, name: str):
        # Only the engine seam passes through: the verbs and the optional hooks. Everything
        # else a caller wants of the wrapped object is asked of `raw` by name.
        if name.startswith("do_") or name in SEAM_HOOKS:
            return getattr(self.raw, name)
        raise AttributeError(f"{type(self).__name__} has no attribute {name!r}")

    def supports(self, kind: str) -> bool:
        if kind == "wait":
            return True
        return kind in STEP_KINDS and callable(getattr(self.raw, f"do_{kind}", None))

    # -- observe --

    def observe(self) -> WorldView:
        view = self.raw.observe()
        self.observers.on_observe(view)
        return view

    def tick(self) -> int:
        raise NotImplementedError

    @property
    def start_tick(self) -> int:
        return 0

    def game_seconds(self) -> float:
        """Game seconds since :attr:`start_tick`."""
        return (self.tick() - self.start_tick) / TICKS_PER_SECOND

    def position(self) -> tuple[float, float]:
        view = self.raw.observe()
        return (view.x, view.y)

    def inventory(self) -> dict[str, int]:
        return dict(self.raw.observe().inventory)

    def entities_near(self, x: float, y: float, radius: float) -> list:
        """Observed entities (``name``, ``x``, ``y``, ``contents``, ``fuel``) round a point."""
        return [e for e in self.raw.observe().entities if math.hypot(e.x - x, e.y - y) <= radius]

    def research(self) -> tuple[frozenset[str], str | None] | None:
        view = self.raw.observe()
        if view.researched is None:
            return None
        return (frozenset(view.researched), view.researching)

    def research_progress(self) -> dict:
        """The research reading's own detail (``ticks``, ``progress``, ``queue``), if any."""
        return {}

    # -- act --

    def _clocks(self) -> dict:
        """Engine keyword arguments for this backend's clock (default: wall time)."""
        return {}

    def engine(self, journal=None, log=None, factory=None) -> Engine:
        """An Engine on this backend's own clock, reporting steps to the subscribers.

        `factory` is the Engine class to build (a caller's own subclass); the engine drives
        :attr:`raw` directly, exactly as before this interface existed.
        """
        make = factory or Engine
        return make(
            self.raw,
            journal=journal,
            log=log or self.log,
            observer=self.observers,
            **self._clocks(),
        )

    # -- time --

    def advance(self, seconds: float) -> None:
        raise NotImplementedError

    # -- checkpoint, audit, lifecycle --

    def save(self, name: str) -> Path | None:
        """A save of the game now, or ``None`` when this backend cannot make one."""
        checkpoint_name(name)
        return None

    def audit(self) -> dict:
        return {"pristine": self.info.pristine, "error": None}

    def _close(self) -> None:
        """Release the game (called once)."""

    def close(self) -> None:
        if self.closed:
            return
        self.closed = True
        self.observers.on_session_event("close", {"kind": self.info.kind})
        self._close()

    def __enter__(self):
        return self

    def __exit__(self, *exc) -> None:
        self.close()

    # -- reactive hooks --

    def subscribe(self, observer: object) -> Callable[[], None]:
        return self.observers.subscribe(observer)


def checkpoint_name(name: str) -> str:
    """`name` if it is safe as a file name, else ValueError."""
    if not name or not name.replace("-", "").replace("_", "").isalnum():
        raise ValueError(f"bad checkpoint name {name!r}")
    return name


def copy_newest_save(saves: Path, dest_dir: Path, name: str, pattern: str = "*.zip") -> Path | None:
    """Copy the newest save under `saves` to ``dest_dir/<name>.zip``; ``None`` if there is none.

    This is what a checkpoint is on a game no command may reach: the game's own newest
    autosave, which is up to one autosave interval old.
    """
    name = checkpoint_name(name)
    found = sorted(Path(saves).glob(pattern), key=lambda p: p.stat().st_mtime)
    if not found:
        return None
    dest_dir.mkdir(parents=True, exist_ok=True)
    dest = dest_dir / f"{name}.zip"
    shutil.copyfile(found[-1], dest)
    return dest


# -- the offline model -----------------------------------------------------------------------


class SimGame(BackendAdapter):
    """``SimWorld`` behind the interface: the stand-in for tests, never a judge of the game."""

    def __init__(self, world, log: Callable[[str], Any] = print):
        super().__init__(BackendInfo("sim", False, None, "model", "stepped"), log=log)
        self.world = world
        self.exact_research = lambda tech: tech in world.researched

    @property
    def raw(self):
        return self.world

    def tick(self) -> int:
        return round(self.world.time * TICKS_PER_SECOND)

    def advance(self, seconds: float) -> None:
        self.world.advance(seconds)

    def _clocks(self) -> dict:
        return {"clock": lambda: self.world.time, "sleep": self.world.advance}


# -- the real game, headless ---------------------------------------------------------------


class HeadlessGame(BackendAdapter):
    """``HeadlessBackend`` (the real game through the Lua console) behind the interface."""

    def __init__(self, backend, log: Callable[[str], Any] = print):
        super().__init__(BackendInfo("headless", True, False, "lua-console", "stepped"), log=log)
        self.backend = backend
        self.exact_research = self._researched

    @property
    def raw(self):
        return self.backend

    def tick(self) -> int:
        return int(self.backend.console.tick)

    @property
    def start_tick(self) -> int:
        return int(self.backend.start_tick)

    def _researched(self, tech: str) -> bool:
        from live.headless_backend import lua_literal

        got = self.backend.console.query(
            f"local t = game.forces.player.technologies[{lua_literal(str(tech))}] "
            "R.done = t ~= nil and t.researched"
        )
        return bool(got.get("done"))

    def research_progress(self) -> dict:
        view = self.backend.observe()
        return {
            "ticks": view.tick,
            "current": view.researching,
            "queue": list(view.research_queue),
        }

    def advance(self, seconds: float) -> None:
        self.backend.advance(seconds)

    def _clocks(self) -> dict:
        return {"clock": lambda: self.backend.time, "sleep": self.backend.advance}

    def save(self, name: str) -> Path | None:
        """The game at this exact tick (console-tainted, under the backend's own root)."""
        import json

        path = self.backend.console.save_game(checkpoint_name(name))
        # what the save does not hold, so HeadlessBackend.boot(state=...) continues exactly
        Path(path).with_suffix(".state.json").write_text(json.dumps(self.backend.state()))
        return Path(path)

    def audit(self) -> dict:
        return {"pristine": False, "error": "driven through console commands (by design)"}

    def _close(self) -> None:
        self.backend.close()


# -- the real game, pristine server + protocol client ---------------------------------------


class LanGame(BackendAdapter):
    """A started LAN rig (az/real/rig.GameRig, or anything of its shape) behind the interface.

    The rig keeps the fields the reads come from: ``session.tick``, ``state`` (the server's
    memory), ``research`` (autosave dumps), ``rcon`` (non-pristine only), ``backend``.
    """

    def __init__(self, rig, log: Callable[[str], Any] | None = None):
        speed = getattr(getattr(rig, "cfg", None), "speed", None)
        info = BackendInfo("lan", True, bool(rig.pristine), "server-memory", "realtime", speed)
        super().__init__(info, log=log or getattr(rig, "say", print))
        self.rig = rig
        self.timings = dict(getattr(rig, "timings", {}) or {})
        rcon = getattr(rig, "rcon", None)
        self.exact_research = rcon.researched if rcon is not None else None

    @property
    def raw(self):
        return self.rig.backend

    def tick(self) -> int:
        return int(self.rig.session.tick or 0)

    @property
    def start_tick(self) -> int:
        return int(self.rig.tick0)

    def position(self) -> tuple[float, float]:
        return self.rig.state.character_position() or (0.0, 0.0)

    def inventory(self) -> dict[str, int]:
        return dict(self.rig.state.read_inventory())

    def entities_near(self, x: float, y: float, radius: float) -> list:
        return list(self.rig.state.entities_near(x, y, radius, contents=True))

    def research(self) -> tuple[frozenset[str], str | None] | None:
        return self.rig.research()

    def research_progress(self) -> dict:
        return dict(getattr(self.rig.research, "progress", None) or {})

    def advance(self, seconds: float) -> None:
        getattr(self.rig, "sleep", time.sleep)(seconds)

    def save(self, name: str) -> Path | None:
        server = getattr(self.rig, "server", None)
        if server is None:
            checkpoint_name(name)
            return None
        workdir = Path(self.rig.cfg.workdir)
        return copy_newest_save(Path(server.dir) / "saves", workdir / "checkpoints", name)

    def audit(self) -> dict:
        return self.rig.audit()

    def _close(self) -> None:
        self.rig.close()


# -- the real game, GUI client ----------------------------------------------------------------


class GuiGame(BackendAdapter):
    """A booted ``live.rig.LiveRig`` (the GUI client on a private display) behind the interface.

    ``raw`` is read from the rig at every use: a restart from an autosave builds a new
    ``LiveBackend``.
    """

    def __init__(self, rig, log: Callable[[str], Any] | None = None):
        fast = getattr(rig, "fast", None)
        speed = float(fast.speed) if fast is not None else None
        info = BackendInfo("gui", True, fast is None, "process-memory", "realtime", speed)
        super().__init__(info, log=log or getattr(rig, "log", print))
        self.rig = rig
        self.timings = dict(getattr(rig, "boot_timings", {}) or {})
        self._start_tick = self.tick()

    @property
    def raw(self):
        return self.rig.backend

    def tick(self) -> int:
        return int(self.rig.tick.read())

    @property
    def start_tick(self) -> int:
        return self._start_tick

    def position(self) -> tuple[float, float]:
        x, y = self.rig.pose.read()
        return (float(x), float(y))

    def inventory(self) -> dict[str, int]:
        return dict(self.rig.state.read_inventory())

    def entities_near(self, x: float, y: float, radius: float) -> list:
        return list(self.rig.state.entities_near(x, y, radius, contents=True))

    def research(self) -> tuple[frozenset[str], str | None] | None:
        reader = self.rig.research
        return None if reader is None else reader()

    def research_progress(self) -> dict:
        return dict(getattr(self.rig.research, "progress", None) or {})

    def advance(self, seconds: float) -> None:
        self.rig.clock.sleep_game(seconds)

    def _clocks(self) -> dict:
        # Waits, their polls and their timeouts are game time (live/gameclock.py).
        return {"clock": self.rig.clock.game, "sleep": self.rig.clock.sleep_game}

    def save(self, name: str) -> Path | None:
        workdir = Path(self.rig.workdir)
        return copy_newest_save(
            workdir / "game" / "saves", workdir / "checkpoints", name, "_autosave*.zip"
        )

    def audit(self) -> dict:
        """Did a console command ever reach the game? (always, in fast mode)."""
        from live.oracle import assert_pristine

        try:
            assert_pristine(Path(self.rig.workdir) / "game")
        except Exception as exc:  # the audit's verdict is data, not a crash
            return {"pristine": False, "error": str(exc)}
        return {"pristine": bool(self.info.pristine), "error": None}

    def _close(self) -> None:
        self.rig.close()


# -- opening a game ---------------------------------------------------------------------------


def open_sim(cfg: BackendConfig) -> SimGame:
    """The offline model on the seed's bundled map (`cfg.extra`: SimWorld's own arguments)."""
    from live.simworld import SimWorld

    kw = dict(cfg.extra)
    kw.setdefault("log", lambda *_: None)
    if cfg.start_kit is not None:
        kw.setdefault("inventory", dict(cfg.start_kit))
    return SimGame(SimWorld(**kw), log=cfg.log)


def open_backend(kind: str, cfg: BackendConfig, openers: dict | None = None) -> GameBackend:
    """Open a game of `kind` (one of :data:`KINDS`); the caller closes it.

    The real-game openers live in live/backend_real.py, imported only when one is asked
    for, so this module stays importable without a game, X11 or the memory readers.
    """
    if kind not in KINDS:
        raise ValueError(f"unknown backend {kind!r}: choose one of {', '.join(KINDS)}")
    if openers is None:
        openers = {"sim": open_sim} if kind == "sim" else _real_openers()
    return openers[kind](cfg)


def _real_openers() -> dict:
    import importlib

    return importlib.import_module("live.backend_real").OPENERS


def world_stream(backend: GameBackend, scheduler):
    """The backend as a ReactiveX stream of ``(tick, WorldView)`` (live/tickstream.py).

    Needs the ``rx`` extra; `scheduler` is a ``live.tickstream.TickScheduler`` whose
    ``advance()`` samples the backend.
    """
    from live import tickstream

    return tickstream.world_stream(backend.tick, backend.observe, scheduler)


__all__ = [
    "KINDS",
    "VERBS",
    "BackendAdapter",
    "BackendConfig",
    "BackendInfo",
    "GameBackend",
    "GuiGame",
    "HeadlessGame",
    "LanGame",
    "Observers",
    "SimGame",
    "copy_newest_save",
    "open_backend",
    "open_sim",
    "world_stream",
]
