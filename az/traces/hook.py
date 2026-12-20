"""Attach a recorder to a bot run without touching the bot's code.

The LAN bot (live/lan.py, az/real/rig.py) builds its protocol session and its engine inside
``run()``; it offers no hook for an observer of the per-tick stream or of step boundaries
(the supervisor's ``observer`` only reaches the checkpointer). This module is the hook: while
``taps(...)`` is active, the names the bot looks up at call time are replaced by thin
subclasses that report to a :class:`~az.traces.record.Recorder` and otherwise behave exactly
like the originals:

* ``live.netsession.NetSession``  -> sets ``crc_sink`` (the server's per-tick state hash; the
  sink exists only in the lan-m5-stall client, an older client simply records no CRC and the
  header says so);
* ``live.engine.Engine`` and ``az.real.env.Engine`` -> ``run_step`` brackets every mission step
  with ``step_begin`` / ``step_end``.

Nothing the bot does changes: the subclasses call ``super()``, and everything the recorder does
runs inside ``try`` blocks that record the error instead of raising.

The LAN compiler run no longer needs the class patching: live/lan.py takes an ``observer``
(on_step_start / on_step_end / on_tick / on_session_event), and :class:`TapObserver` is that
observer for a :class:`Tap`. ``taps(...)`` remains only for the macro path (az/real/env.py builds
its own ``Engine`` through the rig, which has no observer parameter).

Missing hook, for the report: ``crc_sink`` on the base-branch NetClient (older clients record
no CRC).
"""

from __future__ import annotations

import importlib
import inspect
import threading
from collections.abc import Callable
from contextlib import contextmanager

from az.traces.record import Readers, Recorder, Sampler


class Tap:
    """Shared state of one tapped run: the recorder (made on the first engine step, when the
    backend, the memory reader and the mission are all there) and the CRC buffer before it."""

    def __init__(self, make_recorder: Callable[[object], Recorder], log=print):
        self.make_recorder = make_recorder
        self.log = log
        self.recorder: Recorder | None = None
        self.sampler: Sampler | None = None
        self.session = None
        self._early: list[tuple[int, int]] = []
        self._lock = threading.Lock()
        self.failed: str | None = None
        #: Does the bot's session take a ``crc_sink``? (set when the taps go on)
        self.crc_supported = False
        #: Set by a macro-plan driver around each macro action; copied onto every step record.
        self.macro_meta: dict | None = None

    # the CRC sink handed to every client the session creates
    def crc(self, tick: int, value: int) -> None:
        rec = self.recorder
        if rec is not None:
            rec.crc(tick, value)
            return
        with self._lock:
            if self.recorder is not None:
                self.recorder.crc(tick, value)
            else:
                self._early.append((tick, value))

    def ensure(self, backend) -> Recorder | None:
        """The recorder, created at the first call (None if creating it failed)."""
        if self.recorder is not None or self.failed:
            return self.recorder
        try:
            rec = self.make_recorder(backend)
            with self._lock:
                for t, v in self._early:
                    rec.crc(t, v)
                self._early.clear()
                self.recorder = rec
            self.sampler = Sampler(rec)
            self.sampler.start()
        except Exception as exc:  # recording is optional: the run goes on
            self.failed = f"{type(exc).__name__}: {exc}"
            self.log(f"[traces] recorder could not start: {self.failed}")
        return self.recorder

    def finish(self, final: dict | None) -> None:
        if self.sampler is not None:
            self.sampler.stop()
        if self.recorder is not None:
            self.recorder.close(final)


class TapObserver:
    """The :class:`live.lan.Observer` that feeds a :class:`Tap`: no class is patched.

    The recorder is made at the first step, with the backend taken from the ``ready`` session
    event; CRCs that arrive earlier are buffered by the Tap. lan.py already catches whatever an
    observer raises, and the recorder calls go through ``_quiet`` as in :func:`taps`.
    """

    def __init__(self, tap: Tap):
        self.tap = tap
        self.backend = None
        tap.crc_supported = True  # lan.py always routes the per-tick CRC to on_tick

    def on_session_event(self, event: str, payload: dict) -> None:
        if event == "ready":
            self.backend = payload.get("backend")
            self.tap.session = payload.get("session")

    def on_tick(self, tick: int, crc: int) -> None:
        self.tap.crc(tick, crc)

    def on_step_start(self, step) -> None:
        if self.backend is None:
            return
        rec = self.tap.ensure(self.backend)
        if rec is not None:
            rec.macro_meta = self.tap.macro_meta
            _quiet(rec, "step_begin", step)

    def on_step_end(self, step, result) -> None:
        rec = self.tap.recorder
        if rec is not None:
            _quiet(rec, "step_end", step, result)


def readers_for(backend) -> Readers:
    """Memory readers of a live NetBackend (state from the server's memory, the session's tick,
    the oracle's research dump). Only the recorder's own thread and the sampler call these."""
    from factorio_bot import gamedata

    state, session = backend.state, backend.session
    gd = gamedata.load()
    research = getattr(backend, "research", None)

    def is_built(name: str) -> bool:
        info = gd.entities.get(name)
        return bool(info is not None and info.item)

    def progress():
        return getattr(research, "progress", None) if research is not None else None

    def age():
        import time as _t

        t = getattr(research, "progress_time", 0.0) if research is not None else 0.0
        return round(_t.time() - t, 1) if t else None

    def echo():
        client = session.client
        return client.stats.echoed_actions if client is not None else []

    return Readers(
        tick=lambda: session.tick,
        position=state.character_position,
        inventory=state.read_inventory,
        cursor=state.cursor_stack,
        entities=lambda x, y, r: state.entities_near(x, y, r, contents=True),
        research=progress,
        research_age_s=age,
        is_built=is_built,
        echo=echo,
        deviations=lambda: int(getattr(backend, "power_topups", 0) or 0),
    )


def session_supports_crc(session_cls) -> bool:
    return "crc_sink" in inspect.signature(session_cls.__init__).parameters


@contextmanager
def taps(tap: Tap):
    """Patch the bot's session and engine classes for the duration of the block."""
    from live import engine as engine_mod
    from live import netsession as session_mod

    base_session = session_mod.NetSession
    base_engine = engine_mod.Engine
    tap.crc_supported = session_supports_crc(base_session)

    class TapSession(base_session):
        def __init__(self, *a, **kw):
            super().__init__(*a, **kw)
            tap.session = self
            mine = tap.crc
            theirs = getattr(self, "crc_sink", None)
            if tap.crc_supported:
                self.crc_sink = (
                    mine
                    if theirs is None
                    else (lambda t, v, _a=theirs, _b=mine: (_a(t, v), _b(t, v))[0])
                )

    class TapEngine(base_engine):
        def run_step(self, step):
            rec = tap.ensure(self.backend)
            if rec is not None:
                rec.macro_meta = tap.macro_meta
                _quiet(rec, "step_begin", step)
            result = super().run_step(step)
            if rec is not None:
                _quiet(rec, "step_end", step, result)
            return result

    # az.real.env binds ``Engine`` when it is imported: import it first so the binding being
    # replaced is the original, and put the original back afterwards.
    env_mod = importlib.import_module("az.real.env")
    patched = [(session_mod, "NetSession", base_session), (engine_mod, "Engine", base_engine)]
    if env_mod.Engine is base_engine:
        patched.append((env_mod, "Engine", base_engine))
    session_mod.NetSession = TapSession
    for mod, name, _original in patched[1:]:
        setattr(mod, name, TapEngine)
    try:
        yield tap
    finally:
        for mod, name, original in patched:
            setattr(mod, name, original)


def _quiet(rec: Recorder, method: str, *args) -> None:
    """Call a recorder method; whatever it raises is recorded, never propagated."""
    try:
        getattr(rec, method)(*args)
    except Exception as exc:
        rec.errors.append(f"{method}: {type(exc).__name__}: {exc}")
