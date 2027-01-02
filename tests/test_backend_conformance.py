"""One contract, every backend (live/backend.py).

Each test takes ``any_backend`` (tests/conftest.py): the offline model in the fast suite,
and under ``-m game`` the real headless server and the real GUI client. Whatever the env
(az/real/env.py) and the mission runner rely on is asserted here once, so a backend that
passes can be handed to either.

The real games are shared by the whole session, so a test leaves the world as playable as
it found it (a walk of a few tiles, a little game time).
"""

from __future__ import annotations

import math
from pathlib import Path

import pytest

from live import mission as m
from live.backend import KINDS, VERBS, GameBackend
from live.engine import VERIFIED
from live.mission import WorldView

#: How far the walk of the contract goes, and how close it must end.
WALK_TILES = 4.0
WALK_TOL = 1.5


class Recorder:
    """An observer that implements every hook and keeps what it was told."""

    def __init__(self):
        self.events: list[tuple] = []

    def on_step_start(self, step) -> None:
        self.events.append(("start", step.id))

    def on_step_end(self, step, result) -> None:
        self.events.append(("end", step.id, result.status))

    def on_observe(self, view) -> None:
        self.events.append(("observe", view.tick))


def free_spot(game: GameBackend) -> tuple[float, float]:
    """A point WALK_TILES from the character with nothing standing near it or on the way."""
    x, y = game.position()
    near = game.entities_near(x, y, WALK_TILES + 3.0)
    best = None
    for k in range(8):
        angle = k * math.pi / 4
        gx, gy = x + WALK_TILES * math.cos(angle), y + WALK_TILES * math.sin(angle)
        clear = min(
            (
                math.hypot(e.x - (x + t * (gx - x)), e.y - (y + t * (gy - y)))
                for e in near
                if e.name != "character"
                for t in (0.25, 0.5, 0.75, 1.0)
            ),
            default=99.0,
        )
        if best is None or clear > best[0]:
            best = (clear, gx, gy)
    return (best[1], best[2])


def test_it_is_a_game_backend_and_says_what_it_is(any_backend):
    game = any_backend
    assert isinstance(game, GameBackend)
    info = game.info
    assert info.kind in KINDS
    assert info.clock in ("stepped", "realtime")
    assert info.sensing in ("lua-console", "process-memory", "server-memory", "model")
    assert info.real is (info.kind != "sim")
    assert info.as_dict()["kind"] == info.kind
    assert isinstance(game.timings, dict)
    assert isinstance(game.start_tick, int) and game.start_tick <= game.tick()
    assert game.game_seconds() >= 0.0


def test_the_cheap_reads_agree_with_observe(any_backend):
    game = any_backend
    view = game.observe()
    assert isinstance(view, WorldView)
    assert view.tick is not None
    if game.info.clock == "stepped":
        assert game.tick() == view.tick  # nothing runs between two reads
    else:
        assert 0 <= game.tick() - view.tick < 600
    x, y = game.position()
    assert math.hypot(x - view.x, y - view.y) < 0.5
    inventory = game.inventory()
    assert inventory == view.inventory
    assert inventory and all(isinstance(n, int) and n > 0 for n in inventory.values())


def test_game_time_passes_when_asked(any_backend):
    game = any_backend
    t0 = game.tick()
    game.advance(1.0)
    passed = game.tick() - t0
    if game.info.clock == "stepped":
        assert passed == 60
    else:
        assert 30 <= passed < 60 * 60
    assert game.game_seconds() > 0.0


def test_every_verb_is_there(any_backend):
    game = any_backend
    for kind in VERBS:
        assert game.supports(kind), kind
        assert callable(getattr(game, f"do_{kind}")), kind
    assert game.supports("wait")  # the engine's own loop
    assert not game.supports("teleport")
    with pytest.raises(AttributeError):
        _ = game.do_teleport


def test_a_walk_is_verified_by_the_engine_and_seen_by_subscribers(any_backend):
    game = any_backend
    recorder = Recorder()
    unsubscribe = game.subscribe(recorder)
    x0, y0 = game.position()
    gx, gy = free_spot(game)
    step = m.Step(
        id="conformance-walk",
        kind="walk",
        params={"x": gx, "y": gy},
        expect=[m.near(gx, gy, tol=WALK_TOL)],
    )
    engine = game.engine(log=lambda *_: None)
    result = engine.run_step(step)
    assert result.status == VERIFIED, result.as_dict()
    x1, y1 = game.position()
    assert math.hypot(x1 - gx, y1 - gy) <= WALK_TOL + 0.5
    assert math.hypot(x1 - x0, y1 - y0) >= WALK_TILES - WALK_TOL - 0.5
    assert ("start", "conformance-walk") in recorder.events
    assert ("end", "conformance-walk", VERIFIED) in recorder.events

    view = game.observe()
    assert ("observe", view.tick) in recorder.events
    unsubscribe()
    seen = len(recorder.events)
    game.observe()
    assert len(recorder.events) == seen


def test_reads_round_a_point_and_research(any_backend):
    game = any_backend
    x, y = game.position()
    for e in game.entities_near(x, y, 20.0):
        assert isinstance(e.name, str) and math.hypot(e.x - x, e.y - y) <= 20.0
        assert e.contents is None or isinstance(e.contents, dict)
    got = game.research()
    if got is not None:  # None: this backend cannot say yet (never "nothing researched")
        researched, current = got
        assert "automation" not in researched  # nobody has built a lab here
        assert current is None or isinstance(current, str)
    assert isinstance(game.research_progress(), dict)
    if game.exact_research is not None:
        assert game.exact_research("automation") is False


def test_checkpoint_and_audit(any_backend):
    game = any_backend
    with pytest.raises(ValueError):
        game.save("../escape")
    saved = game.save("conformance")
    if saved is not None:  # None: nothing to copy yet, or a backend with no save
        assert Path(saved).exists() and Path(saved).suffix == ".zip"
    audit = game.audit()
    assert audit["pristine"] is game.info.pristine, audit
    if game.info.kind == "headless":
        assert saved is not None and audit["error"]  # console-driven, and says so
    if game.info.kind == "gui":
        assert audit["error"] is None  # no console command reached the client
