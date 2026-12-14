"""The headless backend against a real headless Factorio server (``-m game``).

Boots one disposable game for the module, drives it through the same do_*
surface the Engine uses, and checks the facts only the real engine can give:
the freeplay start kit, real crafting, real collision on placement, real
inventory transfers, the research queue's own answers, and that console use
stayed inside this backend's own tree.
"""

from __future__ import annotations

import hashlib
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from live import headless_server as hs  # noqa: E402
from live import mission as m  # noqa: E402
from live.engine import VERIFIED  # noqa: E402
from live.headless_backend import HeadlessBackend  # noqa: E402

pytestmark = pytest.mark.game


def step(kind: str, **params) -> m.Step:
    return m.Step(id=f"g-{kind}", kind=kind, params=params, expect=[m.has_item("x", 1)])


@pytest.fixture(scope="module")
def root(tmp_path_factory) -> Path:
    return tmp_path_factory.mktemp("headless-root").resolve()


@pytest.fixture(scope="module")
def template(root) -> tuple[Path, str]:
    save = hs.ensure_base_save(root)
    return save, hashlib.sha256(save.read_bytes()).hexdigest()


@pytest.fixture(scope="module")
def game(root, template):
    with HeadlessBackend.open(root=root, log=lambda *_: None) as backend:
        yield backend


def test_the_game_starts_as_freeplay_hands_it_out(game):
    view = game.observe()
    assert view.inventory == {
        "iron-plate": 8,
        "wood": 1,
        "burner-mining-drill": 1,
        "stone-furnace": 1,
    }  # the pistol and the magazines sit in the gun and ammo slots, not the main inventory
    assert abs(view.x) < 5 and abs(view.y) < 5
    assert view.researched == frozenset() or "automation" not in view.researched
    assert view.rockets_launched == 0 and view.tick is not None


def test_console_taint_stays_inside_the_backends_own_tree(game, root, template):
    save, digest = template
    run = game.checkpoint_dir.parent
    assert root in run.parents and (run / "TAINTED.txt").exists()
    assert "COMMAND" in (run / "server-stdout.log").read_text()  # the console really was used
    assert game.console.query("R.used = game.console_command_used")["used"] is True
    # the pristine template was only ever copied; the server booted a different file
    assert hashlib.sha256(save.read_bytes()).hexdigest() == digest
    assert game.console.save != save and game.console.save.parent == run / "saves"
    for bad in hs.forbidden_roots():
        assert bad not in run.parents and bad != run


def test_hand_crafting_is_the_games_own_and_takes_game_time(game):
    t0 = game.time
    out = game.do_craft(step("craft", item="iron-gear-wheel", count=2))
    assert out.startswith("crafted 2x iron-gear-wheel")
    view = game.observe()
    assert view.count("iron-gear-wheel") == 2 and view.count("iron-plate") == 4
    assert game.time - t0 >= 1.0  # two crafts of half a second each


def test_the_game_queues_only_what_the_inventory_can_pay_for(game):
    """begin_crafting is partial: 40 belts asked for, two crafts' worth of plates held."""
    out = game.do_craft(step("craft", item="transport-belt", count=40))
    assert out.startswith("crafted 4x transport-belt (2 crafts")
    assert game.observe().count("transport-belt") == 4


def test_a_locked_recipe_is_not_queued_at_all(game):
    out = game.do_craft(step("craft", item="assembling-machine-1", count=1))
    assert "could not be queued" in out


def test_place_insert_take_and_mine_back_a_furnace(game):
    out = game.do_place(step("place", entity="stone-furnace", x=4.0, y=4.0))
    assert out.startswith("placed stone-furnace")
    assert any(e.name == "stone-furnace" for e in game.observe().entities)
    # the same spot again: the kit's only furnace is spent, and the spot is taken
    assert "no stone-furnace" in game.do_place(step("place", entity="stone-furnace", x=4.0, y=4.0))
    assert "moved into stone-furnace" in game.do_insert(
        step("insert", x=4.0, y=4.0, item="wood", count=1)
    )
    furnace = game.observe().entity_at(4.0, 4.0, name="stone-furnace")
    assert furnace.fuel == {"wood": 1}  # wood went to the fuel slot: the game routed it
    assert "took 1x wood" in game.do_take(step("take", x=4.0, y=4.0, item="wood"))
    assert game.observe().count("wood") == 1
    assert "mined stone-furnace" in game.do_mine(step("mine", x=4.0, y=4.0))
    assert game.observe().count("stone-furnace") == 1


def test_a_drill_will_not_go_down_off_its_ore(game):
    """The 2.0 rule that ate a placement live: refused, and nothing consumed."""
    out = game.do_place(step("place", entity="burner-mining-drill", x=2.0, y=2.0))
    assert "was not placed" in out and "blocked" in out
    assert game.observe().count("burner-mining-drill") == 1


def test_research_answers_come_from_the_games_own_queue(game):
    out = game.do_research(step("research", tech="logistics"))
    assert "missing prerequisites" in out or "trigger" in out or "queued" in out
    assert "unknown technology" in _raises(game.do_research, step("research", tech="nonsense"))


def _raises(fn, *args) -> str:
    try:
        fn(*args)
    except Exception as exc:
        return str(exc)
    return ""


def test_walking_goes_round_trees_with_real_collision(game):
    start = game.observe()
    out = game.do_walk(step("walk", x=start.x + 30.0, y=start.y - 20.0))
    assert out.startswith("at ")
    end = game.observe()
    assert ((end.x - start.x - 30.0) ** 2 + (end.y - start.y + 20.0) ** 2) ** 0.5 <= 1.0
    # ~36 tiles at 0.15 tiles/tick is ~240 ticks; a detour makes it longer, never shorter
    assert end.tick - start.tick >= 240


def test_the_first_mission_slice_runs_unmodified_on_the_real_game(root):
    """Compile M1 for the real seed-424242 map and run it, verifying every step."""
    from test_realmap import compile_real

    mission = compile_real("M1").slice("M1")
    assert len(mission) >= 20
    with HeadlessBackend.open(root=root, log=lambda *_: None) as backend:
        report = backend.engine(log=lambda *_: None).run(mission)
    failed = [(r.step_id, r.detail) for r in report.results if r.status != VERIFIED]
    assert report.ok, failed
