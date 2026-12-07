import json

import pytest

from factorio_bot import blueprint, gamedata
from factorio_bot.tui import app
from factorio_bot.tui.render import render
from factorio_bot.tui.state import PHASES, Planner


@pytest.fixture(scope="module")
def gd():
    return gamedata.load()


@pytest.fixture
def planner(gd, tmp_path):
    return Planner.load(gd, tmp_path / "plan.json", tmp_path / "book.txt")


def type_text(planner, text):
    for ch in text:
        planner.handle(ch)


def test_defaults_are_mid_phase(planner):
    assert planner.phase == "mid"
    assert planner.tech_spec == PHASES["mid"].tech
    assert planner.inputs == list(PHASES["mid"].inputs)
    assert "fast-transport-belt" in planner.kit_summary()


def test_add_search_and_select(planner):
    planner.handle("a")
    assert planner.ui_mode == "add"
    type_text(planner, "electronic")
    matches = planner.matches()
    assert "electronic-circuit" in matches
    planner.handle("ENTER")
    assert planner.ui_mode == "normal"
    assert [r.item for r in planner.rows] == ["electronic-circuit"]
    assert planner.rows[0].halves == 2  # default: one full belt


def test_add_duplicate_moves_cursor(planner):
    planner.add_item("iron-gear-wheel")
    planner.add_item("electronic-circuit")
    planner.add_item("iron-gear-wheel")
    assert [r.item for r in planner.rows] == ["iron-gear-wheel", "electronic-circuit"]
    assert planner.cursor == 0
    assert "already" in planner.message


def test_adjust_halves_and_bounds(planner):
    planner.add_item("iron-gear-wheel")
    planner.handle("-")
    assert planner.rows[0].halves == 1  # floor: half belt
    planner.handle("-")
    assert planner.rows[0].halves == 1
    for _ in range(20):
        planner.handle("+")
    assert planner.rows[0].halves == 8  # cap: 4 belts
    assert planner.rate_of(planner.rows[0]) == pytest.approx(4 * 30.0)


def test_phase_cycle_resets_settings(planner):
    planner.handle("p")  # mid -> late
    assert planner.phase == "late"
    assert planner.modules == "prod"
    assert planner.tech_spec == "all"
    planner.handle("p")  # late -> early
    assert planner.phase == "early"
    assert "transport-belt 15" in planner.kit_summary()
    planner.handle("p")
    assert planner.phase == "mid"


def test_search_scopes_to_phase_tech(planner):
    planner.apply_phase("early")
    assert "processing-unit" not in planner.producible_items()
    planner.apply_phase("late")
    assert "processing-unit" in planner.producible_items()


def test_tech_editor_validates(planner):
    planner.handle("t")
    planner.buffer = "packs:nonsense"
    planner.handle("ENTER")
    assert planner.ui_mode == "tech"  # stays in editor on bad spec
    assert "bad tech spec" in planner.message
    planner.buffer = "packs:red,green"
    planner.handle("ENTER")
    assert planner.ui_mode == "normal"
    assert planner.tech_spec == "packs:red,green"


def test_inputs_editor_validates(planner):
    planner.handle("i")
    planner.buffer = "iron-plate, not-an-item"
    planner.handle("ENTER")
    assert "unknown: not-an-item" in planner.message
    planner.buffer = "iron-plate, water"
    planner.handle("ENTER")
    assert planner.inputs == ["iron-plate", "water"]


def test_delete_and_cursor(planner):
    planner.add_item("iron-gear-wheel")
    planner.add_item("electronic-circuit")
    planner.handle("UP")
    planner.handle("d")
    assert [r.item for r in planner.rows] == ["electronic-circuit"]
    planner.handle("d")
    assert planner.rows == []
    planner.handle("d")  # no-op on empty list


def test_quit_saves_and_reload(planner, gd):
    planner.add_item("iron-gear-wheel")
    planner.handle("+")  # 1.5 belts
    planner.handle("q")
    assert planner.quit_requested
    again = Planner.load(gd, planner.path, planner.out_path)
    assert [(r.item, r.halves) for r in again.rows] == [("iron-gear-wheel", 3)]
    assert again.phase == "mid"


def test_generate_writes_book(planner):
    planner.add_item("iron-gear-wheel")
    planner.handle("+")  # 3 halves: 1 full + 1 half blueprint
    seen = []
    planner.generate(progress=seen.append)
    assert seen and "iron-gear-wheel" in seen[0]
    assert "wrote 2 blueprints" in planner.message
    book = blueprint.decode(planner.out_path.read_text().strip())["blueprint_book"]
    labels = [bp["blueprint"]["label"] for bp in book["blueprints"]]
    assert labels == ["iron-gear-wheel — 1 belt", "iron-gear-wheel — half belt"]
    row = planner.rows[0]
    assert row.machines and row.machines > 0
    assert row.footprint and row.error is None
    # plan auto-saved alongside the book
    assert json.loads(planner.path.read_text())["rows"][0]["halves"] == 3


def test_generate_reports_row_errors(planner):
    planner.add_item("iron-gear-wheel")
    planner.add_item("satellite")  # >3 item ingredients: unplaceable target
    planner.generate()
    bad = planner.rows[1]
    assert bad.error
    assert "1 rows failed" in planner.message
    assert planner.out_path.exists()  # good row still produced a book


def test_generate_empty_list(planner):
    planner.generate()
    assert "nothing to generate" in planner.message
    assert not planner.out_path.exists()


def test_render_screens(planner):
    lines, highlight = render(planner, width=100)
    assert highlight is None  # no rows yet
    assert any("press [a]" in line for line in lines)
    planner.add_item("iron-gear-wheel")
    lines, highlight = render(planner, width=100)
    assert "iron-gear-wheel" in lines[highlight]
    assert any("[g]enerate" in line for line in lines)
    planner.handle("a")
    type_text(planner, "gear")
    lines, _ = render(planner, width=100)
    assert any("add item: gear_" in line for line in lines)
    assert any("iron-gear-wheel" in line for line in lines[-10:])


class FakeScreen:
    """Duck-typed curses screen driven by a scripted key sequence."""

    def __init__(self, keys):
        self.keys = list(keys)
        self.frames = []
        self._current = []

    def getmaxyx(self):
        return (40, 120)

    def erase(self):
        self._current = []

    def addstr(self, y, x, text, attr=0):
        self._current.append(text)

    def refresh(self):
        self.frames.append(list(self._current))

    def getch(self):
        return self.keys.pop(0) if self.keys else ord("q")


def test_app_loop_scripted_session(planner):
    keys = [ord(c) for c in "agear"] + [10] + [ord("+"), ord("g"), ord("q")]
    screen = FakeScreen(keys)
    app.loop(screen, planner)
    assert planner.quit_requested
    assert [r.item for r in planner.rows] == ["iron-gear-wheel"]
    assert planner.rows[0].halves == 3
    assert planner.out_path.exists()
    final = "\n".join(screen.frames[-1])
    assert "iron-gear-wheel" in final


def test_key_token_translation():
    assert app.key_token(ord("a")) == "a"
    assert app.key_token(10) == "ENTER"
    assert app.key_token(27) == "ESC"
    assert app.key_token(127) == "BACKSPACE"
    assert app.key_token(1000) is None

    class FakeCurses:
        KEY_UP = 259
        KEY_DOWN = 258
        KEY_BACKSPACE = 263
        KEY_ENTER = 343

    assert app.key_token(259, FakeCurses) == "UP"
    assert app.key_token(263, FakeCurses) == "BACKSPACE"
