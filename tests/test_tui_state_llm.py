"""factorio_bot.tui.state: branches the existing TUI tests miss.

First drafts by a local model (mimo-v2.6 via llama.cpp, card t_61cf6fe0), kept only where
they passed, then reviewed: shared fixtures, no writes outside tmp_path, and every
"clears results" test sets a result first so the assertion can fail.
"""

import math

import pytest

from factorio_bot import gamedata
from factorio_bot.tui.state import Planner, Row


@pytest.fixture(scope="module")
def gd():
    return gamedata.load()


@pytest.fixture
def planner(gd, tmp_path):
    return Planner(gd=gd, path=tmp_path / "plan.json", out_path=tmp_path / "book.txt")


def type_text(planner, text):
    for ch in text:
        planner.handle(ch)


def with_result(planner, item="iron-gear-wheel"):
    planner.add_item(item)
    row = planner.rows[-1]
    row.machines, row.footprint, row.note, row.error = 3, (1, 2), "full", "boom"
    return row


def assert_cleared(row):
    assert (row.machines, row.footprint, row.note, row.error) == (None, None, "", None)


def test_kit_summary_reports_a_bad_tech_spec(planner):
    planner.tech_spec = "packs:red,nonsense"
    assert planner.kit_summary().startswith("kit error")


def test_rate_of_is_nan_when_the_tech_spec_is_bad(planner):
    planner.tech_spec = "packs:nonsense"
    assert math.isnan(planner.rate_of(Row(item="iron-gear-wheel")))


def test_phase_change_clears_every_row(planner):
    rows = [with_result(planner), with_result(planner, "electronic-circuit")]
    planner.apply_phase("early")
    for row in rows:
        assert_cleared(row)
    assert "phase early" in planner.message


def test_module_cycle_clears_results(planner):
    row = with_result(planner)
    assert planner.modules == "none"
    planner.handle("m")
    assert planner.modules == "prod"
    assert planner.message.startswith("modules: prod")
    assert_cleared(row)


def test_mode_cycle_clears_results(planner):
    row = with_result(planner)
    planner.mode = "belts"
    planner.handle("b")
    assert planner.mode == "bots"
    assert planner.message.startswith("mode: bots")
    assert_cleared(row)


def test_down_clamps_at_the_last_row(planner):
    planner.add_item("iron-gear-wheel")
    planner.add_item("electronic-circuit")
    planner.cursor = 0
    for _ in range(20):
        planner.handle("DOWN")
    assert planner.cursor == 1


def test_generate_with_every_row_failing(planner):
    planner.add_item("satellite")  # not producible under the default tech state
    seen = []
    planner.generate(progress=seen.append)
    assert "generating satellite" in seen[0]
    assert planner.rows[0].error
    assert planner.message == "all rows failed — see errors"
    assert not planner.out_path.exists()


def test_esc_cancels_add_mode(planner):
    planner.handle("a")
    assert planner.ui_mode == "add"
    planner.handle("ESC")
    assert planner.ui_mode == "normal"
    assert planner.message == ""


def test_text_editor_esc_cancels(planner):
    planner.handle("i")
    assert planner.ui_mode == "inputs"
    planner.handle("ESC")
    assert planner.ui_mode == "normal"
    assert planner.message == "cancelled"


def test_text_editor_appends_printable_keys(planner):
    planner.handle("i")
    planner.buffer = "iron-plate,"
    type_text(planner, " wat")
    assert planner.buffer == "iron-plate, wat"
