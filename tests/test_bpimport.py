"""Tests for live/bpimport.py — the R4 blueprint-import helpers."""

from __future__ import annotations

import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from live.bpimport import (  # noqa: E402
    PX_PER_TILE,
    blueprint_entities,
    blueprint_string,
    compare_ghosts,
    furnace_block,
    screen_to_world,
    world_to_screen,
)


def test_furnace_block_is_a_solid_grid_of_centers():
    ents = furnace_block(10, 5)
    assert len(ents) == 50
    assert all(e.name == "stone-furnace" for e in ents)
    xs = sorted({e.x for e in ents})
    ys = sorted({e.y for e in ents})
    assert xs == [float(2 * i) for i in range(10)]
    assert ys == [float(2 * i) for i in range(5)]
    assert len({(e.x, e.y) for e in ents}) == 50  # no overlaps


def test_blueprint_string_round_trips_through_the_planner_codec():
    ents = furnace_block(10, 5)
    bp = blueprint_string(ents)
    assert bp.startswith("0")
    back = blueprint_entities(bp)
    assert len(back) == 50
    assert {(n, x, y) for n, x, y, _d in back} == {(e.name, e.x, e.y) for e in ents}
    assert all(d == 0 for _n, _x, _y, d in back)


def _expected(n: int = 6) -> list[tuple[str, float, float]]:
    return [("stone-furnace", float(2 * i), 0.0) for i in range(n)]


def test_compare_ghosts_solves_the_translation_and_matches_exactly():
    expected = _expected()
    observed = [(n, x + 10.0, y - 3.0) for n, x, y in expected]
    res = compare_ghosts(expected, observed)
    assert res["offset"] == [10.0, -3.0]
    assert res["matched"] == 6 and res["exact"]
    assert res["missing"] == [] and res["extra"] == []


def test_compare_ghosts_reports_a_missing_and_a_displaced_ghost():
    # An L (a plain row is periodic: several translations would tie).
    expected = _expected(5) + [("stone-furnace", 0.0, 6.0)]
    observed = [(n, x + 10.0, y - 3.0) for n, x, y in expected]
    observed[0] = ("stone-furnace", 10.0, -2.0)  # one ghost a tile off
    observed.pop()  # and one never placed
    res = compare_ghosts(expected, observed)
    assert res["offset"] == [10.0, -3.0]
    assert res["matched"] == 4
    assert res["missing"] == [("stone-furnace", 10.0, -3.0), ("stone-furnace", 10.0, 3.0)]
    assert res["extra"] == [("stone-furnace", 10.0, -2.0)]
    assert not res["exact"]


def test_compare_ghosts_accepts_an_explicit_offset():
    expected = _expected(2)
    observed = [("stone-furnace", 0.0, 0.0), ("stone-furnace", 2.0, 0.0)]
    assert compare_ghosts(expected, observed, offset=(0.0, 0.0))["exact"]
    # Forced one pitch off: only the overlapping furnace still lines up.
    assert compare_ghosts(expected, observed, offset=(2.0, 0.0))["matched"] == 1


def test_compare_ghosts_on_an_empty_observation():
    res = compare_ghosts(_expected(3), [])
    assert res["offset"] == [0.0, 0.0]
    assert res["matched"] == 0 and res["observed"] == 0 and not res["exact"]
    assert len(res["missing"]) == 3


def test_world_to_screen_uses_the_measured_scale():
    geom = (32, 32, 1216, 656)
    center = (32 + 608, 32 + 328)
    assert world_to_screen(geom, (10.0, 10.0), (10.0, 10.0)) == center
    sx, sy = world_to_screen(geom, (10.0, 10.0), (12.0, 9.0))
    assert sx == round(center[0] + 2 * PX_PER_TILE)
    assert sy == round(center[1] - PX_PER_TILE)


def test_screen_to_world_inverts_world_to_screen():
    geom = (32, 32, 1216, 656)
    pose = (-3.5, 7.25)
    tile = (6.0, -2.0)
    px = world_to_screen(geom, pose, tile)
    back = screen_to_world(geom, pose, px)
    assert abs(back[0] - tile[0]) < 0.02
    assert abs(back[1] - tile[1]) < 0.02


def _encode(obj) -> str:
    from factorio_bot.blueprint import encode

    return encode(obj)


@pytest.mark.parametrize(
    "bp_json",
    [
        {"blueprint_book": {}},
        {"blueprint": {"entities": [{"name": "a"}]}},
        {"blueprint": {"entities": [{"name": 3, "position": {"x": 0, "y": 0}}]}},
        {"blueprint": {"entities": [{"name": "a", "position": {"x": "1", "y": 0}}]}},
        {"blueprint": {"entities": [{"name": "a", "position": {"x": 10**400, "y": 0}}]}},
        {
            "blueprint": {
                "entities": [{"name": "a", "position": {"x": 0, "y": 0}, "direction": 1.5}]
            }
        },
        {"blueprint": {"entities": [{"name": "a", "position": [0, 0]}]}},
    ],
)
def test_blueprint_entities_malformed_is_valueerror(bp_json):
    """REGRESSION (fuzz): KeyError/TypeError/OverflowError escaped."""
    with pytest.raises(ValueError):
        blueprint_entities(_encode(bp_json))
