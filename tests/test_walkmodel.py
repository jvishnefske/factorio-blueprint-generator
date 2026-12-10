"""Unit tests for live/walkmodel.py and its nav/octile integration."""

import json
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from live.nav import build_blocked, kind_blocks  # noqa: E402
from live.octile import path_tick_budget, ticks_lower_bound  # noqa: E402
from live.tickmover import TickMover, measured_model  # noqa: E402
from live.walkmodel import MovementProfile, WalkModel  # noqa: E402

ORACLE_JSON = Path(__file__).resolve().parent.parent / "live" / "runs" / "lab1" / "oracle.json"


@pytest.fixture(scope="module")
def model() -> WalkModel:
    return WalkModel.load(build="2.0.77")


@pytest.fixture(scope="module")
def profile(model) -> MovementProfile:
    return model.default_profile()


# -- the default (vanilla character) profile ---------------------------------


def test_default_profile_matches_engine_defaults(model, profile):
    # no explicit character mask in data.raw: utility-constants default applies
    assert profile.layers == frozenset({"player", "train", "is_object"})
    assert profile.collision_box == (-0.2, -0.2, 0.2, 0.2)
    assert profile.running_speed == 0.15
    assert profile.consider_tile_transitions is True
    assert profile.movement_bonus == 0.0


@pytest.mark.parametrize(
    "tile,blocked",
    [
        ("water", True),
        ("deepwater", True),
        ("lava", True),
        ("out-of-map", True),
        ("grass-1", False),
        ("sand-1", False),
        ("landfill", False),
        ("concrete", False),
        ("refined-concrete", False),
        ("stone-path", False),
        ("water-shallow", False),  # walkable water: no player layer, 0.8 modifier
    ],
)
def test_blocked_by_tile_default(model, profile, tile, blocked):
    assert model.blocked_by_tile(tile, profile) is blocked


@pytest.mark.parametrize(
    "tile,mod",
    [
        ("concrete", 1.4),
        ("refined-concrete", 1.5),
        ("stone-path", 1.3),
        ("grass-1", 1.0),
        ("water-shallow", 0.8),
    ],
)
def test_tile_speed_modifiers(model, tile, mod):
    assert model.tile_speed_modifier(tile) == pytest.approx(mod)


@pytest.mark.parametrize(
    "proto,blocked",
    [
        ("tree-01", True),
        ("big-rock", True),
        ("huge-rock", True),
        ("cliff", True),
        ("biter-spawner", True),
        ("crash-site-spaceship", True),
        ("fish", False),  # colliding_with_tiles_only: never blocks the character
        ({"type": "tree"}, True),  # bare type: per-type default mask
        ({"name": "not-in-vanilla", "type": "simple-entity"}, True),
    ],
)
def test_blocked_by_entity_default(model, profile, proto, blocked):
    assert model.blocked_by_entity(proto, profile) is blocked


def test_unknown_prototype_raises(model, profile):
    with pytest.raises(KeyError):
        model.blocked_by_entity("no-such-proto", profile)
    with pytest.raises(KeyError):
        model.blocked_by_tile("no-such-tile", profile)


# -- changed profiles change the answers (no hard-coded lists) ---------------


def test_profile_without_player_layer_walks_water(model, profile):
    hover = profile.without_layers("player")
    assert model.blocked_by_tile("water", hover) is False
    assert model.blocked_by_tile("deepwater", hover) is False
    # trees still collide through is_object
    assert model.blocked_by_entity("tree-01", hover) is True


def test_profile_with_no_layers_collides_with_nothing(model, profile):
    ghost = profile.without_layers(*profile.layers)
    assert ghost.layers == frozenset()
    assert model.blocked_by_tile("water", ghost) is False
    assert model.blocked_by_tile("out-of-map", ghost) is False
    assert model.blocked_by_entity("cliff", ghost) is False


def test_speed_with_equipment_and_tiles(model, profile):
    assert model.speed(profile) == pytest.approx(0.15)
    assert model.speed(profile, "concrete") == pytest.approx(0.15 * 1.4)
    exo = profile.with_bonus(0.3)  # one exoskeleton: movement_bonus 0.3
    assert model.speed(exo) == pytest.approx(0.15 * 1.3)
    assert model.speed(exo, "refined-concrete") == pytest.approx(0.15 * 1.3 * 1.5)
    # equipment changes speed only, never collision
    assert model.blocked_by_tile("water", exo) is True


# -- extract / save / load round trip ----------------------------------------

SYNTH_DUMP = {
    "utility-constants": {
        "default": {
            "default_collision_masks": {
                "character": {
                    "layers": {"player": True, "train": True, "is_object": True},
                    "consider_tile_transitions": True,
                },
                "tree": {"layers": {"player": True, "is_object": True}},
                "fish": {"layers": {"ground_tile": True}, "colliding_with_tiles_only": True},
            }
        }
    },
    "tile": {
        "wet": {"type": "tile", "collision_mask": {"layers": {"player": True}}},
        "dry": {
            "type": "tile",
            "collision_mask": {"layers": {"ground_tile": True}},
            "walking_speed_modifier": 2.0,
        },
    },
    "character": {
        "character": {
            "type": "character",
            "collision_box": [[-0.2, -0.2], [0.2, 0.2]],
            "running_speed": 0.15,
        }
    },
    "tree": {
        "oak": {"type": "tree"},
        "ghost-oak": {"type": "tree", "collision_mask": {"layers": {}}},
    },
    "fish": {"carp": {"type": "fish"}},
}


def test_extract_and_roundtrip(tmp_path):
    model = WalkModel.extract(SYNTH_DUMP, build="test-1")
    path = model.save(tmp_path / "walkmodel-test-1.json")
    model2 = WalkModel.load(path)
    assert model2.build == "test-1"
    p = model2.default_profile()
    assert model2.blocked_by_tile("wet", p) is True
    assert model2.blocked_by_tile("dry", p) is False
    assert model2.tile_speed_modifier("dry") == 2.0
    assert model2.blocked_by_entity("oak", p) is True
    # explicit empty-mask override on the prototype beats the type default
    assert model2.blocked_by_entity("ghost-oak", p) is False
    assert model2.blocked_by_entity("carp", p) is False


# -- nav integration: profile-derived obstacle grid --------------------------

SYNTH_MAP_DB = {
    "water": [{"x": 10, "y": 10}, {"x": 11, "y": 10}],
    "trees": [{"x": -3.5, "y": 2.5, "x0": -3.9, "y0": 2.1, "x1": -3.1, "y1": 2.9}],
    "rocks": [
        {"name": "big-rock", "x": 5.0, "y": -4.0, "x0": 4.0, "y0": -4.9, "x1": 6.0, "y1": -3.0}
    ],
    "crash_site": [
        {
            "name": "crash-site-spaceship",
            "x": 0,
            "y": 20,
            "x0": -8.7,
            "y0": 16.7,
            "x1": 6.9,
            "y1": 24.5,
        }
    ],
    "cliffs": [{"x": -15.5, "y": -15.5, "x0": -16.5, "y0": -16.0, "x1": -14.5, "y1": -15.0}],
    "nests": [{"name": "biter-spawner", "x": 40, "y": 40}],
}


def _map_db() -> dict:
    if ORACLE_JSON.exists():
        return json.loads(ORACLE_JSON.read_text())
    return SYNTH_MAP_DB


def test_build_blocked_default_profile_matches_legacy(model):
    """Regression: the profile-derived grid equals the old hard-coded-kinds grid."""
    map_db = _map_db()
    legacy = build_blocked(map_db)  # no model: every kind blocks (old behavior)
    derived = build_blocked(map_db, model=model)  # default profile via masks
    assert derived == legacy
    assert legacy  # non-empty on both the oracle map and the synthetic one


def test_build_blocked_profile_without_player_unblocks_water_only(model):
    profile = model.default_profile().without_layers("player")
    full = build_blocked(SYNTH_MAP_DB, model=model)
    hover = build_blocked(SYNTH_MAP_DB, model=model, profile=profile)
    water_only = build_blocked({"water": SYNTH_MAP_DB["water"]}, model=model)
    assert full - hover == water_only  # water cells dropped
    assert hover < full  # everything else still blocks (is_object)


def test_build_blocked_ghost_profile_blocks_nothing(model):
    ghost = model.default_profile().without_layers("player", "train", "is_object")
    assert build_blocked(SYNTH_MAP_DB, model=model, profile=ghost) == set()


def test_kind_blocks_uses_entry_name_then_type_fallback(model):
    profile = model.default_profile()
    assert kind_blocks("rocks", {"name": "big-rock"}, model, profile) is True
    # unknown (modded) name falls back to the kind's representative type
    assert kind_blocks("rocks", {"name": "modded-rock"}, model, profile) is True
    assert kind_blocks("trees", {"x": 0, "y": 0}, model, profile) is True
    assert kind_blocks("water", {"x": 0, "y": 0}, model, profile) is True


# -- per-tile speed multiplier hook in the step model -------------------------


def test_path_tick_budget_default_identical_to_lower_bound():
    model = measured_model()
    pts = [(0.5, 0.5), (10.5, 0.5), (14.5, 7.5)]
    expect = sum(
        ticks_lower_bound(b[0] - a[0], b[1] - a[1], model)
        for a, b in zip(pts, pts[1:], strict=False)
    )
    assert path_tick_budget(pts, model) == pytest.approx(expect)
    assert path_tick_budget(pts, model, tile_mult=lambda cx, cy: 1.0) == pytest.approx(expect)


def test_path_tick_budget_uniform_concrete():
    model = measured_model()
    pts = [(0.5, 0.5), (20.5, 0.5)]
    base = ticks_lower_bound(20, 0, model)
    assert path_tick_budget(pts, model, tile_mult=lambda cx, cy: 1.4) == pytest.approx(base / 1.4)


def test_path_tick_budget_mixed_cells_weighted_by_length():
    model = measured_model()
    # straight east 10 tiles: first half grass, second half concrete
    pts = [(0.0, 0.5), (10.0, 0.5)]
    mult = lambda cx, cy: 1.4 if cx >= 5 else 1.0  # noqa: E731
    base = ticks_lower_bound(10, 0, model)
    assert path_tick_budget(pts, model, mult) == pytest.approx(base * (0.5 + 0.5 / 1.4))


def test_path_tick_budget_from_walkmodel_tiles(model):
    step = measured_model()
    tiles = {(0, 0): "grass-1", (1, 0): "concrete", (2, 0): "refined-concrete"}

    def mult(cx, cy):
        return model.tile_multiplier(tiles.get((cx, cy)))

    pts = [(0.0, 0.5), (3.0, 0.5)]
    base = ticks_lower_bound(3, 0, step)
    expect = base * (1 / 1.0 + 1 / 1.4 + 1 / 1.5) / 3.0
    assert path_tick_budget(pts, step, mult) == pytest.approx(expect)


def test_stepmodel_scaled():
    model = measured_model()
    fast = model.scaled(1.5)
    for keys, (sx, sy) in model.steps.items():
        fx, fy = fast.step(keys)
        assert fx == pytest.approx(sx * 1.5) and fy == pytest.approx(sy * 1.5)
    assert ticks_lower_bound(15, 0, fast) == pytest.approx(ticks_lower_bound(15, 0, model) / 1.5)


def test_tickmover_tick_budget_hook():
    mover = TickMover(xi=None, tick=None, pose=None)  # sensors unused by tick_budget
    pts = [(0.5, 0.5), (12.5, 8.5)]
    assert mover.tick_budget(pts) == pytest.approx(ticks_lower_bound(12, 8, mover.model))
    mover.tile_mult = lambda cx, cy: 1.5
    assert mover.tick_budget(pts) == pytest.approx(ticks_lower_bound(12, 8, mover.model) / 1.5)
