"""Unit tests for the data distiller's parsing helpers (tools/extract.py)."""

import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "tools"))

import extract  # noqa: E402


@pytest.mark.parametrize(
    ("text", "joules"),
    [
        ("4MJ", 4e6),
        ("0.2kJ", 200.0),
        ("1.21GJ", 1.21e9),
        ("100J", 100.0),
        ("8TJ", 8e12),
        ("50", 50.0),
        (None, 0.0),
        (0, 0.0),
    ],
)
def test_joules(text, joules):
    assert extract._joules(text) == joules


def test_watts():
    assert extract._watts("1.8MW") == 1.8e6
    assert extract._watts("90kW") == 90_000
    assert extract._watts("0kW") == 0
    assert extract._watts(None) == 0.0


def test_minable_single_result_with_count():
    spec = extract._minable({"minable": {"mining_time": 2, "result": "stone", "count": 20}})
    assert spec["mining_time"] == 2
    assert spec["results"] == [
        {"name": "stone", "amount": 20, "type": "item", "ignored_by_productivity": 0}
    ]


def test_minable_result_defaults_to_one():
    spec = extract._minable({"minable": {"mining_time": 1, "result": "iron-ore"}})
    assert spec["results"][0]["amount"] == 1


def test_minable_averages_ranges():
    spec = extract._minable(
        {
            "minable": {
                "mining_time": 3,
                "results": [
                    {"name": "stone", "amount_min": 24, "amount_max": 50},
                    {"name": "coal", "amount_min": 24, "amount_max": 50},
                ],
            }
        }
    )
    assert [r["amount"] for r in spec["results"]] == [37, 37]


def test_minable_absent():
    assert extract._minable({"name": "cliff"}) is None
    assert extract._minable({"minable": None}) is None


def test_extract_builds_the_new_sections():
    raw = {
        "character": {"character": {"crafting_categories": ["crafting"], "mining_speed": 0.5}},
        "item": {
            "coal": {"stack_size": 50, "fuel_value": "4MJ", "fuel_category": "chemical"},
            "boiler": {"stack_size": 50, "place_result": "boiler"},
        },
        "fluid": {"steam": {"heat_capacity": "0.2kJ", "default_temperature": 15}},
        "resource": {
            "coal": {"minable": {"mining_time": 1, "result": "coal"}, "category": "basic-solid"}
        },
        "boiler": {
            "boiler": {
                "collision_box": [[-1.29, -0.79], [1.29, 0.79]],
                "energy_consumption": "1.8MW",
                "target_temperature": 165,
                "energy_source": {"type": "burner", "fuel_categories": ["chemical"]},
                "fluid_box": {"filter": "water"},
                "output_fluid_box": {"filter": "steam"},
                "minable": {"mining_time": 0.2, "result": "boiler"},
            }
        },
        "recipe": {},
        "technology": {},
    }
    out = extract.extract(raw)
    assert out["character"]["mining_speed"] == 0.5
    assert out["fuels"]["coal"] == {"value": 4e6, "category": "chemical"}
    assert out["fluid_props"]["steam"]["heat_capacity"] == 200
    assert out["minables"]["coal"]["category"] == "basic-solid"
    assert out["entities"]["boiler"]["item"] == "boiler"
    assert (out["entities"]["boiler"]["width"], out["entities"]["boiler"]["height"]) == (3, 2)
    assert out["entities"]["boiler"]["fuel_categories"] == ["chemical"]
    assert out["boilers"]["boiler"]["energy_consumption"] == 1.8e6


@pytest.mark.parametrize("text", ["nanJ", "infMJ", "9" * 400 + "kJ", "-infinity"])
def test_joules_rejects_non_finite(text):
    """REGRESSION (fuzz): nan/inf energies were returned as numbers."""
    with pytest.raises(ValueError):
        extract._joules(text)


def test_watts_rejects_non_finite():
    with pytest.raises(ValueError):
        extract._watts("nanW")


@pytest.mark.parametrize(
    "raw",
    [
        {"assembling-machine": {"am": {}}},  # no collision_box: KeyError escaped
        {"resource": ["coal"]},  # .values() on a list: AttributeError escaped
        {"transport-belt": {"b": {"speed": None}}},  # TypeError escaped
        {"inserter": {"i": {"pickup_position": []}}},  # IndexError escaped
    ],
)
def test_extract_malformed_dump_is_extracterror(raw):
    with pytest.raises(extract.ExtractError):
        extract.extract(raw)


_BIG = 1e999  # what json.loads makes of "1e999" (and of an overflowing digit string)


@pytest.mark.parametrize(
    "raw",
    [
        # REGRESSION (fuzz, PR 27 run): a collision box corner of 2...2e222...2
        # reached math.ceil as infinity and escaped as OverflowError.
        {"assembling-machine": {"am": {"collision_box": [[2, 2], [_BIG, 9]]}}},
        {"assembling-machine": {"am": {"collision_box": [[-_BIG, 0], [1, 1]]}}},
        {"furnace": {"f": {"collision_box": [[0, 0], [float("nan"), 1]]}}},
        {"furnace": {"f": {"tile_width": _BIG, "collision_box": [[0, 0], [1, 1]]}}},
        {"furnace": {"f": {"tile_height": float("nan"), "collision_box": [[0, 0], [1, 1]]}}},
        {"resource": {"coal": {"map_color": {"r": 0, "g": -_BIG, "b": 0}}}},
        {"tile": {"water": {"map_color": [0.1, 0.2, float("nan")]}}},
        {"inserter": {"i": {"pickup_position": [0, _BIG]}}},
    ],
)
def test_extract_rejects_non_finite_numbers(raw):
    with pytest.raises(extract.ExtractError, match="finite"):
        extract.extract(raw)


def test_extract_parses_the_fuzz_crash_input_to_extracterror():
    """The exact bytes the fuzzer found, through json.loads as the target does."""
    import json

    text = (
        '{"assembling-machine":{"":{"collision_box":[[2,2],['
        + "2" * 42
        + "e"
        + "2" * 57
        + "1,9]]}}}"
    )
    with pytest.raises(extract.ExtractError):
        extract.extract(json.loads(text))


def test_finite_rejects_non_numbers():
    with pytest.raises(extract.ExtractError, match="not a number"):
        extract._finite("2", "tile_width")
    with pytest.raises(extract.ExtractError, match="not a number"):
        extract._finite(True, "tile_width")
    assert extract._finite(2.5, "x") == 2.5
