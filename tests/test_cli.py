import json

import pytest

from factorio_bot import blueprint, cli


def test_plan_only(capsys):
    rc = cli.main(
        [
            "generate",
            "--output",
            "electronic-circuit",
            "--rate",
            "3",
            "--inputs",
            "iron-plate,copper-plate",
            "--tech",
            "packs:red,green",
            "--plan-only",
        ]
    )
    out = capsys.readouterr().out
    assert rc == 0
    assert "electronic-circuit @ 3.0/s" in out
    assert "copper-cable" in out
    assert "inputs: copper-plate 4.5/s, iron-plate 3/s" in out


def test_generate_belts(capsys):
    rc = cli.main(
        [
            "generate",
            "--output",
            "iron-gear-wheel",
            "--rate",
            "1",
            "--inputs",
            "iron-plate",
            "--tech",
            "packs:red,green",
        ]
    )
    captured = capsys.readouterr()
    assert rc == 0
    bp_string = captured.out.strip()
    data = blueprint.decode(bp_string)
    names = {e["name"] for e in data["blueprint"]["entities"]}
    assert "assembling-machine-2" in names
    assert "footprint:" in captured.err


def test_generate_json_bots(capsys):
    rc = cli.main(
        [
            "generate",
            "--output",
            "iron-gear-wheel",
            "--rate",
            "1",
            "--inputs",
            "iron-plate",
            "--tech",
            "all",
            "--mode",
            "bots",
            "--json",
        ]
    )
    assert rc == 0
    payload = json.loads(capsys.readouterr().out)
    assert payload["blueprint"].startswith("0")
    assert payload["report"]["footprint"]
    names = {e["name"] for e in blueprint.decode(payload["blueprint"])["blueprint"]["entities"]}
    assert "requester-chest" in names


def test_items_listing(capsys):
    rc = cli.main(["items", "--tech", "start", "--filter", "furnace"])
    assert rc == 0
    assert "stone-furnace" in capsys.readouterr().out


def test_decode_arg(capsys):
    e = blueprint.Entity("transport-belt", 0.5, 0.5)
    s = blueprint.encode(blueprint.assemble([e], "t", ["transport-belt"]))
    rc = cli.main(["decode", s])
    assert rc == 0
    assert json.loads(capsys.readouterr().out)["blueprint"]["entities"][0]["name"] == (
        "transport-belt"
    )


def test_unknown_item_errors():
    with pytest.raises(ValueError, match="unknown item"):
        cli.main(["generate", "--output", "not-a-thing", "--rate", "1"])


def test_optimize_rates_cli(capsys):
    rc = cli.main(
        [
            "optimize",
            "rates",
            "--targets",
            "petroleum-gas:45",
            "--inputs",
            "crude-oil,water",
            "--tech",
            "all",
        ]
    )
    out = capsys.readouterr().out
    assert rc == 0
    assert "advanced-oil-processing" in out
    assert "status: optimal" in out


def test_optimize_research_cli_default_goal_is_rocket(capsys):
    rc = cli.main(["optimize", "research", "--labs", "20"])
    out = capsys.readouterr().out
    assert rc == 0
    assert "goal: rocket-silo" in out
    assert "rocket-silo" in out.splitlines()[-30:] or "rocket-silo" in out
    assert "pack factory" in out


def test_optimize_rates_json(capsys):
    rc = cli.main(
        [
            "optimize",
            "rates",
            "--targets",
            "iron-gear-wheel:1",
            "--inputs",
            "iron-plate",
            "--tech",
            "packs:red,green",
            "--json",
        ]
    )
    assert rc == 0
    payload = json.loads(capsys.readouterr().out)
    assert payload["status"] == "optimal"
    assert payload["lines"][0]["recipe"] == "iron-gear-wheel"
