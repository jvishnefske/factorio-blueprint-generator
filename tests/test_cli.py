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
