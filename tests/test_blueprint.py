import pytest

from factorio_bot import blueprint as bp


def test_roundtrip():
    e = bp.Entity("assembling-machine-2", 1.5, 1.5, direction=bp.S, recipe="iron-gear-wheel")
    data = bp.assemble([e], "label", ["iron-gear-wheel"])
    out = bp.decode(bp.encode(data))
    assert out == data
    ent = out["blueprint"]["entities"][0]
    assert ent["entity_number"] == 1
    assert ent["recipe"] == "iron-gear-wheel"
    assert ent["direction"] == 8


def test_version_encodes_2_0():
    assert bp.MAP_VERSION >> 48 == 2
    assert (bp.MAP_VERSION >> 16) & 0xFFFF == 77


def test_decode_rejects_bad_version():
    with pytest.raises(ValueError):
        bp.decode("1abc")
    with pytest.raises(ValueError):
        bp.decode("")


def test_module_request_slots():
    req = bp.module_request(["speed-module", "speed-module", "productivity-module"])
    by_name = {item["id"]["name"]: item for item in req["items"]}
    speed_slots = [s["stack"] for s in by_name["speed-module"]["items"]["in_inventory"]]
    assert speed_slots == [0, 1]
    prod_slots = [s["stack"] for s in by_name["productivity-module"]["items"]["in_inventory"]]
    assert prod_slots == [2]
    assert all(s["inventory"] == 4 for item in req["items"] for s in item["items"]["in_inventory"])


def test_entity_extra_fields_merged():
    e = bp.Entity("underground-belt", 0.5, 0.5, direction=bp.E, extra={"type": "input"})
    obj = e.to_json(7)
    assert obj["type"] == "input"
    assert obj["entity_number"] == 7
    assert "recipe" not in obj


def _bp_string(payload: bytes) -> str:
    import base64
    import zlib

    return "0" + base64.b64encode(zlib.compress(payload)).decode()


@pytest.mark.parametrize(
    "bad",
    [
        "0" + "QUJD",  # valid base64, not zlib: zlib.error used to escape
        "0!!!!",  # base64 with no payload
        _bp_string(b"[1, 2]"),  # JSON, but not an object
        _bp_string(b"[" * 100_000 + b"]" * 100_000),  # RecursionError used to escape
        _bp_string(b'{"a": 1}')[:-8],  # truncated zlib stream
    ],
)
def test_decode_rejects_malformed_strings_with_valueerror(bad):
    """REGRESSION (fuzz): only ValueError may leave decode()."""
    with pytest.raises(ValueError):
        bp.decode(bad)


def test_decode_bounds_decompressed_size(monkeypatch):
    """REGRESSION (fuzz): a zlib bomb inflated without limit."""
    monkeypatch.setattr(bp, "MAX_JSON_BYTES", 1024)
    with pytest.raises(ValueError, match="exceeds"):
        bp.decode(_bp_string(b'{"pad": "' + b" " * 4096 + b'"}'))
    assert bp.decode(_bp_string(b'{"pad": 1}')) == {"pad": 1}
