"""az/traces/features.py: versioned extractors from raw snapshots to float vectors."""

from __future__ import annotations

import math
import sys

import numpy as np
import pytest

from az.traces import features as F
from tests.traces_fixtures import make_trace


@pytest.fixture(scope="module")
def compiler_trace(tmp_path_factory):
    return make_trace(tmp_path_factory.mktemp("feat-c"), seed=11, n_steps=40)


@pytest.fixture(scope="module")
def macro_trace(tmp_path_factory):
    return make_trace(tmp_path_factory.mktemp("feat-m"), seed=12, n_steps=40, macro=True)


def pole(x, y, name="small-electric-pole"):
    return {"name": name, "cls": "pole", "x": x, "y": y}


def ent(name, x, y, d=0):
    return {"name": name, "cls": "x", "x": x, "y": y, "dir": d}


# -- the registry ---------------------------------------------------------------------------


def test_registry_and_info():
    assert {"raw-counts-v1", "az172-v1"} <= set(F.EXTRACTORS)
    info = F.extractor_info()
    assert {i["name"] for i in info} == set(F.EXTRACTORS)
    for i in info:
        ex = F.EXTRACTORS[i["name"]]
        assert i["version"] == ex.version
        assert i["dim"] == ex.dim == len(ex.names)
        assert len(set(ex.names)) == ex.dim, "column names are unique"


def test_vocabulary_covers_the_macro_items():
    from az import macro

    assert set(macro.ITEMS) <= set(F.ITEM_VOCAB)
    assert len(set(F.ITEM_VOCAB)) == len(F.ITEM_VOCAB)


def test_features_never_import_torch():
    for ex in F.EXTRACTORS.values():
        assert ex.dim > 0
    assert "torch" not in sys.modules


# -- raw-counts-v1 ----------------------------------------------------------------------------


def test_raw_counts_shape_deterministic_finite(compiler_trace):
    ex = F.EXTRACTORS["raw-counts-v1"]
    a = ex.extract(compiler_trace)
    b = ex.extract(compiler_trace)
    assert a.dtype == np.float32
    assert a.shape == (len(compiler_trace.snapshots), ex.dim)
    assert np.array_equal(a, b)
    assert np.isfinite(a).all()
    assert np.array_equal(ex(compiler_trace, 5), a[5])


def test_raw_counts_columns_match_the_raw_snapshot(compiler_trace):
    ex = F.EXTRACTORS["raw-counts-v1"]
    col = {n: i for i, n in enumerate(ex.names)}
    x = ex.extract(compiler_trace)
    k = 30
    snap = compiler_trace.snapshots[k]
    assert x[k, col["game_seconds"]] == pytest.approx(snap["tick"] / 60.0, rel=1e-6)
    assert x[k, col["inv:coal"]] == pytest.approx(math.log1p(snap["inventory"].get("coal", 0)))
    n_poles = sum(e["name"] == "small-electric-pole" for e in snap["entities"])
    assert x[k, col["ent:small-electric-pole"]] == n_poles > 0
    assert x[k, col["research:n_researched"]] == len(snap["research"]["researched"])
    assert x[k, col["research:active"]] == 1.0
    assert x[k, col["research:progress"]] == pytest.approx(0.5)
    assert x[k, col["power:any_powered"]] == 1.0
    assert x[k, col["power:groups"]] >= 1
    assert x[k, col["fuel:entities_with_fuel"]] + x[k, col["fuel:entities_without_fuel"]] > 0
    assert x[k, col["machines:with_recipe"]] >= 1
    assert x[0, col["power:any_powered"]] == 0.0


def test_raw_counts_tolerates_missing_and_null_fields():
    ex = F.EXTRACTORS["raw-counts-v1"]

    class T:
        snapshots = [
            {"k": 0},
            {
                "k": 1,
                "tick": None,
                "inventory": None,
                "entities": None,
                "research": None,
                "pos": None,
                "cursor": ["wood", 3],
                "natural": None,
                "resources": None,
                "resource_tiles": None,
            },
        ]

    x = ex.extract(T())
    assert x.shape == (2, ex.dim)
    assert np.isfinite(x).all()
    assert x[1, ex.names.index("cursor:held")] == 1.0


def test_unknown_names_land_in_other_buckets():
    ex = F.EXTRACTORS["raw-counts-v1"]

    class T:
        snapshots = [
            {
                "tick": 60,
                "inventory": {"coal": 1, "mystery-item": 4},
                "entities": [ent("mystery-machine", 1, 1)],
                "natural": {"tree": 3, "odd-rock": 2},
            }
        ]

    x = ex.extract(T())[0]
    assert x[ex.names.index("inv:other")] == pytest.approx(math.log1p(4))
    assert x[ex.names.index("ent:other")] == 1
    assert x[ex.names.index("natural:other")] == pytest.approx(math.log1p(2))


# -- pole_groups -----------------------------------------------------------------------------------


def test_pole_groups_two_groups_one_with_a_steam_engine():
    ents = [
        pole(0, 0),
        pole(6, 0),
        pole(12, 0),  # group A: neighbours 6 apart (<= 7.5)
        pole(40, 40),
        pole(46, 40),  # group B, far from A
        ent("steam-engine", 0, 3, 0),  # 3x5 body overlaps the supply area of pole (0, 0)
        ent("lab", 6, 2),  # inside A
        ent("inserter", 12, 2),  # inside A
        ent("lab", 40, 42),  # inside B (unpowered)
        ent("assembling-machine-1", 100, 100),  # under no pole
    ]
    pg = F.pole_groups(ents)
    assert len(pg) == 2
    sizes = sorted(g.n_poles for g in pg)
    assert sizes == [2, 3]
    big = max(pg, key=lambda g: g.n_poles)
    small = min(pg, key=lambda g: g.n_poles)
    assert big.powered
    assert big.touches_plant
    assert big.consumers == 2
    assert not small.powered
    assert small.consumers == 1
    s = F.power_summary(ents)
    assert s["groups"] == 2
    assert s["powered_groups"] == 1
    assert s["largest"] == 3
    assert s["consumers"] == 3
    assert s["powered_consumers"] == 2
    assert s["poles"] == 5


def test_pole_wire_reach_is_the_smaller_of_the_two():
    # small (7.5) next to a medium (9): 8 tiles apart do not connect, 7 do.
    assert len(F.pole_groups([pole(0, 0), pole(8, 0, "medium-electric-pole")])) == 2
    assert len(F.pole_groups([pole(0, 0), pole(7, 0, "medium-electric-pole")])) == 1
    # two medium poles 9 apart connect, 9.5 do not
    mm = "medium-electric-pole"
    assert len(F.pole_groups([pole(0, 0, mm), pole(9, 0, mm)])) == 1
    assert len(F.pole_groups([pole(0, 0, mm), pole(9.5, 0, mm)])) == 2
    # big pole reaches 30 but a small pole at 20 is limited by the small pole's 7.5
    assert len(F.pole_groups([pole(0, 0, "big-electric-pole"), pole(20, 0)])) == 2
    assert (
        len(F.pole_groups([pole(0, 0, "big-electric-pole"), pole(29, 0, "big-electric-pole")])) == 1
    )
    sub = "substation"
    assert len(F.pole_groups([pole(0, 0, sub), pole(17, 0, sub), pole(40, 0, sub)])) == 2


def test_pole_groups_chain_and_edges():
    assert F.pole_groups([]) == []
    assert F.pole_groups([ent("lab", 0, 0)]) == []
    chain = [pole(7 * i, 0) for i in range(6)]
    pg = F.pole_groups(chain)
    assert len(pg) == 1
    assert pg[0].n_poles == 6
    assert not pg[0].powered
    assert F.power_summary([])["groups"] == 0


def test_supply_area_uses_the_entity_body_and_rotation():
    # steam engine is 3x5: standing (dir 0) it spans y +-2.5, rotated (dir 4) x +-2.5.
    p = [pole(0, 0)]
    far_y = [*p, ent("steam-engine", 0, 4.9, 0)]  # |dy| 4.9 < 2.5 + 2.5
    assert F.pole_groups(far_y)[0].powered
    far_x_unrotated = [*p, ent("steam-engine", 4.9, 0, 0)]  # |dx| 4.9 > 2.5 + 1.5
    assert not F.pole_groups(far_x_unrotated)[0].powered
    far_x_rotated = [*p, ent("steam-engine", 4.9, 0, 4)]  # rotated: |dx| 4.9 < 2.5 + 2.5
    assert F.pole_groups(far_x_rotated)[0].powered
    # a boiler or pump alone marks the plant but does not power the group
    only_boiler = F.pole_groups([*p, ent("boiler", 0, 2)])[0]
    assert only_boiler.touches_plant
    assert not only_boiler.powered
    medium = F.pole_groups([pole(0, 0, "medium-electric-pole"), ent("lab", 4.9, 0)])[0]
    assert medium.consumers == 1  # 3.5 + 1.5 > 4.9
    assert F.pole_groups([pole(0, 0), ent("lab", 4.9, 0)])[0].consumers == 0  # 2.5 + 1.5 < 4.9


# -- az172-v1 --------------------------------------------------------------------------------------


def test_az172_passes_macro_features_through(macro_trace):
    ex = F.EXTRACTORS["az172-v1"]
    assert ex.dim == 172 + 2 == len(ex.names)
    assert F.az172_quality(macro_trace) == "full"
    x = ex.extract(macro_trace)
    assert x.shape == (len(macro_trace.snapshots), ex.dim)
    assert np.isfinite(x).all()
    m = macro_trace.macro
    valid, full = ex.names.index("az172:valid"), ex.names.index("az172:full")
    seen = set()
    for st in macro_trace.steps:
        j = st["macro"]["index"]
        if j in seen:
            continue
        seen.add(j)
        row = x[st["snap_before"]]
        assert np.array_equal(row[:172], m["features"][j])
        assert row[valid] == 1.0
        assert row[full] == 1.0
    assert len(seen) == len(m["action"])
    other = [k for k in range(len(x)) if x[k, valid] == 0.0]
    assert other
    assert all(not x[k, :172].any() for k in other)
    assert np.array_equal(ex(macro_trace, macro_trace.steps[0]["snap_before"]), x[0])


def test_az172_best_effort_from_a_compiler_trace(compiler_trace):
    from az import macro

    ex = F.EXTRACTORS["az172-v1"]
    assert F.az172_quality(compiler_trace) == "partial"
    x = ex.extract(compiler_trace)
    assert x.shape == (len(compiler_trace.snapshots), ex.dim)
    assert np.isfinite(x).all()
    valid, full = ex.names.index("az172:valid"), ex.names.index("az172:full")
    assert (x[:, valid] == 1.0).all()
    assert (x[:, full] == 0.0).all()
    k = 35
    snap = compiler_trace.snapshots[k]
    assert x[k, 0] == pytest.approx(snap["tick"] / 60.0 / macro.T_SCALE, rel=1e-5)
    iron = macro.IDX["iron-plate"]
    assert x[k, 9 + iron] == pytest.approx(
        math.log1p(snap["inventory"]["iron-plate"]) / 5.0, rel=1e-5
    )
    # steam-power researched in the raw snapshot -> bit 0 -> feature 25
    assert x[k, 25] == 1.0
    assert x[0, 25] == 0.0
    # the legality mask is all False in the derived vector
    assert not x[k, macro.N_STATE_FEATURES : 172].any()
    # the power plant is there from step n//4: feature 33
    assert x[k, 33] == 1.0
    assert x[0, 33] == 0.0


def test_az172_on_an_empty_trace():
    class T:
        snapshots = [{}]
        macro = None
        steps = []

    x = F.EXTRACTORS["az172-v1"].extract(T())
    assert x.shape == (1, 174)
    assert np.isfinite(x).all()


def test_az172_ignores_macro_indices_outside_the_stream(macro_trace):
    class T:
        snapshots = macro_trace.snapshots
        macro = {"features": macro_trace.macro["features"][:1]}
        steps = [{"snap_before": 3, "macro": {"index": 7}}, {"snap_before": 4, "macro": None}]

    x = F.EXTRACTORS["az172-v1"].extract(T())
    valid = F.EXTRACTORS["az172-v1"].names.index("az172:valid")
    assert x[3, valid] == 0.0
    assert x[4, valid] == 0.0
