"""Versioned feature extractors: a raw trace snapshot -> a float vector (docs/AZ-TRACES.md).

Traces store the world RAW (az/traces/format.py); nothing here is stored back. An extractor is
a pure, deterministic function of the snapshot (and for ``az172-v1`` of the macro stream), so a
new extractor can be tried on every old trace without playing the game again. Changing what an
extractor computes means a new name (``raw-counts-v2``), never an edit of ``-v1``.

    raw-counts-v1   the WIDE view: clock, position, inventory, built-entity counts per name,
                    fuel and machine contents, power-grid connectivity derived from the pole
                    positions (:func:`pole_groups`), research, natural and resource counts.
                    Counts are ``log1p`` where they can be large (inventory, contents, natural
                    and resource counts) and plain where they are small (entities, groups).
    az172-v1        the az/real observation (172 floats, az/macro.py ``features``) plus two
                    flags. A macro trace carries the real vector of every macro action
                    (``full``); a compiler trace gets a best-effort vector derived from the raw
                    snapshot (``partial``: clock, inventory, research bits, queue, power, labs
                    are real; pairs, smelters and the progress counters stay at the prior's
                    value).

Never imports torch. az.macro and az.world are imported lazily (they read the game data).
"""

from __future__ import annotations

import math
from collections.abc import Callable
from dataclasses import dataclass

import numpy as np

# --------------------------------------------------------------------------------------------
# vocabularies (fixed: a column's meaning never changes within a version)

#: Every inventory item the wide view names: az/macro.py ``ITEMS`` first (a test pins that), then
#: the common intermediates and tools. Anything else is summed into ``inv:other``.
ITEM_VOCAB = (
    "iron-ore",
    "copper-ore",
    "coal",
    "stone",
    "wood",
    "iron-plate",
    "copper-plate",
    "stone-furnace",
    "burner-mining-drill",
    "offshore-pump",
    "boiler",
    "steam-engine",
    "small-electric-pole",
    "lab",
    "automation-science-pack",
    "pipe",
    "iron-gear-wheel",
    "copper-cable",
    "electronic-circuit",
    "transport-belt",
    "inserter",
    "burner-inserter",
    "long-handed-inserter",
    "assembling-machine-1",
    "electric-mining-drill",
    "wooden-chest",
    "iron-chest",
    "iron-stick",
    "steel-plate",
    "medium-electric-pole",
    "underground-belt",
    "splitter",
    "firearm-magazine",
    "pistol",
    "submachine-gun",
    "gun-turret",
    "radar",
    "logistic-science-pack",
    "pipe-to-ground",
    "repair-pack",
    "raw-fish",
    "landfill",
    "rail",
)

#: Built-entity names the wide view counts one column each; the rest go to ``ent:other``.
ENTITY_VOCAB = (
    "stone-furnace",
    "steel-furnace",
    "burner-mining-drill",
    "electric-mining-drill",
    "offshore-pump",
    "boiler",
    "steam-engine",
    "small-electric-pole",
    "medium-electric-pole",
    "big-electric-pole",
    "substation",
    "lab",
    "assembling-machine-1",
    "assembling-machine-2",
    "inserter",
    "burner-inserter",
    "long-handed-inserter",
    "fast-inserter",
    "transport-belt",
    "underground-belt",
    "splitter",
    "wooden-chest",
    "iron-chest",
    "pipe",
    "pipe-to-ground",
    "storage-tank",
    "radar",
    "gun-turret",
)
NATURAL_VOCAB = ("tree", "rock", "fish", "cliff")
RESOURCE_VOCAB = ("iron-ore", "copper-ore", "coal", "stone", "crude-oil", "uranium-ore")
PLATE_ITEMS = ("iron-plate", "copper-plate", "steel-plate")
ORE_ITEMS = ("iron-ore", "copper-ore", "stone", "coal")
FAR = 200.0  # tiles: the "no such resource in range" distance

# --------------------------------------------------------------------------------------------
# the power grid, derived offline from the entity positions

#: name -> (wire reach in tiles, supply-area half extent in tiles). The wire connects two poles
#: whose distance is at most the SMALLER of their reaches; the supply area is a square around the
#: pole and powers every entity whose body overlaps it. Small 7.5/2.5 and medium 9/3.5 are the
#: owner's numbers; big 30/2 and substation 18/4.5 are the game's.
POLES = {
    "small-electric-pole": (7.5, 2.5),
    "medium-electric-pole": (9.0, 3.5),
    "big-electric-pole": (30.0, 2.0),
    "substation": (18.0, 4.5),
}
GENERATORS = ("steam-engine",)
PLANT = ("steam-engine", "boiler", "offshore-pump")
CONSUMERS = (
    "lab",
    "assembling-machine-1",
    "assembling-machine-2",
    "assembling-machine-3",
    "inserter",
    "long-handed-inserter",
    "fast-inserter",
    "filter-inserter",
    "electric-mining-drill",
)
#: Body (width, height) in tiles of the entities the grid logic looks at, facing north/south.
SIZES = {
    "steam-engine": (3.0, 5.0),
    "boiler": (3.0, 2.0),
    "offshore-pump": (1.0, 2.0),
    "lab": (3.0, 3.0),
    "assembling-machine-1": (3.0, 3.0),
    "assembling-machine-2": (3.0, 3.0),
    "assembling-machine-3": (3.0, 3.0),
    "electric-mining-drill": (3.0, 3.0),
}


@dataclass(frozen=True)
class PoleGroup:
    """One connected set of poles. `poles` are indices into the entity list given."""

    poles: tuple[int, ...]
    powered: bool  # a steam engine's body overlaps the supply area of one of its poles
    touches_plant: bool  # an engine, boiler or pump does
    consumers: int  # consumers (see CONSUMERS) inside its supply areas
    consumer_ids: frozenset[int] = frozenset()

    @property
    def n_poles(self) -> int:
        return len(self.poles)


def _body(e: dict) -> tuple[float, float]:
    """Half extents (x, y) of an entity's body; east/west (dir 4, 12) swap width and height."""
    w, h = SIZES.get(e.get("name", ""), (1.0, 1.0))
    if (e.get("dir") or 0) % 8 == 4:
        w, h = h, w
    return w / 2.0, h / 2.0


def _connected_components(link: np.ndarray) -> tuple[np.ndarray, int]:
    n = link.shape[0]
    comp = -np.ones(n, dtype=np.int64)
    n_comp = 0
    for s in range(n):
        if comp[s] >= 0:
            continue
        comp[s] = n_comp
        stack = [s]
        while stack:
            a = stack.pop()
            for b in np.flatnonzero(link[a] & (comp < 0)):
                comp[b] = n_comp
                stack.append(int(b))
        n_comp += 1
    return comp, n_comp


def _mark_group_entity(
    name: str | None,
    entity_idx: int,
    group_idx: int,
    powered: list[bool],
    plant: list[bool],
    cons: list[set[int]],
) -> None:
    if name in GENERATORS:
        powered[group_idx] = True
    if name in PLANT:
        plant[group_idx] = True
    if name in CONSUMERS:
        cons[group_idx].add(entity_idx)


def _assign_entities_to_groups(
    entities: list[dict],
    px: np.ndarray,
    py: np.ndarray,
    half: np.ndarray,
    comp: np.ndarray,
    n_comp: int,
) -> tuple[list[bool], list[bool], list[set[int]]]:
    powered = [False] * n_comp
    plant = [False] * n_comp
    cons: list[set[int]] = [set() for _ in range(n_comp)]
    for j, e in enumerate(entities):
        name = e.get("name")
        if name not in PLANT and name not in CONSUMERS:
            continue
        hw, hh = _body(e)
        covered = (np.abs(px - float(e["x"])) < half + hw) & (
            np.abs(py - float(e["y"])) < half + hh
        )
        for c in {int(comp[p]) for p in np.flatnonzero(covered)}:
            _mark_group_entity(name, j, c, powered, plant, cons)
    return powered, plant, cons


def pole_groups(entities: list[dict]) -> list[PoleGroup]:
    """Electric pole groups of a snapshot's entity list.

    Two poles are wired iff their distance is at most the smaller of their wire reaches; groups
    are the connected components. A group is *powered* when a steam engine's body overlaps the
    supply area of one of its poles (an engine is the only generator in the early game); it
    *touches the plant* when an engine, boiler or offshore pump does. Consumers are the labs,
    assemblers, inserters and electric drills overlapping any supply area of the group (a
    consumer under two groups counts for both). Pure and deterministic; O(poles x entities)."""
    idx = [i for i, e in enumerate(entities) if e.get("name") in POLES]
    if not idx:
        return []
    px = np.array([float(entities[i]["x"]) for i in idx])
    py = np.array([float(entities[i]["y"]) for i in idx])
    reach = np.array([POLES[entities[i]["name"]][0] for i in idx])
    half = np.array([POLES[entities[i]["name"]][1] for i in idx])
    dist = np.hypot(px[:, None] - px[None, :], py[:, None] - py[None, :])
    link = dist <= np.minimum(reach[:, None], reach[None, :]) + 1e-9
    comp, n_comp = _connected_components(link)
    powered, plant, cons = _assign_entities_to_groups(entities, px, py, half, comp, n_comp)
    return [
        PoleGroup(
            tuple(idx[p] for p in np.flatnonzero(comp == c)),
            powered[c],
            plant[c],
            len(cons[c]),
            frozenset(cons[c]),
        )
        for c in range(n_comp)
    ]


def power_summary(entities: list[dict]) -> dict[str, float]:
    """The grid in numbers: pole count, groups, largest group, powered groups, groups touching
    the plant, consumers under any pole, consumers under a powered group, consumers in all."""
    groups = pole_groups(entities)
    under_power: set[int] = set()
    under_any: set[int] = set()
    for g in groups:
        under_any |= g.consumer_ids
        if g.powered:
            under_power |= g.consumer_ids
    return {
        "poles": float(sum(g.n_poles for g in groups)),
        "groups": float(len(groups)),
        "largest": float(max((g.n_poles for g in groups), default=0)),
        "powered_groups": float(sum(g.powered for g in groups)),
        "plant_groups": float(sum(g.touches_plant for g in groups)),
        "consumers": float(len(under_any)),
        "powered_consumers": float(len(under_power)),
        "consumers_all": float(sum(1 for e in entities if e.get("name") in CONSUMERS)),
    }


# --------------------------------------------------------------------------------------------
# the extractor object


@dataclass(frozen=True)
class Extractor:
    """A versioned extractor. ``fn(trace, k)`` is the vector of snapshot `k`; ``bulk`` (optional)
    computes every row at once when that is cheaper. Rows are float32, finite, deterministic."""

    name: str
    version: int
    dim: int
    names: tuple[str, ...]
    fn: Callable
    bulk: Callable | None = None
    description: str = ""

    def __call__(self, trace, k: int) -> np.ndarray:
        return np.asarray(self.fn(trace, k), dtype=np.float32)

    def extract(self, trace) -> np.ndarray:
        """[n_snapshots, dim] float32 for the whole trace."""
        if self.bulk is not None:
            return self.bulk(trace)
        n = len(trace.snapshots)
        out = np.zeros((n, self.dim), dtype=np.float32)
        for k in range(n):
            out[k] = self.fn(trace, k)
        return out


def _lg(x: float) -> float:
    return math.log1p(max(0.0, float(x)))


def _num(x, default: float = 0.0) -> float:
    try:
        v = float(x)
    except (TypeError, ValueError):
        return default
    return v if math.isfinite(v) else default


def _sum_items(d) -> float:
    return float(sum(_num(v) for v in d.values())) if isinstance(d, dict) else 0.0


# -- raw-counts-v1 ---------------------------------------------------------------------------------


def _raw_names() -> tuple[str, ...]:
    names = ["game_seconds", "pos_x", "pos_y", "cursor:held", "cursor:count"]
    names += [f"inv:{i}" for i in ITEM_VOCAB] + ["inv:other", "inv:distinct"]
    names += [f"ent:{e}" for e in ENTITY_VOCAB] + ["ent:other", "ent:total"]
    names += [
        "fuel:entities_with_fuel",
        "fuel:entities_without_fuel",
        "fuel:coal_in_fuel_slots",
        "machines:plates_inside",
        "machines:ore_inside",
        "machines:with_recipe",
    ]
    names += [
        "power:poles",
        "power:groups",
        "power:largest_group",
        "power:powered_groups",
        "power:any_powered",
        "power:plant_groups",
        "power:consumers_in_reach",
        "power:consumers_powered",
        "power:consumers_all",
    ]
    names += [
        "research:n_researched",
        "research:active",
        "research:queue_len",
        "research:progress",
        "research:age_s",
    ]
    names += [f"natural:{n}" for n in NATURAL_VOCAB] + ["natural:other"]
    names += [f"resource:{r}" for r in RESOURCE_VOCAB] + ["resource:tiles_listed"]
    names += [f"nearest:{r}" for r in RESOURCE_VOCAB[:4]]
    return tuple(names)


RAW_NAMES = _raw_names()
_RAW_COL = {n: i for i, n in enumerate(RAW_NAMES)}
_ITEM_SET = frozenset(ITEM_VOCAB)
_ENT_SET = frozenset(ENTITY_VOCAB)
_NAT_SET = frozenset(NATURAL_VOCAB)


def _fill_inventory(v: np.ndarray, col: dict[str, int], inv: dict) -> None:
    other = 0.0
    for name, n in inv.items():
        if name in _ITEM_SET:
            v[col[f"inv:{name}"]] = _lg(n)
        else:
            other += _num(n)
    v[col["inv:other"]] = _lg(other)
    v[col["inv:distinct"]] = sum(1 for n in inv.values() if _num(n) > 0)


def _fill_entities(v: np.ndarray, col: dict[str, int], ents: list[dict]) -> None:
    with_fuel = without = n_other = 0
    coal = plates = ore = recipes = 0.0
    for e in ents:
        name = e.get("name")
        if name in _ENT_SET:
            v[col[f"ent:{name}"]] += 1.0
        else:
            n_other += 1
        fuel = e.get("fuel")
        if isinstance(fuel, dict):
            has_fuel = _sum_items(fuel) > 0
            with_fuel += int(has_fuel)
            without += int(not has_fuel)
            coal += _num(fuel.get("coal"))
        contents = e.get("contents")
        if isinstance(contents, dict):
            plates += sum(_num(contents.get(p)) for p in PLATE_ITEMS)
            ore += sum(_num(contents.get(o)) for o in ORE_ITEMS)
        if e.get("recipe"):
            recipes += 1
    v[col["ent:other"]] = n_other
    v[col["ent:total"]] = len(ents)
    v[col["fuel:entities_with_fuel"]] = with_fuel
    v[col["fuel:entities_without_fuel"]] = without
    v[col["fuel:coal_in_fuel_slots"]] = _lg(coal)
    v[col["machines:plates_inside"]] = _lg(plates)
    v[col["machines:ore_inside"]] = _lg(ore)
    v[col["machines:with_recipe"]] = recipes


def _fill_power(v: np.ndarray, col: dict[str, int], ents: list[dict]) -> None:
    ps = power_summary(ents)
    v[col["power:poles"]] = ps["poles"]
    v[col["power:groups"]] = ps["groups"]
    v[col["power:largest_group"]] = ps["largest"]
    v[col["power:powered_groups"]] = ps["powered_groups"]
    v[col["power:any_powered"]] = 1.0 if ps["powered_groups"] > 0 else 0.0
    v[col["power:plant_groups"]] = ps["plant_groups"]
    v[col["power:consumers_in_reach"]] = ps["consumers"]
    v[col["power:consumers_powered"]] = ps["powered_consumers"]
    v[col["power:consumers_all"]] = ps["consumers_all"]


def _fill_research(v: np.ndarray, col: dict[str, int], res: dict) -> None:
    v[col["research:n_researched"]] = len(res.get("researched") or [])
    v[col["research:active"]] = 1.0 if res.get("current") else 0.0
    v[col["research:queue_len"]] = len(res.get("queue") or [])
    v[col["research:progress"]] = _num(res.get("progress"))
    v[col["research:age_s"]] = _num(res.get("age_s"))


def _fill_environment(v: np.ndarray, col: dict[str, int], snap: dict, px: float, py: float) -> None:
    nat_other = 0.0
    for name, n in (snap.get("natural") or {}).items():
        if name in _NAT_SET:
            v[col[f"natural:{name}"]] = _lg(n)
        else:
            nat_other += _num(n)
    v[col["natural:other"]] = _lg(nat_other)
    for name, n in (snap.get("resources") or {}).items():
        if name in RESOURCE_VOCAB:
            v[col[f"resource:{name}"]] = _lg(n)
    tiles = snap.get("resource_tiles") or []
    v[col["resource:tiles_listed"]] = len(tiles)
    near = dict.fromkeys(RESOURCE_VOCAB[:4], FAR)
    for t in tiles:
        if t[0] in near:
            near[t[0]] = min(near[t[0]], math.hypot(_num(t[1]) - px, _num(t[2]) - py))
    for r, d in near.items():
        v[col[f"nearest:{r}"]] = d


def raw_counts_row(snap: dict, out: np.ndarray | None = None) -> np.ndarray:
    """The raw-counts-v1 vector of one raw snapshot dict (missing/null fields count as zero)."""
    v = np.zeros(len(RAW_NAMES), dtype=np.float32) if out is None else out
    col = _RAW_COL
    v[col["game_seconds"]] = _num(snap.get("tick")) / 60.0
    pos = snap.get("pos") or (0.0, 0.0)
    px, py = _num(pos[0]), _num(pos[1])
    v[col["pos_x"]], v[col["pos_y"]] = px, py
    cur = snap.get("cursor")
    if cur:
        v[col["cursor:held"]] = 1.0
        v[col["cursor:count"]] = _lg(cur[1]) if len(cur) > 1 else 0.0
    _fill_inventory(v, col, snap.get("inventory") or {})
    ents = snap.get("entities") or []
    _fill_entities(v, col, ents)
    _fill_power(v, col, ents)
    _fill_research(v, col, snap.get("research") or {})
    _fill_environment(v, col, snap, px, py)
    return v


def _raw_fn(trace, k: int) -> np.ndarray:
    return raw_counts_row(trace.snapshots[k])


# -- az172-v1 --------------------------------------------------------------------------------------


def _az172_names() -> tuple[str, ...]:
    return (
        *(f"az172:s{i}" for i in range(64)),
        *(f"az172:mask{j}" for j in range(108)),
        "az172:valid",
        "az172:full",
    )


AZ172_NAMES = _az172_names()
AZ172_DIM = len(AZ172_NAMES)


def az172_quality(trace) -> str:
    """``full`` when the trace has the real macro stream, else ``partial`` (derived)."""
    return "full" if getattr(trace, "macro", None) is not None else "partial"


def _macro_rows(trace) -> dict[int, int]:
    """snapshot index -> macro action index, for the snapshot before the first step of each."""
    macro = getattr(trace, "macro", None)
    if macro is None:
        return {}
    n = len(macro["features"])
    out: dict[int, int] = {}
    seen: set[int] = set()
    for st in trace.steps:
        m = st.get("macro")
        k = st.get("snap_before")
        if not m or k is None:
            continue
        j = int(m["index"])
        if j in seen or not 0 <= j < n:
            continue
        seen.add(j)
        out[int(k)] = j
    return out


def _derived_172(snap: dict) -> np.ndarray:
    """A best-effort az/macro vector from a raw snapshot (see the module docstring)."""
    from az import macro
    from az.real.obs import research_bits
    from az.world import START

    s = macro.initial_state(START)
    s.t = _num(snap.get("tick")) / 60.0
    inv = snap.get("inventory") or {}
    for item, i in macro.IDX.items():
        s.inv[i] = _num(inv.get(item))
    res = snap.get("research") or {}
    done = frozenset(res.get("researched") or [])
    s.researched = research_bits(done)
    s.queue = tuple(t for t in [res.get("current"), *(res.get("queue") or [])] if t in macro.TECHS)
    names = [e.get("name") for e in snap.get("entities") or []]
    s.labs = min(2, names.count("lab"))
    s.power = all(n in names for n in PLANT)
    s.lab_crafted = s.labs > 0 or _num(inv.get("lab")) > 0
    return macro.features(s, np.zeros(macro.N_ACTIONS, dtype=bool))


def _az172_bulk(trace) -> np.ndarray:
    n = len(trace.snapshots)
    out = np.zeros((n, AZ172_DIM), dtype=np.float32)
    if getattr(trace, "macro", None) is not None:
        feats = trace.macro["features"]
        for k, j in _macro_rows(trace).items():
            if 0 <= k < n:
                out[k, :172] = feats[j]
                out[k, 172:] = 1.0
        return out
    for k, snap in enumerate(trace.snapshots):
        out[k, :172] = _derived_172(snap)
        out[k, 172] = 1.0
    return out


def _az172_fn(trace, k: int) -> np.ndarray:
    return _az172_bulk(trace)[k]


EXTRACTORS: dict[str, Extractor] = {
    "raw-counts-v1": Extractor(
        "raw-counts-v1",
        1,
        len(RAW_NAMES),
        RAW_NAMES,
        _raw_fn,
        description="wide raw view: clock, inventory, entity counts, fuel, power grid, research",
    ),
    "az172-v1": Extractor(
        "az172-v1",
        1,
        AZ172_DIM,
        AZ172_NAMES,
        _az172_fn,
        bulk=_az172_bulk,
        description="az/real 172-float observation + valid/full flags (macro stream or derived)",
    ),
}


def extractor_info() -> list[dict]:
    """name, version, dim, description of every registered extractor (for reports)."""
    return [
        {"name": e.name, "version": e.version, "dim": e.dim, "description": e.description}
        for e in EXTRACTORS.values()
    ]
