"""Distill factorio's data-raw-dump.json into the compact game-data.json the generator uses.

Usage:
    factorio --dump-data   (writes <write-dir>/script-output/data-raw-dump.json)
    python tools/extract.py <data-raw-dump.json> factorio_bot/data/game-data.json
"""

import json
import math
import os
import sys

# Prototype sections whose entries are inventory items (have stack_size).
_SKIP_SECTIONS = {"recipe", "technology", "fluid"}


class ExtractError(ValueError):
    """The data-raw dump is not shaped like Factorio's (a missing key, a wrong type)."""


def _finite(value, what):
    """`value` itself when it is a finite number; ExtractError otherwise.

    JSON reads ``1e999`` (and Python's ``Infinity``/``NaN`` tokens) as
    non-finite floats, which ``math.ceil``/``int``/``round`` turn into an
    OverflowError or a ValueError deep inside a section; no game value is
    infinite, so the dump is rejected where the number is read.
    """
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ExtractError(f"{what} is {value!r}, not a number")
    if not math.isfinite(value):
        raise ExtractError(f"{what} is {value!r}, not a finite number")
    return value


def _tiles(proto, axis):
    """Footprint of a prototype along one axis, in tiles.

    The prototype's own ``tile_width``/``tile_height`` wins when present: the
    offshore pump's collision box is 1.2 x 1.35 (it reaches over the water),
    which rounds up to 2x2, but the game places it on a 1x1 grid - and a
    placement aimed at the center of a 2x2 would hover a tile corner.
    """
    key = ("tile_width", "tile_height")[axis]
    explicit = proto.get(key)
    if explicit:
        return int(_finite(explicit, key))
    box = proto["collision_box"]
    lo = _finite(box[0][axis], "collision_box corner")
    hi = _finite(box[1][axis], "collision_box corner")
    return math.ceil(_finite(hi - lo, "collision_box extent"))


def _norm_ingredients(raw):
    out = []
    for ing in raw or []:
        out.append({"name": ing["name"], "amount": ing["amount"], "type": ing.get("type", "item")})
    return out


def _norm_results(raw):
    out = []
    for res in raw or []:
        amount = res.get("amount")
        if amount is None:
            amount = (res.get("amount_min", 0) + res.get("amount_max", 0)) / 2
        amount *= res.get("probability", 1)
        out.append(
            {
                "name": res["name"],
                "amount": amount,
                "type": res.get("type", "item"),
                "ignored_by_productivity": res.get("ignored_by_productivity", 0),
            }
        )
    return out


_POWER_UNITS = {"w": 1, "kw": 1e3, "mw": 1e6, "gw": 1e9}


def _quantity(energy_str, units):
    """'1.8MW' / '4MJ' / '50' -> base units; '' or None -> 0.0.

    Raises ValueError for text that is not a finite number with one of `units`
    ("nan", "inf" and overflowing digit strings are not game values).
    """
    if not energy_str:
        return 0.0
    s = str(energy_str).strip().lower()
    mult = 1
    for unit, unit_mult in sorted(units.items(), key=lambda kv: -len(kv[0])):
        if s.endswith(unit):
            s, mult = s[: -len(unit)], unit_mult
            break
    value = float(s) * mult
    if not math.isfinite(value):
        raise ValueError(f"energy value {energy_str!r} is not a finite number")
    return value


def _watts(energy_str):
    return _quantity(energy_str, _POWER_UNITS)


_ENERGY_UNITS = {"j": 1, "kj": 1e3, "mj": 1e6, "gj": 1e9, "tj": 1e12}


def _joules(energy_str):
    """ "4MJ" / "0.2kJ" / "1.21GJ" -> joules."""
    return _quantity(energy_str, _ENERGY_UNITS)


def _minable(proto):
    """Normalized minable spec, or None when the entity cannot be mined."""
    minable = proto.get("minable")
    if not minable:
        return None
    results = minable.get("results") or []
    if minable.get("result"):
        results = [
            *results,
            {"name": minable["result"], "amount": minable.get("count", 1)},
        ]
    return {
        "mining_time": minable.get("mining_time", 0.5),
        "results": _norm_results(results),
    }


def _fluid_ports(proto):
    """[{flow, x, y, dir}] in tile offsets from entity center, direction 0/4/8/12."""
    ports = []
    boxes = proto.get("fluid_boxes") or []
    if isinstance(boxes, dict):  # some prototypes use a dict-like table
        boxes = list(boxes.values())
    single = proto.get("fluid_box")
    if single:
        boxes = [*boxes, single]
    for box in boxes:
        if not isinstance(box, dict):
            continue
        ptype = box.get("production_type", "input-output")
        for conn in box.get("pipe_connections", []):
            if conn.get("connection_type", "normal") != "normal":
                continue
            pos = conn.get("position")
            if pos is None:
                continue
            ports.append(
                {
                    "flow": ptype,
                    "x": pos[0],
                    "y": pos[1],
                    "dir": conn.get("direction", 0),
                }
            )
    return ports


def extract(raw):
    """Compact game data from a data-raw dump.

    Raises ExtractError (a ValueError) when the dump is not shaped like
    Factorio's, and ValueError for an unparseable energy string.
    """
    try:
        return _extract(raw)
    except (KeyError, TypeError, IndexError, AttributeError) as exc:
        raise ExtractError(f"unexpected data-raw dump structure: {exc!r}") from exc


def _extract(raw):
    out = {}

    # ---- items (anything with a stack_size, across all prototype sections) ----
    items = {}
    for section, protos in raw.items():
        if section in _SKIP_SECTIONS or not isinstance(protos, dict):
            continue
        for name, proto in protos.items():
            if not isinstance(proto, dict) or "stack_size" not in proto:
                continue
            entry = {"stack_size": proto["stack_size"]}
            if proto.get("place_result"):
                entry["place_result"] = proto["place_result"]
            fuel = proto.get("fuel_value")
            if fuel:
                entry["fuel_value"] = fuel
                entry["fuel_category"] = proto.get("fuel_category", "chemical")
            if proto.get("hidden"):
                entry["hidden"] = True
            items[name] = entry
    out["items"] = items

    out["fluids"] = sorted(raw.get("fluid", {}))

    # Items/fluids minable from map resources: external inputs by default.
    resources = set()
    for proto in raw.get("resource", {}).values():
        minable = proto.get("minable", {})
        results = minable.get("results") or []
        if minable.get("result"):
            results = [*results, {"name": minable["result"]}]
        for res in results:
            if res.get("name"):
                resources.add(res["name"])
    out["resources"] = sorted(resources)

    # Map-view colors (for minimap/map vision): resources + water tiles.
    def _rgb255(color):
        if color is None:
            return None
        vals = [color.get(k, 0) for k in ("r", "g", "b")] if isinstance(color, dict) else color[:3]
        if all(v <= 1.0 for v in vals):
            vals = [v * 255 for v in vals]
        return [round(_finite(v, "map_color channel")) for v in vals]

    map_colors = {}
    for name, proto in raw.get("resource", {}).items():
        rgb = _rgb255(proto.get("map_color"))
        if rgb:
            map_colors[name] = rgb
    for name in ("water", "deepwater"):
        proto = raw.get("tile", {}).get(name)
        if proto and proto.get("map_color"):
            map_colors[name] = _rgb255(proto["map_color"])
    out["map_colors"] = map_colors

    # ---- recipes ----
    recipes = {}
    for name, proto in raw.get("recipe", {}).items():
        if proto.get("parameter"):
            continue
        recipes[name] = {
            "category": proto.get("category", "crafting"),
            "energy": proto.get("energy_required", 0.5),
            "ingredients": _norm_ingredients(proto.get("ingredients")),
            "results": _norm_results(proto.get("results")),
            "enabled": proto.get("enabled", True),
            "allow_productivity": proto.get("allow_productivity", False),
            "hidden": bool(proto.get("hidden")),
        }
    out["recipes"] = recipes

    # ---- crafting machines ----
    machines = {}
    for section in ("assembling-machine", "furnace"):
        for name, proto in raw.get(section, {}).items():
            source = proto.get("energy_source", {})
            machines[name] = {
                "kind": section,
                "speed": proto.get("crafting_speed", 1),
                "categories": proto.get("crafting_categories", []),
                "module_slots": proto.get("module_slots", 0) or 0,
                "allowed_effects": proto.get("allowed_effects", []),
                "energy": source.get("type", "electric"),
                "energy_usage": _watts(proto.get("energy_usage")),
                "fuel_categories": source.get(
                    "fuel_categories", ["chemical"] if source.get("type") == "burner" else []
                ),
                "width": _tiles(proto, 0),
                "height": _tiles(proto, 1),
                "fluid_ports": _fluid_ports(proto),
                "fixed_recipe": proto.get("fixed_recipe"),
            }
    out["machines"] = machines

    # ---- logistics kit ----
    belts = {}
    for name, proto in raw.get("transport-belt", {}).items():
        belts[name] = {"items_per_sec": proto["speed"] * 480}
    out["belts"] = belts

    undergrounds = {}
    for name, proto in raw.get("underground-belt", {}).items():
        undergrounds[name] = {
            "items_per_sec": proto["speed"] * 480,
            "max_distance": proto["max_distance"],
        }
    out["undergrounds"] = undergrounds

    splitters = {}
    for name, proto in raw.get("splitter", {}).items():
        splitters[name] = {"items_per_sec": proto["speed"] * 480}
    out["splitters"] = splitters

    inserters = {}
    for name, proto in raw.get("inserter", {}).items():
        pickup = proto.get("pickup_position", [0, -1])
        inserters[name] = {
            "reach": round(_finite(abs(pickup[1]) or abs(pickup[0]), "inserter pickup_position")),
            "rotation_speed": proto.get("rotation_speed", 0.014),
            "extension_speed": proto.get("extension_speed", 0.035),
            "burner": proto.get("energy_source", {}).get("type") == "burner",
            "stack": bool(proto.get("max_belt_stack_size", 0) and proto["max_belt_stack_size"] > 1),
            "bulk": bool(proto.get("bulk")),
        }
    out["inserters"] = inserters

    poles = {}
    for name, proto in raw.get("electric-pole", {}).items():
        poles[name] = {
            "supply_area": proto["supply_area_distance"],
            "wire_reach": proto["maximum_wire_distance"],
            "width": _tiles(proto, 0),
            "height": _tiles(proto, 1),
        }
    out["poles"] = poles

    chests = {}
    for name, proto in raw.get("container", {}).items():
        if not proto.get("hidden"):
            chests[name] = {"size": proto.get("inventory_size", 0), "logistic_mode": None}
    for name, proto in raw.get("logistic-container", {}).items():
        chests[name] = {
            "size": proto.get("inventory_size", 0),
            "logistic_mode": proto.get("logistic_mode"),
        }
    out["chests"] = chests

    pipes = {"pipe": {}, "pipe_to_ground": {}}
    for name in raw.get("pipe", {}):
        pipes["pipe"][name] = {}
    for name, proto in raw.get("pipe-to-ground", {}).items():
        dist = 10
        for conn in proto.get("fluid_box", {}).get("pipe_connections", []):
            if conn.get("connection_type") == "underground":
                dist = conn.get("max_underground_distance", 10)
        pipes["pipe_to_ground"][name] = {"max_distance": dist}
    out["pipes"] = pipes

    modules = {}
    for name, proto in raw.get("module", {}).items():
        modules[name] = {
            "category": proto["category"],
            "tier": proto.get("tier", 1),
            "effect": proto.get("effect", {}),
        }
    out["modules"] = modules

    # ---- labs ----
    labs = {}
    for name, proto in raw.get("lab", {}).items():
        labs[name] = {
            "speed": proto.get("researching_speed", 1),
            "inputs": proto.get("inputs", []),
            "energy_usage": _watts(proto.get("energy_usage")),
            "width": _tiles(proto, 0),
            "height": _tiles(proto, 1),
        }
    out["labs"] = labs

    # ---- the character: what it can hand-craft, mine and reach ----
    char = raw.get("character", {}).get("character", {})
    out["character"] = {
        "crafting_categories": char.get("crafting_categories", ["crafting"]),
        "mining_categories": char.get("mining_categories", ["basic-solid"]),
        "mining_speed": char.get("mining_speed", 0.5),
        "inventory_size": char.get("inventory_size", 80),
        "build_distance": char.get("build_distance", 10),
        "reach_distance": char.get("reach_distance", 10),
        "resource_reach_distance": char.get("resource_reach_distance", 2.75),
        "running_speed": char.get("running_speed", 0.15),
    }

    # ---- fuels: joules per item, by fuel category ----
    fuels = {}
    for name, item in items.items():
        if item.get("fuel_value"):
            fuels[name] = {
                "value": _joules(item["fuel_value"]),
                "category": item.get("fuel_category", "chemical"),
            }
    out["fuels"] = fuels

    # ---- fluid thermodynamics (boiler/generator math) ----
    out["fluid_props"] = {
        name: {
            "heat_capacity": _joules(proto.get("heat_capacity", 0)),
            "default_temperature": proto.get("default_temperature", 15),
            "max_temperature": proto.get("max_temperature", proto.get("default_temperature", 15)),
            "fuel_value": _joules(proto.get("fuel_value", 0)),
        }
        for name, proto in raw.get("fluid", {}).items()
    }

    # ---- which raw resources each planet actually has ----
    # A plan for Nauvis must not "import" sulfuric acid just because some
    # other planet has a geyser that yields it.
    planets = {}
    for name, proto in raw.get("planet", {}).items():
        controls = (proto.get("map_gen_settings") or {}).get("autoplace_controls") or {}
        yielded = set()
        for control in controls:
            res = raw.get("resource", {}).get(control)
            if not res:
                continue
            spec = _minable(res)
            for result in spec["results"] if spec else []:
                yielded.add(result["name"])
        planets[name] = {"resources": sorted(yielded)}
    out["planets"] = planets

    # ---- what the map hands out when mined (resources, trees, rocks) ----
    minables = {}
    for section in ("resource", "tree", "simple-entity", "plant", "fish"):
        for name, proto in raw.get(section, {}).items():
            spec = _minable(proto)
            if not spec:
                continue
            spec["section"] = section
            if section == "resource":
                spec["category"] = proto.get("category", "basic-solid")
                spec["infinite"] = proto.get("infinite", False)
            minables[name] = spec
    out["minables"] = minables

    # ---- every entity an item can place: footprint, placing item, minable ----
    place_result_items = {
        entry["place_result"]: name for name, entry in items.items() if "place_result" in entry
    }
    entities = {}
    for section, protos in raw.items():
        if not isinstance(protos, dict):
            continue
        for name, proto in protos.items():
            if not isinstance(proto, dict) or "collision_box" not in proto:
                continue
            if name not in place_result_items:
                continue
            entry = {
                "section": section,
                "item": place_result_items[name],
                "width": _tiles(proto, 0),
                "height": _tiles(proto, 1),
            }
            spec = _minable(proto)
            if spec:
                entry["mining_time"] = spec["mining_time"]
            if proto.get("inventory_size"):
                entry["inventory_size"] = proto["inventory_size"]
            energy = proto.get("energy_source", {})
            if energy.get("type"):
                entry["energy"] = energy["type"]
                if energy.get("fuel_categories"):
                    entry["fuel_categories"] = energy["fuel_categories"]
            if proto.get("energy_usage"):
                entry["energy_usage"] = _watts(proto["energy_usage"])
            entities[name] = entry
    out["entities"] = entities

    # ---- mining drills ----
    drills = {}
    for name, proto in raw.get("mining-drill", {}).items():
        source = proto.get("energy_source", {})
        drills[name] = {
            "mining_speed": proto.get("mining_speed", 0.5),
            "resource_categories": proto.get("resource_categories", []),
            "energy": source.get("type", "electric"),
            "energy_usage": _watts(proto.get("energy_usage")),
            "fuel_categories": source.get("fuel_categories", []),
            "module_slots": proto.get("module_slots", 0) or 0,
            "width": _tiles(proto, 0),
            "height": _tiles(proto, 1),
            "output_offset": proto.get("vector_to_place_result", [0, 0]),
        }
    out["drills"] = drills

    # ---- steam power chain ----
    boilers = {}
    for name, proto in raw.get("boiler", {}).items():
        source = proto.get("energy_source", {})
        boilers[name] = {
            "energy_consumption": _watts(proto.get("energy_consumption")),
            "target_temperature": proto.get("target_temperature", 165),
            "energy": source.get("type", "burner"),
            "fuel_categories": source.get("fuel_categories", []),
            "input_fluid": (proto.get("fluid_box") or {}).get("filter"),
            "output_fluid": (proto.get("output_fluid_box") or {}).get("filter"),
            "width": _tiles(proto, 0),
            "height": _tiles(proto, 1),
        }
    out["boilers"] = boilers

    generators = {}
    for name, proto in raw.get("generator", {}).items():
        box = proto.get("fluid_box") or {}
        generators[name] = {
            "fluid": box.get("filter"),
            "fluid_usage_per_tick": proto.get("fluid_usage_per_tick", 0),
            "effectivity": proto.get("effectivity", 1),
            "maximum_temperature": proto.get("maximum_temperature", 165),
            "minimum_temperature": box.get("minimum_temperature", 0),
            "width": _tiles(proto, 0),
            "height": _tiles(proto, 1),
        }
    out["generators"] = generators

    out["offshore_pumps"] = {
        name: {
            "pumping_speed": proto.get("pumping_speed", 0),
            "fluid": (proto.get("fluid_box") or {}).get("filter", "water"),
            "width": _tiles(proto, 0),
            "height": _tiles(proto, 1),
        }
        for name, proto in raw.get("offshore-pump", {}).items()
    }

    out["solar_panels"] = {
        name: {
            "production": _watts(proto.get("production")),
            "width": _tiles(proto, 0),
            "height": _tiles(proto, 1),
        }
        for name, proto in raw.get("solar-panel", {}).items()
    }

    # ---- rocket silos (the finish line) ----
    out["silos"] = {
        name: {
            "rocket_parts_required": proto.get("rocket_parts_required", 50),
            "fixed_recipe": proto.get("fixed_recipe"),
            "categories": proto.get("crafting_categories", []),
            "speed": proto.get("crafting_speed", 1),
            "energy_usage": _watts(proto.get("energy_usage")),
            "active_energy_usage": _watts(proto.get("active_energy_usage")),
            "module_slots": proto.get("module_slots", 0) or 0,
            "width": _tiles(proto, 0),
            "height": _tiles(proto, 1),
        }
        for name, proto in raw.get("rocket-silo", {}).items()
    }

    # ---- technologies ----
    techs = {}
    for name, proto in raw.get("technology", {}).items():
        unlocks = []
        hand_bonus = 0
        bulk_hand_bonus = 0
        for eff in proto.get("effects", []) or []:
            if eff.get("type") == "unlock-recipe":
                unlocks.append(eff["recipe"])
            elif eff.get("type") == "inserter-stack-size-bonus":
                hand_bonus += eff.get("modifier", 0)
            elif eff.get("type") == "bulk-inserter-capacity-bonus":
                bulk_hand_bonus += eff.get("modifier", 0)
        unit = proto.get("unit", {})
        packs = [ing[0] for ing in unit.get("ingredients", [])]
        # 2.0 gates the early game behind trigger techs: "craft 50 iron plates"
        # unlocks steam power, "craft a lab" unlocks the first science pack.
        # A run has to perform the trigger, so keep it.
        trigger = proto.get("research_trigger")
        techs[name] = {
            "prerequisites": proto.get("prerequisites", []) or [],
            "unlocks": unlocks,
            "packs": packs,
            "essential": bool(proto.get("essential")),
            "hand_bonus": hand_bonus,
            "bulk_hand_bonus": bulk_hand_bonus,
            # Research cost: None count for infinite techs (count_formula).
            "unit_count": unit.get("count"),
            "unit_time": unit.get("time", 0),
            "unit_ingredients": [[ing[0], ing[1]] for ing in unit.get("ingredients", [])],
            "trigger": (
                {
                    "type": trigger["type"],
                    "item": trigger.get("item"),
                    "entity": trigger.get("entity"),
                    "count": trigger.get("count", 1),
                }
                if trigger
                else None
            ),
        }
    out["techs"] = techs

    # ---- shortcuts ----
    # Some GUI paths are gated by a technology the recipe graph does not show:
    # every blueprint shortcut, "Import string" included, needs
    # construction-robotics. Keep the gate so it is data, not a note.
    out["shortcuts"] = {
        name: {"action": proto.get("action"), "technology": proto.get("technology_to_unlock")}
        for name, proto in raw.get("shortcut", {}).items()
    }

    return out


#: Where ``factorio --dump-data`` writes its dump by default (read-only use).
DUMP_DIR = os.path.join(os.path.expanduser("~"), ".factorio", "script-output")


def _workspace_path(arg, *extra_roots):
    """`arg` resolved and kept to the checkout, the cwd or `extra_roots`."""
    root = os.path.dirname(os.path.dirname(os.path.realpath(__file__)))
    if root not in sys.path:  # run as a script, without the package installed
        sys.path.insert(0, root)
    from factorio_bot.safepath import confine

    return confine(arg, *extra_roots)


def main():
    src, dst = _workspace_path(sys.argv[1], DUMP_DIR), _workspace_path(sys.argv[2])
    with open(src) as f:
        raw = json.load(f)
    compact = extract(raw)
    with open(dst, "w") as f:
        json.dump(compact, f, separators=(",", ":"), sort_keys=True)
    sizes = {k: len(v) for k, v in compact.items() if isinstance(v, dict | list)}
    print(f"wrote {dst}: " + ", ".join(f"{k}={n}" for k, n in sorted(sizes.items())))


if __name__ == "__main__":
    main()
