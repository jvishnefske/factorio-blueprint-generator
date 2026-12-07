"""Distill factorio's data-raw-dump.json into the compact game-data.json the generator uses.

Usage:
    factorio --dump-data   (writes <write-dir>/script-output/data-raw-dump.json)
    python tools/extract.py <data-raw-dump.json> factorio_bot/data/game-data.json
"""

import json
import math
import sys

# Prototype sections whose entries are inventory items (have stack_size).
_SKIP_SECTIONS = {"recipe", "technology", "fluid"}


def _tiles(collision_box, axis):
    lo, hi = collision_box[0][axis], collision_box[1][axis]
    return math.ceil(hi - lo)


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


def _watts(energy_str):
    if not energy_str:
        return 0.0
    s = str(energy_str).strip().lower()
    for unit, mult in sorted(_POWER_UNITS.items(), key=lambda kv: -len(kv[0])):
        if s.endswith(unit):
            return float(s[: -len(unit)]) * mult
    return float(s)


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
        return [round(v) for v in vals]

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
                "width": _tiles(proto["collision_box"], 0),
                "height": _tiles(proto["collision_box"], 1),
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
            "reach": round(abs(pickup[1]) or abs(pickup[0])),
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
            "width": _tiles(proto["collision_box"], 0),
            "height": _tiles(proto["collision_box"], 1),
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
            "width": _tiles(proto["collision_box"], 0),
            "height": _tiles(proto["collision_box"], 1),
        }
    out["labs"] = labs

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
        }
    out["techs"] = techs

    return out


def main():
    src, dst = sys.argv[1], sys.argv[2]
    with open(src) as f:
        raw = json.load(f)
    compact = extract(raw)
    with open(dst, "w") as f:
        json.dump(compact, f, separators=(",", ":"), sort_keys=True)
    sizes = {k: len(v) for k, v in compact.items() if isinstance(v, dict | list)}
    print(f"wrote {dst}: " + ", ".join(f"{k}={n}" for k, n in sorted(sizes.items())))


if __name__ == "__main__":
    main()
