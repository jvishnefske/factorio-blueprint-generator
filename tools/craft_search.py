"""Write live/data/craft-search.json: what the crafting search shows, per recipe.

The live bot crafts by typing a recipe's name into the character screen's
search and clicking a result. The game lays the results out like the full
grid: the recipe's item group is the tab, each subgroup starts a new row, and
within a row recipes follow their `order`. Typing "inserter" shows the
burner inserter first and the inserter second, so clicking the first result
crafted the wrong item (C4, m5-0556). This table carries what is needed to
find the right slot: the English name the search matches, the group and the
sort keys.

    python tools/craft_search.py DATA_RAW_DUMP FACTORIO_DATA_DIR

DATA_RAW_DUMP is the game's --dump-data output (see tools/extract.py) and
FACTORIO_DATA_DIR its share/factorio/data (for the English locale).
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

OUT = Path(__file__).resolve().parent.parent / "live" / "data" / "craft-search.json"
SECTIONS = ("recipe-name", "item-name", "entity-name", "fluid-name")


def read_locale(data_dir: Path) -> dict[str, dict[str, str]]:
    """section -> key -> English text, from every mod's en/*.cfg."""
    out: dict[str, dict[str, str]] = {}
    for cfg in sorted(data_dir.glob("*/locale/en/*.cfg")):
        section = ""
        for line in cfg.read_text(encoding="utf-8").splitlines():
            line = line.strip()
            if line.startswith("[") and line.endswith("]"):
                section = line[1:-1]
            elif "=" in line and section in SECTIONS:
                key, text = line.split("=", 1)
                out.setdefault(section, {}).setdefault(key, text)
    return out


def main_product(rec: dict) -> str | None:
    if rec.get("main_product"):
        return rec["main_product"]
    results = rec.get("results") or []
    return results[0]["name"] if len(results) == 1 else None


def build(dump: dict, locale: dict[str, dict[str, str]]) -> dict[str, dict]:
    protos: dict[str, dict] = {}
    for kind, table in dump.items():
        if kind in ("item", "fluid", "tool", "ammo", "capsule", "armor", "gun", "module") or (
            isinstance(table, dict)
            and any(isinstance(v, dict) and "place_result" in v for v in table.values())
        ):
            for name, proto in table.items():
                protos.setdefault(name, proto)
    subgroups = dump.get("item-subgroup", {})
    groups = dump.get("item-group", {})
    out = {}
    for name, rec in sorted(dump["recipe"].items()):
        product = main_product(rec)
        proto = protos.get(product, {}) if product else {}
        subgroup = rec.get("subgroup") or proto.get("subgroup") or "other"
        order = rec.get("order") or proto.get("order") or ""
        group = subgroups.get(subgroup, {}).get("group", "other")
        text = locale.get("recipe-name", {}).get(name)
        if text is None and product:
            for section in ("item-name", "entity-name", "fluid-name"):
                text = locale.get(section, {}).get(product)
                if text is not None:
                    break
        out[name] = {
            "name": text or name,
            "group": group,
            # Not in the character's crafting grid at all (barrelling etc.).
            "hidden": bool(rec.get("hidden") or rec.get("hide_from_player_crafting")),
            "key": [
                groups.get(group, {}).get("order", ""),
                subgroups.get(subgroup, {}).get("order", ""),
                subgroup,
                order,
                name,
            ],
        }
    return out


def main(argv: list[str]) -> int:
    dump = json.loads(Path(argv[1]).read_text())
    table = build(dump, read_locale(Path(argv[2])))
    OUT.write_text(json.dumps(table, indent=0, sort_keys=True, separators=(",", ":")) + "\n")
    print(f"{len(table)} recipes -> {OUT}")
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv))
