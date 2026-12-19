"""Write live/data/craft-search.json: what the crafting search shows, per recipe.

The live bot crafts by typing a recipe's name into the character screen's
search and clicking a result. The game lays the results out like the full
grid: the recipe's item group is the tab, each subgroup starts a new row, and
within a row recipes follow their `order`. Typing "inserter" shows the
burner inserter first and the inserter second, so clicking the first result
crafted the wrong item (C4, m5-0556). This table carries what is needed to
find the right slot: the English name the search matches, the group and the
sort keys.

    python tools/craft_search.py DATA_RAW_DUMP LOCALE.cfg [LOCALE2.cfg ...]
    python tools/craft_search.py DATA_RAW_DUMP --data-dir FACTORIO_DATA_DIR

DATA_RAW_DUMP is the game's --dump-data output (.json, see tools/extract.py),
LOCALE is one or more Factorio locale files (.cfg or .lang), and
FACTORIO_DATA_DIR is share/factorio/data (for scanning every mod's en/*.cfg).
"""

from __future__ import annotations

import argparse
import json
import os
from collections.abc import Iterable
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent
OUT = REPO_ROOT / "live" / "data" / "craft-search.json"
DUMP_DIR = Path.home() / ".factorio" / "script-output"
NIX_STORE = Path("/nix/store")

SECTIONS = ("recipe-name", "item-name", "entity-name", "fluid-name")
ITEM_KINDS = frozenset(("item", "fluid", "tool", "ammo", "capsule", "armor", "gun", "module"))
DUMP_SUFFIXES = (".json",)
LOCALE_SUFFIXES = (".cfg", ".lang")


def _allowed_roots(*extra: Path) -> list[str]:
    roots = [
        os.path.realpath(REPO_ROOT),
        os.path.realpath(os.getcwd()),
        os.path.realpath(DUMP_DIR),
        os.path.realpath(NIX_STORE),
    ]
    roots.extend(os.path.realpath(p) for p in extra)
    return roots


def _confine_resolved(resolved: Path, extra_roots: tuple[Path, ...] = ()) -> Path:
    """Return `resolved` if it lies strictly inside an allowed root."""
    full = os.path.realpath(resolved)
    roots = _allowed_roots(*extra_roots)
    for root in roots:
        if full.startswith(root + os.sep):
            return Path(full)
    raise ValueError(f"path resolves outside allowed roots: {full}")


def _resolve_safe_path(raw: str | Path, *, extra_roots: tuple[Path, ...] = ()) -> Path:
    """Reject '..' traversal segments, resolve strictly, and confine to allowed roots."""
    path = Path(raw)
    if ".." in path.parts:
        raise ValueError(f"path must not contain '..' segments: {raw}")
    try:
        resolved = path.resolve(strict=True)
    except FileNotFoundError as exc:
        raise ValueError(f"path does not exist: {raw}") from exc
    except OSError as exc:
        raise ValueError(f"cannot resolve path {raw!r}: {exc}") from exc
    return _confine_resolved(resolved, extra_roots=extra_roots)


def validate_input_file(
    raw: str | Path,
    *,
    suffixes: tuple[str, ...],
    extra_roots: tuple[Path, ...] = (),
) -> Path:
    """Validate an existing regular file with one of `suffixes`."""
    resolved = _resolve_safe_path(raw, extra_roots=extra_roots)
    if not resolved.is_file():
        kind = "directory" if resolved.is_dir() else "non-regular file"
        raise ValueError(f"expected a file, got a {kind}: {raw}")
    if resolved.suffix.lower() not in suffixes:
        expected = ", ".join(suffixes)
        raise ValueError(
            f"unexpected file suffix {resolved.suffix!r} for {raw} (expected {expected})"
        )
    return resolved


def validate_data_dir(raw: str | Path) -> Path:
    """Validate an existing Factorio data directory."""
    resolved = _resolve_safe_path(raw)
    if not resolved.is_dir():
        raise ValueError(f"expected a directory for --data-dir: {raw}")
    return resolved


def _dump_file_arg(raw: str) -> Path:
    try:
        return validate_input_file(raw, suffixes=DUMP_SUFFIXES)
    except ValueError as exc:
        raise argparse.ArgumentTypeError(str(exc)) from exc


def _locale_file_arg(raw: str) -> Path:
    try:
        return validate_input_file(raw, suffixes=LOCALE_SUFFIXES)
    except ValueError as exc:
        raise argparse.ArgumentTypeError(str(exc)) from exc


def _data_dir_arg(raw: str) -> Path:
    try:
        return validate_data_dir(raw)
    except ValueError as exc:
        raise argparse.ArgumentTypeError(str(exc)) from exc


def _parse_locale_file(cfg: Path, out: dict[str, dict[str, str]]) -> None:
    section = ""
    for line in cfg.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if line.startswith("[") and line.endswith("]"):
            section = line[1:-1]
        elif "=" in line and section in SECTIONS:
            key, text = line.split("=", 1)
            out.setdefault(section, {}).setdefault(key, text)


def _discover_locale_files(data_dir: Path) -> list[Path]:
    found: list[Path] = []
    for suffix in LOCALE_SUFFIXES:
        for candidate in sorted(data_dir.glob(f"*/locale/en/*{suffix}")):
            found.append(
                validate_input_file(
                    candidate,
                    suffixes=LOCALE_SUFFIXES,
                    extra_roots=(data_dir,),
                )
            )
    return sorted(set(found))


def read_locale(source: Path | Iterable[Path]) -> dict[str, dict[str, str]]:
    """section -> key -> English text, from locale file(s) or a Factorio data dir."""
    if isinstance(source, Path):
        files = _discover_locale_files(source) if source.is_dir() else [source]
    else:
        files = list(source)
    out: dict[str, dict[str, str]] = {}
    for cfg in files:
        _parse_locale_file(cfg, out)
    return out


def main_product(rec: dict) -> str | None:
    if rec.get("main_product"):
        return rec["main_product"]
    results = rec.get("results") or []
    return results[0]["name"] if len(results) == 1 else None


def _is_item_table(kind: str, table: object) -> bool:
    if kind in ITEM_KINDS:
        return True
    if not isinstance(table, dict):
        return False
    return any(isinstance(v, dict) and "place_result" in v for v in table.values())


def _collect_item_protos(dump: dict) -> dict[str, dict]:
    protos: dict[str, dict] = {}
    for kind, table in dump.items():
        if not _is_item_table(kind, table):
            continue
        for name, proto in table.items():
            protos.setdefault(name, proto)
    return protos


def _lookup_locale_name(name: str, product: str | None, locale: dict[str, dict[str, str]]) -> str:
    text = locale.get("recipe-name", {}).get(name)
    if text is not None:
        return text
    if product:
        for section in ("item-name", "entity-name", "fluid-name"):
            found = locale.get(section, {}).get(product)
            if found is not None:
                return found
    return name


def build(dump: dict, locale: dict[str, dict[str, str]]) -> dict[str, dict]:
    protos = _collect_item_protos(dump)
    subgroups = dump.get("item-subgroup", {})
    groups = dump.get("item-group", {})
    out = {}
    for name, rec in sorted(dump["recipe"].items()):
        product = main_product(rec)
        proto = protos.get(product, {}) if product else {}
        subgroup = rec.get("subgroup") or proto.get("subgroup") or "other"
        order = rec.get("order") or proto.get("order") or ""
        group = subgroups.get(subgroup, {}).get("group", "other")
        out[name] = {
            "name": _lookup_locale_name(name, product, locale),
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


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Generate live/data/craft-search.json from a Factorio data dump and locale."
    )
    parser.add_argument(
        "dump",
        type=_dump_file_arg,
        help="Path to Factorio data-raw-dump.json (.json file)",
    )
    parser.add_argument(
        "locale",
        nargs="*",
        type=_locale_file_arg,
        help="Path(s) to Factorio locale files (.cfg or .lang)",
    )
    parser.add_argument(
        "--data-dir",
        type=_data_dir_arg,
        default=None,
        help="Path to Factorio share/factorio/data directory (scans */locale/en/*.cfg)",
    )
    return parser


def main(argv: list[str] | None = None, *, out_path: Path | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    locale_files: list[Path] = list(args.locale)
    if args.data_dir is not None:
        locale_files.extend(_discover_locale_files(args.data_dir))
    if not locale_files:
        parser.error("provide at least one locale file (.cfg/.lang) or --data-dir")

    dump = json.loads(args.dump.read_text(encoding="utf-8"))
    table = build(dump, read_locale(locale_files))
    target = out_path if out_path is not None else OUT
    target.write_text(
        json.dumps(table, indent=0, sort_keys=True, separators=(",", ":")) + "\n",
        encoding="utf-8",
    )
    print(f"{len(table)} recipes -> {target}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
