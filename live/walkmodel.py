"""Data-driven walkability model built from the game's own prototype dump.

"Where can the character walk?" is not a fixed fact about the map: it is the
intersection of the character's collision mask with each tile's and entity's
collision mask, all of which are data (``factorio --dump-data`` →
data-raw-dump.json). Vanilla 2.0 facts this encodes rather than hard-codes:

- the character has no explicit collision_mask; the engine default is
  utility-constants.default.default_collision_masks["character"] =
  {player, train, is_object} (plus consider_tile_transitions);
- water/deepwater/lava/out-of-map tiles carry the ``player`` layer (block the
  character); ground tiles carry only ``ground_tile`` (walkable);
- trees/rocks/cliffs/spawners block through their own masks (mostly the
  per-type defaults from the same utility-constants table);
- tiles carry walking_speed_modifier (concrete 1.4, refined 1.5, stone-path
  1.3; grass none = 1.0) — the measured 38/256 tiles/tick step is grass only;
- exoskeleton-equipment adds movement_bonus 0.3 (speed only, no mask change).

A hypothetical jetpack / bionic-legs mod is then just a different
`MovementProfile` (drop a layer, add a bonus) and every blocked/speed answer
changes consistently — no water/trees lists anywhere.

The 27 MB dump is distilled once into a small cache json keyed by game build
(live/data/walkmodel-<build>.json, committed):

    python live/walkmodel.py extract <data-raw-dump.json> --build 2.0.77
"""

from __future__ import annotations

import argparse
import json
import sys
from dataclasses import dataclass, field, replace
from pathlib import Path

DATA_DIR = Path(__file__).resolve().parent / "data"

# Entity flag meaning "collides with tiles only, never with other entities"
# (e.g. fish): such a prototype never blocks the character.
_TILES_ONLY = "colliding_with_tiles_only"


@dataclass(frozen=True)
class MovementProfile:
    """What the moving character is, collision- and speed-wise.

    `layers` is the character's collision mask: a tile/entity blocks iff its
    own mask shares at least one layer with this set. `movement_bonus` is the
    additive equipment bonus (one exoskeleton = 0.3); effective speed is
    running_speed * (1 + movement_bonus) * tile_walking_speed_modifier.
    """

    layers: frozenset[str]
    collision_box: tuple[float, float, float, float] = (-0.2, -0.2, 0.2, 0.2)
    running_speed: float = 0.15
    movement_bonus: float = 0.0
    consider_tile_transitions: bool = True

    def without_layers(self, *drop: str) -> MovementProfile:
        """E.g. dropping "player" makes water tiles non-blocking (jetpack-ish)."""
        return replace(self, layers=self.layers - set(drop))

    def with_layers(self, *add: str) -> MovementProfile:
        return replace(self, layers=self.layers | set(add))

    def with_bonus(self, bonus: float) -> MovementProfile:
        return replace(self, movement_bonus=bonus)

    @property
    def speed(self) -> float:
        """Base tiles/tick on unmodified ground."""
        return self.running_speed * (1.0 + self.movement_bonus)


@dataclass
class WalkModel:
    """Collision + speed facts distilled from one game build's prototypes."""

    build: str
    character: dict
    tiles: dict[str, dict]  # name -> {"layers": [...], "mod": float?}
    type_layers: dict[str, list[str]]  # per-type default collision masks
    type_flags: dict[str, list[str]] = field(default_factory=dict)
    entity_types: dict[str, str] = field(default_factory=dict)  # proto name -> type
    entity_masks: dict[str, dict] = field(default_factory=dict)  # explicit overrides

    # -- construction --------------------------------------------------------

    @classmethod
    def extract(cls, dump: dict, build: str) -> WalkModel:
        """Distill a full data-raw-dump.json dict into a WalkModel."""
        constants = dump["utility-constants"]["default"]["default_collision_masks"]
        type_layers = {
            t: sorted((m.get("layers") or {}).keys()) for t, m in constants.items()
        }
        type_flags = {
            t: sorted(k for k, v in m.items() if k != "layers" and v is True)
            for t, m in constants.items()
        }
        type_flags = {t: f for t, f in type_flags.items() if f}

        tiles: dict[str, dict] = {}
        for name, proto in dump["tile"].items():
            entry: dict = {"layers": sorted((proto.get("collision_mask") or {}).get(
                "layers", {}).keys())}
            mod = proto.get("walking_speed_modifier")
            if mod and mod != 1.0:
                entry["mod"] = float(mod)
            tiles[name] = entry

        entity_types: dict[str, str] = {}
        entity_masks: dict[str, dict] = {}
        for category, protos in dump.items():
            if category == "tile" or category not in type_layers:
                continue
            if not isinstance(protos, dict):
                continue
            for name, proto in protos.items():
                if not isinstance(proto, dict) or proto.get("type") != category:
                    continue
                entity_types[name] = category
                mask = proto.get("collision_mask")
                if mask is not None:
                    entity_masks[name] = {
                        "layers": sorted((mask.get("layers") or {}).keys()),
                        "flags": sorted(
                            k for k, v in mask.items() if k != "layers" and v is True
                        ),
                    }

        char_proto = dump["character"]["character"]
        char_mask = char_proto.get("collision_mask") or constants["character"]
        box = char_proto["collision_box"]
        character = {
            "layers": sorted((char_mask.get("layers") or {}).keys()),
            "collision_box": [box[0][0], box[0][1], box[1][0], box[1][1]],
            "running_speed": float(char_proto["running_speed"]),
            "consider_tile_transitions": bool(char_mask.get("consider_tile_transitions")),
        }
        return cls(
            build=build,
            character=character,
            tiles=tiles,
            type_layers=type_layers,
            type_flags=type_flags,
            entity_types=entity_types,
            entity_masks=entity_masks,
        )

    # -- persistence ---------------------------------------------------------

    def save(self, path: Path | None = None) -> Path:
        path = path or DATA_DIR / f"walkmodel-{self.build}.json"
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(
            json.dumps(
                {
                    "build": self.build,
                    "character": self.character,
                    "tiles": self.tiles,
                    "type_layers": self.type_layers,
                    "type_flags": self.type_flags,
                    "entity_types": self.entity_types,
                    "entity_masks": self.entity_masks,
                },
                indent=0,
                sort_keys=True,
            )
        )
        return path

    @classmethod
    def load(cls, path: Path | None = None, build: str | None = None) -> WalkModel:
        """Load a cached model: explicit path, or the build's (or newest) cache."""
        if path is None:
            caches = sorted(DATA_DIR.glob("walkmodel-*.json"))
            if build is not None:
                caches = [c for c in caches if c.stem == f"walkmodel-{build}"]
            if not caches:
                raise FileNotFoundError(f"no walkmodel cache in {DATA_DIR}")
            path = caches[-1]
        raw = json.loads(Path(path).read_text())
        return cls(**raw)

    # -- queries -------------------------------------------------------------

    def default_profile(self) -> MovementProfile:
        c = self.character
        return MovementProfile(
            layers=frozenset(c["layers"]),
            collision_box=tuple(c["collision_box"]),
            running_speed=c["running_speed"],
            consider_tile_transitions=c["consider_tile_transitions"],
        )

    def tile_layers(self, tile_name: str) -> frozenset[str]:
        return frozenset(self.tiles[tile_name]["layers"])

    def tile_speed_modifier(self, tile_name: str) -> float:
        return float(self.tiles[tile_name].get("mod", 1.0))

    def blocked_by_tile(self, tile_name: str, profile: MovementProfile) -> bool:
        """Mask intersection: the tile blocks iff it shares a layer with the profile."""
        return bool(self.tile_layers(tile_name) & profile.layers)

    def entity_collision(self, proto: str | dict) -> tuple[frozenset[str], bool]:
        """(collision layers, collides-with-tiles-only?) for an entity prototype.

        `proto` is a prototype name known to this build, a dict with "name"
        and/or "type", or a bare type name (used for oracle entries that carry
        no prototype name, e.g. trees).
        """
        name = type_ = None
        if isinstance(proto, dict):
            name, type_ = proto.get("name"), proto.get("type")
        elif proto in self.entity_types or proto in self.entity_masks:
            name = proto
        else:
            type_ = proto
        if name is not None and name in self.entity_masks:
            override = self.entity_masks[name]
            return frozenset(override["layers"]), _TILES_ONLY in override.get("flags", [])
        if type_ is None:
            if name not in self.entity_types:
                raise KeyError(f"unknown entity prototype {name!r}")
            type_ = self.entity_types[name]
        if type_ not in self.type_layers:
            raise KeyError(f"unknown entity type {type_!r}")
        return (
            frozenset(self.type_layers[type_]),
            _TILES_ONLY in self.type_flags.get(type_, []),
        )

    def blocked_by_entity(self, proto: str | dict, profile: MovementProfile) -> bool:
        layers, tiles_only = self.entity_collision(proto)
        if tiles_only:  # collides with tiles, never with the character
            return False
        return bool(layers & profile.layers)

    def speed(self, profile: MovementProfile, tile_name: str | None = None) -> float:
        """Effective tiles/tick for the profile on a tile (None = unmodified ground)."""
        mod = self.tile_speed_modifier(tile_name) if tile_name else 1.0
        return profile.speed * mod

    def tile_multiplier(self, tile_name: str | None) -> float:
        """Speed multiplier for octile.path_tick_budget hooks (unknown/None = 1.0)."""
        if tile_name is None or tile_name not in self.tiles:
            return 1.0
        return self.tile_speed_modifier(tile_name)


def _main(argv: list[str]) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    sub = ap.add_subparsers(dest="cmd", required=True)
    ex = sub.add_parser("extract", help="distill a data-raw-dump.json into a cache")
    ex.add_argument("dump", type=Path)
    ex.add_argument("--build", required=True)
    ex.add_argument("--out", type=Path, default=None)
    args = ap.parse_args(argv)
    model = WalkModel.extract(json.loads(args.dump.read_text()), args.build)
    out = model.save(args.out)
    print(
        f"{out} ({out.stat().st_size / 1024:.0f} KiB): {len(model.tiles)} tiles, "
        f"{len(model.entity_types)} entity prototypes, "
        f"{len(model.entity_masks)} explicit masks"
    )
    return 0


if __name__ == "__main__":
    sys.exit(_main(sys.argv[1:]))
