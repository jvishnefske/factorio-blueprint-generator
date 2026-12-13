"""Typed access to the distilled game data (factorio_bot/data/game-data.json)."""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from functools import lru_cache
from importlib import resources


@dataclass(frozen=True)
class Ingredient:
    name: str
    amount: float
    type: str  # "item" | "fluid"


@dataclass(frozen=True)
class Result:
    name: str
    amount: float
    type: str
    ignored_by_productivity: float = 0


@dataclass(frozen=True)
class Recipe:
    name: str
    category: str
    energy: float
    ingredients: tuple[Ingredient, ...]
    results: tuple[Result, ...]
    enabled: bool
    allow_productivity: bool
    hidden: bool

    def result_amount(self, item: str) -> float:
        return sum(r.amount for r in self.results if r.name == item)


@dataclass(frozen=True)
class FluidPort:
    flow: str  # "input" | "output" | "input-output"
    x: float
    y: float
    dir: int  # 0=N 4=E 8=S 12=W (facing-north orientation)


@dataclass(frozen=True)
class Machine:
    name: str
    kind: str  # "assembling-machine" | "furnace"
    speed: float
    categories: frozenset[str]
    module_slots: int
    allowed_effects: frozenset[str]
    energy: str  # "electric" | "burner" | ...
    energy_usage: float  # watts while crafting
    fuel_categories: tuple[str, ...]  # burner machines: what they can burn
    width: int
    height: int
    fluid_ports: tuple[FluidPort, ...]
    fixed_recipe: str | None = None


@dataclass(frozen=True)
class Tech:
    name: str
    prerequisites: tuple[str, ...]
    unlocks: tuple[str, ...]
    packs: tuple[str, ...]
    hand_bonus: int = 0  # inserter-stack-size-bonus total
    bulk_hand_bonus: int = 0  # bulk-inserter-capacity-bonus total
    unit_count: int | None = None  # research units; None for infinite techs
    unit_time: float = 0.0  # seconds per unit at lab speed 1
    unit_ingredients: tuple[tuple[str, float], ...] = ()  # (pack, amount per unit)
    # 2.0 trigger techs: researched by doing something, not by lab time
    # ({"type": "craft-item"|"mine-entity"|..., "item"/"entity", "count"}).
    trigger: dict | None = field(default=None, hash=False)


@dataclass(frozen=True)
class Character:
    """The player character's own capabilities (hand crafting, mining, reach)."""

    crafting_categories: frozenset[str]
    mining_categories: frozenset[str]
    mining_speed: float
    inventory_size: int
    build_distance: float
    reach_distance: float
    resource_reach_distance: float
    running_speed: float


@dataclass(frozen=True)
class Minable:
    """What a natural entity (resource tile, tree, rock) yields when mined."""

    name: str
    section: str  # "resource" | "tree" | "simple-entity" | ...
    mining_time: float
    results: tuple[Result, ...]
    category: str | None = None  # resources only: "basic-solid" | "basic-fluid"
    infinite: bool = False

    def amount(self, item: str) -> float:
        return sum(r.amount for r in self.results if r.name == item)


@dataclass(frozen=True)
class EntityInfo:
    """Footprint and placement data for an entity some item can build."""

    name: str
    section: str
    item: str
    width: int
    height: int
    mining_time: float | None = None
    inventory_size: int = 0
    energy: str | None = None
    fuel_categories: tuple[str, ...] = ()
    energy_usage: float = 0.0


@dataclass(frozen=True)
class Module:
    name: str
    category: str
    tier: int
    effect: dict = field(hash=False)


class GameData:
    def __init__(self, raw: dict):
        self.raw = raw
        self.items: dict[str, dict] = raw["items"]
        self.fluids: set[str] = set(raw["fluids"])
        self.resources: set[str] = set(raw.get("resources", []))
        self.map_colors: dict[str, list[int]] = raw.get("map_colors", {})
        self.recipes: dict[str, Recipe] = {
            name: Recipe(
                name=name,
                category=r["category"],
                energy=r["energy"],
                ingredients=tuple(Ingredient(**i) for i in r["ingredients"]),
                results=tuple(Result(**res) for res in r["results"]),
                enabled=r["enabled"],
                allow_productivity=r["allow_productivity"],
                hidden=r["hidden"],
            )
            for name, r in raw["recipes"].items()
        }
        self.machines: dict[str, Machine] = {
            name: Machine(
                name=name,
                kind=m["kind"],
                speed=m["speed"],
                categories=frozenset(m["categories"]),
                module_slots=m["module_slots"],
                allowed_effects=frozenset(m["allowed_effects"]),
                energy=m["energy"],
                energy_usage=m.get("energy_usage", 0.0),
                fuel_categories=tuple(m.get("fuel_categories", [])),
                width=m["width"],
                height=m["height"],
                fluid_ports=tuple(FluidPort(**p) for p in m["fluid_ports"]),
                fixed_recipe=m.get("fixed_recipe"),
            )
            for name, m in raw["machines"].items()
        }
        self.techs: dict[str, Tech] = {
            name: Tech(
                name=name,
                prerequisites=tuple(t["prerequisites"]),
                unlocks=tuple(t["unlocks"]),
                packs=tuple(t["packs"]),
                hand_bonus=t.get("hand_bonus", 0),
                bulk_hand_bonus=t.get("bulk_hand_bonus", 0),
                unit_count=t.get("unit_count"),
                unit_time=t.get("unit_time", 0.0),
                unit_ingredients=tuple(
                    (pack, amount) for pack, amount in t.get("unit_ingredients", [])
                ),
                trigger=t.get("trigger"),
            )
            for name, t in raw["techs"].items()
        }
        self.modules: dict[str, Module] = {
            name: Module(name=name, category=m["category"], tier=m["tier"], effect=m["effect"])
            for name, m in raw["modules"].items()
        }
        self.belts: dict[str, dict] = raw["belts"]
        self.undergrounds: dict[str, dict] = raw["undergrounds"]
        self.splitters: dict[str, dict] = raw["splitters"]
        self.inserters: dict[str, dict] = raw["inserters"]
        self.poles: dict[str, dict] = raw["poles"]
        self.chests: dict[str, dict] = raw["chests"]
        self.pipes: dict[str, dict] = raw["pipes"]
        self.labs: dict[str, dict] = raw.get("labs", {})
        self.drills: dict[str, dict] = raw.get("drills", {})
        self.boilers: dict[str, dict] = raw.get("boilers", {})
        self.generators: dict[str, dict] = raw.get("generators", {})
        self.offshore_pumps: dict[str, dict] = raw.get("offshore_pumps", {})
        self.solar_panels: dict[str, dict] = raw.get("solar_panels", {})
        self.silos: dict[str, dict] = raw.get("silos", {})
        self.fuels: dict[str, dict] = raw.get("fuels", {})
        self.fluid_props: dict[str, dict] = raw.get("fluid_props", {})
        self.planets: dict[str, dict] = raw.get("planets", {})
        #: shortcut name -> {"action", "technology"} (the tech that unlocks it, or None)
        self.shortcuts: dict[str, dict] = raw.get("shortcuts", {})

        char = raw.get("character", {})
        self.character = Character(
            crafting_categories=frozenset(char.get("crafting_categories", ["crafting"])),
            mining_categories=frozenset(char.get("mining_categories", ["basic-solid"])),
            mining_speed=char.get("mining_speed", 0.5),
            inventory_size=char.get("inventory_size", 80),
            build_distance=char.get("build_distance", 10),
            reach_distance=char.get("reach_distance", 10),
            resource_reach_distance=char.get("resource_reach_distance", 2.75),
            running_speed=char.get("running_speed", 0.15),
        )
        self.minables: dict[str, Minable] = {
            name: Minable(
                name=name,
                section=m["section"],
                mining_time=m["mining_time"],
                results=tuple(Result(**r) for r in m["results"]),
                category=m.get("category"),
                infinite=m.get("infinite", False),
            )
            for name, m in raw.get("minables", {}).items()
        }
        self.entities: dict[str, EntityInfo] = {
            name: EntityInfo(
                name=name,
                section=e["section"],
                item=e["item"],
                width=e["width"],
                height=e["height"],
                mining_time=e.get("mining_time"),
                inventory_size=e.get("inventory_size", 0),
                energy=e.get("energy"),
                fuel_categories=tuple(e.get("fuel_categories", [])),
                energy_usage=e.get("energy_usage", 0.0),
            )
            for name, e in raw.get("entities", {}).items()
        }

        # item -> recipes producing it (visible, non-recycling)
        self.producers: dict[str, list[Recipe]] = {}
        for rec in self.recipes.values():
            if rec.hidden or rec.category.startswith("recycling"):
                continue
            for res in rec.results:
                self.producers.setdefault(res.name, []).append(rec)

        # entity name -> item that places it
        self.item_for_entity: dict[str, str] = {
            item["place_result"]: name
            for name, item in self.items.items()
            if "place_result" in item
        }

    def is_fluid(self, name: str) -> bool:
        return name in self.fluids

    # -- derived queries -------------------------------------------------

    def planet_resources(self, planet: str) -> frozenset[str]:
        """Raw items/fluids this planet's map actually generates.

        ``resources`` is every resource in the game, which on a Nauvis-only run
        would let a plan import, say, Vulcanus' sulfuric acid for free.
        """
        entry = self.planets.get(planet)
        if entry is None:
            raise ValueError(f"unknown planet {planet!r}; known: {sorted(self.planets)}")
        return frozenset(entry["resources"])

    def fuel_value(self, item: str) -> float:
        """Joules one unit of `item` releases when burned (0 if it is not fuel)."""
        return self.fuels.get(item, {}).get("value", 0.0)

    def fuel_category(self, item: str) -> str | None:
        entry = self.fuels.get(item)
        return entry["category"] if entry else None

    def hand_craftable(self, recipe: str) -> bool:
        """True when the character's own crafting categories cover this recipe."""
        rec = self.recipes.get(recipe)
        return rec is not None and rec.category in self.character.crafting_categories

    def entity_size(self, entity: str, direction: int = 0) -> tuple[int, int]:
        """Footprint in tiles; (1, 1) for anything not in the entity table.

        The table holds the size at direction 0 (north). Facing east or west
        (direction 4 or 12) the game turns the collision box with the entity,
        so a 3x2 boiler stands 2x3 and a 3x5 steam engine lies 5x3.
        """
        info = self.entities.get(entity)
        w, h = (info.width, info.height) if info else (1, 1)
        return (h, w) if direction % 8 == 4 else (w, h)

    def entity_center(
        self, entity: str, x0: int, y0: int, direction: int = 0
    ) -> tuple[float, float]:
        """Center of an entity whose top-left footprint tile is (x0, y0).

        An even footprint centers on a tile corner and an odd one on a tile
        center, per axis, so this is the only safe way to turn "I want it here"
        into the coordinate the game (and the memory reader) will report. The
        footprint is the one the entity has when facing `direction`.
        """
        w, h = self.entity_size(entity, direction)
        return (x0 + w / 2, y0 + h / 2)

    def mining_yield(self, entity: str, item: str) -> float:
        """Average units of `item` from mining one `entity` (0 if none)."""
        minable = self.minables.get(entity)
        return minable.amount(item) if minable else 0.0

    def generator_power(self, name: str) -> float:
        """Electric watts a fluid generator makes at its maximum temperature.

        P = fluid/sec x (max_temp - default_temp) x heat_capacity x effectivity,
        which reproduces the steam engine's 900 kW from the prototypes alone.
        """
        gen = self.generators.get(name)
        if not gen:
            return 0.0
        props = self.fluid_props.get(gen["fluid"] or "", {})
        per_sec = gen["fluid_usage_per_tick"] * 60.0
        delta = gen["maximum_temperature"] - props.get("default_temperature", 15)
        return per_sec * delta * props.get("heat_capacity", 0.0) * gen["effectivity"]

    def boiler_output_per_sec(self, name: str) -> float:
        """Units of hot output fluid a boiler makes per second at full fuel."""
        boiler = self.boilers.get(name)
        if not boiler:
            return 0.0
        props = self.fluid_props.get(boiler["output_fluid"] or "", {})
        delta = boiler["target_temperature"] - props.get("default_temperature", 15)
        per_unit = delta * props.get("heat_capacity", 0.0)
        return boiler["energy_consumption"] / per_unit if per_unit else 0.0


@lru_cache(maxsize=1)
def load() -> GameData:
    path = resources.files("factorio_bot.data").joinpath("game-data.json")
    with path.open() as f:
        return GameData(json.load(f))
