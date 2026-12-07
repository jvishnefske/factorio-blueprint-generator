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


@lru_cache(maxsize=1)
def load() -> GameData:
    path = resources.files("factorio_bot.data").joinpath("game-data.json")
    with path.open() as f:
        return GameData(json.load(f))
