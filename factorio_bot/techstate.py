"""Tech state: which techs are researched, what that unlocks, and the logistics kit."""

from __future__ import annotations

import difflib
import math
from dataclasses import dataclass, field

from . import plan
from .gamedata import GameData

PACK_ALIASES = {
    "red": "automation-science-pack",
    "green": "logistic-science-pack",
    "military": "military-science-pack",
    "blue": "chemical-science-pack",
    "purple": "production-science-pack",
    "yellow": "utility-science-pack",
    "white": "space-science-pack",
    "space": "space-science-pack",
}

POLE_PREFERENCE = (
    "medium-electric-pole",
    "small-electric-pole",
    "substation",
    "big-electric-pole",
)

INSERTER_PREFERENCE = ("stack-inserter", "bulk-inserter", "fast-inserter", "inserter")

PIPE_TO_GROUND_MAX_GAP = 9


def inserter_throughput(gd: GameData, name: str, hand: int | None = None) -> float:
    """Rough items/sec estimate: 60/(2*ceil(0.5/rotation_speed)) x hand size.

    Without `hand`, assumes the historical default of 3 for bulk/stack inserters
    and 1 otherwise; pass TechState.hand_size(name) for a tech-aware value.
    """
    ins = gd.inserters[name]
    cycles_per_sec = 60.0 / (2 * math.ceil(0.5 / ins["rotation_speed"]))
    if hand is None:
        hand = 3 if ins.get("bulk") or ins.get("stack") else 1
    return cycles_per_sec * hand


def _close_matches(name: str, candidates: list[str]) -> str:
    close = difflib.get_close_matches(name, candidates, n=3, cutoff=0.5)
    return f" (did you mean: {', '.join(close)}?)" if close else ""


@dataclass
class TechState:
    """A set of researched techs and everything derived from it."""

    gd: GameData
    researched: frozenset[str]
    unlocked_recipes: set[str] = field(init=False)

    def __post_init__(self) -> None:
        gd = self.gd
        unlocked = {name for name, rec in gd.recipes.items() if rec.enabled}
        for tech_name in self.researched:
            for unlock in gd.techs[tech_name].unlocks:
                if unlock in gd.recipes:
                    unlocked.add(unlock)
        self.unlocked_recipes = {n for n in unlocked if not gd.recipes[n].hidden}
        self._producible: set[str] = {
            res.name for name in self.unlocked_recipes for res in gd.recipes[name].results
        }

    # -- construction ----------------------------------------------------

    @classmethod
    def from_spec(cls, gd: GameData, spec: str) -> TechState:
        spec = spec.strip()
        if spec == "all":
            researched = frozenset(gd.techs)
        elif spec == "start":
            researched = frozenset()
        elif spec.startswith("packs:"):
            researched = cls._researched_from_packs(gd, spec[len("packs:") :])
        else:
            researched = cls._closure_of_names(gd, spec)
        return cls(gd=gd, researched=researched)

    @staticmethod
    def _researched_from_packs(gd: GameData, packs_csv: str) -> frozenset[str]:
        known: set[str] = set()
        for tech in gd.techs.values():
            known.update(tech.packs)
        allowed: set[str] = set()
        for token in packs_csv.split(","):
            token = token.strip()
            if not token:
                continue
            pack = PACK_ALIASES.get(token, token)
            if pack not in known:
                raise ValueError(
                    f"unknown science pack {token!r}"
                    + _close_matches(token, sorted(known) + sorted(PACK_ALIASES))
                )
            allowed.add(pack)

        # A tech is researched iff its own packs are within `allowed` and all of
        # its prerequisites (transitively) are researched.  Trigger techs have
        # empty packs and are researchable whenever their prerequisites are.
        memo: dict[str, bool] = {}

        def ok(name: str) -> bool:
            if name in memo:
                return memo[name]
            memo[name] = False  # cycle guard
            tech = gd.techs.get(name)
            result = (
                tech is not None
                and set(tech.packs) <= allowed
                and all(ok(p) for p in tech.prerequisites)
            )
            memo[name] = result
            return result

        return frozenset(name for name in gd.techs if ok(name))

    @staticmethod
    def _closure_of_names(gd: GameData, names_csv: str) -> frozenset[str]:
        researched: set[str] = set()
        stack: list[str] = []
        for token in names_csv.split(","):
            token = token.strip()
            if not token:
                continue
            if token not in gd.techs:
                raise ValueError(f"unknown tech {token!r}" + _close_matches(token, list(gd.techs)))
            stack.append(token)
        while stack:
            name = stack.pop()
            if name in researched:
                continue
            researched.add(name)
            stack.extend(gd.techs[name].prerequisites)
        return frozenset(researched)

    # -- queries ---------------------------------------------------------

    def is_producible(self, item: str) -> bool:
        """Some unlocked recipe has this item (or fluid) among its results."""
        return item in self._producible

    def is_buildable(self, entity_name: str) -> bool:
        """Some unlocked recipe produces an item whose place_result is this entity."""
        item = self.gd.item_for_entity.get(entity_name)
        return item is not None and item in self._producible

    def hand_size(self, inserter_name: str) -> int:
        """Items per swing for this inserter under the researched capacity bonuses."""
        ins = self.gd.inserters[inserter_name]
        bulk = bool(ins.get("bulk") or ins.get("stack"))
        bonus = sum(
            (self.gd.techs[t].bulk_hand_bonus if bulk else self.gd.techs[t].hand_bonus)
            for t in self.researched
        )
        return 1 + bonus

    # -- kit ---------------------------------------------------------------

    def kit(self) -> plan.Kit:
        gd = self.gd

        belts = [name for name in gd.belts if self.is_buildable(name)]
        if not belts:
            raise ValueError("no transport belt is buildable under this tech state")
        belt = max(belts, key=lambda n: (gd.belts[n]["items_per_sec"], n))
        belt_speed = gd.belts[belt]["items_per_sec"]

        underground = self._matching_tier(gd.undergrounds, belt_speed, "underground belt")
        splitter = self._matching_tier(gd.splitters, belt_speed, "splitter")

        inserters = [
            name
            for name, ins in gd.inserters.items()
            if not ins["burner"] and ins["reach"] == 1 and self.is_buildable(name)
        ]
        if not inserters:
            raise ValueError("no electric inserter is buildable under this tech state")

        def inserter_key(name: str) -> tuple:
            pref = (
                INSERTER_PREFERENCE.index(name)
                if name in INSERTER_PREFERENCE
                else len(INSERTER_PREFERENCE)
            )
            return (-inserter_throughput(gd, name, self.hand_size(name)), pref, name)

        inserter = min(inserters, key=inserter_key)

        pole = next((p for p in POLE_PREFERENCE if self.is_buildable(p)), None)
        if pole is None:
            raise ValueError("no electric pole is buildable under this tech state")

        pipe = next(iter(gd.pipes["pipe"]))
        pipe_to_ground = next(iter(gd.pipes["pipe_to_ground"]))

        return plan.Kit(
            belt=belt,
            underground=underground,
            splitter=splitter,
            inserter=inserter,
            long_inserter=(
                "long-handed-inserter" if self.is_buildable("long-handed-inserter") else None
            ),
            pole=pole,
            pipe=pipe,
            pipe_to_ground=pipe_to_ground,
            requester_chest=("requester-chest" if self.is_buildable("requester-chest") else None),
            provider_chest=(
                "passive-provider-chest" if self.is_buildable("passive-provider-chest") else None
            ),
            belt_items_per_sec=belt_speed,
            underground_max_gap=gd.undergrounds[underground]["max_distance"] - 1,
            pipe_to_ground_max_gap=PIPE_TO_GROUND_MAX_GAP,
            inserter_items_per_sec=inserter_throughput(gd, inserter, self.hand_size(inserter)),
        )

    def _matching_tier(self, table: dict[str, dict], belt_speed: float, kind: str) -> str:
        buildable = [name for name in table if self.is_buildable(name)]
        exact = [n for n in buildable if table[n]["items_per_sec"] == belt_speed]
        if exact:
            return min(exact)
        slower = [n for n in buildable if table[n]["items_per_sec"] <= belt_speed]
        if slower:
            return max(slower, key=lambda n: (table[n]["items_per_sec"], n))
        raise ValueError(f"no {kind} is buildable under this tech state")
