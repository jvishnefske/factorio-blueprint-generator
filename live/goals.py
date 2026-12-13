"""The run's milestones as goals: what must be true, not how to get there.

A :class:`Goal` is a name, a description and a predicate - a list of
:class:`Term` clauses over the state the sensors and the simulator can read
(``WorldView``: researched techs, inventory, entities with their recipe and
contents, cumulative production, rockets launched, the tick). *How* a goal is
reached stays in ``live/compiler.py``.

The order of the goals is not chosen by hand. Each term names the techs,
items and entities it is about; :class:`Requirements` expands those through
the game's own graph (``factorio_bot/data/game-data.json``: tech
prerequisites, research unit costs, trigger techs, the tech that unlocks each
recipe, the machine each recipe is made in, recipe ingredients, the drill or
pump that extracts each resource, the tech that unlocks each GUI shortcut)
into everything reaching the goal needs. Goal G **requires** goal H when one
of those needs is something H's predicate *asserts*:

* a tech H asserts researched (literally, or through a shortcut it asserts),
* an item H asserts produced at a rate, or stocked in at least the amount
  needed,
* an entity H asserts built.

The requirements form a DAG; :func:`goal_order` is its topological order with
a stated tie-break (among goals whose prerequisites are all placed, the lowest
milestone number goes first) and :func:`explain` gives, for every edge, the
chain of game-data facts that forces it.

Edges come in three strengths, added strongest first:

1. **implied** - a tech G needs that H asserts researched, or an item G needs
   at a sustained rate that H asserts produced at a rate. G's predicate
   cannot hold without that clause of H's holding. A cycle among implied
   edges is an error (:class:`CycleError`).
2. **supply** - a finite amount of an item (research packs, a trigger's
   count, a building's ingredients) that H's predicate produces at a rate.
3. **delivery** - a finite amount H's predicate holds in stock, or an entity
   H's predicate has built.

A supply or delivery edge is kept unless it would close a cycle with the
edges already kept; then G's own needs already include how to make the item
and the edge is reported, not kept. That is how the bootstrap reads: M3
needs red packs, but the only goal that automates them, M5, needs M3's
`automation`, so M3 makes its packs by hand (the recipe is hand-craftable).

``python -m live.goals`` prints the DAG with the reasons.
"""

from __future__ import annotations

import math
from collections import deque
from dataclasses import dataclass, field
from functools import cached_property

from factorio_bot.gamedata import GameData
from live.mission import Check, Verdict, WorldView

INF = math.inf

#: The WorldView fields both backends populate: SimWorld.observe() and the
#: live Backend.observe() (memory reader + autosave oracle). ``status`` is not
#: here on purpose - the game computes entity status and never stores it (R2).
SENSOR_FIELDS = frozenset(
    {
        "inventory",
        "entities.name",
        "entities.recipe",
        "entities.contents",
        "researched",
        "production",
        "rockets_launched",
        "tick",
    }
)

#: The rate a rate goal has to sustain, as a share of plan ("within 15%").
RATE_SLACK = 0.85
#: Planned science rates (packs/s) when no factory plan is given; the
#: compiler's own fallbacks for ``plan.pack_rates``.
DEFAULT_RATES = {
    "automation-science-pack": 0.3,
    "logistic-science-pack": 0.3,
    "chemical-science-pack": 0.2,
}
#: How a ``built(family=...)`` clause reads.
FAMILY_NAMES = {
    "drills": "a mining drill",
    "generators": "an electric generator",
    "labs": "a lab",
    "furnaces": "a furnace",
}
#: Built entities a stamped blueprint must have produced (ROADMAP R5).
BLUEPRINT_ENTITIES = 50


class GoalError(ValueError):
    """A goal names something the game data does not have."""


class CycleError(GoalError):
    """The hard requirements between goals form a cycle."""

    def __init__(self, cycle: list[str], reasons: list[str]):
        self.cycle = cycle
        self.reasons = reasons
        super().__init__("goal requirements form a cycle: " + " -> ".join(cycle))


# -- predicates ------------------------------------------------------------------


@dataclass(frozen=True)
class Term:
    """One clause of a goal predicate, with the sensor fields it reads.

    Kinds and args:

    * ``researched``: ``tech``
    * ``shortcut``: ``shortcut`` (a GUI shortcut the game gates behind a tech)
    * ``stocked``: ``item``, ``count`` (inventory plus entity contents)
    * ``bom``: ``item`` (the item itself, or the full ingredient list of its recipe)
    * ``rate``: ``item``, ``per_s``, ``window`` (seconds), ``slack``
    * ``built``: one of ``entity`` / ``family`` (a game-data table: "labs",
      "generators", "drills", "furnaces") / ``recipe`` (a machine set to it),
      and ``count``
    * ``blueprint``: ``entities`` (stamped entities standing at their tiles)
    * ``launched``: ``count``
    """

    kind: str
    args: dict = field(default_factory=dict, hash=False, compare=False)
    key: tuple = ()

    READS = {
        "researched": ("researched",),
        "shortcut": ("researched",),
        "stocked": ("inventory", "entities.contents"),
        "bom": ("inventory", "entities.contents"),
        "rate": ("production", "tick"),
        "built": ("entities.name", "entities.recipe"),
        "blueprint": ("entities.name",),
        "launched": ("rockets_launched",),
    }

    @property
    def reads(self) -> frozenset[str]:
        return frozenset(self.READS[self.kind])

    def describe(self) -> str:
        a = self.args
        if self.kind == "researched":
            return f"`{a['tech']}` researched"
        if self.kind == "shortcut":
            return f"the `{a['shortcut']}` shortcut unlocked"
        if self.kind == "stocked":
            return f">= {a['count']:g} `{a['item']}` held (inventory or chests)"
        if self.kind == "bom":
            return f"a `{a['item']}` or its full bill of materials held"
        if self.kind == "rate":
            return (
                f"`{a['item']}` produced at >= {a['slack']:.0%} of {a['per_s']:g}/s "
                f"over {a['window'] / 60:g} min"
            )
        if self.kind == "built":
            if a.get("entity"):
                what = f"`{a['entity']}`"
            elif a.get("recipe"):
                what = f"a machine set to `{a['recipe']}`"
            else:
                what = FAMILY_NAMES.get(a["family"], f"one of `{a['family']}`")
            return f"{what} built" + (f" (x{a['count']})" if a.get("count", 1) > 1 else "")
        if self.kind == "blueprint":
            return f"a stamped blueprint's {a['entities']} entities standing at their tiles"
        if self.kind == "launched":
            return f">= {a['count']} rocket launched"
        raise GoalError(f"unknown term kind {self.kind!r}")


def _term(kind: str, **args) -> Term:
    return Term(kind=kind, args=args, key=(kind, tuple(sorted(args.items()))))


def researched(tech: str) -> Term:
    return _term("researched", tech=tech)


def shortcut(name: str) -> Term:
    return _term("shortcut", shortcut=name)


def stocked(item: str, count: float) -> Term:
    return _term("stocked", item=item, count=count)


def bom(item: str) -> Term:
    return _term("bom", item=item)


def rate(item: str, per_s: float, window: float = 600.0, slack: float = RATE_SLACK) -> Term:
    return _term("rate", item=item, per_s=per_s, window=window, slack=slack)


def built(
    entity: str | None = None,
    family: str | None = None,
    recipe: str | None = None,
    count: int = 1,
) -> Term:
    if sum(x is not None for x in (entity, family, recipe)) != 1:
        raise GoalError("built() takes exactly one of entity / family / recipe")
    args = {"count": count}
    for k, v in (("entity", entity), ("family", family), ("recipe", recipe)):
        if v is not None:
            args[k] = v
    return _term("built", **args)


def blueprint_built(entities: int = BLUEPRINT_ENTITIES) -> Term:
    return _term("blueprint", entities=entities)


def launched(count: int = 1) -> Term:
    return _term("launched", count=count)


@dataclass(frozen=True)
class Goal:
    name: str  # "M1".."M10"
    title: str
    description: str
    terms: tuple[Term, ...]

    @property
    def number(self) -> int:
        return int(self.name[1:])

    @property
    def reads(self) -> frozenset[str]:
        return frozenset().union(*(t.reads for t in self.terms))

    def predicate(self) -> str:
        return "; ".join(t.describe() for t in self.terms)


# -- the goals ----------------------------------------------------------------------


def _ingredient_rate(gd: GameData, product: str, per_s: float, want: str, _depth=0) -> float:
    """Units/s of `want` that `per_s` of `product` consumes, down its recipe tree."""
    if product == want:
        return per_s
    if _depth > 12:
        return 0.0
    rec = _req(gd).recipe_for(product)
    if rec is None:
        return 0.0
    crafts = per_s / (rec.result_amount(product) or 1)
    return sum(
        _ingredient_rate(gd, ing.name, crafts * ing.amount, want, _depth + 1)
        for ing in rec.ingredients
    )


def milestone_goals(gd: GameData, rates: dict[str, float] | None = None) -> dict[str, Goal]:
    """M1..M10 as goals. `rates` are the planned science rates (packs/s)."""
    r = {**DEFAULT_RATES, **(rates or {})}
    red, green, blue = (
        r["automation-science-pack"],
        r["logistic-science-pack"],
        r["chemical-science-pack"],
    )
    goals = [
        Goal(
            "M1",
            "Verified action primitives",
            "Every primitive (walk, chop, craft, place, rotate, insert, take, mine, smelt) "
            "has run once and been read back; the state it leaves is a furnace set to iron "
            "plates and the plates it made.",
            (built(recipe="iron-plate"), stocked("iron-plate", 8)),
        ),
        Goal(
            "M2",
            "First plates, unattended",
            "A mining drill is built and 100 iron plates have been made and are held.",
            (built(family="drills"), stocked("iron-plate", 100)),
        ),
        Goal(
            "M3",
            "Electric power and the first research",
            "Electricity, a lab, and the first two lab technologies researched. A lab only "
            "works when powered, so the research finishing is the proof the power is online "
            "(entity status itself is not readable).",
            (
                built(family="generators"),
                built(family="labs"),
                researched("automation"),
                researched("electric-mining-drill"),
            ),
        ),
        Goal(
            "M4",
            "Blueprint pipeline",
            "A planner string imported as a blueprint, stamped as ghosts, and built by "
            "construction robots at the right tiles.",
            (
                shortcut("import-string"),
                built(entity="roboport"),
                stocked("construction-robot", 1),
                blueprint_built(),
            ),
        ),
        Goal(
            "M5",
            "Red science automated at the planned rate",
            "Automation science packs made by machines at the planned rate for 10 minutes.",
            (built(recipe="automation-science-pack"), rate("automation-science-pack", red)),
        ),
        Goal(
            "M6",
            "Green science at the planned rate, sustained",
            "Logistic science packs made by machines at the planned rate over a 30-minute soak.",
            (
                built(recipe="logistic-science-pack"),
                rate("logistic-science-pack", green, window=1800.0),
            ),
        ),
        Goal(
            "M7",
            "Oil products at the planned rate",
            "Oil processing researched; plastic and sulfur produced at the rate blue science "
            "needs.",
            (
                researched("oil-processing"),
                rate(
                    "plastic-bar",
                    _ingredient_rate(gd, "chemical-science-pack", blue, "plastic-bar"),
                ),
                rate("sulfur", _ingredient_rate(gd, "chemical-science-pack", blue, "sulfur")),
            ),
        ),
        Goal(
            "M8",
            "Blue science automated at the planned rate",
            "Chemical science packs made by machines at the planned rate for 10 minutes.",
            (built(recipe="chemical-science-pack"), rate("chemical-science-pack", blue)),
        ),
        Goal(
            "M9",
            "Rocket silo researched, its materials stocked",
            "`rocket-silo` researched and the silo (or its full bill of materials) on hand.",
            (researched("rocket-silo"), bom("rocket-silo")),
        ),
        Goal(
            "M10",
            "Rocket launched",
            "A rocket has left the silo.",
            (launched(1),),
        ),
    ]
    return {g.name: g for g in goals}


# -- the game's requirement graph ---------------------------------------------------


@dataclass(frozen=True)
class Link:
    """One step of a requirement chain, citing the tech or recipe behind it."""

    text: str
    tech: str | None = None
    recipe: str | None = None


Fact = tuple[str, str]  # ("tech" | "item" | "entity", name)


@dataclass
class Need:
    fact: Fact
    amount: float  # the largest single need on one chain (a lower bound); INF = sustained
    chain: tuple[Link, ...]


class Requirements:
    """Expands goal terms into everything they need, from the game data alone.

    Where the game offers several ways to make an item, the cheapest is taken:
    a recipe enabled at the start, else the one whose unlocking tech has the
    fewest prerequisites (ties: the recipe named after the item, then by
    name). Raw resources are mined (by hand if the character can mine the
    category, else by the cheapest drill that can); water comes from an
    offshore pump. A recipe that consumes something made from its own product
    (emptying a barrel) is never chosen.
    """

    def __init__(self, gd: GameData, planet: str = "nauvis"):
        self.gd = gd
        self.planet_resources = (
            gd.planet_resources(planet) if planet in gd.planets else frozenset(gd.resources)
        )
        self.unlocked_by: dict[str, list[str]] = {}
        for tech in gd.techs.values():
            for rec in tech.unlocks:
                self.unlocked_by.setdefault(rec, []).append(tech.name)
        self._closure: dict[str, frozenset[str]] = {}
        self._recipe: dict[str, object] = {}

    # -- tech graph -------------------------------------------------------

    def closure(self, tech: str) -> frozenset[str]:
        """`tech` and every tech it transitively needs."""
        if tech not in self._closure:
            seen: set[str] = set()
            stack = [tech]
            while stack:
                t = stack.pop()
                if t in seen:
                    continue
                seen.add(t)
                stack.extend(self.gd.techs[t].prerequisites)
            self._closure[tech] = frozenset(seen)
        return self._closure[tech]

    def unlock_tech(self, recipe: str) -> str | None:
        """The cheapest tech that unlocks `recipe` (None when enabled at the start)."""
        rec = self.gd.recipes[recipe]
        if rec.enabled:
            return None
        techs = self.unlocked_by.get(recipe, [])
        if not techs:
            return None
        return min(techs, key=lambda t: (len(self.closure(t)), t))

    def _cost(self, recipe: str) -> int:
        tech = self.unlock_tech(recipe)
        if tech is None:
            return 0 if self.gd.recipes[recipe].enabled else 10**6
        return len(self.closure(tech))

    # -- items -------------------------------------------------------------

    def is_raw(self, item: str) -> bool:
        return item in self.planet_resources or any(
            p["fluid"] == item for p in self.gd.offshore_pumps.values()
        )

    def recipe_for(self, item: str):
        """The cheapest recipe making `item`, or None for raw resources."""
        if item in self._recipe:
            return self._recipe[item]
        rec = None
        if not self.is_raw(item):
            cands = [
                r
                for r in self.gd.producers.get(item, [])
                if not any(self._makes_from(ing.name, item) for ing in r.ingredients)
            ]
            if cands:
                rec = min(cands, key=lambda r: (self._cost(r.name), r.name != item, r.name))
        self._recipe[item] = rec
        return rec

    def _makes_from(self, ingredient: str, product: str) -> bool:
        """True when every recipe for `ingredient` consumes `product` (a barrel)."""
        prods = self.gd.producers.get(ingredient, [])
        return bool(prods) and all(any(i.name == product for i in r.ingredients) for r in prods)

    def machine_for(self, category: str) -> str | None:
        """The cheapest entity crafting `category`; None when the character can."""
        if category in self.gd.character.crafting_categories:
            return None
        cands = [m.name for m in self.gd.machines.values() if category in m.categories]
        cands += [n for n, s in self.gd.silos.items() if category in s["categories"]]
        cands = [c for c in cands if c in self.gd.item_for_entity]
        if not cands:
            return None
        return min(cands, key=lambda e: (self._item_cost(self.gd.item_for_entity[e]), e))

    def _item_cost(self, item: str) -> int:
        rec = self.recipe_for(item)
        return self._cost(rec.name) if rec else 0

    def extractor_for(self, resource: str, sustained: bool = False) -> str | None:
        """What extracts a raw resource: None (by hand), a drill, or a pump.

        Hand mining covers a finite amount of a solid the character can mine;
        a sustained rate of it takes a drill.
        """
        for name, pump in sorted(self.gd.offshore_pumps.items()):
            if pump["fluid"] == resource:
                return name
        minable = self.gd.minables.get(resource)
        cat = minable.category if minable else "basic-solid"
        if cat in self.gd.character.mining_categories and not sustained:
            return None
        drills = [n for n, d in self.gd.drills.items() if cat in d.get("resource_categories", [])]
        drills = [d for d in drills if d in self.gd.item_for_entity]
        if not drills:
            return None
        return min(drills, key=lambda e: (self._item_cost(self.gd.item_for_entity[e]), e))

    def family(self, family: str) -> list[str]:
        """Entity names in a game-data table ("labs", "generators", "drills", "furnaces")."""
        if family == "furnaces":
            names = [m.name for m in self.gd.machines.values() if m.kind == "furnace"]
        elif family in ("labs", "generators", "drills", "silos", "offshore_pumps"):
            names = list(getattr(self.gd, family))
        else:
            raise GoalError(f"unknown entity family {family!r}")
        return sorted(n for n in names if n in self.gd.item_for_entity)

    def cheapest_entity(self, names: list[str]) -> str:
        return min(names, key=lambda e: (self._item_cost(self.gd.item_for_entity[e]), e))

    def machines_for_recipe(self, recipe: str) -> list[str]:
        cat = self.gd.recipes[recipe].category
        names = [m.name for m in self.gd.machines.values() if cat in m.categories]
        names += [n for n, s in self.gd.silos.items() if cat in s["categories"]]
        return sorted(names)

    # -- expansion ---------------------------------------------------------

    def children(self, fact: Fact, amount: float) -> list[tuple[Fact, float, Link]]:
        """What `fact` directly needs, each with the game-data link that says so."""
        kind, name = fact
        gd = self.gd
        out: list[tuple[Fact, float, Link]] = []
        if kind == "tech":
            tech = gd.techs[name]
            for p in tech.prerequisites:
                out.append((("tech", p), 0, Link(f"tech `{name}` has prerequisite `{p}`", tech=p)))
            if tech.unit_ingredients:
                lab = self.cheapest_entity(self.family("labs"))
                out.append(
                    (("entity", lab), 1, Link(f"`{name}` is researched in {_a(lab)}", tech=name))
                )
            for pack, per_unit in tech.unit_ingredients:
                n = (tech.unit_count or 0) * per_unit or INF
                out.append(
                    (
                        ("item", pack),
                        n,
                        Link(f"`{name}` research costs {n:g} `{pack}`", tech=name),
                    )
                )
            trig = tech.trigger
            if trig and trig["type"] == "craft-item":
                out.append(
                    (
                        ("item", trig["item"]),
                        trig["count"],
                        Link(
                            f"`{name}` is researched by crafting {trig['count']} `{trig['item']}`",
                            tech=name,
                        ),
                    )
                )
            elif trig and trig["type"] == "mine-entity":
                ext = self.extractor_for(trig["entity"])
                if ext:
                    out.append(
                        (
                            ("entity", ext),
                            1,
                            Link(
                                f"`{name}` is researched by mining `{trig['entity']}`, "
                                f"which takes {_a(ext)}",
                                tech=name,
                            ),
                        )
                    )
            elif trig and trig["type"] == "build-entity":
                out.append(
                    (
                        ("entity", trig["entity"]),
                        1,
                        Link(f"`{name}` is researched by building `{trig['entity']}`", tech=name),
                    )
                )
            return out
        if kind == "entity":
            info = gd.entities.get(name)
            if info is not None and info.energy == "electric":
                gen = self.cheapest_entity(self.family("generators"))
                rec = self.recipe_for(gd.item_for_entity[gen])
                out.append(
                    (
                        ("entity", gen),
                        1,
                        Link(
                            f"`{name}` runs on electricity, made by {_a(gen)}",
                            recipe=rec.name if rec else None,
                        ),
                    )
                )
            item = gd.item_for_entity.get(name)
            if item:
                rec = self.recipe_for(item)
                out.append(
                    (
                        ("item", item),
                        amount,
                        Link(
                            f"`{name}` is placed from the item `{item}`",
                            recipe=rec.name if rec else None,
                        ),
                    )
                )
            return out
        # an item
        if self.is_raw(name):
            ext = self.extractor_for(name, sustained=amount == INF)
            if ext:
                how = "at a sustained rate " if amount == INF else ""
                out.append(
                    (("entity", ext), 1, Link(f"raw `{name}` is extracted {how}by {_a(ext)}"))
                )
            return out
        rec = self.recipe_for(name)
        if rec is None:
            return out
        tech = self.unlock_tech(rec.name)
        if tech:
            out.append(
                (
                    ("tech", tech),
                    0,
                    Link(
                        f"recipe `{rec.name}` is unlocked by `{tech}`", tech=tech, recipe=rec.name
                    ),
                )
            )
        machine = self.machine_for(rec.category)
        if machine:
            out.append(
                (
                    ("entity", machine),
                    1,
                    Link(
                        f"recipe `{rec.name}` ({rec.category}) is made in {_a(machine)}",
                        recipe=rec.name,
                    ),
                )
            )
        crafts = amount / (rec.result_amount(name) or 1) if amount else 0
        if crafts not in (0, INF):
            crafts = math.ceil(crafts)
        for ing in rec.ingredients:
            n = crafts * ing.amount if crafts else 0
            out.append(
                (
                    ("item", ing.name),
                    n,
                    Link(
                        f"recipe `{rec.name}` takes {_qty(n)}`{ing.name}`",
                        recipe=rec.name,
                    ),
                )
            )
        return out

    def term_roots(self, term: Term) -> list[tuple[Fact, float, Link]]:
        """The facts a term is directly about (what it needs to be true)."""
        a, gd = term.args, self.gd
        if term.kind == "researched":
            self._check("tech", a["tech"])
            return [
                (("tech", a["tech"]), 0, Link(f"goal: `{a['tech']}` researched", tech=a["tech"]))
            ]
        if term.kind == "shortcut":
            tech = self.shortcut_tech(a["shortcut"])
            return [
                (
                    ("tech", tech),
                    0,
                    Link(f"the `{a['shortcut']}` shortcut is locked until `{tech}`", tech=tech),
                )
            ]
        if term.kind == "stocked":
            self._check("item", a["item"])
            return [(("item", a["item"]), a["count"], Link(f"goal: {a['count']:g} `{a['item']}`"))]
        if term.kind == "bom":
            self._check("item", a["item"])
            rec = self.recipe_for(a["item"])
            return [
                (
                    ("item", i.name),
                    i.amount,
                    Link(
                        f"goal: the `{rec.name}` bill of materials, {i.amount:g} `{i.name}`",
                        recipe=rec.name,
                    ),
                )
                for i in rec.ingredients
            ]
        if term.kind == "rate":
            self._check("item", a["item"])
            return [(("item", a["item"]), INF, Link(f"goal: `{a['item']}` at a sustained rate"))]
        if term.kind == "built":
            ent = self.built_entity(term)
            return [(("entity", ent), a["count"], Link(f"goal: {_a(ent)} built"))]
        if term.kind == "blueprint":
            tech = self.shortcut_tech("import-string")
            return [
                (
                    ("tech", tech),
                    0,
                    Link(f"importing a blueprint string is locked until `{tech}`", tech=tech),
                ),
                (
                    ("item", "construction-robot"),
                    1,
                    Link("ghosts are built by a `construction-robot`", recipe="construction-robot"),
                ),
            ]
        if term.kind == "launched":
            silo = sorted(gd.silos)[0]
            part = gd.silos[silo]["fixed_recipe"]
            parts = gd.silos[silo]["rocket_parts_required"]
            return [
                (("entity", silo), 1, Link(f"a launch needs {_a(silo)}")),
                (
                    ("item", part),
                    parts,
                    Link(f"a rocket is {parts} `{part}` (recipe `{part}`)", recipe=part),
                ),
            ]
        raise GoalError(f"unknown term kind {term.kind!r}")

    def _check(self, kind: str, name: str) -> None:
        table = self.gd.techs if kind == "tech" else self.gd.items
        if name not in table and name not in self.gd.fluids:
            raise GoalError(f"unknown {kind} {name!r}")

    def shortcut_tech(self, name: str) -> str:
        entry = self.gd.shortcuts.get(name)
        if not entry or not entry.get("technology"):
            raise GoalError(f"shortcut {name!r} has no unlocking technology in the game data")
        return entry["technology"]

    def built_entity(self, term: Term) -> str:
        """The entity a ``built`` term stands for in the requirement graph."""
        a = term.args
        if a.get("entity"):
            if a["entity"] not in self.gd.item_for_entity:
                raise GoalError(f"unknown entity {a['entity']!r}")
            return a["entity"]
        if a.get("family"):
            return self.cheapest_entity(self.family(a["family"]))
        rec = self.gd.recipes.get(a["recipe"])
        if rec is None:
            raise GoalError(f"unknown recipe {a['recipe']!r}")
        machine = self.machine_for(rec.category)
        if machine is None:
            # hand-craftable: "a machine set to it" means an assembler
            machine = self.cheapest_entity(
                [m for m in self.machines_for_recipe(rec.name) if m in self.gd.item_for_entity]
            )
        return machine

    def needs(self, terms: tuple[Term, ...]) -> dict[Fact, Need]:
        """Every fact the terms need, with the largest single amount and its chain.

        A breadth-first walk, so a fact's chain is the first (shortest) one that
        reached it, unless a later chain needs a larger amount of it: then the
        fact is walked again and that chain is kept. A chain never revisits a
        fact, so cycles in the graph cannot loop the walk.
        """
        found: dict[Fact, Need] = {}
        queue: deque[tuple[Fact, float, tuple[Link, ...], frozenset[Fact]]] = deque()
        for term in terms:
            for fact, amount, link in self.term_roots(term):
                queue.append((fact, amount, (link,), frozenset()))
        while queue:
            fact, amount, chain, path = queue.popleft()
            have = found.get(fact)
            if have is not None and amount <= have.amount:
                continue
            found[fact] = Need(fact, amount, chain)
            for child, n, link in self.children(fact, amount):
                if child in path or child == fact:
                    continue
                queue.append((child, n, (*chain, link), path | {fact}))
        return found

    def provides(self, terms: tuple[Term, ...]) -> dict[Fact, float]:
        """What a predicate asserts, with amounts (INF for a sustained rate)."""
        out: dict[Fact, float] = {}

        def put(fact: Fact, n: float) -> None:
            out[fact] = max(out.get(fact, 0), n)

        for t in terms:
            a = t.args
            if t.kind == "researched":
                put(("tech", a["tech"]), INF)
            elif t.kind == "shortcut":
                put(("tech", self.shortcut_tech(a["shortcut"])), INF)
            elif t.kind == "stocked":
                put(("item", a["item"]), a["count"])
            elif t.kind == "bom":
                # The parts *are* the item, not a store of each ingredient.
                put(("item", a["item"]), 1)
            elif t.kind == "rate":
                put(("item", a["item"]), INF)
            elif t.kind == "built":
                put(("entity", self.built_entity(t)), a["count"])
            elif t.kind == "launched":
                put(("rockets", "launched"), a["count"])
        return out


def _qty(n: float) -> str:
    if n == INF:
        return "a steady flow of "
    return f"{n:g} " if n else ""


def _a(name: str) -> str:
    return ("an" if name[0] in "aeiou" else "a") + f" `{name}`"


_REQS: dict[int, Requirements] = {}


def _req(gd: GameData) -> Requirements:
    if id(gd) not in _REQS:
        _REQS[id(gd)] = Requirements(gd)
    return _REQS[id(gd)]


# -- the goal DAG ------------------------------------------------------------------

IMPLIED, SUPPLY, DELIVERY = 0, 1, 2
STRENGTHS = ("implied", "supply", "delivery")


def _strength(fact: Fact, need: float, have: float) -> int:
    if fact[0] == "tech":
        return IMPLIED
    if fact[0] == "item" and have == INF:
        return IMPLIED if need == INF else SUPPLY
    return DELIVERY


@dataclass(frozen=True)
class Reason:
    """Why `src` must come before `dst`: a fact `dst` needs that `src` asserts."""

    src: str
    dst: str
    fact: Fact
    amount: float
    provided: float
    chain: tuple[Link, ...]
    strength: int  # IMPLIED, SUPPLY or DELIVERY

    @property
    def kind(self) -> str:
        return STRENGTHS[self.strength]

    def cites(self) -> list[str]:
        """The techs and recipes this reason rests on."""
        out = []
        for link in self.chain:
            if link.tech:
                out.append(f"tech:{link.tech}")
            if link.recipe:
                out.append(f"recipe:{link.recipe}")
        return out

    def text(self) -> str:
        kind, name = self.fact
        what = {"tech": "researched", "item": "asserts", "entity": "has built"}[kind]
        if kind == "item":
            have = "at a sustained rate" if self.provided == INF else f"{self.provided:g}"
            need = (
                ""
                if not self.amount
                else (" (sustained)" if self.amount == INF else f" (>= {self.amount:g} needed)")
            )
            tail = f"{self.src} produces `{name}` {have}{need}"
        else:
            tail = f"{self.src} {what} `{name}`"
        steps = " -> ".join(link.text for link in self.chain)
        return f"{steps} => {tail}"


@dataclass
class GoalGraph:
    gd: GameData
    goals: dict[str, Goal]
    reasons: dict[tuple[str, str], list[Reason]]  # kept edges
    skipped: dict[tuple[str, str], list[Reason]]  # would close a cycle: met inside dst
    order: list[str]

    @cached_property
    def prerequisites(self) -> dict[str, list[str]]:
        pre: dict[str, list[str]] = {g: [] for g in self.goals}
        for src, dst in self.reasons:
            pre[dst].append(src)
        return {g: sorted(p, key=_num) for g, p in pre.items()}

    def edges(self) -> list[tuple[str, str]]:
        return sorted(self.reasons, key=lambda e: (_num(e[1]), _num(e[0])))

    def reduced_edges(self) -> list[tuple[str, str]]:
        """The edges not implied by a longer path (transitive reduction)."""
        reach = {g: self.ancestors(g) for g in self.goals}
        keep = []
        for src, dst in self.edges():
            via = [p for p in self.prerequisites[dst] if p != src and src in reach[p]]
            if not via:
                keep.append((src, dst))
        return keep

    def ancestors(self, goal: str) -> set[str]:
        seen: set[str] = set()
        stack = list(self.prerequisites[goal])
        while stack:
            g = stack.pop()
            if g not in seen:
                seen.add(g)
                stack.extend(self.prerequisites[g])
        return seen

    def best_reason(self, src: str, dst: str) -> Reason:
        """The strongest reason for an edge: by strength, then the shortest chain."""
        return min(self.reasons[(src, dst)], key=lambda r: (r.strength, len(r.chain), r.fact))

    def strength(self, src: str, dst: str) -> int:
        return self.best_reason(src, dst).strength


def _num(name: str) -> int:
    return int(name[1:])


def build_graph(gd: GameData, goals: dict[str, Goal] | None = None) -> GoalGraph:
    """Derive the requirement DAG between goals and topologically sort it."""
    goals = goals or milestone_goals(gd)
    req = _req(gd)
    provides = {g: req.provides(goal.terms) for g, goal in goals.items()}
    needs = {g: req.needs(goal.terms) for g, goal in goals.items()}

    candidates: dict[tuple[str, str], list[Reason]] = {}
    for dst in sorted(goals, key=_num):
        for fact, need in sorted(needs[dst].items()):
            if fact in provides[dst]:
                continue  # the goal makes this itself
            for src in sorted(goals, key=_num):
                if src == dst or fact not in provides[src]:
                    continue
                have = provides[src][fact]
                if fact[0] == "item" and have != INF and have < need.amount:
                    continue  # a stock too small to cover the need
                candidates.setdefault((src, dst), []).append(
                    Reason(
                        src,
                        dst,
                        fact,
                        need.amount,
                        have,
                        need.chain,
                        _strength(fact, need.amount, have),
                    )
                )

    def best(pair) -> int:
        return min(r.strength for r in candidates[pair])

    kept: dict[tuple[str, str], list[Reason]] = {}
    skipped: dict[tuple[str, str], list[Reason]] = {}
    for pair in sorted(candidates, key=lambda p: (best(p), _num(p[1]), _num(p[0]))):
        src, dst = pair
        if best(pair) == IMPLIED:
            kept[pair] = candidates[pair]
            continue
        _check_acyclic(goals, kept)  # implied edges first, and they must not cycle
        if _reaches(kept, dst, src):
            skipped[pair] = candidates[pair]  # would close a cycle: met inside dst
        else:
            kept[pair] = candidates[pair]
    _check_acyclic(goals, kept)
    return GoalGraph(gd, goals, kept, skipped, _toposort(goals, kept))


def _reaches(edges, start: str, target: str) -> bool:
    """Is there a path start -> ... -> target over `edges`?"""
    nxt: dict[str, list[str]] = {}
    for src, dst in edges:
        nxt.setdefault(src, []).append(dst)
    seen, stack = set(), [start]
    while stack:
        g = stack.pop()
        if g == target:
            return True
        if g not in seen:
            seen.add(g)
            stack.extend(nxt.get(g, []))
    return False


def _check_acyclic(goals, edges) -> None:
    nxt: dict[str, list[str]] = {g: [] for g in goals}
    for src, dst in edges:
        nxt[src].append(dst)
    color: dict[str, int] = {}
    stack_path: list[str] = []

    def visit(g: str) -> None:
        color[g] = 1
        stack_path.append(g)
        for h in sorted(nxt[g], key=_num):
            if color.get(h) == 1:
                cycle = stack_path[stack_path.index(h) :] + [h]
                reasons = [
                    f"{a} -> {b}: " + "; ".join(r.text() for r in edges[(a, b)][:1])
                    for a, b in zip(cycle, cycle[1:], strict=False)
                ]
                raise CycleError(cycle, reasons)
            if h not in color:
                visit(h)
        stack_path.pop()
        color[g] = 2

    for g in sorted(goals, key=_num):
        if g not in color:
            visit(g)


def _toposort(goals, edges) -> list[str]:
    """Kahn's algorithm; tie-break: the lowest milestone number goes first."""
    indeg = {g: 0 for g in goals}
    nxt: dict[str, list[str]] = {g: [] for g in goals}
    for src, dst in edges:
        indeg[dst] += 1
        nxt[src].append(dst)
    ready = sorted((g for g, d in indeg.items() if d == 0), key=_num)
    order = []
    while ready:
        g = ready.pop(0)
        order.append(g)
        for h in nxt[g]:
            indeg[h] -= 1
            if indeg[h] == 0:
                ready.append(h)
        ready.sort(key=_num)
    if len(order) != len(goals):
        _check_acyclic(goals, edges)  # raises with the cycle
    return order


_GRAPH: dict[int, GoalGraph] = {}


def graph(gd: GameData | None = None) -> GoalGraph:
    """The milestone DAG for `gd` (the shipped game data by default), cached."""
    if gd is None:
        from factorio_bot import gamedata

        gd = gamedata.load()
    if id(gd) not in _GRAPH:
        _GRAPH[id(gd)] = build_graph(gd)
    return _GRAPH[id(gd)]


def goal_order(through: str | None = None, gd: GameData | None = None) -> list[str]:
    """The derived milestone order, up to and including `through` (all by default)."""
    order = graph(gd).order
    if through is None:
        return list(order)
    if through not in order:
        raise GoalError(f"unknown milestone {through!r}; known: {order}")
    return order[: order.index(through) + 1]


def explain(goal: str, gd: GameData | None = None) -> list[str]:
    """For each prerequisite of `goal`, the requirement chain that forces it."""
    g = graph(gd)
    if goal not in g.goals:
        raise GoalError(f"unknown milestone {goal!r}")
    lines = []
    for src in g.prerequisites[goal]:
        r = g.best_reason(src, goal)
        tag = f" [{r.kind}]"
        lines.append(f"{src} -> {goal}{tag}: {r.text()}")
    for (src, dst), rs in sorted(g.skipped.items()):
        if dst == goal:
            r = min(rs, key=lambda r: (r.strength, len(r.chain), r.fact))
            rec = _req(g.gd).recipe_for(r.fact[1]) if r.fact[0] == "item" else None
            how = (
                f" by hand (recipe `{rec.name}` is hand-craftable)"
                if rec is not None and g.gd.hand_craftable(rec.name)
                else " itself"
            )
            lines.append(
                f"(not an edge) {src} -> {goal} [{r.kind}]: {goal} needs `{r.fact[1]}` "
                f"({r.chain[-1].text}), but {src} already requires {goal}, so {goal} makes "
                f"it{how}"
            )
    return lines


# -- predicates over game state -----------------------------------------------------


def _held(view: WorldView, item: str) -> int:
    """Inventory plus every observed entity's contents.

    In the simulator every connected chest is a window onto one shared bus,
    so with several connected chests this counts the bus more than once; the
    live game's chests are separate and the sum is exact.
    """
    n = view.count(item)
    for e in view.entities:
        if e.contents:
            n += int(e.contents.get(item, 0))
    return n


def evaluate_term(
    term: Term,
    after: WorldView,
    before: WorldView | None = None,
    gd: GameData | None = None,
    blueprint: list[tuple[str, float, float]] | None = None,
) -> Check:
    """Evaluate one predicate clause against observed state."""
    a = term.args
    if term.kind in ("researched", "shortcut"):
        tech = (
            a["tech"] if term.kind == "researched" else _req(_gd(gd)).shortcut_tech(a["shortcut"])
        )
        if after.researched is None:
            return Check(Verdict.UNKNOWN, "research state not observable")
        ok = tech in after.researched
        return Check(Verdict.PASS if ok else Verdict.FAIL, f"{tech} researched: {ok}")
    if term.kind == "stocked":
        n = _held(after, a["item"])
        ok = n >= a["count"]
        return Check(Verdict.PASS if ok else Verdict.FAIL, f"{a['item']}: {n} held")
    if term.kind == "bom":
        if _held(after, a["item"]) >= 1:
            return Check(Verdict.PASS, f"{a['item']} held")
        placed = _gd(gd).items.get(a["item"], {}).get("place_result")
        if placed and any(e.name == placed for e in after.entities):
            return Check(Verdict.PASS, f"{placed} placed")
        rec = _req(_gd(gd)).recipe_for(a["item"])
        short = [
            f"{i.name} {_held(after, i.name)}/{i.amount:g}"
            for i in rec.ingredients
            if _held(after, i.name) < i.amount
        ]
        return Check(Verdict.FAIL if short else Verdict.PASS, "short: " + ", ".join(short))
    if term.kind == "rate":
        if before is None or after.production is None or before.production is None:
            return Check(Verdict.UNKNOWN, "needs production counters at both ends of the window")
        if after.tick is None or before.tick is None:
            return Check(Verdict.UNKNOWN, "needs the tick at both ends of the window")
        elapsed = (after.tick - before.tick) / 60.0
        if elapsed < a["window"]:
            return Check(Verdict.UNKNOWN, f"window not elapsed ({elapsed:.0f}/{a['window']:g} s)")
        made = after.production.get(a["item"], 0) - before.production.get(a["item"], 0)
        want = a["per_s"] * elapsed * a["slack"]
        ok = made >= want
        return Check(
            Verdict.PASS if ok else Verdict.FAIL, f"{a['item']}: {made:g} in {elapsed:.0f}s"
        )
    if term.kind == "built":
        req = _req(_gd(gd))
        if a.get("entity"):
            hits = [e for e in after.entities if e.name == a["entity"]]
        elif a.get("family"):
            names = set(req.family(a["family"]))
            hits = [e for e in after.entities if e.name in names]
        else:
            names = set(req.machines_for_recipe(a["recipe"]))
            hits = [e for e in after.entities if e.name in names and e.recipe == a["recipe"]]
        ok = len(hits) >= a["count"]
        return Check(Verdict.PASS if ok else Verdict.FAIL, f"{len(hits)} found")
    if term.kind == "blueprint":
        if blueprint is None:
            return Check(Verdict.UNKNOWN, "no stamped blueprint to compare against")
        standing = sum(1 for name, x, y in blueprint if after.entity_at(x, y, 0.6, name))
        ok = standing >= a["entities"]
        return Check(Verdict.PASS if ok else Verdict.FAIL, f"{standing} standing")
    if term.kind == "launched":
        if after.rockets_launched is None:
            return Check(Verdict.UNKNOWN, "launch count not observable")
        ok = after.rockets_launched >= a["count"]
        return Check(Verdict.PASS if ok else Verdict.FAIL, f"{after.rockets_launched} launched")
    raise GoalError(f"unknown term kind {term.kind!r}")


def evaluate(
    goal: Goal,
    after: WorldView,
    before: WorldView | None = None,
    gd: GameData | None = None,
    blueprint: list[tuple[str, float, float]] | None = None,
) -> Check:
    """Is the goal's predicate true? PASS only when every clause passes."""
    checks = [evaluate_term(t, after, before, gd, blueprint) for t in goal.terms]
    detail = "; ".join(
        f"{t.describe()}: {c.detail}" for t, c in zip(goal.terms, checks, strict=True)
    )
    if any(c.verdict == Verdict.FAIL for c in checks):
        return Check(Verdict.FAIL, detail)
    if any(c.verdict == Verdict.UNKNOWN for c in checks):
        return Check(Verdict.UNKNOWN, detail)
    return Check(Verdict.PASS, detail)


def _gd(gd: GameData | None) -> GameData:
    if gd is not None:
        return gd
    from factorio_bot import gamedata

    return gamedata.load()


# -- printing ------------------------------------------------------------------------


def render(gd: GameData | None = None) -> str:
    g = graph(gd)
    lines = ["Goals (derived order: " + ", ".join(g.order) + ")", ""]
    for name in g.order:
        goal = g.goals[name]
        pre = ", ".join(g.prerequisites[name]) or "none"
        lines.append(f"{name}  {goal.title}")
        lines.append(f"    predicate: {goal.predicate()}")
        lines.append(f"    requires:  {pre}")
        for line in explain(name, gd):
            lines.append(f"      {line}")
        lines.append("")
    lines.append("Transitive reduction: " + ", ".join(f"{a}->{b}" for a, b in g.reduced_edges()))
    lines.append(
        "Tie-break: among goals whose prerequisites are all placed, the lowest number first."
    )
    return "\n".join(lines)


if __name__ == "__main__":
    print(render())
