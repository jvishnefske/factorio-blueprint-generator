"""The mission IR: what the compiler emits and the engine executes.

A mission is a flat, ordered list of :class:`Step` s. Every step carries its
own *verification contract*:

- ``require``: conditions that must already hold before the step runs, and
- ``expect``: conditions that must hold afterwards — the read-back check.

Conditions are data, not closures, so a whole mission round-trips through
JSON. That matters for three reasons: the compiler's output can be inspected
and diffed without a game, a run can resume from a journal written by an
earlier process, and the *same* contract is checked against the live memory
reader and against the offline simulator (live/simworld.py), so a mission
that passes in the simulator is testing the same predicates the live bot will.

Verification is deliberately **tri-state** (:class:`Verdict`): a condition can
pass, fail, or be *unknown* — e.g. ``researched`` when no research reader is
attached, or ``entity_contains`` when an entity's inventory could not be
decoded. The engine never treats unknown as success (live/engine.py); the
roadmap's rule is that a silent success is never accepted, and an
unverifiable step is not a verified step.

Coordinates are always entity **centers** in world tiles, the same convention
the memory reader (live/state.py) and the oracle report, so a condition can be
checked against either without conversion. Mapping a center to the cursor tile
a placement click needs is the live backend's job (live/actions.py).
"""

from __future__ import annotations

import json
import math
from dataclasses import asdict, dataclass, field, replace
from enum import StrEnum
from pathlib import Path

# -- verdicts ------------------------------------------------------------------


class Verdict(StrEnum):
    """Outcome of checking one condition against the world."""

    PASS = "pass"
    FAIL = "fail"
    UNKNOWN = "unknown"  # the world could not answer; never counted as success


@dataclass(frozen=True)
class Check:
    verdict: Verdict
    detail: str = ""

    def __bool__(self) -> bool:  # only PASS is truthy
        return self.verdict is Verdict.PASS

    def as_dict(self) -> dict:
        return {"verdict": self.verdict.value, "detail": self.detail}


def _ok(detail: str = "") -> Check:
    return Check(Verdict.PASS, detail)


def _no(detail: str) -> Check:
    return Check(Verdict.FAIL, detail)


def _dunno(detail: str) -> Check:
    return Check(Verdict.UNKNOWN, detail)


# -- the observed world --------------------------------------------------------


@dataclass
class EntitySpec:
    """One observed entity. ``None`` fields mean "not observable", not "absent"."""

    name: str
    x: float
    y: float
    direction: int | None = None
    recipe: str | None = None
    contents: dict[str, int] | None = None  # merged inventories, None if undecoded
    fuel: dict[str, int] | None = None
    status: str | None = None

    def as_dict(self) -> dict:
        return asdict(self)


@dataclass
class WorldView:
    """Everything a verification pass may look at, from either backend.

    ``researched``/``rockets_launched``/``production`` are ``None`` when the
    backend cannot observe them, which makes the conditions that need them
    return :data:`Verdict.UNKNOWN` instead of quietly passing.
    """

    x: float = 0.0
    y: float = 0.0
    tick: int | None = None
    inventory: dict[str, int] = field(default_factory=dict)
    entities: list[EntitySpec] = field(default_factory=list)
    researched: frozenset[str] | None = None
    researching: str | None = None
    #: Technologies waiting behind the one being researched, in order.
    research_queue: tuple[str, ...] = ()
    rockets_launched: int | None = None
    production: dict[str, float] | None = None  # cumulative items produced

    # -- queries used by conditions -------------------------------------

    def count(self, item: str) -> int:
        return int(self.inventory.get(item, 0))

    def entities_at(
        self, x: float, y: float, tol: float = 0.6, name: str | None = None
    ) -> list[EntitySpec]:
        """Observed entities whose center is within `tol` tiles of (x, y)."""
        hits = [
            e
            for e in self.entities
            if (name is None or e.name == name) and math.hypot(e.x - x, e.y - y) <= tol
        ]
        return sorted(hits, key=lambda e: math.hypot(e.x - x, e.y - y))

    def entity_at(self, x: float, y: float, tol: float = 0.6, name: str | None = None):
        hits = self.entities_at(x, y, tol, name)
        return hits[0] if hits else None

    def holds(self, x: float, y: float, item: str, tol: float = 0.6) -> int | None:
        """How many of `item` the entity at (x, y) holds, fuel included.

        The larger of the two pools, not their sum: live, ``contents`` is
        everything the entity holds and ``fuel`` the part of it that is fuel
        (state.entity_contents), while the sim keeps them apart. Summed, a
        live boiler with 34 coal read 68 (run-20261214-044820, m5-0364) and
        a top-up to 40 would have put nothing in.
        None when there is no entity there or its inventories are not observed.
        """
        hit = self.entity_at(x, y, tol)
        if hit is None:
            return None
        pools = [p for p in (hit.contents, hit.fuel) if p is not None]
        if not pools:
            return None
        return int(max(p.get(item, 0) for p in pools))

    def as_dict(self) -> dict:
        return {
            "x": self.x,
            "y": self.y,
            "tick": self.tick,
            "inventory": dict(self.inventory),
            "entities": [e.as_dict() for e in self.entities],
            "researched": sorted(self.researched) if self.researched is not None else None,
            "researching": self.researching,
            "research_queue": list(self.research_queue),
            "rockets_launched": self.rockets_launched,
            "production": self.production,
        }


# -- conditions ----------------------------------------------------------------


@dataclass(frozen=True)
class Condition:
    """A data-only predicate over a :class:`WorldView` (and optionally a prior one)."""

    kind: str
    args: dict = field(default_factory=dict)

    def as_dict(self) -> dict:
        return {"kind": self.kind, "args": dict(self.args)}

    @classmethod
    def from_dict(cls, data: dict) -> Condition:
        return cls(kind=data["kind"], args=dict(data.get("args", {})))

    def describe(self) -> str:
        args = ", ".join(f"{k}={v!r}" for k, v in sorted(self.args.items()))
        return f"{self.kind}({args})"


def has_item(item: str, at_least: int) -> Condition:
    return Condition("has_item", {"item": item, "at_least": at_least})


def item_delta(item: str, at_least: int | None = None, at_most: int | None = None) -> Condition:
    args: dict = {"item": item}
    if at_least is not None:
        args["at_least"] = at_least
    if at_most is not None:
        args["at_most"] = at_most
    return Condition("item_delta", args)


def entity_at(
    name: str,
    x: float,
    y: float,
    tol: float = 0.6,
    direction: int | None = None,
    recipe: str | None = None,
) -> Condition:
    args: dict = {"name": name, "x": x, "y": y, "tol": tol}
    if direction is not None:
        args["direction"] = direction
    if recipe is not None:
        args["recipe"] = recipe
    return Condition("entity_at", args)


def no_entity_at(x: float, y: float, tol: float = 0.6, name: str | None = None) -> Condition:
    args: dict = {"x": x, "y": y, "tol": tol}
    if name is not None:
        args["name"] = name
    return Condition("no_entity_at", args)


def entity_recipe(
    x: float, y: float, recipe: str, tol: float = 0.6, product: str | None = None
) -> Condition:
    """The machine at (x, y) runs `recipe`.

    A furnace has no recipe of its own: it adopts one from the ore it is fed
    and drops it again once the ore is used up. With `product` given, a
    furnace that reads no recipe but holds that product has adopted the
    recipe and finished - in fast mode (game.speed = N) 8 ore are smelted
    before the bot looks (run-20261212-200208, m1-0021).
    """
    args = {"x": x, "y": y, "recipe": recipe, "tol": tol}
    if product is not None:
        args["product"] = product
    return Condition("entity_recipe", args)


def entity_contains(
    x: float, y: float, item: str, at_least: int, tol: float = 0.6, product: str | None = None
) -> Condition:
    """The entity at (x, y) holds `at_least` of `item`.

    With `product` given, what the machine has already made of `item` counts
    too: ore fed to a furnace is smelted while the bot looks - at
    game.speed=10 four copper ore are plates within two wall seconds
    (run-20261212-201444, m3-0104) - and a furnace holding plates and no ore
    was fed all the same.
    """
    args = {"x": x, "y": y, "item": item, "at_least": at_least, "tol": tol}
    if product is not None:
        args["product"] = product
    return Condition("entity_contains", args)


def researched(tech: str) -> Condition:
    return Condition("researched", {"tech": tech})


def researching(tech: str) -> Condition:
    return Condition("researching", {"tech": tech})


def near(x: float, y: float, tol: float = 1.5) -> Condition:
    return Condition("near", {"x": x, "y": y, "tol": tol})


def rockets_launched(at_least: int = 1) -> Condition:
    return Condition("rockets_launched", {"at_least": at_least})


def produced(item: str, at_least: float) -> Condition:
    return Condition("produced", {"item": item, "at_least": at_least})


def production_delta(item: str, at_least: float) -> Condition:
    """How much of `item` was produced since the step started.

    Paired with a ``wait`` step this is a *rate* check: "did the factory make
    N of these within the step's timeout", which is how the roadmap's
    "within 15% of plan" exit tests are expressed.
    """
    return Condition("production_delta", {"item": item, "at_least": at_least})


# -- the evaluator -------------------------------------------------------------


def _check_has_item(cond: Condition, after: WorldView, _before) -> Check:
    item, want = cond.args["item"], cond.args["at_least"]
    got = after.count(item)
    if got >= want:
        return _ok(f"{item}={got}>={want}")
    return _no(f"{item}={got}<{want}")


def _check_item_delta(cond: Condition, after: WorldView, before: WorldView | None) -> Check:
    item = cond.args["item"]
    if before is None:
        return _dunno(f"no before-view for {item} delta")
    delta = after.count(item) - before.count(item)
    lo, hi = cond.args.get("at_least"), cond.args.get("at_most")
    if lo is not None and delta < lo:
        return _no(f"{item} delta {delta:+d} < {lo:+d}")
    if hi is not None and delta > hi:
        return _no(f"{item} delta {delta:+d} > {hi:+d}")
    return _ok(f"{item} delta {delta:+d}")


def _check_entity_at(cond: Condition, after: WorldView, _before) -> Check:
    name, x, y = cond.args["name"], cond.args["x"], cond.args["y"]
    tol = cond.args.get("tol", 0.6)
    hit = after.entity_at(x, y, tol, name)
    if hit is None:
        other = after.entity_at(x, y, tol)
        extra = f" (found {other.name} instead)" if other else ""
        return _no(f"no {name} within {tol} of ({x}, {y}){extra}")
    want_dir = cond.args.get("direction")
    if want_dir is not None:
        if hit.direction is None:
            return _dunno(f"{name} at ({hit.x}, {hit.y}) reports no direction")
        if hit.direction != want_dir:
            return _no(f"{name} direction {hit.direction} != {want_dir}")
    want_recipe = cond.args.get("recipe")
    if want_recipe is not None and hit.recipe != want_recipe:
        return _no(f"{name} recipe {hit.recipe!r} != {want_recipe!r}")
    return _ok(f"{name} at ({hit.x}, {hit.y})")


def _check_no_entity_at(cond: Condition, after: WorldView, _before) -> Check:
    """Nothing (or nothing called `name`) stands there. A stump is what a
    felled tree leaves and the character is not "there", so without a name
    neither counts."""
    x, y = cond.args["x"], cond.args["y"]
    tol = cond.args.get("tol", 0.6)
    name = cond.args.get("name")
    hits = [
        e
        for e in after.entities_at(x, y, tol, name)
        if name is not None or (e.name != "character" and not e.name.endswith("-stump"))
    ]
    hit = hits[0] if hits else None
    if hit is None:
        return _ok(f"nothing within {tol} of ({x}, {y})")
    return _no(f"{hit.name} still at ({hit.x}, {hit.y})")


def _check_entity_recipe(cond: Condition, after: WorldView, _before) -> Check:
    x, y, recipe = cond.args["x"], cond.args["y"], cond.args["recipe"]
    hit = after.entity_at(x, y, cond.args.get("tol", 0.6))
    if hit is None:
        return _no(f"no entity within {cond.args.get('tol', 0.6)} of ({x}, {y})")
    if hit.recipe == recipe:
        return _ok(f"{hit.name} recipe={recipe}")
    product = cond.args.get("product")
    if product and hit.recipe is None:
        made = sum((p or {}).get(product, 0) for p in (hit.contents, hit.fuel))
        if made > 0:
            return _ok(f"{hit.name} finished {recipe}: holds {product}={made}, recipe cleared")
    return _no(f"{hit.name} recipe {hit.recipe!r} != {recipe!r}")


def _check_entity_contains(cond: Condition, after: WorldView, _before) -> Check:
    x, y, item, want = (cond.args["x"], cond.args["y"], cond.args["item"], cond.args["at_least"])
    hit = after.entity_at(x, y, cond.args.get("tol", 0.6))
    if hit is None:
        return _no(f"no entity within {cond.args.get('tol', 0.6)} of ({x}, {y})")
    pools = [p for p in (hit.contents, hit.fuel) if p is not None]
    if not pools:
        return _dunno(f"{hit.name} inventory not observable")
    got = sum(p.get(item, 0) for p in pools)
    if got >= want:
        return _ok(f"{hit.name} holds {item}={got}>={want}")
    product = cond.args.get("product")
    if product:
        made = sum(p.get(product, 0) for p in pools)
        if got + made >= want:
            return _ok(f"{hit.name} holds {item}={got} and {product}={made} made of it")
        return _no(f"{hit.name} holds {item}={got} and {product}={made}, <{want}")
    return _no(f"{hit.name} holds {item}={got}<{want}")


def _check_researched(cond: Condition, after: WorldView, _before) -> Check:
    tech = cond.args["tech"]
    if after.researched is None:
        return _dunno(f"research state not observable ({tech})")
    if tech in after.researched:
        return _ok(f"{tech} researched")
    return _no(f"{tech} not researched")


def _check_researching(cond: Condition, after: WorldView, _before) -> Check:
    tech = cond.args["tech"]
    if after.researching is None and after.researched is None:
        return _dunno(f"research state not observable ({tech})")
    if after.researching == tech:
        return _ok(f"researching {tech}")
    if after.researched is not None and tech in after.researched:
        return _ok(f"{tech} already researched")
    if tech in after.research_queue:
        return _ok(f"{tech} queued behind {after.researching!r}")
    return _no(f"current research is {after.researching!r}, not {tech!r}")


def _check_near(cond: Condition, after: WorldView, _before) -> Check:
    x, y = cond.args["x"], cond.args["y"]
    tol = cond.args.get("tol", 1.5)
    dist = math.hypot(after.x - x, after.y - y)
    if dist <= tol:
        return _ok(f"{dist:.2f} <= {tol} from ({x}, {y})")
    return _no(f"{dist:.2f} > {tol} from ({x}, {y})")


def _check_rockets_launched(cond: Condition, after: WorldView, _before) -> Check:
    want = cond.args.get("at_least", 1)
    if after.rockets_launched is None:
        return _dunno("launch count not observable")
    if after.rockets_launched >= want:
        return _ok(f"{after.rockets_launched} launched")
    return _no(f"{after.rockets_launched} launched < {want}")


def _check_production_delta(cond: Condition, after: WorldView, before: WorldView | None) -> Check:
    item, want = cond.args["item"], cond.args["at_least"]
    if after.production is None:
        return _dunno(f"production stats not observable ({item})")
    if before is None or before.production is None:
        return _dunno(f"no baseline production for {item}")
    delta = after.production.get(item, 0.0) - before.production.get(item, 0.0)
    if delta >= want:
        return _ok(f"made {delta:g} {item} (wanted {want:g})")
    return _no(f"made {delta:g} {item} < {want:g}")


def _check_produced(cond: Condition, after: WorldView, _before) -> Check:
    item, want = cond.args["item"], cond.args["at_least"]
    if after.production is None:
        return _dunno(f"production stats not observable ({item})")
    got = after.production.get(item, 0.0)
    if got >= want:
        return _ok(f"produced {item}={got:g}>={want:g}")
    return _no(f"produced {item}={got:g}<{want:g}")


CONDITION_CHECKS = {
    "has_item": _check_has_item,
    "item_delta": _check_item_delta,
    "entity_at": _check_entity_at,
    "no_entity_at": _check_no_entity_at,
    "entity_recipe": _check_entity_recipe,
    "entity_contains": _check_entity_contains,
    "researched": _check_researched,
    "researching": _check_researching,
    "near": _check_near,
    "rockets_launched": _check_rockets_launched,
    "produced": _check_produced,
    "production_delta": _check_production_delta,
}

CONDITION_REQUIRED_ARGS = {
    "has_item": ("item", "at_least"),
    "item_delta": ("item",),
    "entity_at": ("name", "x", "y"),
    "no_entity_at": ("x", "y"),
    "entity_recipe": ("x", "y", "recipe"),
    "entity_contains": ("x", "y", "item", "at_least"),
    "researched": ("tech",),
    "researching": ("tech",),
    "near": ("x", "y"),
    "rockets_launched": (),
    "produced": ("item", "at_least"),
    "production_delta": ("item", "at_least"),
}


def evaluate(cond: Condition, after: WorldView, before: WorldView | None = None) -> Check:
    """Check one condition. Unknown kinds are UNKNOWN, never an accidental pass."""
    fn = CONDITION_CHECKS.get(cond.kind)
    if fn is None:
        return _dunno(f"unknown condition kind {cond.kind!r}")
    try:
        return fn(cond, after, before)
    except KeyError as exc:  # malformed condition: report, do not crash a run
        return _dunno(f"{cond.kind} missing arg {exc}")


def evaluate_all(
    conds: list[Condition], after: WorldView, before: WorldView | None = None
) -> tuple[Verdict, list[tuple[Condition, Check]]]:
    """Worst verdict over `conds` (FAIL > UNKNOWN > PASS) plus every result.

    An empty condition list is UNKNOWN: a step that claims nothing verified
    nothing.
    """
    results = [(c, evaluate(c, after, before)) for c in conds]
    if not results:
        return Verdict.UNKNOWN, results
    verdicts = {check.verdict for _, check in results}
    if Verdict.FAIL in verdicts:
        return Verdict.FAIL, results
    if Verdict.UNKNOWN in verdicts:
        return Verdict.UNKNOWN, results
    return Verdict.PASS, results


# -- steps ---------------------------------------------------------------------

#: Every action the engine knows how to ask a backend to perform. The backend
#: implements one method per kind (``do_<kind>``); see live/actions.py (live
#: game) and live/simworld.py (offline simulator).
STEP_KINDS = {
    "walk": ("x", "y"),
    "craft": ("item", "count"),
    "place": ("entity", "x", "y"),
    "rotate": ("x", "y"),
    "mine": ("x", "y"),
    "mine_resource": ("resource", "count"),
    "insert": ("x", "y", "item"),
    "take": ("x", "y", "item"),
    "set_recipe": ("x", "y", "recipe"),
    "research": ("tech",),
    "stamp": ("blueprint", "x", "y"),
    "launch": ("x", "y"),
    "wait": (),
    "checkpoint": ("name",),
}

ON_FAIL = ("abort", "continue", "skip_to_checkpoint")


@dataclass(frozen=True)
class Step:
    """One verified action: what to do, what must hold first, what must change.

    ``retries`` is how many extra attempts the engine makes when the read-back
    fails; ``timeout`` bounds a ``wait`` step (and the backend's own patience
    for the rest). ``on_fail`` decides what a definitively failed step does to
    the run.
    """

    id: str
    kind: str
    params: dict = field(default_factory=dict)
    require: list[Condition] = field(default_factory=list)
    expect: list[Condition] = field(default_factory=list)
    retries: int = 2
    timeout: float = 60.0
    on_fail: str = "abort"
    note: str = ""
    milestone: str = ""

    def as_dict(self) -> dict:
        return {
            "id": self.id,
            "kind": self.kind,
            "params": dict(self.params),
            "require": [c.as_dict() for c in self.require],
            "expect": [c.as_dict() for c in self.expect],
            "retries": self.retries,
            "timeout": self.timeout,
            "on_fail": self.on_fail,
            "note": self.note,
            "milestone": self.milestone,
        }

    @classmethod
    def from_dict(cls, data: dict) -> Step:
        return cls(
            id=data["id"],
            kind=data["kind"],
            params=dict(data.get("params", {})),
            require=[Condition.from_dict(c) for c in data.get("require", [])],
            expect=[Condition.from_dict(c) for c in data.get("expect", [])],
            retries=data.get("retries", 2),
            timeout=data.get("timeout", 60.0),
            on_fail=data.get("on_fail", "abort"),
            note=data.get("note", ""),
            milestone=data.get("milestone", ""),
        )

    def describe(self) -> str:
        args = ", ".join(f"{k}={v!r}" for k, v in sorted(self.params.items()) if k != "blueprint")
        if "blueprint" in self.params:
            args += f", blueprint={len(self.params['blueprint'])}ch"
        return f"{self.id} {self.kind}({args})"

    def with_params(self, **changes) -> Step:
        return replace(self, params={**self.params, **changes})


# -- missions ------------------------------------------------------------------


class MissionError(ValueError):
    """A mission that cannot be executed as written."""


@dataclass
class Mission:
    name: str
    steps: list[Step] = field(default_factory=list)
    meta: dict = field(default_factory=dict)

    def __len__(self) -> int:
        return len(self.steps)

    def __iter__(self):
        return iter(self.steps)

    def index_of(self, step_id: str) -> int:
        for i, step in enumerate(self.steps):
            if step.id == step_id:
                return i
        raise KeyError(step_id)

    def milestones(self) -> list[str]:
        """Distinct milestone tags, in the order they first appear."""
        return list(dict.fromkeys(s.milestone for s in self.steps if s.milestone))

    def slice(self, milestone: str) -> Mission:
        steps = [s for s in self.steps if s.milestone == milestone]
        return Mission(name=f"{self.name}:{milestone}", steps=steps, meta=dict(self.meta))

    def validate(self) -> None:
        """Reject a mission the engine could not honestly execute.

        The strict rule worth having here: every step must carry at least one
        expectation. Without one the engine would report a silent success,
        which the roadmap forbids.
        """
        seen: set[str] = set()
        for step in self.steps:
            if step.id in seen:
                raise MissionError(f"duplicate step id {step.id!r}")
            seen.add(step.id)
            if step.kind not in STEP_KINDS:
                raise MissionError(f"{step.id}: unknown step kind {step.kind!r}")
            for key in STEP_KINDS[step.kind]:
                if key not in step.params:
                    raise MissionError(f"{step.id}: {step.kind} needs param {key!r}")
            if not step.expect:
                raise MissionError(f"{step.id}: no expectation — nothing would be verified")
            if step.on_fail not in ON_FAIL:
                raise MissionError(f"{step.id}: unknown on_fail {step.on_fail!r}")
            for cond in [*step.require, *step.expect]:
                if cond.kind not in CONDITION_CHECKS:
                    raise MissionError(f"{step.id}: unknown condition {cond.kind!r}")
                for key in CONDITION_REQUIRED_ARGS[cond.kind]:
                    if key not in cond.args:
                        raise MissionError(f"{step.id}: {cond.kind} needs arg {key!r}")

    def as_dict(self) -> dict:
        return {
            "name": self.name,
            "meta": dict(self.meta),
            "steps": [s.as_dict() for s in self.steps],
        }

    @classmethod
    def from_dict(cls, data: dict) -> Mission:
        return cls(
            name=data["name"],
            steps=[Step.from_dict(s) for s in data.get("steps", [])],
            meta=dict(data.get("meta", {})),
        )

    def to_json(self, indent: int | None = 2) -> str:
        return json.dumps(self.as_dict(), indent=indent, sort_keys=False)

    @classmethod
    def from_json(cls, text: str) -> Mission:
        return cls.from_dict(json.loads(text))

    def save(self, path: Path | str) -> Path:
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(self.to_json())
        return path

    @classmethod
    def load(cls, path: Path | str) -> Mission:
        return cls.from_json(Path(path).read_text())

    def describe(self) -> str:
        lines = [f"mission {self.name} ({len(self.steps)} steps)"]
        current = None
        for step in self.steps:
            if step.milestone != current:
                current = step.milestone
                lines.append(f"-- {current or 'untagged'} --")
            lines.append(f"  {step.describe()}")
            for cond in step.expect:
                lines.append(f"      expect {cond.describe()}")
        return "\n".join(lines)


def concat(name: str, missions: list[Mission], meta: dict | None = None) -> Mission:
    """One mission from several, keeping step order and rejecting id clashes."""
    steps: list[Step] = []
    for mission in missions:
        steps.extend(mission.steps)
    out = Mission(name=name, steps=steps, meta=meta or {})
    out.validate()
    return out
