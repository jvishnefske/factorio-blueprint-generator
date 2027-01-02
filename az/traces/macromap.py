"""Primitive mission steps as macro actions: behaviour-cloning labels for the policy head.

The policy head speaks the 108 macro actions of az/macro.py. A macro trace records the action
it played (label family ``L1_macro``). A compiler trace, and so every live GUI trace, records
primitive steps instead. Four kinds of primitive ARE a macro action on their own, and only those
are mapped; everything else (walks, placements, inserts, takes) is part of a composite macro
action that the step alone does not identify, and gets no label:

    mine_resource(resource, count)  -> mine(resource, nearest count the macro world offers)
    craft(item, count)              -> craft(item, nearest count offered for that item)
    research(tech)                  -> queue(tech)
    wait                            -> wait(nearest offered seconds to the game time it took)

The count and the seconds are snapped to the nearest option (a tie goes to the smaller one), so
the label is "the macro action closest to what the bot did", not an exact replay. A wait's
seconds are what the wait turned out to take, which the bot did not choose beforehand.

The derived 172-vector of a compiler trace carries no legality mask (az/traces/features.py), so
rows of this family get :data:`MAPPABLE` as their mask: the actions this mapping can produce.
"""

from __future__ import annotations

import numpy as np

from az import macro
from az.traces import labels as L

FAMILY_NAME = "L1_macro_mapped"
#: Waits longer than this many times the longest macro wait are not a macro wait at all.
MAX_WAIT_FACTOR = 1.5

_CRAFT_COUNTS = dict(macro.CRAFTS)


def nearest(options, value: float):
    """The option closest to `value`; the smaller one on a tie."""
    return min(options, key=lambda o: (abs(o - value), o))


def macro_action(step: dict) -> int | None:
    """The macro action id of one recorded primitive step, or None (not a macro on its own)."""
    kind = step.get("kind")
    params = step.get("params") or {}
    count = L._num(params.get("count"))
    if kind == "mine_resource":
        resource = params.get("resource")
        if resource in macro.RESOURCES and count is not None and count > 0:
            return macro.action_id("mine", resource, nearest(macro.MINE_COUNTS, count))
    elif kind == "craft":
        item = params.get("item")
        if item in _CRAFT_COUNTS and count is not None and count > 0:
            return macro.action_id("craft", item, nearest(_CRAFT_COUNTS[item], count))
    elif kind == "research":
        if params.get("tech") in macro.TECHS:
            return macro.action_id("queue", params["tech"])
    elif kind == "wait":
        t0, t1 = L._num(step.get("tick0")), L._num(step.get("tick1"))
        if t0 is not None and t1 is not None:
            seconds = (t1 - t0) / 60.0
            if 0 <= seconds <= MAX_WAIT_FACTOR * max(macro.WAIT_SECONDS):
                return macro.action_id("wait", "", nearest(macro.WAIT_SECONDS, seconds))
    return None


def mappable_mask() -> np.ndarray:
    """The actions :func:`macro_action` can produce (mine, craft, queue, wait)."""
    return np.array([a.kind in ("mine", "craft", "queue", "wait") for a in macro.ACTIONS])


MAPPABLE = mappable_mask()


def _family(trace, fam: L.Family) -> L.LabelSet:
    b = L._Builder(trace, fam)
    classes = tuple(f"macro-{j}" for j in range(macro.N_ACTIONS))
    if getattr(trace, "macro", None) is not None:
        return b.finish(classes=classes, why_empty="a macro trace has its own actions (L1_macro)")
    for i, st, k, snap in L._steps(trace):
        if st.get("status") != "verified":
            continue  # a step that did not happen is not a demonstration
        action = macro_action(st)
        if action is not None:
            b.add(i, st, k, action, snap)
    return b.finish(classes=classes, why_empty="no step maps to a macro action")


#: The label family (not in labels.FAMILIES: the epoch loop of docs/AZ-TRACES.md is unchanged;
#: az/traces/pretrain.py hands it to the signal test itself).
FAMILY = L.Family(
    FAMILY_NAME,
    1,
    "the macro action a primitive step amounts to (mine, craft, queue, wait)",
    "class",
    (),
    _family,
)


def coverage(trace) -> dict:
    """How much of a trace the mapping labels: steps, verified steps, mapped steps per kind."""
    steps = list(trace.steps)
    mapped: dict[str, int] = {}
    for st in steps:
        if st.get("status") == "verified" and macro_action(st) is not None:
            mapped[st["kind"]] = mapped.get(st["kind"], 0) + 1
    return {
        "steps": len(steps),
        "verified": sum(1 for st in steps if st.get("status") == "verified"),
        "mapped": sum(mapped.values()),
        "mapped_by_kind": dict(sorted(mapped.items())),
    }
