"""Plans a trace can be recorded from, and how the scripted one is perturbed.

Three plan kinds (``header.plan.kind``):

* ``compiler``  - the mission compiler's own M1..M3 plan, played step by step (live/lan.py);
* ``scripted``  - az/guide.py's reference macro plan, played through the real environment;
* ``perturbed`` - the reference plan with seeded edits (``perturb``): a different amount in
  some action, an extra short wait, a dropped optional action. Every edit is listed in the
  header, so a trace says exactly how it differs from the scripted plan.
"""

from __future__ import annotations

import random

from az import macro

#: Kinds whose amount (``b``) has several legal sizes; an edit moves it to a neighbour.
RESIZABLE = ("mine", "craft", "fuel_pairs", "fuel_boiler", "load", "wait")
#: Actions that may be dropped without making the plan illegal for good (the agent skips
#: an action that stays illegal and counts it).
DROPPABLE = ("wait", "fuel_boiler", "fuel_pairs")


def _variants(kind: str, a: str) -> list[int]:
    return sorted(act.b for act in macro.ACTIONS if act.kind == kind and act.a == a)


def _maybe_resize(act, pos: int, rng: random.Random) -> tuple[int, dict] | None:
    sizes = _variants(act.kind, act.a)
    if len(sizes) <= 1:
        return None
    i = sizes.index(act.b)
    j = max(0, min(len(sizes) - 1, i + rng.choice((-1, 1))))
    if j == i:
        return None
    new = macro.action_id(act.kind, act.a, sizes[j])
    edit = {
        "at": pos,
        "op": "resize",
        "from": act.label(),
        "to": macro.ACTIONS[new].label(),
    }
    return new, edit


def perturb(
    actions: list[int],
    seed: int,
    p_resize: float = 0.08,
    p_wait: float = 0.05,
    p_drop: float = 0.02,
) -> tuple[list[int], list[dict]]:
    """A seeded edit of a macro plan: (new actions, the list of edits made).

    The defaults are small on purpose: in the stand-in game about half of the plans edited at
    this strength still finish and half fail, which is the spread a learner needs; at 0.3
    almost none finish."""
    rng = random.Random(seed)
    out: list[int] = []
    edits: list[dict] = []
    for pos, aid in enumerate(actions):
        act = macro.ACTIONS[aid]
        if rng.random() < p_wait:
            wait = macro.action_id("wait", "", rng.choice((5, 10, 20)))
            out.append(wait)
            edits.append({"at": pos, "op": "insert", "label": macro.ACTIONS[wait].label()})
        if act.kind in DROPPABLE and rng.random() < p_drop:
            edits.append({"at": pos, "op": "drop", "label": act.label()})
            continue
        if act.kind in RESIZABLE and rng.random() < p_resize:
            resized = _maybe_resize(act, pos, rng)
            if resized is not None:
                out.append(resized[0])
                edits.append(resized[1])
                continue
        out.append(aid)
    return out, edits
