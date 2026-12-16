"""Which map seed an epoch uses, by a recorded deterministic rule.

* The seed stream is ``random.Random(MASTER)``: draw d is ``1 + randrange(10**7)``. Nothing
  else enters the rule, so the same ledger, code and offline screen always give the same seed.
* Epoch k takes the first draw that is not held out, was not used by an earlier epoch and
  passes the offline playability screen (az/traces/feasibility.py). Every draw looked at,
  accepted or not, is returned with its reason so the epoch ledger can record it BEFORE
  the epoch starts.
* ``HELD_OUT`` is a fixed list from a second stream with the same screen; those seeds are
  never trained on (a test and the signal module both refuse an overlap).
"""

from __future__ import annotations

import random
from collections.abc import Callable, Iterator

MASTER = "az-traces-seed-stream-v1"
HELD_OUT_MASTER = "az-traces-heldout-stream-v1"
SEED_SPACE = 10**7

#: The held-out seeds: the first draws of HELD_OUT_MASTER that pass the screen, derived by
#: ``heldout_from_stream(6, screen)`` with the offline screen of 2026-12-15 and frozen here so
#: that a changed screen cannot move them.
HELD_OUT: tuple[int, ...] = (7940352, 3615044, 2688415, 1338112, 1149434, 8538615)

#: A screen answers (ok, reason) for a seed.
Screen = Callable[[int], tuple[bool, str]]


def stream(master: str = MASTER) -> Iterator[int]:
    """The infinite deterministic seed stream."""
    rng = random.Random(master)
    while True:
        yield 1 + rng.randrange(SEED_SPACE)


def choose(
    used: set[int] | frozenset[int],
    screen: Screen,
    *,
    master: str = MASTER,
    held_out: tuple[int, ...] | None = None,
    max_draws: int = 200,
) -> tuple[int, list[dict]]:
    """The next epoch seed and every draw examined on the way.

    `used` are the seeds of earlier epochs. Draws that are held out, already used or repeated
    are skipped with that reason; the rest are screened. Raises if `max_draws` draws find none."""
    held = HELD_OUT if held_out is None else held_out
    draws: list[dict] = []
    seen: set[int] = set()
    for index, seed in zip(range(max_draws), stream(master), strict=False):
        if seed in held:
            draws.append({"draw": index, "seed": seed, "accepted": False, "reason": "held out"})
        elif seed in used or seed in seen:
            draws.append({"draw": index, "seed": seed, "accepted": False, "reason": "already used"})
        else:
            ok, why = screen(seed)
            draws.append({"draw": index, "seed": seed, "accepted": ok, "reason": why})
            if ok:
                return seed, draws
        seen.add(seed)
    raise RuntimeError(f"no acceptable seed in {max_draws} draws of {master!r}")


def heldout_from_stream(
    n: int, screen: Screen, max_draws: int = 500
) -> tuple[list[int], list[dict]]:
    """The first `n` screened seeds of the held-out stream (how ``HELD_OUT`` was derived)."""
    out: list[int] = []
    draws: list[dict] = []
    seen: set[int] = set()
    for index, seed in zip(range(max_draws), stream(HELD_OUT_MASTER), strict=False):
        if seed in seen:
            continue
        seen.add(seed)
        ok, why = screen(seed)
        draws.append({"draw": index, "seed": seed, "accepted": ok, "reason": why})
        if ok:
            out.append(seed)
            if len(out) == n:
                return out, draws
    raise RuntimeError(f"only {len(out)} acceptable seeds in {max_draws} draws")


def disjoint(train_seeds, heldout_seeds) -> bool:
    return not (set(train_seeds) & set(heldout_seeds))
