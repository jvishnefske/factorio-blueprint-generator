"""Cheap inserts: spend wall seconds, not presses, on moving items into a machine.

Insert steps are a quarter of step time live (run-20261214-124344), and the
cost is the exact count: one Z press per item with a memory read-back after
each. Where a little more than asked is harmless (fuel, ore, plates, anything
the plan tops up) the amount only has to land in ``[want, want + slack]``, and
a stack or a half-stack transfer gets there in one or two presses.

``plan`` is a greedy rule of a few lines for the stack in hand: no search, no
press-count minimisation. The driver runs the ops, reads the inventory once,
and re-plans only if the result fell outside the tolerance.
"""

from __future__ import annotations

STACK = "stack"  # ctrl+left click: the whole held stack goes in
HALF = "half"  # ctrl+right click: half of the held stack goes in
DROP = "drop"  # the drop key: one item per press
MAX_HALVES = 2


def default_slack(want: int, held: int) -> int:
    """Items past `want` that do no harm: min(want, half the stack in hand)."""
    return max(0, min(want, held // 2))


def plan(want: int, held: int, slack: int, half_ok: bool = False) -> list[tuple[str, int]]:
    """Ops for moving ~`want` items out of a held stack of `held`.

    Returns ``[(op, n)]``: STACK/HALF carry n=0, DROP carries the press count.
    A STACK op moves what is left in hand, which can be less than `want` when
    the step spans several stacks: the caller re-plans on the next stack.
    HALF assumes the hand gives up ``held // 2``; the real rounding is the
    open live probe (live/HALF.md), so `half_ok` stays off until it is known.
    """
    ops: list[tuple[str, int]] = []
    left, cur, halves = want, held, 0
    while left > 0 and cur > 0:
        if cur <= left + slack:
            ops.append((STACK, 0))
            return ops
        half = cur // 2
        if half_ok and halves < MAX_HALVES and 1 <= half <= left + slack:
            ops.append((HALF, 0))
            left, cur, halves = left - half, cur - half, halves + 1
            continue
        ops.append((DROP, left))
        return ops
    return ops


def presses(ops: list[tuple[str, int]]) -> int:
    """Key or click presses an op list costs."""
    return sum(n if op == DROP else 1 for op, n in ops)
