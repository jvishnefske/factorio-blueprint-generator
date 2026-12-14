"""Built-in rollout entry points (``"entry": "live.orch.rollouts:<name>"``).

A rollout is ``function(backend, budget) -> json-able result``: it drives the
headless backend however it likes and calls ``budget.point()`` between actions,
the places where it may be checkpointed, preempted or stopped by its budget.
Anything it keeps in ``budget.state`` survives a preemption (it is written into
every checkpoint and handed back on resume). These are the policy-free ones the
orchestrator itself needs; a learned policy plugs in the same way.
"""

from __future__ import annotations

import time


def idle(backend, budget) -> dict:
    """Run the factory without acting: ``args.ticks`` (default: the tick budget) in
    chunks of ``args.chunk`` ticks (default 600). The throughput benchmark."""
    # fixed at the first call: after a resume the budget left is smaller, the goal is not
    total = budget.state.setdefault("total", budget.args.get("ticks") or budget.ticks_left)
    if not total:
        raise ValueError("idle needs args.ticks or a tick budget")
    chunk = int(budget.args.get("chunk", 600))
    done = int(budget.state.get("done", 0))
    stepping = float(budget.state.get("stepping_s", 0.0))
    while done < int(total):
        budget.point()
        left = budget.ticks_left
        n = min(chunk, int(total) - done, left if left is not None else chunk)
        if n <= 0:
            break
        t0 = time.monotonic()
        done += backend.console.run_ticks(n)
        stepping += time.monotonic() - t0
        budget.state["done"] = done
        budget.state["stepping_s"] = stepping
    rate = done / stepping if stepping > 0 else None
    return {"ticks": done, "stepping_s": round(stepping, 3), "ticks_per_s": rate and round(rate, 1)}


def observe_every(backend, budget) -> dict:
    """Like :func:`idle`, but look at the world every ``args.every`` ticks and keep a
    short summary per look (tick, entity count, inventory size) in the state."""
    total = int(
        budget.state.setdefault("total", budget.args.get("ticks") or budget.ticks_left or 0)
    )
    every = int(budget.args.get("every", 600))
    looks = budget.state.setdefault("looks", [])
    done = int(budget.state.get("done", 0))
    while done < total:
        budget.point()
        done += backend.console.run_ticks(min(every, total - done))
        budget.state["done"] = done
        view = backend.observe()
        looks.append([view.tick, len(view.entities), sum(view.inventory.values())])
    return {"ticks": done, "looks": len(looks)}
