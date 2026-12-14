"""The scheduling policy: which waiting jobs start, which running jobs make room.

Pure functions of the job rows and the clock, no I/O, so every rule is tested
directly (tests/test_orch_scheduler.py) and the daemon only carries out a plan.

Rules:

- Queue order: effective priority (highest first), then ``submitted`` (FIFO
  within a priority; a preempted job keeps its original submission time, so it
  goes ahead of newer jobs of the same priority), then id.
- Effective priority is the base priority plus one level per ``aging_seconds``
  the job has waited since it was (re)queued, capped at 9: a starved job
  eventually outranks everything. Running jobs do not age.
- Free slots (``slots`` minus every active job; a job that is being preempted,
  paused or cancelled still holds its slot until its process exits) start the
  head of the queue.
- The next waiting jobs are first covered by the slots already being freed, so
  the daemon never preempts twice for one waiting job.
- Every further waiting job, in queue order, may preempt one RUNNING job whose
  base priority is below its effective priority, that has been preempted fewer
  than ``max_preemptions`` times and has run at least ``min_run_seconds``. The
  victim is the lowest priority one, the most recently started among equals
  (it has the least unsaved work). Each victim is taken once; the first waiting
  job without a victim ends the search (nobody behind it outranks it).
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field

from live.orch.db import ACTIVE, CANCELLING, PAUSING, PREEMPTING, RUNNING

#: Active states whose slot is already on its way back.
FREEING = frozenset({PREEMPTING, PAUSING, CANCELLING})


@dataclass
class Plan:
    #: Job ids to start now, in queue order (no more than the free slots).
    starts: list[int] = field(default_factory=list)
    #: (victim job id, waiting job id it makes room for), in queue order.
    preempt: list[tuple[int, int]] = field(default_factory=list)


def effective_priority(job, now: float, cfg) -> int:
    """`job`'s priority aged by its time in the queue (see the module docstring)."""
    if cfg.aging_seconds <= 0:
        return int(job.priority)
    waited = max(0.0, now - job.enqueued)
    return min(9, int(job.priority) + math.floor(waited / cfg.aging_seconds))


def queue_order(runnable_jobs, now: float, cfg) -> list:
    """The runnable jobs, the next one to start first."""
    return sorted(
        runnable_jobs,
        key=lambda j: (-effective_priority(j, now, cfg), j.submitted, j.id),
    )


def _victim_order(job) -> tuple:
    started = job.started if job.started is not None else float("-inf")
    return (job.priority, -started, -job.id)


def plan(runnable_jobs, active, slots: int, now: float, cfg) -> Plan:
    """What to do this round, given the runnable jobs and the active ones."""
    queue = queue_order(runnable_jobs, now, cfg)
    active = [j for j in active if j.state in ACTIVE]
    free = slots - len(active)
    n_start = max(0, free)
    out = Plan(starts=[j.id for j in queue[:n_start]])
    waiting = queue[n_start:]
    # Slots on their way back first pay off any over-subscription (slots lowered
    # below the active count), then cover waiting jobs one each.
    freeing = sum(1 for j in active if j.state in FREEING)
    covered = max(0, freeing + min(0, free))
    waiting = waiting[covered:]
    candidates = sorted((j for j in active if j.state == RUNNING), key=_victim_order)
    taken: set[int] = set()
    for w in waiting:
        prio = effective_priority(w, now, cfg)
        victim = next(
            (
                v
                for v in candidates
                if v.id not in taken
                and v.priority < prio
                and v.preemptions < v.max_preemptions
                and v.started is not None
                and now - v.started >= cfg.min_run_seconds
            ),
            None,
        )
        if victim is None:
            break
        taken.add(victim.id)
        out.preempt.append((victim.id, w.id))
    return out
