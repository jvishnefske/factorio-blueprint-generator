"""The pure scheduling policy (live/orch/scheduler.py)."""

from __future__ import annotations

from dataclasses import dataclass

from live.orch import scheduler as S
from live.orch.db import CANCELLING, PAUSING, PREEMPTED, PREEMPTING, QUEUED, RUNNING
from live.orch.spec import Config

NOW = 10_000.0


@dataclass
class J:
    id: int
    priority: int = 5
    state: str = QUEUED
    submitted: float = 0.0
    enqueued: float | None = None
    started: float | None = None
    preemptions: int = 0
    max_preemptions: int = 1000

    def __post_init__(self):
        if self.enqueued is None:
            self.enqueued = NOW  # just queued: no aging unless a test says so


def cfg(**kw) -> Config:
    base = dict(slots=4, aging_seconds=0, min_run_seconds=20)
    base.update(kw)
    return Config(**base)


def running(id, priority=1, started=NOW - 100, **kw) -> J:
    return J(id, priority=priority, state=RUNNING, started=started, **kw)


def test_effective_priority_aging_and_cap():
    c = cfg(aging_seconds=100)
    assert S.effective_priority(J(1, priority=3, enqueued=NOW), NOW, c) == 3
    assert S.effective_priority(J(1, priority=3, enqueued=NOW - 99), NOW, c) == 3
    assert S.effective_priority(J(1, priority=3, enqueued=NOW - 250), NOW, c) == 5
    assert S.effective_priority(J(1, priority=3, enqueued=NOW - 1e6), NOW, c) == 9
    # a clock that went backwards never lowers a priority
    assert S.effective_priority(J(1, priority=3, enqueued=NOW + 50), NOW, c) == 3
    assert S.effective_priority(J(1, priority=3, enqueued=0), NOW, cfg(aging_seconds=0)) == 3
    assert S.effective_priority(J(1, priority=3, enqueued=0), NOW, cfg(aging_seconds=-1)) == 3


def test_fifo_within_priority():
    jobs = [J(3, submitted=30), J(1, submitted=10), J(2, submitted=20)]
    p = S.plan(jobs, [], slots=2, now=NOW, cfg=cfg())
    assert p.starts == [1, 2]
    assert p.preempt == []


def test_id_breaks_submission_ties():
    jobs = [J(5, submitted=1), J(4, submitted=1)]
    assert S.plan(jobs, [], 1, NOW, cfg()).starts == [4]


def test_priority_order():
    jobs = [J(1, priority=2, submitted=1), J(2, priority=7, submitted=2), J(3, priority=5)]
    assert S.plan(jobs, [], 4, NOW, cfg()).starts == [2, 3, 1]


def test_preempted_job_keeps_its_place():
    # the preempted job was submitted first, so it goes ahead of newer equals
    old = J(1, state=PREEMPTED, submitted=1, enqueued=NOW)
    new = J(2, submitted=5)
    assert S.plan([new, old], [], 1, NOW, cfg()).starts == [1]


def test_no_free_slot_no_start():
    act = [running(i, priority=5) for i in range(10, 14)]
    p = S.plan([J(1, priority=5)], act, 4, NOW, cfg())
    assert p.starts == [] and p.preempt == []


def test_high_priority_preempts_one_lowest_newest():
    act = [
        running(10, priority=1, started=NOW - 500),
        running(11, priority=1, started=NOW - 100),  # newest of the lowest
        running(12, priority=2, started=NOW - 50),
        running(13, priority=3, started=NOW - 30),
    ]
    p = S.plan([J(1, priority=8)], act, 4, NOW, cfg())
    assert p.starts == []
    assert p.preempt == [(11, 1)]


def test_each_victim_at_most_once_and_stop_at_first_without_victim():
    act = [running(10, priority=1), running(11, priority=2), running(12, priority=6)]
    waiting = [J(1, priority=8, submitted=1), J(2, priority=8, submitted=2)]
    waiting += [J(3, priority=3, submitted=3), J(4, priority=8, submitted=4)]
    p = S.plan(waiting, act, 3, NOW, cfg())
    # 1 -> 10, 2 -> 11, 4 (p8) outranks 3 in the queue and takes 12; 3 (p3) finds none
    assert p.preempt == [(10, 1), (11, 2), (12, 4)]
    # the search stops at the first waiting job with no victim, even if a later
    # one could have found one (a later one never outranks it)
    act2 = [running(10, priority=1), running(11, priority=4)]
    waiting2 = [J(1, priority=3, submitted=1), J(2, priority=3, submitted=2)]
    p2 = S.plan(waiting2, act2, 2, NOW, cfg())
    assert p2.preempt == [(10, 1)]
    act3 = [running(10, priority=5), running(11, priority=1)]
    waiting3 = [J(1, priority=4, submitted=1), J(2, priority=4, submitted=2)]
    assert S.plan(waiting3, act3, 2, NOW, cfg()).preempt == [(11, 1)]


def test_equal_priority_never_preempts():
    act = [running(10, priority=5)]
    assert S.plan([J(1, priority=5)], act, 1, NOW, cfg()).preempt == []


def test_max_preemptions_protects_victim():
    act = [
        running(10, priority=1, preemptions=3, max_preemptions=3),
        running(11, priority=2, preemptions=0, max_preemptions=3),
    ]
    p = S.plan([J(1, priority=9)], act, 2, NOW, cfg())
    assert p.preempt == [(11, 1)]
    act[1].max_preemptions = 0
    assert S.plan([J(1, priority=9)], act, 2, NOW, cfg()).preempt == []


def test_min_run_seconds():
    act = [running(10, priority=1, started=NOW - 5), running(11, priority=2, started=NOW - 25)]
    assert S.plan([J(1, priority=9)], act, 2, NOW, cfg()).preempt == [(11, 1)]
    act[1].started = NOW - 19
    assert S.plan([J(1, priority=9)], act, 2, NOW, cfg()).preempt == []
    act[1].started = None  # no start recorded: not a victim
    assert S.plan([J(1, priority=9)], act, 2, NOW, cfg()).preempt == []


def test_no_over_preemption_while_slots_are_being_freed():
    act = [
        J(10, priority=1, state=PREEMPTING, started=NOW - 100),
        J(11, priority=1, state=PAUSING, started=NOW - 100),
        running(12, priority=1),
        running(13, priority=1),
    ]
    waiting = [J(1, priority=9, submitted=1), J(2, priority=9, submitted=2)]
    p = S.plan(waiting, act, 4, NOW, cfg())
    assert p == S.Plan(starts=[], preempt=[])
    # a third waiting job is not covered: one more victim
    waiting.append(J(3, priority=9, submitted=3))
    p = S.plan(waiting, act, 4, NOW, cfg())
    assert p.preempt == [(13, 3)] or p.preempt == [(12, 3)]
    assert len(p.preempt) == 1
    # cancelling ones free their slot too, and are never victims themselves
    act[0].state = CANCELLING
    assert len(S.plan(waiting, act, 4, NOW, cfg()).preempt) == 1


def test_oversubscribed_freeing_slots_pay_the_deficit_first():
    # slots were lowered to 2 with 3 active: the one being freed only fixes that
    act = [J(10, priority=1, state=PREEMPTING, started=0), running(11), running(12)]
    p = S.plan([J(1, priority=9)], act, 2, NOW, cfg())
    assert p.starts == []
    assert len(p.preempt) == 1


def test_free_slots_start_and_rest_preempt():
    act = [running(10, priority=1), running(11, priority=1)]
    waiting = [J(1, priority=9, submitted=1), J(2, priority=9, submitted=2)]
    waiting.append(J(3, priority=9, submitted=3))
    p = S.plan(waiting, act, 3, NOW, cfg())
    assert p.starts == [1]
    assert len(p.preempt) == 2
    assert {v for v, _ in p.preempt} == {10, 11}
    assert [w for _, w in p.preempt] == [2, 3]


def test_inactive_jobs_in_active_list_are_ignored():
    act = [J(10, priority=1, state=QUEUED)]
    assert S.plan([J(1)], act, 1, NOW, cfg()).starts == [1]


def test_aging_promotes_a_starved_job_and_lets_it_preempt():
    c = cfg(aging_seconds=100)
    starved = J(1, priority=2, submitted=1, enqueued=NOW - 450)  # effective 6
    fresh = J(2, priority=5, submitted=2, enqueued=NOW)
    # ahead of the fresh higher-priority job in the queue
    assert S.plan([fresh, starved], [], 1, NOW, c).starts == [1]
    # and preempts a running p5 job it could not touch at base priority
    act = [running(10, priority=5)]
    assert S.plan([starved], act, 1, NOW, c).preempt == [(10, 1)]
    assert S.plan([starved], act, 1, NOW, cfg()).preempt == []
    # running jobs do not age: an old running p5 is still p5
    act = [running(10, priority=5, started=0)]
    act[0].enqueued = 0
    assert S.plan([J(3, priority=5, enqueued=NOW)], act, 1, NOW, c).preempt == []
