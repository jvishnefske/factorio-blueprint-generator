"""The orchestrator's decisions as a pure function.

`decide` takes the clock, one memory snapshot, the instance list, the wanted
instance count and a config, and returns the actions to take plus the new
policy state. It performs no I/O, so every rule here is unit-tested without a
game and without a clock.

Rules, in this order each tick:

1. an instance that was asked to close and is still alive after `kill_after_s`
   is killed (escalation);
2. the stop file closes everything, newest first, and nothing is started;
3. an instance whose PSS exceeds `pss_cap_kb` is closed;
4. memory pressure (MemAvailable under `close_floor_kb`, or swap in use grown by
   `swap_growth_kb` over the baseline) closes ONE instance per `close_interval_s`.
   Memory that closing instances will still return counts as available, so one
   pressure episode does not shed more than it must;
5. a target below the live count closes the surplus;
6. otherwise a start is ordered when the target asks for one, the memory after
   the start would still be above `add_floor_kb` (otherwise `State.blocked` is set, the
   ramp's ceiling) (the new instance is priced at
   the mean PSS of the running ones), nothing is closing, and the policy is not
   in the shedding state.

Hysteresis: pressure puts the policy in the shedding state; it leaves it only
when MemAvailable is back above `add_floor_kb + resume_margin_kb`, so an
instance is not started again the moment the one just closed returned its pages.
With `retry_after_trip` false (the capacity test) a tripped guard also ends the
ramp: nothing is started again.
"""

from __future__ import annotations

from dataclasses import dataclass, field, replace
from typing import Literal

GB_KB = 1024 * 1024

#: instance states as the policy sees them
STARTING = "starting"
RUNNING = "running"
CLOSING = "closing"


@dataclass(frozen=True)
class Memory:
    """One reading of the system: MemAvailable and swap in use, both in kB."""

    avail_kb: int
    swap_used_kb: int = 0


@dataclass(frozen=True)
class Inst:
    """One instance as the policy sees it. `started` and `closing_since` are clock seconds."""

    id: str
    started: float
    pss_kb: int = 0
    state: str = RUNNING
    closing_since: float | None = None


@dataclass(frozen=True)
class Config:
    add_floor_kb: int = 14 * GB_KB
    close_floor_kb: int = 10 * GB_KB
    resume_margin_kb: int = 2 * GB_KB
    swap_growth_kb: int = 64 * 1024
    est_new_pss_kb: int = 1 * GB_KB
    max_instances: int = 1000
    max_starting: int = 1
    victim: Literal["newest", "highest_pss"] = "newest"
    close_interval_s: float = 5.0
    add_interval_s: float = 2.0
    kill_after_s: float = 10.0
    pss_cap_kb: int | None = None
    retry_after_trip: bool = False

    def __post_init__(self) -> None:
        if self.close_floor_kb > self.add_floor_kb:
            raise ValueError("close_floor_kb must not exceed add_floor_kb")
        if self.victim not in ("newest", "highest_pss"):
            raise ValueError(f"unknown victim policy {self.victim!r}")


@dataclass(frozen=True)
class State:
    shedding: bool = False
    tripped: bool = False
    last_add: float | None = None
    last_close: float | None = None
    swap_baseline_kb: int | None = None
    blocked: bool = False  # wanted another instance but the memory floor said no


@dataclass(frozen=True)
class Start:
    pass


@dataclass(frozen=True)
class Close:
    id: str
    reason: str


@dataclass(frozen=True)
class Kill:
    id: str
    reason: str


Action = Start | Close | Kill


@dataclass(frozen=True)
class Decision:
    actions: tuple[Action, ...]
    state: State
    notes: tuple[str, ...] = field(default=())


def pick_victim(candidates: list[Inst], victim: str) -> Inst:
    """The instance to close next: the newest, or the one with the highest PSS (newest on ties)."""
    if victim == "highest_pss":
        return max(candidates, key=lambda i: (i.pss_kb, i.started))
    return max(candidates, key=lambda i: i.started)


def estimate_new_pss(insts: list[Inst], cfg: Config) -> int:
    """Price of one more instance: mean PSS of the running ones, else the configured guess."""
    seen = [i.pss_kb for i in insts if i.state == RUNNING and i.pss_kb > 0]
    return round(sum(seen) / len(seen)) if seen else cfg.est_new_pss_kb


def decide(
    now: float,
    mem: Memory,
    insts: list[Inst],
    target: int,
    cfg: Config,
    state: State,
    stop: bool = False,
) -> Decision:
    actions: list[Action] = []
    notes: list[str] = []
    baseline = state.swap_baseline_kb if state.swap_baseline_kb is not None else mem.swap_used_kb
    st = replace(state, swap_baseline_kb=baseline)

    closing = [i for i in insts if i.state == CLOSING]
    for i in closing:
        if i.closing_since is not None and now - i.closing_since >= cfg.kill_after_s:
            actions.append(Kill(i.id, "close-timeout"))
    live = [i for i in insts if i.state != CLOSING]
    pending_return = sum(i.pss_kb for i in closing)

    if stop:
        for i in sorted(live, key=lambda x: -x.started):
            actions.append(Close(i.id, "stop-file"))
        return Decision(tuple(actions), replace(st, last_close=now if live else st.last_close))

    if cfg.pss_cap_kb is not None:
        for i in sorted(live, key=lambda x: -x.started):
            if i.pss_kb > cfg.pss_cap_kb:
                actions.append(Close(i.id, "pss-cap"))
        capped = {a.id for a in actions if isinstance(a, Close)}
        live = [i for i in live if i.id not in capped]

    swap_grown = mem.swap_used_kb - baseline >= cfg.swap_growth_kb
    ram_low = mem.avail_kb < cfg.close_floor_kb
    effective_low = mem.avail_kb + pending_return < cfg.close_floor_kb
    pressure = ram_low or swap_grown
    if pressure:
        st = replace(st, shedding=True, tripped=True)
        spaced = st.last_close is None or now - st.last_close >= cfg.close_interval_s
        # ram_low is judged on what the pending closes will return; swap has no such credit
        still_needed = effective_low or (swap_grown and not closing)
        if live and spaced and still_needed and not any(isinstance(a, Close) for a in actions):
            v = pick_victim(live, cfg.victim)
            reason = "guard-swap" if swap_grown and not ram_low else "guard-ram"
            actions.append(Close(v.id, reason))
            st = replace(st, last_close=now)
            notes.append(f"avail={mem.avail_kb} swap_grown={swap_grown}")
        return Decision(tuple(actions), st, tuple(notes))

    if st.shedding and mem.avail_kb >= cfg.add_floor_kb + cfg.resume_margin_kb and not closing:
        st = replace(st, shedding=False)

    surplus = len(live) - target
    if surplus > 0 and not any(isinstance(a, Close) for a in actions):
        spaced = st.last_close is None or now - st.last_close >= cfg.close_interval_s
        if spaced:
            v = pick_victim(live, cfg.victim)
            actions.append(Close(v.id, "target-reduced"))
            st = replace(st, last_close=now)
        return Decision(tuple(actions), st, tuple(notes))

    wants_more = len(live) < min(target, cfg.max_instances)
    starting = sum(1 for i in live if i.state == STARTING)
    blocked_by_trip = st.tripped and not cfg.retry_after_trip
    closing_now = closing or any(isinstance(a, Close) for a in actions)
    blocked = False
    if wants_more and not st.shedding and not blocked_by_trip and not closing_now:
        spaced = st.last_add is None or now - st.last_add >= cfg.add_interval_s
        projected = mem.avail_kb - estimate_new_pss(live, cfg)
        blocked = projected < cfg.add_floor_kb
        if blocked:
            notes.append(f"add-blocked: projected={projected} < floor")
        elif starting < cfg.max_starting and spaced:
            actions.append(Start())
            st = replace(st, last_add=now)
    return Decision(tuple(actions), replace(st, blocked=blocked), tuple(notes))
