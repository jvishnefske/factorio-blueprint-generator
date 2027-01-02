"""The real game as the object az/executor.Executor drives (instead of SimWorld).

``RealWorld`` offers what the executor reads: ``time`` (game seconds since the episode
start), ``inventory``, ``researched``, ``research_done_at``, ``entity_at`` and ``advance``.
Every reader is injected, so the class is tested without a game; az/real/rig.py wires it to
the LAN bot's session, the server-memory reader and the research reader.

Research is the one thing memory does not give (live/STATE.md): the pristine path reads it
from the newest autosave (live/netresearch.py), so a technology is seen up to one reading
interval after it finished. Two things bound the error and both are recorded:

- ``research_bracket[tech] = (lo, hi)``: the game time of the last reading before the
  technology showed up researched and of the first one that showed it;
- ``research_done_at[tech]``: the estimate used as the finish time: the interpolation of the
  reading's research progress when it falls inside the bracket, else the bracket midpoint.

With an RCON connection (flagged non-pristine) the finish is read exactly, at every look.
"""

from __future__ import annotations

import math
import time
from dataclasses import dataclass, field

TICKS_PER_S = 60.0


@dataclass
class SeenEntity:
    """What the executor wants of an entity: the plates it holds."""

    outputs: dict[str, float] = field(default_factory=dict)


def interpolate_finish(
    save_s: float, progress: float, units_left_s: float, bracket: tuple[float, float]
) -> float:
    """Finish time of the technology a reading caught at `progress` (0..1) at game time
    `save_s`, if `units_left_s` is the lab-seconds the whole technology takes at the labs'
    combined speed. Falls back to the bracket midpoint when the estimate leaves the bracket."""
    est = save_s + (1.0 - progress) * units_left_s
    lo, hi = bracket
    return est if lo <= est <= hi else (lo + hi) / 2.0


class RealWorld:
    def __init__(
        self,
        *,
        tick,
        inventory,
        research,
        entities_at,
        tick0: int = 0,
        exact_research=None,
        sleep=time.sleep,
        wall=time.monotonic,
        tech_seconds=None,
        stepped: bool = False,
    ):
        """tick() -> server tick; inventory() -> dict; research() -> (researched, current) or
        None and may carry ``.progress`` (the autosave dump) like NetResearch; entities_at(x, y)
        -> dict of plate counts of the entity there or None; exact_research(tech) -> bool
        (RCON) or None; tech_seconds(tech) -> lab-seconds the technology takes now.
        `stepped`: the game runs only inside ``sleep`` (a tick-stepped backend), so a wait
        asks for all of it at once instead of polling a game that plays by itself."""
        self._tick = tick
        self._inventory = inventory
        self._research = research
        self._entities_at = entities_at
        self.tick0 = tick0
        self.exact = exact_research
        self.sleep = sleep
        self.stepped = stepped
        self.wall = wall
        self.tech_seconds = tech_seconds or (lambda tech: 0.0)
        self._researched: set[str] = set()
        self.research_done_at: dict[str, float] = {}
        self.research_bracket: dict[str, tuple[float, float]] = {}
        self._last_reading_s: float | None = None
        self._prev: tuple[float, str | None, float] | None = None
        self.exact_calls = 0

    # -- clock -------------------------------------------------------------------------

    @property
    def time(self) -> float:
        return (self._tick() - self.tick0) / TICKS_PER_S

    # -- the executor's reads -------------------------------------------------------------

    @property
    def inventory(self) -> dict[str, int]:
        return dict(self._inventory())

    def entity_at(self, x: float, y: float) -> SeenEntity | None:
        got = self._entities_at(x, y)
        if got is None:
            return None
        return SeenEntity({k: float(v) for k, v in got.items()})

    @property
    def researched(self) -> set[str]:
        """The technologies seen finished; looks again first (rate limited by the reader)."""
        self.poll_research()
        return set(self._researched)

    def poll_research(self, techs=("automation", "electric-mining-drill")) -> None:
        """Look at research once (cheap when the reader is rate limited) and book finishes."""
        now = self.time
        if self.exact is not None:
            for tech in techs:
                if tech not in self._researched and self.exact(tech):
                    self.exact_calls += 1
                    self._researched.add(tech)
                    self.research_done_at[tech] = now
                    self.research_bracket[tech] = (self._last_reading_s or 0.0, now)
            self._last_reading_s = now
            return
        got = self._research()
        if got is None:
            return
        seen, current = got
        progress = getattr(self._research, "progress", None) or {}
        save_s = (progress.get("ticks", self._tick()) - self.tick0) / TICKS_PER_S
        # a reading is new when its save tick moved
        if self._last_reading_s is not None and math.isclose(save_s, self._last_reading_s):
            return
        prev = self._prev
        for tech in sorted(set(seen) - self._researched):
            lo = self._last_reading_s if self._last_reading_s is not None else 0.0
            bracket = (lo, save_s)
            self.research_bracket[tech] = bracket
            est = (lo + save_s) / 2.0
            if prev is not None and prev[1] == tech and self.tech_seconds(tech) > 0:
                est = interpolate_finish(prev[0], prev[2], self.tech_seconds(tech), bracket)
            self.research_done_at[tech] = est
        self._researched |= set(seen)
        self._prev = (save_s, current, float(progress.get("progress") or 0.0))
        self._last_reading_s = save_s

    # -- waiting ------------------------------------------------------------------------------

    def advance(self, dt: float) -> None:
        """Wait until `dt` game seconds have passed (the server keeps playing meanwhile)."""
        if dt <= 0:
            return
        target = self._tick() + dt * TICKS_PER_S
        while self._tick() < target:
            left = (target - self._tick()) / TICKS_PER_S
            self.sleep(left if self.stepped else min(0.25, max(0.01, left / 4)))
