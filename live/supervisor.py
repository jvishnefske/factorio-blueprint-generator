"""Run supervision: keep a long mission going when a step does not verify.

The engine (live/engine.py) is deliberately strict: a step whose read-back
fails after its retries aborts the run, because pretending otherwise is how a
bot ends up building on top of a mistake. Strict is right for one step and
wrong for a five-hour run, where the honest reaction to a failure is to look
at the world again and decide what it now needs. That decision lives here:

1. **Check the sensors first.** A step that "failed" while the tick was frozen
   behind a menu did not fail on its merits (live/sensors.py repairs that).
2. **Re-observe.** If the world already satisfies what the step was for - the
   furnace *is* on its tile, placed by the attempt whose read-back raced - the
   step is recorded as verified with a note saying it was recovered, and the
   run moves on. Only state conditions count for this; a delta that cannot be
   observed twice is never assumed.
3. **Repair from what is observed.** :func:`plan_repair` turns the failure
   into a few extra verified steps: pick a misplaced building back up, craft
   the item a placement found missing, clear whatever now stands on the tile.
4. **Retry, a bounded number of times,** then stop and say exactly where.

Every recovery is counted and reported. A run that needed forty recoveries
and a run that needed none both say so in the report.
"""

from __future__ import annotations

import json
import time
from dataclasses import dataclass, field
from pathlib import Path

from live import mission as m
from live.engine import (
    FAILED,
    SKIPPED,
    VERIFIED,
    Engine,
    RunReport,
    StepResult,
    verified_steps,
)
from live.mission import Mission, Step, Verdict, WorldView

#: Conditions that compare against the view from before the step. They cannot
#: be re-checked after the fact, so they never count towards "already done".
DELTA_CONDITIONS = frozenset({"item_delta", "production_delta"})

#: Step kinds whose purpose is a *state of the world*; if that state holds on a
#: fresh observation, the step's goal is met however it came about. ``take``,
#: ``craft`` and ``mine_resource`` are absent on purpose: their absolute check
#: (``has_item``) can pass on stock that was already there. So is ``insert``:
#: its state check is "the machine holds at least one of the item, or of its
#: product", which a furnace with a plate left in it passes. Live
#: (run-20270101-190121) m5-0781 never put its 6 copper ore in, was accepted
#: on the plates of the insert before it, and m5-0782 then waited five times
#: for 6 plates that nothing was making.
STATE_KINDS = frozenset(
    {"place", "mine", "rotate", "set_recipe", "walk", "research", "launch", "wait"}
)


def satisfied(step: Step, view: WorldView) -> bool:
    """True when the world already shows what `step` was meant to achieve."""
    if step.kind not in STATE_KINDS:
        return False
    conds = [c for c in step.expect if c.kind not in DELTA_CONDITIONS]
    if not conds:
        return False
    verdict, _ = m.evaluate_all(conds, view, None)
    return verdict is Verdict.PASS


def _repair_step(step: Step, n: int, kind: str, params: dict, expect: list, **kw) -> Step:
    return Step(
        id=f"{step.id}~r{n}-{kind}",
        kind=kind,
        params=params,
        expect=expect,
        milestone=step.milestone,
        note=f"repair for {step.id}",
        on_fail="continue",
        **kw,
    )


def plan_repair(
    step: Step, result: StepResult, view: WorldView, craftable=None, n: int = 1
) -> list[Step]:
    """Extra steps that put the world back where `step` can succeed.

    `craftable(item, inventory) -> bool` says whether the character can hand
    craft `item` from what it holds right now (the caller knows the recipes).
    Returns an empty list when a plain retry is the only thing to try.
    """
    repairs: list[Step] = []
    if step.kind == "place":
        entity = step.params["entity"]
        item = step.params.get("item") or entity
        tx, ty = float(step.params["x"]), float(step.params["y"])
        # 1. The building went down somewhere else: pick it up again.
        for added in result.delta.get("entities", {}).get("added", []):
            if added["name"] != entity:
                continue
            if abs(added["x"] - tx) < 1e-6 and abs(added["y"] - ty) < 1e-6:
                continue
            repairs.append(
                _repair_step(
                    step,
                    n,
                    "mine",
                    {"x": added["x"], "y": added["y"], "tol": 0.45},
                    [m.no_entity_at(added["x"], added["y"], 0.45, entity)],
                    timeout=60.0,
                )
            )
        # 2. Something else stands on the tile: clear it.
        other = view.entity_at(tx, ty, 0.45)
        if other is not None and other.name not in (entity, "character"):
            repairs.append(
                _repair_step(
                    step,
                    n,
                    "mine",
                    {"x": other.x, "y": other.y, "tol": 0.45},
                    [m.no_entity_at(other.x, other.y, 0.45, other.name)],
                    timeout=90.0,
                )
            )
        # 3. The item is gone and nothing above will return one: craft it.
        if not repairs and view.count(item) < 1 and craftable and craftable(item, view.inventory):
            repairs.append(
                _repair_step(
                    step,
                    n,
                    "craft",
                    {"item": item, "count": 1},
                    [m.item_delta(item, at_least=1)],
                    timeout=600.0,
                )
            )
    return repairs


def rollback_journal(journal: Path | str, cutoff: float) -> int:
    """Un-verify journal entries newer than `cutoff` (a wall-clock time).

    After the game is restarted from an autosave, everything the journal says
    happened after that autosave was written did not happen in the world we
    are now in. Those lines are kept (they are history) but marked rolled
    back, so a resume does not skip them. Returns how many were rolled back.
    """
    path = Path(journal)
    if not path.exists():
        return 0
    out, rolled = [], 0
    for line in path.read_text().splitlines():
        try:
            entry = json.loads(line)
        except json.JSONDecodeError:
            continue
        if entry.get("status") == VERIFIED and float(entry.get("t", 0.0)) > cutoff:
            entry["status"] = "rolled-back"
            entry["detail"] = f"rolled back to the autosave: {entry.get('detail', '')}"
            rolled += 1
        out.append(json.dumps(entry))
    path.write_text("".join(line + "\n" for line in out))
    return rolled


@dataclass
class Recovery:
    step: str
    attempt: int
    reason: str
    action: str

    def as_dict(self) -> dict:
        return {
            "step": self.step,
            "attempt": self.attempt,
            "reason": self.reason,
            "action": self.action,
        }


@dataclass
class Outcome:
    """What a supervised run reached, in the terms the roadmap uses."""

    mission: str
    total_steps: int
    results: dict[str, StepResult] = field(default_factory=dict)
    recoveries: list[Recovery] = field(default_factory=list)
    milestones_reached: list[str] = field(default_factory=list)
    milestone_ticks: dict[str, int | None] = field(default_factory=dict)
    stopped_at: str | None = None
    stop_reason: str = ""
    started: float = 0.0
    finished: float = 0.0
    first_tick: int | None = None
    last_tick: int | None = None
    rockets_launched: int | None = None
    sensor_relocks: int = 0
    restarts: int = 0
    #: The run hit a fatal error (the character died, a nest in the way):
    #: `stop_reason` says which, and no recovery was tried.
    fatal: bool = False

    @property
    def counts(self) -> dict[str, int]:
        out: dict[str, int] = {}
        for res in self.results.values():
            out[res.status] = out.get(res.status, 0) + 1
        return out

    @property
    def verified(self) -> int:
        """Steps verified in total, including those a resumed journal vouches for."""
        return sum(1 for r in self.results.values() if r.status in (VERIFIED, SKIPPED_DONE))

    @property
    def complete(self) -> bool:
        return self.stopped_at is None and self.verified == self.total_steps

    @property
    def launched(self) -> bool:
        """True only when the game's own statistics show a launch."""
        return bool(self.rockets_launched)

    def as_dict(self) -> dict:
        ticks = None
        if self.first_tick is not None and self.last_tick is not None:
            ticks = self.last_tick - self.first_tick
        return {
            "mission": self.mission,
            "complete": self.complete,
            "rocket_launched": self.launched,
            "rockets_launched": self.rockets_launched,
            "total_steps": self.total_steps,
            "verified_steps": self.verified,
            "counts": self.counts,
            "milestones_reached": list(self.milestones_reached),
            "furthest_milestone": self.milestones_reached[-1] if self.milestones_reached else None,
            "milestone_ticks": dict(self.milestone_ticks),
            "stopped_at": self.stopped_at,
            "stop_reason": self.stop_reason,
            "fatal": self.fatal,
            "recoveries": [r.as_dict() for r in self.recoveries],
            "sensor_relocks": self.sensor_relocks,
            "game_restarts": self.restarts,
            "wall_seconds": round(self.finished - self.started, 1),
            "game_ticks": ticks,
            "last_tick": self.last_tick,
            "steps": [r.as_dict() for r in self.results.values() if r.status != SKIPPED],
        }

    def summary(self) -> str:
        reached = self.milestones_reached[-1] if self.milestones_reached else "none"
        text = (
            f"{self.mission}: {self.verified}/{self.total_steps} steps verified, "
            f"furthest milestone {reached}, {len(self.recoveries)} recoveries"
        )
        if self.stopped_at:
            text += f", stopped at {self.stopped_at} ({self.stop_reason})"
        text += f", rocket launched: {'yes' if self.launched else 'no'}"
        return text


#: Added to the supervisor's recovery count when it asks the backend to
#: recover: the engine's own in-place retries came first (live/actions.py
#: escalates from attempt 3).
ESCALATION = 2

#: Status used inside an Outcome for a step an earlier process verified.
SKIPPED_DONE = "verified-earlier"


class Supervisor:
    """Drives an :class:`Engine` through a mission, recovering from failures."""

    def __init__(
        self,
        engine: Engine,
        mission: Mission,
        suite=None,
        craftable=None,
        rig=None,
        max_restarts: int = 3,
        max_recoveries: int = 4,
        max_total_recoveries: int = 500,
        health_every: int = 40,
        report_path: Path | str | None = None,
        extra=None,
        observer=None,
        log=print,
        progress_note=None,
    ):
        # Optional ``progress_note() -> str`` appended to every progress line (the LAN bot
        # reports its deviations from the plan there).
        self.progress_note = progress_note
        # Optional ``observer(event, step, result)`` told about every step
        # as it starts ("step"), ends ("result") and completes a milestone
        # ("milestone"). It only watches: whatever it raises is dropped.
        self.observer = observer
        self.engine = engine
        self.mission = mission
        self.suite = suite
        self.craftable = craftable
        # Optional owner of the game process: ``alive()``, and
        # ``restart_from_autosave() -> autosave time | None`` after which its
        # ``backend`` and ``suite`` attributes are the new session's.
        self.rig = rig
        self.max_restarts = max_restarts
        self.max_recoveries = max_recoveries
        self.max_total_recoveries = max_total_recoveries
        self.health_every = health_every
        self.report_path = Path(report_path) if report_path else None
        self.extra = extra  # callable -> dict merged into every written report
        self.log = log
        self.outcome = Outcome(mission=mission.name, total_steps=len(mission.steps))
        self._per_step: dict[str, int] = {}
        self._current: str | None = None  # the step the engine is on right now
        self._since_health = 0
        self._last_of: dict[str, str] = {}
        for step in mission.steps:
            if step.milestone:
                self._last_of[step.milestone] = step.id
        self._index = {step.id: i for i, step in enumerate(mission.steps)}

    # -- bookkeeping -------------------------------------------------------

    def _note_tick(self) -> None:
        tick = getattr(self.suite, "tick", None)
        if tick is None:
            return
        try:
            now = int(tick.read())
        except (OSError, RuntimeError):
            return
        if self.outcome.first_tick is None:
            self.outcome.first_tick = now
        self.outcome.last_tick = now

    def _tell(self, event: str, step: Step, result: StepResult | None = None) -> None:
        if self.observer is None:
            return
        try:
            self.observer(event, step, result)
        except Exception as exc:  # an onlooker must never stop the run
            self.log(f"[supervisor] observer raised {exc!r}")

    def _before_step(self, step: Step) -> None:
        self._current = step.id
        self._tell("step", step)

    def _on_step(self, step: Step, result: StepResult) -> None:
        self._current = None
        self.outcome.results[step.id] = result
        self._note_tick()
        self._tell("result", step, result)
        if result.status == VERIFIED:
            self._milestone_check(step)
            done = self.outcome.verified
            if done % 10 == 0 or self._last_of.get(step.milestone) == step.id:
                self.log(
                    f"[progress] {step.milestone} {done}/{self.outcome.total_steps} steps "
                    f"verified ({100.0 * done / max(1, self.outcome.total_steps):.1f}%), "
                    f"{len(self.outcome.recoveries)} recoveries, tick {self.outcome.last_tick}"
                    f"{self._note()}"
                )
                self.write_report()
        self._since_health += 1
        if self.suite is not None and self._since_health >= self.health_every:
            self._since_health = 0
            self.suite.ensure()

    def _milestone_check(self, step: Step) -> None:
        if self._last_of.get(step.milestone) != step.id:
            return
        if step.milestone in self.outcome.milestones_reached:
            return
        # A milestone is reached only when *every* step tagged with it is
        # verified - by this process or by the journal it resumed from.
        if not self._milestone_done(step.milestone):
            return
        self.outcome.milestones_reached.append(step.milestone)
        # The game tick the milestone was completed at - known only when this
        # process saw its last step verify (a resumed journal carries no tick).
        res = self.outcome.results.get(step.id)
        if res is not None and res.status == VERIFIED:
            self.outcome.milestone_ticks[step.milestone] = self.outcome.last_tick
        self._tell("milestone", step)
        self.log(
            f"[progress] MILESTONE {step.milestone} REACHED (all its steps verified), "
            f"tick {self.outcome.milestone_ticks.get(step.milestone)}{self._note()}"
        )

    def _note(self) -> str:
        if self.progress_note is None:
            return ""
        try:
            text = self.progress_note()
        except Exception:  # a note must never stop a run
            return ""
        return f", {text}" if text else ""

    def write_report(self) -> None:
        if self.report_path is None:
            return
        self.outcome.finished = time.time()
        if self.suite is not None:
            self.outcome.sensor_relocks = getattr(self.suite, "relocks", 0)
        data = self.outcome.as_dict()
        if self.extra is not None:
            try:
                data.update(self.extra() or {})
            except Exception as exc:  # a report must never kill the run it describes
                data["extra_error"] = repr(exc)
        self.report_path.parent.mkdir(parents=True, exist_ok=True)
        tmp = self.report_path.with_suffix(".tmp")
        tmp.write_text(json.dumps(data, indent=1))
        tmp.replace(self.report_path)

    # -- recovery ----------------------------------------------------------

    def _observe(self) -> WorldView | None:
        try:
            return self.engine.backend.observe()
        except Exception as exc:
            self.log(f"[supervisor] cannot observe the world: {exc!r}")
            return None

    def _settle_world(self, step: Step, attempt: int) -> str:
        """Sensors first, then hands and GUIs: back to a known state.

        By the time a failure reaches the supervisor the engine has already
        retried the step in place, so the backend is asked for its escalated
        recovery (`ESCALATION` attempts in): not the same thing once more,
        but from somewhere else. Returns what the backend says it did.
        """
        if self.suite is not None:
            try:
                self.suite.release_keys()
                self.suite.ensure()
            except Exception as exc:
                self.log(f"[supervisor] sensor repair raised {exc!r}")
        recover = getattr(self.engine.backend, "recover", None)
        if recover is not None:
            try:
                return str(recover(step, attempt + ESCALATION) or "")
            except Exception as exc:
                self.log(f"[supervisor] backend recover raised {exc!r}")
        return ""

    def _accept(self, step: Step, why: str) -> None:
        result = StepResult(
            step_id=step.id,
            kind=step.kind,
            status=VERIFIED,
            verdict=Verdict.PASS.value,
            detail=f"recovered: {why}",
            milestone=step.milestone,
        )
        self.engine._record(result)
        self._on_step(step, result)

    def _restart_game(self, step: Step, reason: str) -> bool:
        """The game process is gone: boot the newest autosave and roll back."""
        if self.outcome.restarts >= self.max_restarts:
            self.outcome.stop_reason = f"the game died {self.outcome.restarts + 1} times"
            return False
        self.log("[supervisor] the game process is gone; restarting from the newest autosave")
        try:
            stamp = self.rig.restart_from_autosave()
        except Exception as exc:
            self.outcome.stop_reason = f"the game died and could not be restarted: {exc!r}"
            return False
        if stamp is None:
            self.outcome.stop_reason = "the game died before its first autosave"
            return False
        self.outcome.restarts += 1
        rolled = rollback_journal(self.engine.journal, stamp) if self.engine.journal else 0
        self.engine.backend = self.rig.backend
        self.suite = self.rig.suite
        # What the journal no longer vouches for did not happen in this world.
        still = verified_steps(self.engine.journal) if self.engine.journal else set()
        for sid, res in list(self.outcome.results.items()):
            if res.status in (VERIFIED, SKIPPED_DONE) and sid not in still:
                del self.outcome.results[sid]
        self.outcome.milestones_reached = [
            ms for ms in self.outcome.milestones_reached if self._milestone_done(ms)
        ]
        self.outcome.recoveries.append(
            Recovery(
                step.id,
                self.outcome.restarts,
                reason,
                f"game restarted from an autosave; {rolled} journal steps rolled back",
            )
        )
        return True

    def _milestone_done(self, milestone: str) -> bool:
        for step in self.mission.steps:
            if step.milestone != milestone:
                continue
            res = self.outcome.results.get(step.id)
            if res is None or res.status not in (VERIFIED, SKIPPED_DONE):
                return False
        return True

    def recover(self, step: Step, result: StepResult) -> bool:
        """React to a step that did not verify. False means: give up."""
        if self.rig is not None and not self.rig.alive():
            return self._restart_game(step, result.detail or result.status)
        attempt = self._per_step.get(step.id, 0) + 1
        self._per_step[step.id] = attempt
        reason = result.detail or result.status
        if attempt > self.max_recoveries:
            self.outcome.stop_reason = (
                f"{step.kind} did not verify after {self.max_recoveries} recoveries: {reason}"
            )
            return False
        if len(self.outcome.recoveries) >= self.max_total_recoveries:
            self.outcome.stop_reason = "recovery budget for the whole run is spent"
            return False

        settled = self._settle_world(step, attempt)
        view = self._observe()
        if view is None:
            self.outcome.recoveries.append(Recovery(step.id, attempt, reason, "retry (blind)"))
            return True
        if satisfied(step, view):
            self.outcome.recoveries.append(
                Recovery(step.id, attempt, reason, "accepted: the world already shows the result")
            )
            self.log(f"[supervisor] {step.id}: the world already shows the result; accepting")
            self._accept(step, "state conditions hold on re-observation")
            return True

        repairs = plan_repair(step, result, view, self.craftable, n=attempt)
        action = f"retry ({settled})" if settled else "retry"
        if repairs:
            action = "repair: " + ", ".join(r.describe() for r in repairs)
            for repair in repairs:
                self.log(f"[supervisor] {repair.describe()}")
                res = self.engine.run_step(repair)
                if res.status != VERIFIED:
                    self.log(f"[supervisor] repair {repair.id} {res.status}: {res.detail}")
        self.outcome.recoveries.append(Recovery(step.id, attempt, reason, action))
        self.log(f"[supervisor] {step.id} recovery {attempt}/{self.max_recoveries}: {action}")
        return True

    # -- the loop ----------------------------------------------------------

    def _adopt_journal(self) -> None:
        """Count what an earlier process verified, before running anything.

        Done up front so milestones a previous process finished are reported
        in mission order, ahead of the ones this process goes on to reach.
        """
        if self.engine.journal is None:
            return
        done = verified_steps(self.engine.journal)
        for step in self.mission.steps:
            if step.id in done and step.id not in self.outcome.results:
                self.outcome.results[step.id] = StepResult(
                    step_id=step.id,
                    kind=step.kind,
                    status=SKIPPED_DONE,
                    detail="already verified in the journal",
                    milestone=step.milestone,
                )
        for step in self.mission.steps:
            if self._last_of.get(step.milestone) == step.id:
                self._milestone_check(step)

    def run(self, resume: bool = True) -> Outcome:
        self.mission.validate()
        self.outcome.started = time.time()
        self._note_tick()
        if resume:
            self._adopt_journal()
        try:
            self._loop(resume)
        except KeyboardInterrupt:
            # An operator's Ctrl-C still gets a truthful report: what was
            # verified up to this point, and that the run did not finish.
            self.outcome.stopped_at = self._current or "(between steps)"
            self.outcome.stop_reason = "interrupted by the operator"
            self.outcome.finished = time.time()
            self.write_report()
            self.log(f"[supervisor] {self.outcome.summary()}")
            raise
        self._note_tick()
        view = self._observe()
        if view is not None:
            self.outcome.rockets_launched = view.rockets_launched
        self.outcome.finished = time.time()
        self.write_report()
        self.log(f"[supervisor] {self.outcome.summary()}")
        return self.outcome

    def _loop(self, resume: bool) -> None:
        while True:
            report: RunReport = self.engine.run(
                self.mission, resume=resume, on_step=self._on_step, before_step=self._before_step
            )
            resume = True  # every later round continues from the journal
            if report.aborted_at is None:
                self.outcome.stopped_at = None
                failed = [r for r in report.results if r.status == FAILED]
                if failed and not self.outcome.complete:
                    self.outcome.stopped_at = failed[0].step_id
                    self.outcome.stop_reason = failed[0].detail
                break
            step = self.mission.steps[self._index[report.aborted_at]]
            result = self.outcome.results[step.id]
            if report.fatal is not None:
                # Nothing to recover: the character is dead, or the plan
                # leads into a nest. Say so and leave the autosaves alone.
                self.outcome.stopped_at = step.id
                self.outcome.stop_reason = report.fatal
                self.outcome.fatal = True
                self.log(f"[supervisor] stopping at {step.id}: {report.fatal}")
                break
            if not self.recover(step, result):
                self.outcome.stopped_at = step.id
                self.log(f"[supervisor] giving up at {step.id}: {self.outcome.stop_reason}")
                break
