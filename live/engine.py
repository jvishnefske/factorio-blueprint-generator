"""The execution engine: run a mission step by step, verify every step.

One loop, the same for the live game and for the offline simulator:

    observe -> check preconditions -> perform -> observe again -> verify

Properties the rest of the system leans on:

- **Nothing passes silently.** A step is ``verified`` only when every one of
  its ``expect`` conditions returns :data:`~live.mission.Verdict.PASS`. If any
  condition cannot be answered (no research reader, an entity inventory that
  did not decode) the step is ``unverified`` — reported separately from
  ``failed``, and never counted as success.
- **Observed deltas, not assumptions.** Each result carries the inventory and
  entity diff between the before- and after-views, which is what the
  roadmap's "every action returns an observed delta" means in practice.
- **Bounded retries.** A failed read-back retries ``step.retries`` times,
  calling the backend's optional ``recover`` hook in between; the live backend
  uses that to clear a held item or close a stuck GUI.
- **Resumable.** Every step appends one JSON line to a journal. A later
  process replays the journal, skips the steps already verified, and
  continues — which is how a multi-hour run survives a crash or a restart
  from an autosave.

A backend implements ``observe() -> WorldView`` plus one ``do_<kind>`` method
per step kind it supports (see live/mission.STEP_KINDS), and may add
``recover(step, attempt)`` and ``settle(step)``. Live: live/actions.py.
Offline: live/simworld.py.
"""

from __future__ import annotations

import json
import time
from dataclasses import dataclass, field
from pathlib import Path

from live.mission import Mission, Step, Verdict, WorldView, evaluate_all

# Step outcomes. Only VERIFIED counts as success anywhere in the system.
VERIFIED = "verified"
UNVERIFIED = "unverified"  # acted, but the world could not confirm it
FAILED = "failed"  # acted, and the read-back says it did not happen
BLOCKED = "blocked"  # preconditions were already false
SKIPPED = "skipped"  # resumed past, or skipped after an earlier failure


class BackendError(RuntimeError):
    """The backend could not perform a step at all (vs. performed it wrongly)."""


class FatalError(RuntimeError):
    """The run cannot go on, and no retry or recovery can change that.

    The character died (live/sensors.CharacterDead), or the next step would
    walk it into an enemy nest (live/actions.HazardError). The engine fails
    the step once, marks the result `fatal` and stops the mission there; the
    supervisor reports it as the stop reason instead of spending recoveries.
    """


def inventory_delta(before: WorldView, after: WorldView) -> dict[str, int]:
    """Signed per-item change between two views (absent items count as 0)."""
    names = set(before.inventory) | set(after.inventory)
    delta = {n: after.count(n) - before.count(n) for n in names}
    return {n: d for n, d in sorted(delta.items()) if d}


def entity_delta(before: WorldView, after: WorldView) -> dict[str, list[dict]]:
    """Entities that appeared and disappeared between two views."""

    def key(e):
        return (e.name, round(e.x, 3), round(e.y, 3))

    old = {key(e): e for e in before.entities}
    new = {key(e): e for e in after.entities}
    added = [new[k].as_dict() for k in new.keys() - old.keys()]
    removed = [old[k].as_dict() for k in old.keys() - new.keys()]
    changed = [
        new[k].as_dict()
        for k in new.keys() & old.keys()
        if (new[k].direction, new[k].recipe) != (old[k].direction, old[k].recipe)
    ]
    out = {}
    if added:
        out["added"] = sorted(added, key=lambda e: (e["name"], e["x"], e["y"]))
    if removed:
        out["removed"] = sorted(removed, key=lambda e: (e["name"], e["x"], e["y"]))
    if changed:
        out["changed"] = sorted(changed, key=lambda e: (e["name"], e["x"], e["y"]))
    return out


@dataclass
class StepResult:
    step_id: str
    kind: str
    status: str
    attempts: int = 0
    verdict: str = Verdict.UNKNOWN.value
    checks: list[dict] = field(default_factory=list)
    delta: dict = field(default_factory=dict)
    duration: float = 0.0
    detail: str = ""
    milestone: str = ""
    # Game ticks at the step's first and last look (None when the backend
    # cannot see the tick). With them a journal pairs each step's game time
    # with its wall `duration` (live/calibrate.py).
    tick0: int | None = None
    tick1: int | None = None
    #: The step hit a :class:`FatalError`: the run stops here, unrecovered.
    fatal: bool = False

    @property
    def ok(self) -> bool:
        return self.status == VERIFIED

    def as_dict(self) -> dict:
        return {
            "step": self.step_id,
            "kind": self.kind,
            "status": self.status,
            "attempts": self.attempts,
            "verdict": self.verdict,
            "checks": self.checks,
            "delta": self.delta,
            "duration": round(self.duration, 3),
            "detail": self.detail,
            "milestone": self.milestone,
            **{k: v for k, v in (("tick0", self.tick0), ("tick1", self.tick1)) if v is not None},
            **({"fatal": True} if self.fatal else {}),
        }


@dataclass
class RunReport:
    mission: str
    results: list[StepResult] = field(default_factory=list)
    started: float = 0.0
    finished: float = 0.0
    aborted_at: str | None = None
    #: Why the run cannot go on (a :class:`FatalError` at `aborted_at`), or None.
    fatal: str | None = None

    @property
    def counts(self) -> dict[str, int]:
        out = {VERIFIED: 0, UNVERIFIED: 0, FAILED: 0, BLOCKED: 0, SKIPPED: 0}
        for res in self.results:
            out[res.status] = out.get(res.status, 0) + 1
        return out

    @property
    def ok(self) -> bool:
        """True only when nothing failed, nothing blocked and nothing was unverified."""
        counts = self.counts
        return (
            self.aborted_at is None
            and counts[FAILED] == 0
            and counts[BLOCKED] == 0
            and counts[UNVERIFIED] == 0
        )

    def as_dict(self) -> dict:
        return {
            "mission": self.mission,
            "ok": self.ok,
            "counts": self.counts,
            "aborted_at": self.aborted_at,
            "fatal": self.fatal,
            "wall_seconds": round(self.finished - self.started, 3),
            "steps": [r.as_dict() for r in self.results],
        }

    def summary(self) -> str:
        counts = self.counts
        return (
            f"{self.mission}: {counts[VERIFIED]} verified, {counts[FAILED]} failed, "
            f"{counts[UNVERIFIED]} unverified, {counts[BLOCKED]} blocked, "
            f"{counts[SKIPPED]} skipped"
            + (f", aborted at {self.aborted_at}" if self.aborted_at else "")
        )


def verified_steps(journal: Path | str) -> set[str]:
    """Step ids a previous run already verified (for resuming)."""
    path = Path(journal)
    if not path.exists():
        return set()
    done: set[str] = set()
    for line in path.read_text().splitlines():
        line = line.strip()
        if not line:
            continue
        try:
            entry = json.loads(line)
        except json.JSONDecodeError:  # a half-written last line after a crash
            continue
        if entry.get("status") == VERIFIED and entry.get("step"):
            done.add(entry["step"])
    return done


#: Longest pause between two looks of a wait step, in seconds.
WAIT_POLL_MAX = 1.0
#: How often a backend's ``before_wait`` hook runs while a wait is still unsatisfied.
WAIT_HOOK_EVERY = 120.0


class Engine:
    """Runs missions against a backend, verifying every step by read-back."""

    def __init__(
        self,
        backend,
        journal: Path | str | None = None,
        log=print,
        clock=time.monotonic,
        sleep=time.sleep,
        observer=None,
    ):
        self.backend = backend
        self.journal = Path(journal) if journal else None
        self.log = log
        self.clock = clock
        self.sleep = sleep
        self.observer = observer
        if self.journal is not None:
            self.journal.parent.mkdir(parents=True, exist_ok=True)

    def _notify_observer(self, method: str, *args) -> None:
        if self.observer is None:
            return
        fn = getattr(self.observer, method, None)
        if fn is None:
            return
        try:
            fn(*args)
        except Exception as exc:
            self.log(f"[observer] {method} raised {type(exc).__name__}: {exc}")

    # -- plumbing ----------------------------------------------------------

    def _record(self, result: StepResult) -> None:
        if self.journal is None:
            return
        with self.journal.open("a") as fh:
            fh.write(json.dumps({"t": time.time(), **result.as_dict()}) + "\n")

    def _perform(self, step: Step) -> str:
        """Dispatch one step to the backend; returns the backend's detail string."""
        handler = getattr(self.backend, f"do_{step.kind}", None)
        if handler is None:
            raise BackendError(f"backend cannot perform {step.kind!r}")
        prepare = getattr(self.backend, "prepare", None)
        if prepare is not None:  # time the backend spends before the action lands
            prepare(step)
        detail = handler(step)
        settle = getattr(self.backend, "settle", None)
        if settle is not None:
            settle(step)
        return "" if detail is None else str(detail)

    def _wait_for(self, step: Step, before: WorldView) -> tuple[Verdict, list, WorldView, str]:
        """Poll until the step's expectations pass, or its timeout runs out."""
        # A wait ends at the first look that passes, so the look interval is
        # what the run overshoots by: half of it on average. The compiler's
        # intervals (5-60 s) were chosen for cost, but a look is a memory read
        # (a few ms; the research state is cached for two minutes whatever the
        # interval), so the interval is capped. Measured on run-20261212-010025:
        # seven waits of 5-15 s intervals, ~30 s of overshoot in M1-M3.
        poll = min(float(step.params.get("poll", 1.0)), WAIT_POLL_MAX)
        deadline = self.clock() + step.timeout
        # A backend may act while the run waits on machines (the LAN bot fuels a dry boiler and
        # wires unpowered poles: live/netexec.py): once as the wait starts, then every
        # WAIT_HOOK_EVERY seconds while it is still unsatisfied.
        hook = getattr(self.backend, "before_wait", None)
        if hook is not None:
            hook(step)
        hooked = self.clock()
        after = self.backend.observe()
        verdict, checks = evaluate_all(step.expect, after, before)
        while verdict is not Verdict.PASS and self.clock() < deadline:
            self.sleep(poll)
            if hook is not None and self.clock() - hooked >= WAIT_HOOK_EVERY:
                hook(step)
                hooked = self.clock()
            after = self.backend.observe()
            verdict, checks = evaluate_all(step.expect, after, before)
        detail = "" if verdict is Verdict.PASS else f"timed out after {step.timeout}s"
        return verdict, checks, after, detail

    # -- the loop ----------------------------------------------------------

    def run_step(self, step: Step) -> StepResult:
        """Perform and verify one step, retrying a failed read-back."""
        self._notify_observer("on_step_start", step)
        t0 = self.clock()
        try:
            result = self._execute_step(step)
        except FatalError as exc:
            # Wherever it was raised - the first look, the action, the look
            # after it - the world can no longer be played.
            result = StepResult(
                step_id=step.id,
                kind=step.kind,
                status=FAILED,
                attempts=1,
                verdict=Verdict.FAIL.value,
                detail=str(exc),
                milestone=step.milestone,
                duration=self.clock() - t0,
                fatal=True,
            )
            self.log(f"[engine] {step.id}: fatal: {exc}")
            self._record(result)
        self._notify_observer("on_step_end", step, result)
        return result

    def _execute_step(self, step: Step) -> StepResult:
        result = StepResult(
            step_id=step.id, kind=step.kind, status=FAILED, milestone=step.milestone
        )
        t0 = self.clock()
        before = self.backend.observe()
        result.tick0 = before.tick
        result.tick1 = before.tick

        if step.require:
            verdict, checks = evaluate_all(step.require, before)
            if verdict is not Verdict.PASS:
                result.status = BLOCKED
                result.verdict = verdict.value
                result.checks = [
                    {"cond": c.as_dict(), **chk.as_dict(), "phase": "require"} for c, chk in checks
                ]
                result.detail = "; ".join(
                    chk.detail for _, chk in checks if chk.verdict is not Verdict.PASS
                )
                result.duration = self.clock() - t0
                self._record(result)
                return result

        detail = ""
        for attempt in range(1, step.retries + 2):
            result.attempts = attempt
            if attempt > 1:
                recover = getattr(self.backend, "recover", None)
                if recover is not None:
                    try:
                        recover(step, attempt)
                    except FatalError:
                        raise
                    except Exception as exc:  # a failed recovery is not fatal
                        self.log(f"[engine] {step.id}: recover raised {exc!r}")
                before = self.backend.observe()

            if step.kind == "wait":
                verdict, checks, after, detail = self._wait_for(step, before)
            else:
                try:
                    detail = self._perform(step)
                except FatalError:
                    raise
                except BackendError as exc:
                    # The backend cannot do this kind of step at all; retrying
                    # is pointless, and the run report must say so plainly.
                    result.status = FAILED
                    result.verdict = Verdict.FAIL.value
                    result.detail = str(exc)
                    result.duration = self.clock() - t0
                    self._record(result)
                    return result
                except Exception as exc:
                    detail = f"{type(exc).__name__}: {exc}"
                    self.log(f"[engine] {step.id} attempt {attempt} raised {detail}")
                    after = self.backend.observe()
                    verdict, checks = Verdict.FAIL, []
                else:
                    after = self.backend.observe()
                    verdict, checks = evaluate_all(step.expect, after, before)

            result.tick1 = after.tick
            result.verdict = verdict.value
            result.checks = [{"cond": c.as_dict(), **chk.as_dict()} for c, chk in checks]
            result.delta = {
                k: v
                for k, v in (
                    ("inventory", inventory_delta(before, after)),
                    ("entities", entity_delta(before, after)),
                )
                if v
            }
            result.detail = detail
            if verdict is Verdict.PASS:
                result.status = VERIFIED
                break
            result.status = UNVERIFIED if verdict is Verdict.UNKNOWN else FAILED
            failures = "; ".join(chk.detail for _, chk in checks if chk.verdict is not Verdict.PASS)
            self.log(
                f"[engine] {step.id} attempt {attempt}/{step.retries + 1} "
                f"{result.status}: {failures or detail}"
            )
            if verdict is Verdict.UNKNOWN:
                break  # retrying cannot make an unobservable world observable
            if step.kind == "wait":
                break  # the wait already polled for the whole timeout

        result.duration = self.clock() - t0
        self._record(result)
        return result

    def run(
        self,
        mission: Mission,
        resume: bool = False,
        on_step=None,
        before_step=None,
        start_at: str | None = None,
    ) -> RunReport:
        """Execute a whole mission. `resume` skips steps a journal already verified.

        `start_at` is an exact resume point (the headless orchestrator's
        checkpoints, live/orch): every step before that id was already played -
        verified, failed or skipped - by the process that saved the game, at
        exactly the tick the save holds. They are reported skipped and not
        replayed, and no walk back is inserted: the save's pose is the
        mission's.
        """
        mission.validate()
        done = verified_steps(self.journal) if (resume and self.journal) else set()
        before_start: set[str] = set()
        if start_at is not None:
            ids = [s.id for s in mission.steps]
            if start_at not in ids:
                raise ValueError(f"start_at {start_at!r} is not a step of {mission.name}")
            before_start = set(ids[: ids.index(start_at)])
        report = RunReport(mission=mission.name, started=time.time())
        skipping_to_checkpoint = False
        # The last walk the resume skipped: where the mission put the
        # character before the first step this process plays. The saved game
        # may hold it elsewhere (a restart lands wherever the autosave was;
        # booting moves it), so that walk is played again first.
        resume_walk: Step | None = None

        for step in mission.steps:
            if step.id in before_start:
                report.results.append(
                    StepResult(
                        step_id=step.id,
                        kind=step.kind,
                        status=SKIPPED,
                        detail="played before the resume point",
                        milestone=step.milestone,
                    )
                )
                continue
            if step.id in done:
                if step.kind == "walk":
                    resume_walk = step
                res = StepResult(
                    step_id=step.id,
                    kind=step.kind,
                    status=SKIPPED,
                    detail="already verified in the journal",
                    milestone=step.milestone,
                )
                report.results.append(res)
                continue
            if skipping_to_checkpoint:
                if step.kind == "checkpoint":
                    skipping_to_checkpoint = False
                else:
                    report.results.append(
                        StepResult(
                            step_id=step.id,
                            kind=step.kind,
                            status=SKIPPED,
                            detail="skipped to the next checkpoint after a failure",
                            milestone=step.milestone,
                        )
                    )
                    continue

            play = [step]
            if resume_walk is not None and step.kind != "walk":
                self.log("[engine] resume: back to the mission's pose before the first step")
                play.insert(0, resume_walk)
            resume_walk = None
            stop = False
            for current in play:
                self.log(f"[engine] {current.describe()}")
                if before_step is not None:
                    before_step(current)
                result = self.run_step(current)
                report.results.append(result)
                if on_step is not None:
                    on_step(current, result)
                if result.status == VERIFIED:
                    continue
                self.log(f"[engine] {current.id}: {result.status} ({result.detail})")
                if result.fatal:
                    report.aborted_at = current.id
                    report.fatal = result.detail
                    stop = True
                    break
                if current.on_fail == "abort":
                    report.aborted_at = current.id
                    stop = True
                    break
                if current.on_fail == "skip_to_checkpoint":
                    skipping_to_checkpoint = True
                    break
            if stop:
                break

        report.finished = time.time()
        self.log(f"[engine] {report.summary()}")
        return report
