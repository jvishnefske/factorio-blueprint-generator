"""Where a simulated run's game time goes, per milestone.

The build-order comparison (current compiler vs the LP planner, live/PROGRESS.md)
needs the same yardsticks for both: game time at the end of each milestone,
and how much of it the character spent walking, hand crafting and waiting.
The engine already measures each step's duration on the world's clock; this
module only adds them up. Attach :meth:`RunStats.on_step` to ``Engine.run``.
"""

from __future__ import annotations

from dataclasses import dataclass, field


@dataclass
class RunStats:
    """Accumulates per-milestone time from engine step results."""

    clock: object  # () -> game seconds now
    milestone_end: dict[str, float] = field(default_factory=dict)
    by_kind: dict[str, dict[str, float]] = field(default_factory=dict)
    order: list[str] = field(default_factory=list)

    def on_step(self, step, result) -> None:
        ms = step.milestone or "-"
        if ms not in self.by_kind:
            self.by_kind[ms] = {}
            self.order.append(ms)
        kinds = self.by_kind[ms]
        kinds[step.kind] = kinds.get(step.kind, 0.0) + float(result.duration)
        if result.status == "verified":
            self.milestone_end[ms] = float(self.clock())

    def total(self, kind: str) -> float:
        return sum(k.get(kind, 0.0) for k in self.by_kind.values())

    def as_dict(self, hand_craft_seconds: float | None = None) -> dict:
        """JSON-ready summary; `hand_craft_seconds` is the world's own count."""
        out = {
            "milestone_end_s": {
                ms: round(self.milestone_end[ms], 1)
                for ms in self.order
                if ms in self.milestone_end
            },
            "walk_s": round(self.total("walk"), 1),
            "craft_step_s": round(self.total("craft"), 1),
            "wait_s": round(self.total("wait"), 1),
            "by_milestone": {
                ms: {k: round(v, 1) for k, v in sorted(self.by_kind[ms].items())}
                for ms in self.order
            },
        }
        if hand_craft_seconds is not None:
            out["hand_craft_s"] = round(hand_craft_seconds, 1)
        return out
