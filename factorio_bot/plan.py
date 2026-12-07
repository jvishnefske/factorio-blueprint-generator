"""Shared plan types: the interface between the solver and the layout engine."""

from __future__ import annotations

from dataclasses import dataclass, field


@dataclass
class Kit:
    """Best buildable logistics hardware under the given tech state (entity names)."""

    belt: str
    underground: str
    splitter: str
    inserter: str
    long_inserter: str | None  # None until researched
    pole: str
    pipe: str
    pipe_to_ground: str
    requester_chest: str | None  # None until logistic system researched
    provider_chest: str | None
    belt_items_per_sec: float
    underground_max_gap: int  # max tiles *between* the two ends
    pipe_to_ground_max_gap: int
    # Estimated items/sec one kit.inserter moves under this tech state's hand-size
    # bonuses; the solver adds machines so no single machine's flow exceeds it.
    inserter_items_per_sec: float = 1e9


@dataclass
class Stage:
    """One recipe worth of production: N identical machines."""

    recipe: str
    machine: str  # entity name
    machines: int  # ceil of exact need
    machines_exact: float
    crafts_per_sec: float  # total across the stage, module-adjusted
    modules: list[str] = field(default_factory=list)  # per machine
    inputs: dict[str, float] = field(default_factory=dict)  # name -> units/sec (items & fluids)
    outputs: dict[str, float] = field(default_factory=dict)
    fuel: str | None = None  # burner machines: fuel item fed on the input belt
    fuel_rate: float = 0.0  # items/sec of fuel across the stage


@dataclass
class Plan:
    target: str
    rate: float  # requested items/sec of target
    stages: list[Stage]  # topological: every stage appears after the stages feeding it
    external_inputs: dict[str, float]  # name -> units/sec entering the blueprint
    byproducts: dict[str, float]  # name -> units/sec produced but unconsumed (excl. target)
    kit: Kit
    warnings: list[str] = field(default_factory=list)
