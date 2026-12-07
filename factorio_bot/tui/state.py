"""Planner state machine for the TUI — pure logic, no curses.

The planner holds a list of rows (item, amount in half-belts), a game phase
preset (early/mid/late: tech state + modules + default external inputs), and
the generate pipeline that turns the list into a blueprint book. Keys arrive
as string tokens ("a", "UP", "ENTER", ...) so everything here is unit-testable
without a terminal.
"""

from __future__ import annotations

import json
import math
from dataclasses import dataclass, field
from pathlib import Path

from .. import blueprint, layout, solver, techstate
from ..gamedata import GameData

MAX_HALVES = 8  # 4 belts; above one belt the book says "build xN"
MAX_MATCHES = 8


@dataclass(frozen=True)
class Phase:
    tech: str
    modules: str
    inputs: tuple[str, ...]


PHASES: dict[str, Phase] = {
    "early": Phase(
        tech="packs:red",
        modules="none",
        inputs=("iron-plate", "copper-plate"),
    ),
    "mid": Phase(
        tech="packs:red,green,military,blue",
        modules="none",
        inputs=("iron-plate", "copper-plate", "steel-plate", "plastic-bar"),
    ),
    "late": Phase(
        tech="all",
        modules="prod",
        inputs=("iron-plate", "copper-plate", "steel-plate", "plastic-bar"),
    ),
}
PHASE_ORDER = ("early", "mid", "late")
MODULE_ORDER = ("none", "prod", "speed")
MODE_ORDER = ("belts", "bots")


@dataclass
class Row:
    item: str
    halves: int = 2  # 2 halves = 1 full belt
    machines: int | None = None
    footprint: tuple[int, int] | None = None
    note: str = ""
    error: str | None = None

    @property
    def belts(self) -> float:
        return self.halves / 2

    def clear_result(self) -> None:
        self.machines = None
        self.footprint = None
        self.note = ""
        self.error = None


@dataclass
class Planner:
    gd: GameData
    path: Path
    out_path: Path
    phase: str = "mid"
    tech_spec: str = PHASES["mid"].tech
    modules: str = PHASES["mid"].modules
    mode: str = "belts"
    inputs: list[str] = field(default_factory=lambda: list(PHASES["mid"].inputs))
    rows: list[Row] = field(default_factory=list)
    cursor: int = 0
    message: str = "press [a] to add an item"
    ui_mode: str = "normal"  # normal | add | inputs | tech
    buffer: str = ""
    match_sel: int = 0
    quit_requested: bool = False

    # -- derived (cached per tech spec) -------------------------------------

    def _tech_state(self) -> techstate.TechState:
        if getattr(self, "_tech_cache_key", None) != self.tech_spec:
            self._tech_cache = techstate.TechState.from_spec(self.gd, self.tech_spec)
            self._tech_cache_key = self.tech_spec
        return self._tech_cache

    def kit_summary(self) -> str:
        try:
            kit = self._tech_state().kit()
        except ValueError as exc:
            return f"kit error: {exc}"
        return f"{kit.belt} {kit.belt_items_per_sec:g}/s"

    def belt_speed(self) -> float:
        return self._tech_state().kit().belt_items_per_sec

    def producible_items(self) -> list[str]:
        tech = self._tech_state()
        names = {
            res.name
            for rec in tech.unlocked_recipes
            for res in self.gd.recipes[rec].results
            if res.type == "item"
        }
        return sorted(names)

    def matches(self) -> list[str]:
        needle = self.buffer.strip().lower()
        pool = self.producible_items()
        if not needle:
            return pool[:MAX_MATCHES]
        exact = [n for n in pool if n == needle]
        prefix = [n for n in pool if n.startswith(needle) and n != needle]
        inner = [n for n in pool if needle in n and not n.startswith(needle)]
        return (exact + prefix + inner)[:MAX_MATCHES]

    # -- persistence ---------------------------------------------------------

    def save(self) -> None:
        data = {
            "phase": self.phase,
            "tech": self.tech_spec,
            "modules": self.modules,
            "mode": self.mode,
            "inputs": self.inputs,
            "rows": [{"item": r.item, "halves": r.halves} for r in self.rows],
        }
        self.path.write_text(json.dumps(data, indent=2) + "\n")

    @classmethod
    def load(cls, gd: GameData, path: Path, out_path: Path) -> Planner:
        planner = cls(gd=gd, path=path, out_path=out_path)
        if path.exists():
            data = json.loads(path.read_text())
            planner.phase = data.get("phase", planner.phase)
            preset = PHASES.get(planner.phase, PHASES["mid"])
            planner.tech_spec = data.get("tech", preset.tech)
            planner.modules = data.get("modules", preset.modules)
            planner.mode = data.get("mode", planner.mode)
            planner.inputs = list(data.get("inputs", preset.inputs))
            planner.rows = [
                Row(item=r["item"], halves=int(r.get("halves", 2)))
                for r in data.get("rows", [])
                if r.get("item") in gd.items
            ]
            planner.message = f"loaded {len(planner.rows)} rows from {path.name}"
        return planner

    # -- actions -------------------------------------------------------------

    def _clear_results(self) -> None:
        for row in self.rows:
            row.clear_result()

    def apply_phase(self, name: str) -> None:
        preset = PHASES[name]
        self.phase = name
        self.tech_spec = preset.tech
        self.modules = preset.modules
        self.inputs = list(preset.inputs)
        self._clear_results()
        self.message = f"phase {name}: tech={preset.tech}"

    def add_item(self, name: str) -> None:
        for i, row in enumerate(self.rows):
            if row.item == name:
                self.cursor = i
                self.message = f"{name} already listed"
                return
        self.rows.append(Row(item=name))
        self.cursor = len(self.rows) - 1
        self.message = f"added {name} (1 belt)"

    # -- key handling ----------------------------------------------------------

    def handle(self, key: str) -> None:
        if self.ui_mode == "normal":
            self._handle_normal(key)
        elif self.ui_mode == "add":
            self._handle_add(key)
        else:  # inputs / tech text editors
            self._handle_text(key)

    def _handle_normal(self, key: str) -> None:
        if key == "q":
            self.save()
            self.quit_requested = True
        elif key in ("UP", "k"):
            self.cursor = max(0, self.cursor - 1)
        elif key in ("DOWN", "j"):
            self.cursor = min(max(len(self.rows) - 1, 0), self.cursor + 1)
        elif key == "a":
            self.ui_mode = "add"
            self.buffer = ""
            self.match_sel = 0
            self.message = "type to search; ENTER adds, ESC cancels"
        elif key == "d" and self.rows:
            gone = self.rows.pop(self.cursor)
            self.cursor = min(self.cursor, max(len(self.rows) - 1, 0))
            self.message = f"removed {gone.item}"
        elif key in ("+", "=") and self.rows:
            row = self.rows[self.cursor]
            row.halves = min(MAX_HALVES, row.halves + 1)
            row.clear_result()
        elif key == "-" and self.rows:
            row = self.rows[self.cursor]
            row.halves = max(1, row.halves - 1)
            row.clear_result()
        elif key == "p":
            order = PHASE_ORDER
            self.apply_phase(order[(order.index(self.phase) + 1) % len(order)])
        elif key == "m":
            order = MODULE_ORDER
            self.modules = order[(order.index(self.modules) + 1) % len(order)]
            self._clear_results()
            self.message = f"modules: {self.modules}"
        elif key == "b":
            order = MODE_ORDER
            self.mode = order[(order.index(self.mode) + 1) % len(order)]
            self._clear_results()
            self.message = f"mode: {self.mode}"
        elif key == "i":
            self.ui_mode = "inputs"
            self.buffer = ", ".join(self.inputs)
            self.message = "edit external inputs (comma separated); ENTER saves, ESC cancels"
        elif key == "t":
            self.ui_mode = "tech"
            self.buffer = self.tech_spec
            self.message = "edit tech spec; ENTER saves, ESC cancels"
        elif key == "g":
            self.generate()

    def _handle_add(self, key: str) -> None:
        matches = self.matches()
        if key == "ESC":
            self.ui_mode = "normal"
            self.message = ""
        elif key == "ENTER":
            if matches:
                self.add_item(matches[min(self.match_sel, len(matches) - 1)])
                self.ui_mode = "normal"
            else:
                self.message = "no match"
        elif key in ("UP",):
            self.match_sel = max(0, self.match_sel - 1)
        elif key in ("DOWN",):
            self.match_sel = min(max(len(matches) - 1, 0), self.match_sel + 1)
        elif key == "BACKSPACE":
            self.buffer = self.buffer[:-1]
            self.match_sel = 0
        elif len(key) == 1 and key.isprintable():
            self.buffer += key
            self.match_sel = 0

    def _handle_text(self, key: str) -> None:
        if key == "ESC":
            self.ui_mode = "normal"
            self.message = "cancelled"
        elif key == "ENTER":
            self._commit_text()
        elif key == "BACKSPACE":
            self.buffer = self.buffer[:-1]
        elif len(key) == 1 and key.isprintable():
            self.buffer += key

    def _commit_text(self) -> None:
        text = self.buffer.strip()
        if self.ui_mode == "inputs":
            names = [n.strip() for n in text.split(",") if n.strip()]
            unknown = [n for n in names if n not in self.gd.items and n not in self.gd.fluids]
            if unknown:
                self.message = f"unknown: {', '.join(unknown)}"
                return
            self.inputs = names
            self.message = f"{len(names)} external inputs"
        else:  # tech
            try:
                techstate.TechState.from_spec(self.gd, text).kit()
            except ValueError as exc:
                self.message = f"bad tech spec: {exc}"
                return
            self.tech_spec = text
            self.message = f"tech: {text}"
        self._clear_results()
        self.ui_mode = "normal"

    # -- generation ------------------------------------------------------------

    def generate(self, progress=None) -> None:
        if not self.rows:
            self.message = "nothing to generate — add items first"
            return
        try:
            tech = self._tech_state()
            belt_speed = self.belt_speed()
        except ValueError as exc:
            self.message = f"tech error: {exc}"
            return
        declared = frozenset(self.inputs)
        books: list[dict] = []
        errors = 0
        for i, row in enumerate(self.rows):
            if progress:
                progress(f"generating {row.item} ({i + 1}/{len(self.rows)})")
            row.clear_result()
            full, half = divmod(row.halves, 2)
            units = []
            if full:
                units.append((belt_speed, "1 belt", full))
            if half:
                units.append((belt_speed / 2, "half belt", 1))
            machines = 0
            try:
                for rate, kind, copies in units:
                    plan = solver.solve(
                        self.gd, tech, row.item, rate, inputs=declared, modules=self.modules
                    )
                    bp_string, report = layout.build_blueprint(self.gd, plan, mode=self.mode)
                    bp_json = blueprint.decode(bp_string)
                    label = f"{row.item} — {kind}"
                    if copies > 1:
                        label += f" (build x{copies})"
                    bp_json["blueprint"]["label"] = label
                    books.append(bp_json)
                    machines += copies * sum(s.machines for s in plan.stages)
                    row.footprint = tuple(report["footprint"])
                row.machines = machines
                notes = []
                if full > 1 or (full and half):
                    notes.append(f"{full}x full" + (" + half" if half else ""))
                if plan.warnings:
                    notes.append(f"{len(plan.warnings)} warn")
                row.note = ", ".join(notes)
            except (ValueError, layout.LayoutError) as exc:
                row.error = str(exc).split("\n")[0][:60]
                errors += 1
        if books:
            book = blueprint.assemble_book(books, label=f"factorio-bot ({self.phase})")
            self.out_path.write_text(blueprint.encode(book) + "\n")
            self.message = f"wrote {len(books)} blueprints to {self.out_path.name}"
            if errors:
                self.message += f" ({errors} rows failed)"
        else:
            self.message = "all rows failed — see errors"
        self.save()

    # -- display helpers -------------------------------------------------------

    def rate_of(self, row: Row) -> float:
        try:
            return row.belts * self.belt_speed()
        except ValueError:
            return math.nan
