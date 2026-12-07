"""Pure rendering: Planner -> list of screen lines (+ highlighted line index)."""

from __future__ import annotations

import math

from .state import MAX_HALVES, Planner

HELP = (
    "[a]dd [d]el [+/-]belts [j/k]move [p]hase [m]odules [b]elts/bots "
    "[i]nputs [t]ech [g]enerate [q]uit+save"
)


def _fmt_belts(halves: int) -> str:
    return f"{halves / 2:.1f}"


def render(planner: Planner, width: int = 100) -> tuple[list[str], int | None]:
    """Returns (lines, index-of-highlighted-line or None)."""
    w = max(60, width)
    lines: list[str] = []
    lines.append(
        f" factorio-bot planner   phase:{planner.phase}  belt:{planner.kit_summary()}  "
        f"mode:{planner.mode}  modules:{planner.modules}"
    )
    lines.append(f" tech: {planner.tech_spec}")
    lines.append(f" inputs: {', '.join(planner.inputs) or '(none)'}")
    lines.append("─" * w)
    lines.append(f"   {'ITEM':<32}{'BELTS':>6}{'RATE/S':>9}{'MACHINES':>10}  INFO")
    highlight: int | None = None
    if not planner.rows:
        lines.append("   (empty — press [a] to add an item)")
    for i, row in enumerate(planner.rows):
        marker = "▶" if i == planner.cursor else " "
        rate = planner.rate_of(row)
        rate_s = "?" if math.isnan(rate) else f"{rate:g}"
        machines = "-" if row.machines is None else str(row.machines)
        info = row.error or row.note
        if row.footprint and not row.error:
            info = f"{row.footprint[0]}x{row.footprint[1]}  {info}".strip()
        line = (
            f" {marker} {row.item:<32}{_fmt_belts(row.halves):>6}{rate_s:>9}{machines:>10}  {info}"
        )
        if i == planner.cursor:
            highlight = len(lines)
        lines.append(line[:w])
    lines.append("─" * w)
    if planner.ui_mode == "add":
        lines.append(f" add item: {planner.buffer}_")
        for j, name in enumerate(planner.matches()):
            sel = "▶" if j == planner.match_sel else " "
            lines.append(f"   {sel} {name}")
    elif planner.ui_mode in ("inputs", "tech"):
        lines.append(f" {planner.ui_mode}: {planner.buffer}_")
    else:
        lines.append(f" {HELP}")
        lines.append(
            f" belts per row: 0.5 .. {MAX_HALVES / 2:g} (above 1 belt => 'build xN' copies)"
        )
    lines.append(f" {planner.message}")
    return lines, highlight
