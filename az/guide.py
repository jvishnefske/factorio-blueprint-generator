"""The scripted bootstrap plan that guides iteration 0 of self-play.

The compiler's own M1-M3 mission is 221 primitive steps (walks, trips for three
coal at a time, a chest demo); it cannot be expressed one-to-one in the macro
action set, and its M1 is a primitive exercise, not a speed plan. This is the
same *structure* the compiler's M2/M3 follow, written as macro actions:
bootstrap a smelting loop (a drill+furnace pair and hand-fed furnaces), make
the steam plant, the lab and red science by hand, research the two
technologies. It is verified by replay in SimWorld (tests/test_az_replay.py),
so it is a valid plan, but it is a scripted reference, not the compiler's
mission; the compiler's mission time (2001 s on this map) stays the baseline.
"""

from __future__ import annotations

from az import macro

#: (kind, a, b) macro actions.
REFERENCE: tuple[tuple[str, str, int], ...] = (
    ("mine", "coal", 20),
    ("build_pair", "iron", 0),
    ("fuel_pairs", "iron", 5),
    ("mine", "stone", 40),
    ("mine", "iron-ore", 30),
    ("craft", "stone-furnace", 2),
    ("build_smelter", "iron", 0),
    ("load", "iron", 30),
    ("mine", "copper-ore", 20),
    ("mine", "coal", 20),
    ("build_smelter", "copper", 0),
    ("load", "copper", 20),
    ("wait", "", 60),
    ("take", "smelter:iron", 0),
    ("take", "pair:iron", 0),
    ("take", "smelter:copper", 0),
    ("craft", "burner-mining-drill", 1),
    ("craft", "stone-furnace", 1),
    ("build_pair", "iron", 0),
    ("fuel_pairs", "iron", 5),
    ("craft", "stone-furnace", 1),
    ("craft", "boiler", 1),
    ("craft", "offshore-pump", 1),
    ("mine", "iron-ore", 40),
    ("mine", "coal", 20),
    ("load", "iron", 40),
    ("mine", "copper-ore", 40),
    ("mine", "coal", 30),
    ("load", "copper", 40),
    ("wait", "", 90),
    ("take", "smelter:iron", 0),
    ("take", "pair:iron", 0),
    ("take", "smelter:copper", 0),
    ("craft", "steam-engine", 1),
    ("craft", "small-electric-pole", 2),
    ("craft", "lab", 1),
    ("build_power", "", 0),
    ("build_lab", "", 0),
    ("fuel_boiler", "", 10),
    ("craft", "automation-science-pack", 20),
    ("insert_packs", "", 0),
    ("queue", "automation", 0),
    ("queue", "electric-mining-drill", 0),
    ("fuel_pairs", "iron", 5),
    ("mine", "copper-ore", 20),
    ("load", "copper", 20),
    ("wait", "", 60),
    ("take", "smelter:copper", 0),
    ("take", "pair:iron", 0),
    ("craft", "automation-science-pack", 20),
    ("insert_packs", "", 0),
    ("wait", "", 240),
)


def reference_actions() -> list[int]:
    """The reference plan as macro action ids."""
    return [macro.action_id(k, a, b) for k, a, b in REFERENCE]
