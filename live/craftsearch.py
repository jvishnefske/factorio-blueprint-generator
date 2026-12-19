"""Where a recipe lands among the character screen's crafting-search results.

The bot crafts by typing a recipe's name into the crafting search and
clicking a result. The results keep the full grid's layout: the tab is the
item group, every subgroup starts a new row, rows are GRID_COLUMNS wide and
recipes within a subgroup follow their `order`. Only unlocked recipes show.
So "inserter" lists the burner inserter, the inserter, and (after
`automation`) the long-handed inserter, in that order, and clicking the
first result crafted burner inserters (live, C4, m5-0556-craft,
run-20261214-064456: 0/2 inserters, +2 burner-inserter).

A machine's recipe picker ("Select a recipe for assembling") lays its
search results out the same way, 10 to a row at the same 30 px pitch, but
lists only what that machine can craft (live, C4, m5-1551-recipe,
run-20261214-151557, 48:58: "inserter" showed the burner inserter, the
inserter and the long-handed inserter at x 505, 535, 565, and clicking the
first set the burner inserter).

The table (live/data/craft-search.json) comes from the game's own data by
tools/craft_search.py.
"""

from __future__ import annotations

import json
from functools import cache
from pathlib import Path

TABLE = Path(__file__).resolve().parent / "data" / "craft-search.json"
#: Results per row in the character screen's crafting grid (1280x720, UI 100%).
GRID_COLUMNS = 10


@cache
def table() -> dict[str, dict]:
    return json.loads(TABLE.read_text())


def query(recipe: str) -> str:
    """What the bot types for `recipe` (live/actions.py do_craft and
    do_set_recipe): its English name as the game spells it. The search
    keeps a hyphen a hyphen: "long handed inserter" found nothing in the
    recipe picker (live, C4, m5-1653-recipe, run-20261214-164200, 9:31),
    the name is "Long-handed inserter". Names the locale did not resolve
    (the table holds the id) fall back to the id with spaces."""
    entry = table().get(recipe)
    if entry is None or entry["name"] == recipe:
        return recipe.replace("-", " ")
    return entry["name"].lower()


def matches(text: str, unlocked: set[str] | frozenset[str]) -> list[str]:
    """Unlocked recipes whose English name contains `text`, in grid order.

    The whole text, not word by word: "long handed inserter" matched
    nothing live (m5-1653), though each of its words is in the name."""
    t = table()
    text = text.lower()
    found = [
        name
        for name in unlocked
        if name in t and not t[name]["hidden"] and text in t[name]["name"].lower()
    ]
    return sorted(found, key=lambda n: t[n]["key"])


def layout(text: str, unlocked: set[str] | frozenset[str]) -> dict[tuple[int, int], str]:
    """(column, row) -> recipe on the tab a search for `text` opens: the
    first group (in group order) with a match."""
    t = table()
    found = matches(text, unlocked)
    if not found:
        return {}
    group = t[found[0]]["group"]
    out: dict[tuple[int, int], str] = {}
    col = row = 0
    subgroup = t[found[0]]["key"][2]
    for name in found:
        if t[name]["group"] != group:
            break
        if t[name]["key"][2] != subgroup:
            subgroup = t[name]["key"][2]
            row, col = row + 1, 0
        out[(col, row)] = name
        col += 1
        if col == GRID_COLUMNS:
            row, col = row + 1, 0
    return out


def result_slot(recipe: str, unlocked: set[str] | frozenset[str]) -> tuple[int, int] | None:
    """(column, row) of `recipe` among the search results for its own name,
    or None when it is not on the tab the search opens (an earlier group also
    matches) or the table does not know it."""
    if recipe not in table():
        return None
    for slot, name in layout(query(recipe), unlocked).items():
        if name == recipe:
            return slot
    return None


def picker_unlocked(
    unlocked: set[str] | frozenset[str], categories, recipe_category
) -> frozenset[str]:
    """The unlocked recipes a machine's recipe picker lists: those whose
    category (`recipe_category(name)`, None when unknown) the machine crafts."""
    return frozenset(r for r in unlocked if recipe_category(r) in categories)
