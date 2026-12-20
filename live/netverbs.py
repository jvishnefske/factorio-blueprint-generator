"""The bot's verbs as native input actions: what the GUI bot does with mouse and keys.

One method per thing a step does. Each sends InputActions through a client with
``act(action_type, data)`` (live/netclient.py) and never reads game state: the
backend (live/netexec.py) reads the server's memory to verify. Layouts and what
was seen on a real server are in live/LAN.md.

Positions are tile coordinates (floats); on the wire they are fixed point, tiles x 256.
"""

from __future__ import annotations

import math

from live import netproto as P

FIXED = 256
#: ``Source`` byte of a ClientItemStackLocation that names a stack of the player's own
#: inventory (found live: 0 does nothing, 1 puts the stack on the cursor).
SOURCE_PLAYER = 1
#: ``defines.inventory.character_main``.
INVENTORY_MAIN = 1
QUALITY_NORMAL = 1
#: Walking vectors longer than 1 are rejected by the game ("Bad InputAction::StartWalking").
WALK_VECTOR_LENGTH = 0.9999
SYM_TECH_INDEX = "_ZN13PrototypeListI19TechnologyPrototypeE16indexToPrototypeE"


def fixed(v: float) -> int:
    return round(v * FIXED)


def walk_vector(dx: float, dy: float) -> tuple[float, float]:
    """`(dx, dy)` scaled to the longest vector the game accepts (y grows south)."""
    d = math.hypot(dx, dy)
    if d == 0:
        raise ValueError("no direction to walk in")
    return (dx / d * WALK_VECTOR_LENGTH, dy / d * WALK_VECTOR_LENGTH)


def stack_location(item_id: int, slot: int, extra_id: int = 0) -> tuple:
    """ClientItemStackLocation for slot `slot` of the player's main inventory.

    `extra_id` is the id of the stack's extra-data object when it has one (durability: science
    packs, tools; ServerState.slot_extra_id); the server refuses the location without it."""
    return (item_id, QUALITY_NORMAL, extra_id, 0, (INVENTORY_MAIN, slot), SOURCE_PLAYER)


class Verbs:
    """Typed senders over a client; `items`, `recipes`, `techs` map names to prototype ids."""

    def __init__(self, client, items: dict[str, int], recipes: dict[str, int], techs=None):
        self.client = client
        self.items = items
        self.recipes = recipes
        self.techs = techs or {}

    def _act(self, name: str, data: tuple = ()) -> None:
        self.client.act(P.ACTION[name], data)

    def _id(self, table: dict[str, int], kind: str, name: str) -> int:
        try:
            return table[name]
        except KeyError:
            raise KeyError(f"unknown {kind} {name!r}") from None

    # -- movement and mining ------------------------------------------------

    def walk(self, dx: float, dy: float) -> None:
        self._act("StartWalking", walk_vector(dx, dy))

    def stop_walking(self) -> None:
        self._act("StopWalking")

    def select(self, x: float, y: float) -> None:
        """Point the cursor at a map position: what mining, transfers and rotation act on."""
        self._act("SelectedEntityChanged", (fixed(x), fixed(y)))

    def begin_mining(self) -> None:
        self._act("BeginMining")

    def stop_mining(self) -> None:
        self._act("StopMining")

    # -- inventory and the cursor ---------------------------------------------

    def craft(self, recipe: str, count: int) -> None:
        self._act("Craft", (self._id(self.recipes, "recipe", recipe), count))

    def pick_up(self, item: str, slot: int = 0, extra_id: int = 0) -> None:
        """Put the stack of `item` the player holds onto the cursor."""
        loc = stack_location(self._id(self.items, "item", item), slot, extra_id)
        self._act("CursorTransfer", (loc,))

    def clear_cursor(self) -> None:
        self._act("ClearCursor")

    # -- the world ---------------------------------------------------------------

    def build(self, x: float, y: float, direction: int = 0) -> None:
        """Place the cursor's item. `direction` is the game's 16-step one (N=0, E=4, S=8, W=12)."""
        self._act("Build", ((fixed(x), fixed(y), direction, 0, None, 0, 0),))

    def insert_cursor(self) -> None:
        """Put the whole cursor stack into the selected entity."""
        self._act("FastEntityTransfer", (1,))

    def take_all(self) -> None:
        """Empty hand: move the selected entity's output into the player's inventory."""
        self._act("FastEntityTransfer", (0,))

    def drop_one(self, x: float, y: float) -> None:
        """Put one item of the cursor stack into the entity at (x, y)."""
        self._act("DropItem", (fixed(x), fixed(y)))

    def rotate(self, reverse: bool = False) -> None:
        self._act("RotateEntity", (1 if reverse else 0,))

    # -- machines, research, rocket -------------------------------------------------

    def set_recipe(self, recipe: str) -> None:
        """Set the recipe of the opened machine (open it first)."""
        self._act(
            "SetupAssemblingMachine", ((self._id(self.recipes, "recipe", recipe), QUALITY_NORMAL),)
        )

    def open_selected(self) -> None:
        self._act("OpenGui")

    def close_gui(self) -> None:
        self._act("CloseGui", (0,))

    def research(self, tech: str) -> None:
        self._act("StartResearch", (self._id(self.techs, "technology", tech),))

    def import_blueprint_string(self, blueprint: str, *, temporary: bool = True) -> None:
        """Import a blueprint exchange string directly onto the player's cursor."""
        self._act("ImportBlueprintString", (blueprint.encode("utf-8"), int(temporary), 0, 0))

    def launch_rocket(self, *, destination: int = 5) -> None:
        """Launch the rocket in the opened silo (open it first).

        `destination=5` is ``CargoDestination::Space`` (launch to orbit); works on both
        vanilla (which ignores the mode byte) and Space Age (where mode 0 is a no-op)."""
        self._act("LaunchRocket", (destination, 0, 0))
