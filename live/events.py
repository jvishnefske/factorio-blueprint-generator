"""Pure, game-free world-snapshot diffing and ReactiveX event stream (backlog B1).

Turns a tick-stamped stream of :class:`~live.mission.WorldView` snapshots (such
as :func:`live.tickstream.world_stream`) into discrete, immutable, tick-stamped
events by diffing consecutive snapshots.

All event dataclasses are frozen and hashable, carry the game ``tick`` (never
wall-clock time), and are emitted in a deterministic canonical order within
each tick:

1. Clock / lifecycle: :class:`GamePaused`, :class:`GameResumed`, :class:`TickGap`
2. GUI state: :class:`GuiChanged`
3. Player inventory: :class:`InventoryChanged` (sorted by ``item``)
4. World entities: :class:`EntityRemoved`, :class:`EntityAdded`,
   :class:`EntityContentsChanged`, :class:`FuelLow` (each sorted by entity key,
   then item name)
"""

from __future__ import annotations

from collections.abc import Callable, Mapping
from dataclasses import dataclass, field
from enum import Enum
from typing import Any, NamedTuple, TypeVar, overload

import reactivex as rx
from reactivex import Observable
from reactivex import operators as ops

from live.mission import EntitySpec, WorldView

GuiState = str | int | None


class _Unset(Enum):
    TOKEN = 0


_UNSET = _Unset.TOKEN


class EntityKey(NamedTuple):
    """Stable identity of an entity in a :class:`WorldView` snapshot."""

    name: str
    x: float
    y: float


def entity_key(entity: EntitySpec) -> EntityKey:
    """Return the :class:`EntityKey` for an :class:`EntitySpec`."""
    return EntityKey(entity.name, entity.x, entity.y)


# -- events -------------------------------------------------------------------


@dataclass(frozen=True)
class Event:
    """Base class for all tick-stamped world events."""

    tick: int


@dataclass(frozen=True)
class InventoryChanged(Event):
    """Player inventory count for ``item`` changed between snapshots."""

    item: str
    before: int
    after: int


@dataclass(frozen=True)
class EntityAdded(Event):
    """An entity appeared that was not present in the previous snapshot."""

    entity: EntityKey
    direction: int | None = None
    recipe: str | None = None
    status: str | None = None


@dataclass(frozen=True)
class EntityRemoved(Event):
    """An entity from the previous snapshot is no longer present."""

    entity: EntityKey


@dataclass(frozen=True)
class EntityContentsChanged(Event):
    """An existing entity's observed contents for ``item`` changed."""

    entity: EntityKey
    item: str
    before: int
    after: int


@dataclass(frozen=True)
class FuelLow(Event):
    """An existing entity's fuel for ``fuel_item`` crossed below ``threshold``."""

    entity: EntityKey
    fuel_item: str
    amount: int
    threshold: int


@dataclass(frozen=True)
class GuiChanged(Event):
    """The observed GUI state changed between snapshots."""

    before: GuiState
    after: GuiState


@dataclass(frozen=True)
class GamePaused(Event):
    """Game tick stopped advancing between consecutive observations."""


@dataclass(frozen=True)
class GameResumed(Event):
    """Game tick began advancing again after a paused observation."""


@dataclass(frozen=True)
class TickGap(Event):
    """One or more game ticks were skipped between consecutive snapshots."""

    dropped: int


# -- configuration ------------------------------------------------------------


@dataclass(frozen=True)
class EventConfig:
    """Configurable thresholds for :func:`diff_events` and :func:`event_stream`.

    ``fuel_low_by_entity`` maps an entity prototype name (e.g. ``"boiler"``,
    ``"burner-mining-drill"``) to its low-fuel threshold. Entity kinds absent
    from that mapping fall back to ``fuel_low_default``. A threshold ``<= 0``
    disables :class:`FuelLow` for that entity kind.
    """

    fuel_low_default: int = 5
    fuel_low_by_entity: Mapping[str, int] = field(default_factory=dict)

    def fuel_threshold(self, entity_name: str) -> int:
        """Low-fuel threshold for ``entity_name``."""
        return self.fuel_low_by_entity.get(entity_name, self.fuel_low_default)


DEFAULT_CONFIG = EventConfig()


def _read_gui_attr(world: Any) -> GuiState:
    """Read optional GUI state from a snapshot if present (WorldView has none yet)."""
    for attr in ("gui_state", "gui", "gui_type"):
        val = getattr(world, attr, _UNSET)
        if val is not _UNSET:
            return val
    return None


# -- snapshot differ ----------------------------------------------------------


def diff_events(
    prev: WorldView,
    cur: WorldView,
    config: EventConfig | None = None,
    *,
    prev_tick: int | None = None,
    cur_tick: int | None = None,
    prev_gui: GuiState | _Unset = _UNSET,
    cur_gui: GuiState | _Unset = _UNSET,
    was_paused: bool = False,
) -> list[Event]:
    """Diff two consecutive :class:`WorldView` snapshots into tick-stamped events.

    Parameters
    ----------
    prev, cur:
        Consecutive world snapshots.
    config:
        Optional :class:`EventConfig` controlling per-entity fuel thresholds.
    prev_tick, cur_tick:
        Optional tick overrides (used when snapshots carry ``tick=None`` and
        ticks come from an outer ``(tick, world)`` stream).
    prev_gui, cur_gui:
        Optional GUI state overrides; when omitted, GUI state is read from
        ``gui_state`` / ``gui`` / ``gui_type`` attributes on ``prev``/``cur``
        if present (plain :class:`WorldView` has none, yielding no spurious
        :class:`GuiChanged` events).
    was_paused:
        Whether the previous observation was already paused. Suppresses
        duplicate :class:`GamePaused` events and triggers :class:`GameResumed`
        when the tick advances again.
    """
    cfg = DEFAULT_CONFIG if config is None else config
    t_prev = prev_tick if prev_tick is not None else prev.tick
    t_cur = cur_tick if cur_tick is not None else cur.tick
    tick = t_cur if t_cur is not None else (t_prev if t_prev is not None else 0)

    events: list[Event] = []

    # 1. Clock / pause / gap events.
    if t_prev is not None and t_cur is not None:
        if t_cur <= t_prev:
            if not was_paused:
                events.append(GamePaused(tick=tick))
        else:
            if was_paused:
                events.append(GameResumed(tick=tick))
            delta = t_cur - t_prev
            if delta > 1:
                events.append(TickGap(tick=tick, dropped=delta - 1))

    # 2. GUI state.
    g_prev = _read_gui_attr(prev) if prev_gui is _UNSET else prev_gui
    g_cur = _read_gui_attr(cur) if cur_gui is _UNSET else cur_gui
    if g_prev != g_cur:
        events.append(GuiChanged(tick=tick, before=g_prev, after=g_cur))

    # 3. Player inventory.
    prev_inv = prev.inventory
    cur_inv = cur.inventory
    if prev_inv is not cur_inv and prev_inv != cur_inv:
        for item in sorted(prev_inv.keys() | cur_inv.keys()):
            before = int(prev_inv.get(item, 0))
            after = int(cur_inv.get(item, 0))
            if before != after:
                events.append(InventoryChanged(tick=tick, item=item, before=before, after=after))

    # 4. World entities: use plain 3-tuples in the hot path, wrap in EntityKey only on events.
    prev_entities = prev.entities
    cur_entities = cur.entities
    if prev_entities or cur_entities:
        prev_map: dict[tuple[str, float, float], EntitySpec] = {
            (e.name, e.x, e.y): e for e in prev_entities
        }
        cur_map: dict[tuple[str, float, float], EntitySpec] = {
            (e.name, e.x, e.y): e for e in cur_entities
        }

        added: list[tuple[tuple[str, float, float], EntitySpec]] = []
        contents_changes: list[tuple[tuple[str, float, float], str, int, int]] = []
        fuel_lows: list[tuple[tuple[str, float, float], str, int, int]] = []

        fuel_by_entity = cfg.fuel_low_by_entity
        fuel_default = cfg.fuel_low_default

        for raw_key, cur_ent in cur_map.items():
            prev_ent = prev_map.get(raw_key)
            if prev_ent is None:
                added.append((raw_key, cur_ent))
                continue

            pc = prev_ent.contents
            cc = cur_ent.contents
            if pc is not cc and pc is not None and cc is not None and pc != cc:
                for item in sorted(pc.keys() | cc.keys()):
                    before = int(pc.get(item, 0))
                    after = int(cc.get(item, 0))
                    if before != after:
                        contents_changes.append((raw_key, item, before, after))

            pf = prev_ent.fuel
            cf = cur_ent.fuel
            if pf is not cf and pf is not None and cf is not None and pf != cf:
                threshold = fuel_by_entity.get(raw_key[0], fuel_default)
                if threshold > 0:
                    for fuel_item in sorted(pf.keys() | cf.keys()):
                        before = int(pf.get(fuel_item, 0))
                        after = int(cf.get(fuel_item, 0))
                        if before >= threshold and after < threshold:
                            fuel_lows.append((raw_key, fuel_item, after, threshold))

        # Only scan prev_map for removals when some previous entity is missing.
        removed_count = len(prev_map) - (len(cur_map) - len(added))
        if removed_count > 0:
            removed_keys = sorted(k for k in prev_map if k not in cur_map)
            for raw_key in removed_keys:
                events.append(EntityRemoved(tick=tick, entity=EntityKey(*raw_key)))

        if added:
            added.sort(key=lambda pair: pair[0])
            for raw_key, ent in added:
                events.append(
                    EntityAdded(
                        tick=tick,
                        entity=EntityKey(*raw_key),
                        direction=ent.direction,
                        recipe=ent.recipe,
                        status=ent.status,
                    )
                )

        if contents_changes:
            contents_changes.sort(key=lambda row: (row[0], row[1]))
            for raw_key, item, before, after in contents_changes:
                events.append(
                    EntityContentsChanged(
                        tick=tick,
                        entity=EntityKey(*raw_key),
                        item=item,
                        before=before,
                        after=after,
                    )
                )

        if fuel_lows:
            fuel_lows.sort(key=lambda row: (row[0], row[1]))
            for raw_key, fuel_item, amount, threshold in fuel_lows:
                events.append(
                    FuelLow(
                        tick=tick,
                        entity=EntityKey(*raw_key),
                        fuel_item=fuel_item,
                        amount=amount,
                        threshold=threshold,
                    )
                )

    return events


# -- ReactiveX stream & operators ---------------------------------------------


def event_stream(
    stream: Observable[tuple[int, WorldView]],
    config: EventConfig | None = None,
    *,
    read_gui: Callable[[], GuiState] | None = None,
) -> Observable[Event]:
    """Turn a ``(tick, WorldView)`` observable into a stream of :class:`Event`s.

    Uses ``pairwise`` + ``flat_map`` over ``stream``. Each subscription keeps
    its own pause-tracking state via ``rx.defer``.
    """
    cfg = DEFAULT_CONFIG if config is None else config

    def _subscribe_factory(_scheduler: Any = None) -> Observable[Event]:
        paused = False

        def _attach_gui(
            sample: tuple[int, WorldView],
        ) -> tuple[int, WorldView, GuiState | _Unset]:
            t, world = sample
            gui: GuiState | _Unset = read_gui() if read_gui is not None else _UNSET
            return (t, world, gui)

        def _diff_pair(
            pair: tuple[
                tuple[int, WorldView, GuiState | _Unset],
                tuple[int, WorldView, GuiState | _Unset],
            ],
        ) -> Observable[Event]:
            nonlocal paused
            (prev_t, prev_w, prev_g), (cur_t, cur_w, cur_g) = pair
            t_prev = prev_w.tick if prev_w.tick is not None else prev_t
            t_cur = cur_w.tick if cur_w.tick is not None else cur_t
            batch = diff_events(
                prev_w,
                cur_w,
                cfg,
                prev_tick=t_prev,
                cur_tick=t_cur,
                prev_gui=prev_g,
                cur_gui=cur_g,
                was_paused=paused,
            )
            if t_prev is not None and t_cur is not None:
                paused = t_cur <= t_prev
            return rx.from_iterable(batch)

        return stream.pipe(
            ops.map(_attach_gui),
            ops.pairwise(),
            ops.flat_map(_diff_pair),
        )

    return rx.defer(_subscribe_factory)


E = TypeVar("E", bound=Event)


@overload
def events_of(kind: type[E]) -> Callable[[Observable[Event]], Observable[E]]:
    """One kind: the operator keeps that kind's events, typed as it."""


@overload
def events_of(
    kind: type[Event], *more: type[Event]
) -> Callable[[Observable[Event]], Observable[Event]]:
    """Several kinds: the operator keeps the events of any of them."""


def events_of(
    kind: type[Event], *more: type[Event]
) -> Callable[[Observable[Event]], Observable[Any]]:
    """RxPY operator filtering an event stream to instances of ``kind`` (or ``*more``)."""
    kinds: type[Event] | tuple[type[Event], ...] = (kind, *more) if more else kind
    return ops.filter(lambda ev: isinstance(ev, kinds))


__all__ = [
    "DEFAULT_CONFIG",
    "EntityAdded",
    "EntityContentsChanged",
    "EntityKey",
    "EntityRemoved",
    "Event",
    "EventConfig",
    "FuelLow",
    "GamePaused",
    "GameResumed",
    "GuiChanged",
    "GuiState",
    "InventoryChanged",
    "TickGap",
    "diff_events",
    "entity_key",
    "event_stream",
    "events_of",
]
