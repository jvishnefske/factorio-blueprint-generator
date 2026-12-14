"""Deterministic unit tests for live/events.py (no game, no network, no cv2)."""

from __future__ import annotations

import dataclasses
import random
import subprocess
import sys
import time
from pathlib import Path

import pytest
from reactivex.subject import Subject

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from live.events import (  # noqa: E402
    EntityAdded,
    EntityContentsChanged,
    EntityKey,
    EntityRemoved,
    Event,
    EventConfig,
    FuelLow,
    GamePaused,
    GameResumed,
    GuiChanged,
    InventoryChanged,
    TickGap,
    diff_events,
    entity_key,
    event_stream,
    events_of,
)
from live.mission import EntitySpec, WorldView  # noqa: E402
from live.tickstream import TickScheduler, world_stream  # noqa: E402


class FakeClock:
    """Manual tick source matching tests/test_tickstream.py."""

    def __init__(self, start: int = 0) -> None:
        self.tick = start

    def read(self) -> int:
        return self.tick

    def step(self, delta: int = 1) -> int:
        self.tick += delta
        return self.tick


class TestDiffEventsBasics:
    def test_no_events_when_nothing_changed(self) -> None:
        ent = EntitySpec(
            name="stone-furnace",
            x=10.5,
            y=20.5,
            direction=0,
            recipe="iron-plate",
            contents={"iron-ore": 4, "iron-plate": 2},
            fuel={"coal": 2},  # already below default threshold 5, unchanged
        )
        prev = WorldView(
            x=1.0,
            y=2.0,
            tick=100,
            inventory={"iron-plate": 10, "coal": 5},
            entities=[ent],
        )
        cur = WorldView(
            x=1.5,
            y=2.5,
            tick=101,
            inventory={"coal": 5, "iron-plate": 10},
            entities=[
                EntitySpec(
                    name="stone-furnace",
                    x=10.5,
                    y=20.5,
                    direction=0,
                    recipe="iron-plate",
                    contents={"iron-plate": 2, "iron-ore": 4},
                    fuel={"coal": 2},
                )
            ],
        )
        assert diff_events(prev, cur) == []

    def test_events_are_frozen_and_hashable(self) -> None:
        ev = InventoryChanged(tick=5, item="coal", before=1, after=2)
        with pytest.raises(dataclasses.FrozenInstanceError):
            ev.after = 99  # type: ignore[misc]
        assert isinstance(ev, Event)
        assert ev in {ev}

        key = entity_key(EntitySpec(name="boiler", x=3.0, y=4.0))
        assert key == EntityKey("boiler", 3.0, 4.0)
        assert key == ("boiler", 3.0, 4.0)
        assert (key.name, key.x, key.y) == ("boiler", 3.0, 4.0)

    def test_inventory_changed_add_modify_remove_and_ignore_zero(self) -> None:
        prev = WorldView(tick=10, inventory={"coal": 5, "wood": 3, "stone": 0})
        cur = WorldView(tick=11, inventory={"coal": 8, "iron-plate": 2})

        assert diff_events(prev, cur) == [
            InventoryChanged(tick=11, item="coal", before=5, after=8),
            InventoryChanged(tick=11, item="iron-plate", before=0, after=2),
            InventoryChanged(tick=11, item="wood", before=3, after=0),
        ]

    def test_entity_added_and_removed(self) -> None:
        ghost = EntitySpec(name="stone-furnace-ghost", x=4.0, y=5.0, status="ghost")
        furnace = EntitySpec(
            name="stone-furnace", x=4.0, y=5.0, direction=4, recipe="iron-plate", status="working"
        )
        prev = WorldView(tick=20, entities=[ghost])
        cur = WorldView(tick=21, entities=[furnace])

        assert diff_events(prev, cur) == [
            EntityRemoved(tick=21, entity=EntityKey("stone-furnace-ghost", 4.0, 5.0)),
            EntityAdded(
                tick=21,
                entity=EntityKey("stone-furnace", 4.0, 5.0),
                direction=4,
                recipe="iron-plate",
                status="working",
            ),
        ]

    def test_entity_contents_changed_and_none_is_unobservable(self) -> None:
        prev = WorldView(
            tick=30,
            entities=[
                EntitySpec(
                    name="wooden-chest",
                    x=1.5,
                    y=2.5,
                    contents={"iron-ore": 10, "coal": 4},
                ),
                EntitySpec(name="stone-furnace", x=5.0, y=5.0, contents=None),
                EntitySpec(name="steel-furnace", x=8.0, y=8.0, contents={"iron-plate": 1}),
            ],
        )
        cur = WorldView(
            tick=31,
            entities=[
                EntitySpec(
                    name="wooden-chest",
                    x=1.5,
                    y=2.5,
                    contents={"iron-ore": 6, "iron-plate": 4},
                ),
                EntitySpec(name="stone-furnace", x=5.0, y=5.0, contents={"iron-ore": 5}),
                EntitySpec(name="steel-furnace", x=8.0, y=8.0, contents=None),
            ],
        )

        # Only wooden-chest has observable contents on both sides.
        assert diff_events(prev, cur) == [
            EntityContentsChanged(
                tick=31,
                entity=EntityKey("wooden-chest", 1.5, 2.5),
                item="coal",
                before=4,
                after=0,
            ),
            EntityContentsChanged(
                tick=31,
                entity=EntityKey("wooden-chest", 1.5, 2.5),
                item="iron-ore",
                before=10,
                after=6,
            ),
            EntityContentsChanged(
                tick=31,
                entity=EntityKey("wooden-chest", 1.5, 2.5),
                item="iron-plate",
                before=0,
                after=4,
            ),
        ]

    def test_fuel_low_thresholds_and_edge_trigger(self) -> None:
        cfg = EventConfig(
            fuel_low_default=5,
            fuel_low_by_entity={"boiler": 10, "burner-inserter": 2, "disabled-burner": 0},
        )
        prev = WorldView(
            tick=40,
            entities=[
                EntitySpec(name="stone-furnace", x=0.0, y=0.0, fuel={"coal": 5}),
                EntitySpec(name="boiler", x=2.0, y=0.0, fuel={"coal": 12}),
                EntitySpec(name="burner-inserter", x=4.0, y=0.0, fuel={"coal": 4}),
                EntitySpec(name="disabled-burner", x=6.0, y=0.0, fuel={"coal": 5}),
                EntitySpec(name="already-low", x=8.0, y=0.0, fuel={"coal": 3}),
                EntitySpec(name="freshly-fueled", x=10.0, y=0.0, fuel={}),
                EntitySpec(name="unobserved", x=12.0, y=0.0, fuel=None),
            ],
        )
        cur = WorldView(
            tick=41,
            entities=[
                # Crossed default threshold 5 -> 0 (key dropped when empty)
                EntitySpec(name="stone-furnace", x=0.0, y=0.0, fuel={}),
                # Crossed boiler threshold 10: 12 -> 8
                EntitySpec(name="boiler", x=2.0, y=0.0, fuel={"coal": 8}),
                # Still >= threshold 2 (4 -> 3): no event
                EntitySpec(name="burner-inserter", x=4.0, y=0.0, fuel={"coal": 3}),
                # Disabled via threshold 0: no event
                EntitySpec(name="disabled-burner", x=6.0, y=0.0, fuel={}),
                # Already below threshold (3 -> 2): edge-triggered, no duplicate event
                EntitySpec(name="already-low", x=8.0, y=0.0, fuel={"coal": 2}),
                # Fueled from 0 -> 2 (still < 5, but didn't cross downward): no event
                EntitySpec(name="freshly-fueled", x=10.0, y=0.0, fuel={"coal": 2}),
                # Was None -> dict: no event
                EntitySpec(name="unobserved", x=12.0, y=0.0, fuel={"coal": 1}),
            ],
        )

        assert diff_events(prev, cur, cfg) == [
            FuelLow(
                tick=41,
                entity=EntityKey("boiler", 2.0, 0.0),
                fuel_item="coal",
                amount=8,
                threshold=10,
            ),
            FuelLow(
                tick=41,
                entity=EntityKey("stone-furnace", 0.0, 0.0),
                fuel_item="coal",
                amount=0,
                threshold=5,
            ),
        ]

    def test_gui_changed_via_kwargs_and_snapshot_attribute(self) -> None:
        w1 = WorldView(tick=1)
        w2 = WorldView(tick=2)
        assert diff_events(w1, w2) == []
        assert diff_events(w1, w2, prev_gui="world", cur_gui="window") == [
            GuiChanged(tick=2, before="world", after="window")
        ]
        assert diff_events(w1, w2, prev_gui="world", cur_gui="world") == []
        assert diff_events(w1, w2, prev_gui=0, cur_gui=3) == [GuiChanged(tick=2, before=0, after=3)]

        class GuiWorld(WorldView):
            gui_state: str | None = None

        g1 = GuiWorld(tick=1)
        g1.gui_state = "world"
        g2 = GuiWorld(tick=2)
        g2.gui_state = "menu"
        assert diff_events(g1, g2) == [GuiChanged(tick=2, before="world", after="menu")]

        class GuiTypeWorld(WorldView):
            gui_type: int = 0

        gt1 = GuiTypeWorld(tick=1)
        gt1.gui_type = 0
        gt2 = GuiTypeWorld(tick=2)
        gt2.gui_type = 1
        assert diff_events(gt1, gt2) == [GuiChanged(tick=2, before=0, after=1)]

    def test_unknown_ticks_default_to_zero_without_clock_events(self) -> None:
        prev = WorldView(tick=None, inventory={"coal": 1})
        cur = WorldView(tick=None, inventory={"coal": 2})
        assert diff_events(prev, cur) == [InventoryChanged(tick=0, item="coal", before=1, after=2)]

    def test_event_config_fuel_threshold_lookup(self) -> None:
        cfg = EventConfig(fuel_low_default=4, fuel_low_by_entity={"boiler": 12})
        assert cfg.fuel_threshold("boiler") == 12
        assert cfg.fuel_threshold("stone-furnace") == 4

    def test_game_paused_resumed_and_tick_gap(self) -> None:
        w10 = WorldView(tick=10)
        w10_again = WorldView(tick=10)
        w11 = WorldView(tick=11)
        w15 = WorldView(tick=15)

        # Entering pause
        assert diff_events(w10, w10_again, was_paused=False) == [GamePaused(tick=10)]
        # Staying paused produces no duplicate
        assert diff_events(w10, w10_again, was_paused=True) == []
        # Resuming on next tick
        assert diff_events(w10_again, w11, was_paused=True) == [GameResumed(tick=11)]
        # Normal tick jump
        assert diff_events(w10, w15, was_paused=False) == [TickGap(tick=15, dropped=4)]
        # Resuming with a tick jump emits GameResumed then TickGap
        assert diff_events(w10_again, w15, was_paused=True) == [
            GameResumed(tick=15),
            TickGap(tick=15, dropped=4),
        ]

    def test_deterministic_ordering_independent_of_input_order(self) -> None:
        prev_entities = [
            EntitySpec(name="wooden-chest", x=2.0, y=0.0, contents={"coal": 2, "iron-ore": 5}),
            EntitySpec(name="burner-mining-drill", x=1.0, y=0.0, fuel={"coal": 6, "wood": 6}),
            EntitySpec(name="stone-furnace", x=5.0, y=0.0),
            EntitySpec(name="stone-furnace", x=1.0, y=0.0),
        ]
        cur_entities = [
            EntitySpec(
                name="wooden-chest", x=2.0, y=0.0, contents={"iron-ore": 1, "copper-ore": 3}
            ),
            EntitySpec(name="burner-mining-drill", x=1.0, y=0.0, fuel={"coal": 2, "wood": 1}),
            EntitySpec(name="boiler", x=3.0, y=0.0),
            EntitySpec(name="assembling-machine-1", x=0.0, y=0.0),
        ]

        expected = [
            GameResumed(tick=55),
            TickGap(tick=55, dropped=4),
            GuiChanged(tick=55, before="menu", after="world"),
            InventoryChanged(tick=55, item="coal", before=10, after=8),
            InventoryChanged(tick=55, item="iron-plate", before=0, after=4),
            EntityRemoved(tick=55, entity=EntityKey("stone-furnace", 1.0, 0.0)),
            EntityRemoved(tick=55, entity=EntityKey("stone-furnace", 5.0, 0.0)),
            EntityAdded(tick=55, entity=EntityKey("assembling-machine-1", 0.0, 0.0)),
            EntityAdded(tick=55, entity=EntityKey("boiler", 3.0, 0.0)),
            EntityContentsChanged(
                tick=55,
                entity=EntityKey("wooden-chest", 2.0, 0.0),
                item="coal",
                before=2,
                after=0,
            ),
            EntityContentsChanged(
                tick=55,
                entity=EntityKey("wooden-chest", 2.0, 0.0),
                item="copper-ore",
                before=0,
                after=3,
            ),
            EntityContentsChanged(
                tick=55,
                entity=EntityKey("wooden-chest", 2.0, 0.0),
                item="iron-ore",
                before=5,
                after=1,
            ),
            FuelLow(
                tick=55,
                entity=EntityKey("burner-mining-drill", 1.0, 0.0),
                fuel_item="coal",
                amount=2,
                threshold=5,
            ),
            FuelLow(
                tick=55,
                entity=EntityKey("burner-mining-drill", 1.0, 0.0),
                fuel_item="wood",
                amount=1,
                threshold=5,
            ),
        ]

        rng = random.Random(42)
        for _ in range(10):
            pe = list(prev_entities)
            ce = list(cur_entities)
            rng.shuffle(pe)
            rng.shuffle(ce)
            prev_inv_items = [("iron-plate", 0), ("coal", 10)]
            cur_inv_items = [("iron-plate", 4), ("coal", 8)]
            rng.shuffle(prev_inv_items)
            rng.shuffle(cur_inv_items)

            prev = WorldView(tick=50, inventory=dict(prev_inv_items), entities=pe)
            cur = WorldView(tick=55, inventory=dict(cur_inv_items), entities=ce)
            got = diff_events(
                prev,
                cur,
                prev_gui="menu",
                cur_gui="world",
                was_paused=True,
            )
            assert got == expected


class TestEventStream:
    def test_tick_scheduler_world_stream_all_events_and_filter(self) -> None:
        clock = FakeClock(100)
        sched = TickScheduler(clock.read)

        inventory: dict[str, int] = {"coal": 10}
        entities: list[EntitySpec] = [
            EntitySpec(
                name="stone-furnace",
                x=2.0,
                y=3.0,
                contents={"iron-ore": 4},
                fuel={"coal": 6},
            )
        ]
        gui = "world"

        def observe() -> WorldView:
            return WorldView(
                tick=clock.read(),
                inventory=dict(inventory),
                entities=[
                    EntitySpec(
                        name=e.name,
                        x=e.x,
                        y=e.y,
                        direction=e.direction,
                        recipe=e.recipe,
                        contents=dict(e.contents) if e.contents is not None else None,
                        fuel=dict(e.fuel) if e.fuel is not None else None,
                        status=e.status,
                    )
                    for e in entities
                ],
            )

        ws = world_stream(clock.read, observe, sched)
        ev_obs = event_stream(ws, EventConfig(fuel_low_default=5), read_gui=lambda: gui)

        all_events: list[Event] = []
        inv_events: list[InventoryChanged] = []
        entity_lifecycle: list[Event] = []

        ev_obs.subscribe(all_events.append)
        ev_obs.pipe(events_of(InventoryChanged)).subscribe(inv_events.append)
        ev_obs.pipe(events_of(EntityAdded, EntityRemoved)).subscribe(entity_lifecycle.append)

        # Tick 101: initial snapshot buffered by pairwise, no events yet.
        clock.step(1)
        sched.advance()
        assert all_events == []

        # Tick 102: nothing changed -> still no events.
        clock.step(1)
        sched.advance()
        assert all_events == []

        # Tick 103: inventory + entity added + contents + fuel low + gui change.
        inventory["coal"] = 8
        entities[0].contents = {"iron-ore": 3, "iron-plate": 1}
        entities[0].fuel = {"coal": 4}
        entities.append(EntitySpec(name="wooden-chest", x=5.0, y=5.0))
        gui = "window"
        clock.step(1)
        sched.advance()

        assert all_events == [
            GuiChanged(tick=103, before="world", after="window"),
            InventoryChanged(tick=103, item="coal", before=10, after=8),
            EntityAdded(tick=103, entity=EntityKey("wooden-chest", 5.0, 5.0)),
            EntityContentsChanged(
                tick=103,
                entity=EntityKey("stone-furnace", 2.0, 3.0),
                item="iron-ore",
                before=4,
                after=3,
            ),
            EntityContentsChanged(
                tick=103,
                entity=EntityKey("stone-furnace", 2.0, 3.0),
                item="iron-plate",
                before=0,
                after=1,
            ),
            FuelLow(
                tick=103,
                entity=EntityKey("stone-furnace", 2.0, 3.0),
                fuel_item="coal",
                amount=4,
                threshold=5,
            ),
        ]
        assert inv_events == [InventoryChanged(tick=103, item="coal", before=10, after=8)]
        assert entity_lifecycle == [
            EntityAdded(tick=103, entity=EntityKey("wooden-chest", 5.0, 5.0))
        ]

        # Tick 104: remove wooden-chest; fuel stays 4 -> no duplicate FuelLow.
        entities.pop()
        clock.step(1)
        sched.advance()
        assert all_events[-1] == EntityRemoved(tick=104, entity=EntityKey("wooden-chest", 5.0, 5.0))
        assert len(entity_lifecycle) == 2

    def test_tick_jump_emits_tick_gap_once(self) -> None:
        clock = FakeClock(200)
        sched = TickScheduler(clock.read)
        ws = world_stream(clock.read, lambda: WorldView(tick=None), sched)

        gaps: list[TickGap] = []
        event_stream(ws).pipe(events_of(TickGap)).subscribe(gaps.append)

        # Tick 201: baseline
        clock.step(1)
        sched.advance()
        assert gaps == []

        # Tick 201 -> 206: 4 ticks dropped -> emits TickGap once
        clock.step(5)
        sched.advance()
        assert gaps == [TickGap(tick=206, dropped=4)]

        # Tick 206 -> 207: normal single tick -> no second TickGap
        clock.step(1)
        sched.advance()
        assert gaps == [TickGap(tick=206, dropped=4)]

    def test_pause_and_resume_stream_with_independent_subscribers(self) -> None:
        src: Subject[tuple[int, WorldView]] = Subject()
        ev_obs = event_stream(src)

        sub1: list[Event] = []
        sub2: list[Event] = []
        ev_obs.pipe(events_of(GamePaused, GameResumed)).subscribe(sub1.append)

        src.on_next((10, WorldView(tick=10)))
        src.on_next((10, WorldView(tick=10)))  # paused
        src.on_next((10, WorldView(tick=10)))  # still paused -> no duplicate

        # Second subscriber joins while paused; gets its own fresh state.
        ev_obs.pipe(events_of(GamePaused, GameResumed)).subscribe(sub2.append)
        src.on_next((10, WorldView(tick=10)))  # sub1 still paused; sub2 sees first sample
        src.on_next((10, WorldView(tick=10)))  # sub2 now sees GamePaused
        src.on_next((11, WorldView(tick=11)))  # both see GameResumed

        assert sub1 == [GamePaused(tick=10), GameResumed(tick=11)]
        assert sub2 == [GamePaused(tick=10), GameResumed(tick=11)]

    def test_fuel_low_refires_after_refuel_cycle(self) -> None:
        clock = FakeClock(0)
        sched = TickScheduler(clock.read)
        coal = 8

        def observe() -> WorldView:
            return WorldView(
                tick=clock.read(),
                entities=[
                    EntitySpec(
                        name="burner-mining-drill",
                        x=1.0,
                        y=1.0,
                        fuel={"coal": coal} if coal > 0 else {},
                    )
                ],
            )

        ws = world_stream(clock.read, observe, sched)
        lows: list[FuelLow] = []
        event_stream(ws, EventConfig(fuel_low_by_entity={"burner-mining-drill": 5})).pipe(
            events_of(FuelLow)
        ).subscribe(lows.append)

        for next_coal in (8, 5, 4, 3, 0, 10, 5, 4):
            coal = next_coal
            clock.step(1)
            sched.advance()

        assert lows == [
            FuelLow(
                tick=3,
                entity=EntityKey("burner-mining-drill", 1.0, 1.0),
                fuel_item="coal",
                amount=4,
                threshold=5,
            ),
            FuelLow(
                tick=8,
                entity=EntityKey("burner-mining-drill", 1.0, 1.0),
                fuel_item="coal",
                amount=4,
                threshold=5,
            ),
        ]

    def test_stream_error_propagation_and_unsubscribe(self) -> None:
        clock = FakeClock(0)
        sched = TickScheduler(clock.read)
        fail = False
        calls = 0

        def observe() -> WorldView:
            nonlocal calls
            calls += 1
            if fail:
                raise RuntimeError("snapshot failed")
            return WorldView(tick=clock.read(), inventory={"coal": calls})

        ws = world_stream(clock.read, observe, sched)
        seen: list[Event] = []
        errors: list[Exception] = []

        sub = event_stream(ws).subscribe(on_next=seen.append, on_error=errors.append)
        clock.step(1)
        sched.advance()
        clock.step(1)
        sched.advance()
        assert len(seen) == 1

        sub.dispose()
        clock.step(1)
        sched.advance()
        assert calls == 2

        event_stream(ws).subscribe(on_next=seen.append, on_error=errors.append)
        fail = True
        clock.step(1)
        sched.advance()
        assert len(errors) == 1
        assert isinstance(errors[0], RuntimeError)


class TestPerformanceAndPurity:
    def test_diff_2000_entities_under_budget(self) -> None:
        prev_entities = [
            EntitySpec(
                name="transport-belt" if i % 5 else "stone-furnace",
                x=float(i % 100),
                y=float(i // 100),
                direction=0,
                contents={"iron-ore": i % 10} if i % 5 == 0 else {},
                fuel={"coal": 10} if i % 5 == 0 else None,
            )
            for i in range(2000)
        ]
        cur_entities = [
            EntitySpec(
                name=e.name,
                x=e.x,
                y=e.y,
                direction=e.direction,
                contents=dict(e.contents) if e.contents is not None else None,
                fuel=dict(e.fuel) if e.fuel is not None else None,
            )
            for e in prev_entities
        ]
        # Mutate a handful of entities: 1 removed, 1 added, 2 contents changed, 2 fuel low.
        cur_entities.pop(10)
        cur_entities.append(EntitySpec(name="wooden-chest", x=999.0, y=999.0))
        cur_entities[0].contents = {"iron-ore": 99}
        cur_entities[5].contents = {"iron-plate": 3}
        cur_entities[0].fuel = {"coal": 2}
        cur_entities[15].fuel = {"coal": 1}

        prev = WorldView(tick=1000, inventory={"coal": 50}, entities=prev_entities)
        cur = WorldView(tick=1001, inventory={"coal": 48}, entities=cur_entities)

        # Warm up and verify correctness first.
        events = diff_events(prev, cur)
        assert any(isinstance(e, EntityRemoved) for e in events)
        assert any(isinstance(e, EntityAdded) for e in events)
        assert any(isinstance(e, EntityContentsChanged) for e in events)
        assert any(isinstance(e, FuelLow) for e in events)

        runs = 20
        t0 = time.perf_counter()
        for _ in range(runs):
            diff_events(prev, cur)
        avg_ms = (time.perf_counter() - t0) * 1000.0 / runs

        # Target is < 5 ms; generous bound (25 ms) avoids flakiness on loaded CI.
        assert avg_ms < 25.0, f"diff_events(2000 entities) took {avg_ms:.2f} ms"

    def test_no_cv2_or_memory_reader_imported(self) -> None:
        # In a fresh interpreter: other tests in the same session import live.state.
        code = (
            "import sys, live.events;"
            "bad=[m for m in ('cv2','live.state','live.memscan') if m in sys.modules];"
            "sys.exit(1 if bad else 0)"
        )
        root = Path(__file__).resolve().parent.parent
        assert subprocess.run([sys.executable, "-c", code], cwd=root, check=False).returncode == 0
