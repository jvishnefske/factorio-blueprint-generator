"""Pure parts of the LAN runner (the real run is live; see live/LAN.md)."""

from factorio_bot import gamedata
from live import lan, livenav


def test_trees_and_rocks_are_not_buildings_for_the_obstacle_grid():
    size_of = lan.building_size(gamedata.load())
    assert size_of("stone-furnace") == (2, 2)
    assert size_of("wooden-chest") == (1, 1)
    # the game data says (1, 1) for these: not a building, so livenav's class guess applies
    assert size_of("tree-03") is None and size_of("big-rock") is None
    assert size_of("no-such-entity") is None


def test_a_tree_blocks_a_thin_box_not_a_whole_tile():
    size_of = lan.building_size(gamedata.load())

    class Tree:
        name, cls, x, y, direction = "tree-03", "Tree", 9.375, -68.25, None

    box = livenav.collision_box(Tree, size_of)
    assert box[2] - box[0] < 0.5 and box[3] - box[1] < 0.5
    cells = livenav.blocked_from_entities([Tree], lambda e: True, size_of)
    assert cells == {(9, -69)}


def test_observer_protocol_and_crc_sink_composition():
    class FullObserver:
        def __init__(self):
            self.ticks: list[tuple[int, int]] = []
            self.events: list[tuple[str, dict]] = []

        def on_step_start(self, step):
            return None

        def on_step_end(self, step, result):
            return None

        def on_tick(self, tick: int, crc: int) -> None:
            self.ticks.append((tick, crc))

        def on_session_event(self, event: str, payload: dict) -> None:
            self.events.append((event, payload))

    obs = FullObserver()
    assert isinstance(obs, lan.Observer)

    logged: list[tuple[int, int]] = []

    def base_sink(t: int, c: int) -> None:
        logged.append((t, c))

    assert lan.compose_crc_sink(base_sink, None) is base_sink
    wrapped = lan.compose_crc_sink(base_sink, obs)
    wrapped(10, 0xCAFE)
    assert logged == [(10, 0xCAFE)] and obs.ticks == [(10, 0xCAFE)]

    lan.notify_observer(obs, "on_session_event", "ready", {"seed": 42})
    assert obs.events == [("ready", {"seed": 42})]


def test_observer_errors_in_crc_sink_never_block_crc_log():
    logged: list[tuple[int, int]] = []
    errors: list[str] = []

    class BadTickObserver:
        def on_tick(self, tick: int, crc: int) -> None:
            raise RuntimeError("disk full")

    def base_sink(t: int, c: int) -> None:
        logged.append((t, c))

    wrapped = lan.compose_crc_sink(base_sink, BadTickObserver(), log=errors.append)
    wrapped(42, 0x1234)
    assert logged == [(42, 0x1234)]
    assert any("on_tick" in e and "disk full" in e for e in errors)
    # None and partial observers without the requested method are silent no-ops
    lan.notify_observer(None, "on_session_event", "ready", {})
    lan.notify_observer(object(), "on_session_event", "ready", {})
    assert lan.compose_crc_sink(base_sink, object()) is base_sink
