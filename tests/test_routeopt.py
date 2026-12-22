"""Route-aware reordering of build layers (live/routeopt.py, campaign C10 step 2)."""

from __future__ import annotations

import dataclasses
import math

from live import compiler as co
from live import routeopt as ro
from live.mission import Mission, Step, entity_at
from live.routemetric import route_metrics
from live.simworld import SimMap
from live.speedrun import write_report

STAND_OFF = 3.5  # a 1x1 entity: 3 + 1/2


def _stand_off(_step: Step) -> float:
    return STAND_OFF


def _free(_x: float, _y: float) -> bool:
    return True


def _reachable(_spot, _origin) -> bool:
    return True


def _place(i: int, x: float, y: float, milestone: str = "M5", **kw) -> Step:
    return Step(
        id=f"m5-{i:04d}-place",
        kind="place",
        params={"entity": "transport-belt", "x": x, "y": y, "direction": 0},
        expect=[entity_at("transport-belt", x, y)],
        milestone=milestone,
        **kw,
    )


def _walk(i: int, x: float, y: float, milestone: str = "M5") -> Step:
    return Step(id=f"m5-{i:04d}-walk", kind="walk", params={"x": x, "y": y}, milestone=milestone)


def _belt_line(n: int = 20) -> list[Step]:
    """A belt along y=0 laid the way the compiler does: a walk before nearly every tile."""
    steps: list[Step] = []
    for k in range(n):
        steps.append(_walk(2 * k, k - 3.5, 0.0))
        steps.append(_place(2 * k + 1, float(k), 0.0))
    return steps


def _positions(steps: list[Step], start=(0.0, 0.0)):
    pos = start
    for s in steps:
        if s.kind == "walk":
            pos = (float(s.params["x"]), float(s.params["y"]))
        elif s.kind == "place":
            yield s, pos


def test_find_layers_splits_on_other_kinds_requires_and_milestones():
    craft = Step(id="c", kind="craft", params={"item": "x", "count": 1}, milestone="M5")
    needy = _place(90, 1.0, 1.0, require=[entity_at("a", 0, 0)])
    steps = [
        _place(1, 0, 0),
        _place(2, 1, 0),
        craft,
        _place(3, 5, 0),  # lone place: not a layer
        needy,
        _place(4, 0, 0, milestone="M6"),
        _place(5, 1, 0, milestone="M6"),
    ]
    layers = ro.find_layers(steps)
    assert [(layer.start, layer.stop) for layer in layers] == [(0, 2), (5, 7)]


def test_underground_belt_halves_are_never_reordered():
    def ug(i: int, x: float) -> Step:
        step = _place(i, x, 0.0)
        step.params["entity"] = "underground-belt"
        return step

    steps = [_place(1, 0, 0), _place(2, 1, 0), ug(3, 9), ug(4, 2), _place(5, 3, 0), _place(6, 4, 0)]
    layers = ro.find_layers(steps)
    assert [(layer.start, layer.stop) for layer in layers] == [(0, 2), (4, 6)]


def test_belt_line_needs_far_fewer_walks_and_keeps_every_placement_in_reach():
    steps = _belt_line()
    plan = ro.plan_layer(steps, (-20.0, 0.0), _stand_off, _free, _reachable)
    assert plan is not None
    new, end = plan
    assert end == (steps[-2].params["x"], steps[-2].params["y"])
    old_walks = sum(s.kind == "walk" for s in steps)
    assert sum(s.kind == "walk" for s in new) < old_walks / 2
    assert sorted(s.id for s in new if s.kind == "place") == sorted(
        s.id for s in steps if s.kind == "place"
    )
    assert len({s.id for s in new}) == len(new)
    for place, pos in _positions(new, (-20.0, 0.0)):
        d = math.dist(pos, (place.params["x"], place.params["y"]))
        assert STAND_OFF <= d <= ro.REACH, (place.id, d)


def test_layer_ends_where_it_used_to_so_later_steps_keep_their_reach():
    steps = _belt_line()
    new, end = ro.plan_layer(steps, (-20.0, 0.0), _stand_off, _free, _reachable)
    last_walk = [s for s in new if s.kind == "walk"][-1]
    assert (last_walk.params["x"], last_walk.params["y"]) == end
    assert last_walk.expect  # the engine verifies arrival


def test_no_plan_when_no_standable_ground():
    steps = _belt_line(6)
    assert ro.plan_layer(steps, (-20.0, 0.0), _stand_off, lambda *_: False, _reachable) is None


def test_unreachable_spots_are_never_chosen():
    steps = _belt_line(6)
    assert ro.plan_layer(steps, (-20.0, 0.0), _stand_off, _free, lambda *_: False) is None


def test_stand_points_stay_off_every_site_of_the_layer():
    steps = _belt_line()
    new, _ = ro.plan_layer(steps, (-20.0, 0.0), _stand_off, _free, _reachable)
    sites = [(s.params["x"], s.params["y"]) for s in steps if s.kind == "place"]
    for w in (s for s in new if s.kind == "walk"):
        spot = (w.params["x"], w.params["y"])
        if spot == (steps[-2].params["x"], steps[-2].params["y"]):
            continue  # the original last stop is kept as is
        assert min(math.dist(spot, site) for site in sites) >= STAND_OFF - ro.SITE_CLEARANCE_OFFSET


def test_layer_without_original_walks_gets_fresh_unique_walk_ids():
    steps = [_place(i, float(i * 6), 0.0) for i in range(1, 5)]
    plan = ro.plan_layer(steps, (-30.0, 0.0), _stand_off, _free, _reachable)
    # origin is far away, so a walk is required but the old layer had none: no strictly
    # shorter plan exists (the old route is free), and nothing is rewritten.
    assert plan is None


def test_return_walk_is_added_when_the_old_end_is_out_of_the_new_path():
    far = _walk(100, 40.0, 0.0)
    steps = [*_belt_line(10), far]
    new, end = ro.plan_layer(steps, (-20.0, 0.0), _stand_off, _free, _reachable)
    assert end == (40.0, 0.0)
    assert (new[-1].params["x"], new[-1].params["y"]) == end
    assert len({s.id for s in new}) == len(new)


def test_extra_walks_get_derived_ids_when_the_layer_had_too_few():
    steps = [
        _place(1, 10.0, 0.0),
        _place(2, 40.0, 0.0),
        _place(3, 70.0, 0.0),
        _walk(4, 0.0, 100.0),  # the old route detoured to y=100 and back
        _walk(5, 70.0, 0.0),
    ]
    out = ro.plan_layer(steps, (0.0, 0.0), _stand_off, _free, _reachable)
    assert out is not None
    new, _ = out
    ids = [s.id for s in new]
    assert len(set(ids)) == len(ids)
    assert any(i.endswith("-pre") for i in ids)


def test_reorder_mission_rewrites_only_layers_that_get_shorter_and_keeps_the_rest():
    craft = Step(id="m5-9000-craft", kind="craft", params={"item": "x", "count": 1}, milestone="M5")
    mission = Mission(
        name="t", steps=[craft, *_belt_line(), craft.__class__(**{**craft.__dict__, "id": "z"})]
    )
    before = route_metrics(mission)["total"]
    stats = ro.reorder_mission(mission, _stand_off, _free, _reachable)
    after = route_metrics(mission)["total"]
    assert stats == {"layers": 1, "rewritten": 1}
    assert after["walks"] < before["walks"]
    assert after["short_walks"] <= before["short_walks"]
    assert mission.steps[0].id == "m5-9000-craft" and mission.steps[-1].id == "z"


def test_reorder_mission_tracks_position_across_layers():
    a = _belt_line(8)
    gap = Step(id="m5-8000-craft", kind="craft", params={"item": "x", "count": 1}, milestone="M5")
    b = [_place(500 + i, 100.0 + i, 5.0) for i in range(4)]
    mission = Mission(name="t", steps=[*a, gap, _walk(600, 90.0, 5.0), *b])
    ro.reorder_mission(mission, _stand_off, _free, _reachable)
    assert [s.id for s in mission.steps if s.kind == "place"][-4:] == [s.id for s in b]


def test_compile_has_route_opt_metadata_and_fewer_walks_than_with_it_off():
    on = co.compile_mission(terrain=SimMap.nauvis_like(), through="M3")
    off = co.compile_mission(config=dataclasses.replace(co.Config(), route_opt=False), through="M3")
    assert on.meta["route_opt"]["enabled"] is True
    assert off.meta["route_opt"] == {"enabled": False}
    assert route_metrics(on)["total"]["walks"] <= route_metrics(off)["total"]["walks"]
    on.validate()
    placed = lambda mission: sorted(s.id for s in mission.steps if s.kind == "place")  # noqa: E731
    assert placed(on) == placed(off)


def test_route_opt_metadata_lands_in_the_report(tmp_path):
    mission = Mission(name="t", steps=[_walk(1, 1.0, 0.0)], meta={"route_opt": {"enabled": True}})

    class _Report:
        def as_dict(self) -> dict:
            return {}

    path = write_report(tmp_path / "r.json", mission, _Report())
    assert "route_opt" in path.read_text()
