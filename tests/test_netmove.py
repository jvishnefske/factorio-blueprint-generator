"""Planning and execution of tick-exact walks, against a fake client that plays the schedule."""

import math

import pytest

from live import netproto as P
from live.netmove import TICK_STEP, NetMover, plan_legs


class FakeClient:
    """Accepts scheduled walking actions and moves a point by them, a tick per tick."""

    def __init__(self, drag=1.0, start=(0.0, 0.0)):
        self.pos = start
        self.drag = drag  # < 1: the character is held back (a tree in the way)
        self.next_closure_tick = 1000
        self.last_server_tick = 1000
        self.disconnected_reason = None
        self.queue: list[tuple[int, str, tuple]] = []
        self.played_ticks = 0

    def schedule(self, tick, action_type, data=()):
        self.queue.append((tick, P.INPUT_ACTION_TYPES[action_type], tuple(data)))

    def _play(self):
        walking = None
        last = None
        for tick, name, data in sorted(self.queue, key=lambda q: q[0]):
            if walking is not None and last is not None:
                n = tick - last
                self.pos = (
                    self.pos[0] + walking[0] * TICK_STEP * n * self.drag,
                    self.pos[1] + walking[1] * TICK_STEP * n * self.drag,
                )
                self.played_ticks += n
            walking = data if name == "StartWalking" else None
            last = tick
        self.queue = []

    @property
    def tick_probe(self):
        return self.last_server_tick


def make(client, **kw):
    state = {"calls": 0}

    def pose():
        # the mover reads the pose before and after a round; play what was scheduled first
        client._play()
        state["calls"] += 1
        return client.pos

    mover = NetMover(client, pose, log=lambda *_: None, sleep=lambda _s: advance(client))
    return mover


def advance(client):
    client.last_server_tick += 5
    client.next_closure_tick = client.last_server_tick + 5


def test_plan_legs_use_whole_ticks_and_track_where_the_rounding_leaves_us():
    legs = plan_legs([(10.0, 0.0), (10.0, 10.0)], (0.0, 0.0))
    assert [round(leg.ticks) for leg in legs] == [67, 67]
    assert legs[0].dx == 1.0 and legs[1].dy > 0.9999 and abs(legs[1].dx) < 0.01
    assert plan_legs([(0.05, 0.0)], (0.0, 0.0)) == []  # less than half a tick away


def test_goto_straight_line_lands_within_a_tick_of_the_target():
    c = FakeClient()
    r = make(c).goto(10.0, 7.0, tol=0.2)
    assert r.error <= TICK_STEP and r.rounds == 1 and r.replans == 0
    assert r.ticks == c.played_ticks > 60


def test_goto_when_already_there_does_nothing():
    c = FakeClient(start=(5.0, 5.0))
    r = make(c).goto(5.05, 5.0, tol=0.2)
    assert r.rounds == 0 and not c.queue


def test_goto_routes_around_blocked_cells():
    c = FakeClient()
    m = make(c)
    m.blocked = {(x, 0) for x in range(3, 6)} | {(x, -1) for x in range(3, 6)}
    waypoints = m.route((0.5, 0.5), (8.5, 0.5))
    assert len(waypoints) >= 2 and waypoints[-1] == (8.5, 0.5)
    r = m.goto(8.5, 0.5, tol=0.3)
    assert r.error <= 0.3


def test_goto_that_comes_up_short_marks_the_cells_ahead_and_tries_again():
    c = FakeClient(drag=0.5)
    m = make(c)
    r = m.goto(10.0, 0.0, tol=0.3, max_rounds=3)
    assert r.replans >= 1 and m.blocked
    assert r.rounds <= 3


def test_run_legs_notices_a_drop_and_a_stuck_clock():
    c = FakeClient()
    m = NetMover(c, lambda: c.pos, log=lambda *_: None, sleep=lambda _s: None)
    c.disconnected_reason = "server dropped us"
    with pytest.raises(RuntimeError, match="disconnected while walking"):
        m.run_legs(plan_legs([(3.0, 0.0)], (0.0, 0.0)))
    c.disconnected_reason = None
    c.last_server_tick = -10_000_000  # the clock never gets there
    ticking = iter(range(0, 10**13, 10**6))
    m.clock = lambda: next(ticking)
    with pytest.raises(RuntimeError, match="never arrived"):
        m.run_legs(plan_legs([(3.0, 0.0)], (0.0, 0.0)))


def test_route_without_obstacles_is_the_goal_itself():
    m = make(FakeClient())
    assert m.route((0.0, 0.0), (4.0, 3.0)) == [(4.0, 3.0)]
    assert math.isclose(TICK_STEP, 38 / 256)
