from live import cheapinsert as ci


def test_default_slack_is_half_the_stack_capped_by_want():
    assert ci.default_slack(5, 50) == 5
    assert ci.default_slack(40, 50) == 25
    assert ci.default_slack(0, 50) == 0


def test_whole_stack_when_it_fits_the_tolerance():
    assert ci.plan(40, 50, 25) == [(ci.STACK, 0)]


def test_small_want_from_a_big_stack_falls_back_to_drops():
    assert ci.plan(3, 50, 3) == [(ci.DROP, 3)]


def test_half_used_only_when_enabled_and_it_fits():
    assert ci.plan(25, 50, 5, half_ok=True) == [(ci.HALF, 0)]
    assert ci.plan(25, 50, 5, half_ok=False) == [(ci.DROP, 25)]


def test_one_half_lands_inside_the_tolerance():
    assert ci.plan(50, 100, 3, half_ok=True) == [(ci.HALF, 0)]


def test_halving_stops_after_the_cap():
    ops = ci.plan(1, 1000, 0, half_ok=True)
    assert ops == [(ci.DROP, 1)]


def test_two_halves_then_a_few_drops():
    ops = ci.plan(80, 100, 10, half_ok=True)
    assert ops == [(ci.HALF, 0), (ci.HALF, 0), (ci.DROP, 5)]
    assert ci.presses(ops) == 7


def test_empty_want_or_hand_plans_nothing():
    assert ci.plan(0, 10, 0) == []
    assert ci.plan(5, 0, 0) == []
    assert ci.presses([]) == 0
