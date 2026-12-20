"""The verbs encode to the bytes the server accepted, with no game involved."""

import math

import pytest

from live import netproto as P
from live.netverbs import Verbs, fixed, stack_location, walk_vector


class Recorder:
    def __init__(self):
        self.sent = []

    def act(self, action_type, data=()):
        self.sent.append((P.INPUT_ACTION_TYPES[action_type], tuple(data)))
        # encode as the client does, so a wrong shape fails here
        P.InputAction(action_type, 0, tuple(data)).write_data(P.Writer())


@pytest.fixture
def verbs():
    r = Recorder()
    return Verbs(r, {"stone-furnace": 98, "wood": 7}, {"wooden-chest": 1}, {"automation": 18}), r


def roundtrip(action_type, data):
    w = P.Writer()
    P.InputAction(action_type, 0, data).write_data(w)
    a = P.InputAction(action_type, 0)
    a.read_data(P.Reader(w.bytes()))
    return a.data


def test_build_layout_roundtrips_and_matches_the_live_bytes():
    data = ((fixed(39.0), fixed(-62.0), 0, 0, None, 0, 0),)
    w = P.Writer()
    P.InputAction(P.ACTION["Build"], 0, data).write_data(w)
    # i32 x, i32 y, direction, has_position2, mode, flags: the bytes that placed a furnace live
    assert w.bytes() == (9984).to_bytes(4, "little", signed=True) + (-15872).to_bytes(
        4, "little", signed=True
    ) + bytes([0, 0, 0, 0])
    assert roundtrip(P.ACTION["Build"], data) == data


def test_build_with_a_second_position_roundtrips():
    data = ((1, 2, 4, 1, (3, 4), 0, 0x10),)
    assert roundtrip(P.ACTION["Build"], data) == data
    plain = ((1, 2, 4, 1, None, 0, 0),)
    assert roundtrip(P.ACTION["Build"], plain) == plain


def test_build_with_blueprint_parameters_is_refused():
    with pytest.raises(P.ProtocolError):
        P.InputAction(P.ACTION["Build"], 0, ((0, 0, 0, 0, None, 0, 0x80),)).write_data(P.Writer())


def test_cursor_transfer_roundtrips():
    data = (stack_location(98, 2),)
    assert data[0] == (98, 1, 0, 0, (1, 2), 1)
    assert roundtrip(P.ACTION["CursorTransfer"], data) == data


def test_verbs_send_the_actions_the_server_accepted(verbs):
    v, r = verbs
    v.craft("wooden-chest", 2)
    v.pick_up("stone-furnace", 2)
    v.clear_cursor()
    v.select(6.5, 3.5)
    v.insert_cursor()
    v.take_all()
    v.drop_one(6.5, 3.5)
    v.rotate()
    v.rotate(reverse=True)
    v.build(1.5, -2.0, 4)
    v.begin_mining()
    v.stop_mining()
    v.stop_walking()
    v.set_recipe("wooden-chest")
    v.open_selected()
    v.close_gui()
    v.research("automation")
    v.import_blueprint_string("0eNpTest")
    v.launch_rocket()
    names = [n for n, _ in r.sent]
    assert names == [
        "Craft",
        "CursorTransfer",
        "ClearCursor",
        "SelectedEntityChanged",
        "FastEntityTransfer",
        "FastEntityTransfer",
        "DropItem",
        "RotateEntity",
        "RotateEntity",
        "Build",
        "BeginMining",
        "StopMining",
        "StopWalking",
        "SetupAssemblingMachine",
        "OpenGui",
        "CloseGui",
        "StartResearch",
        "ImportBlueprintString",
        "LaunchRocket",
    ]
    assert r.sent[0][1] == (1, 2)
    assert r.sent[3][1] == (1664, 896)
    assert r.sent[4][1] == (1,) and r.sent[5][1] == (0,)
    assert r.sent[9][1] == ((384, -512, 4, 0, None, 0, 0),)
    assert r.sent[-3][1] == (18,)
    assert r.sent[-2][1] == (b"0eNpTest", 1, 0, 0)
    assert r.sent[-1][1] == (5, 0, 0)


def test_import_blueprint_and_launch_rocket_roundtrip():
    bp = (b"0eNpTest", 1, 0, 0)
    assert roundtrip(P.ACTION["ImportBlueprintString"], bp) == bp
    launch = (5, 0, 0)
    assert roundtrip(P.ACTION["LaunchRocket"], launch) == launch


def test_walk_vector_is_just_under_one_and_keeps_the_direction(verbs):
    v, r = verbs
    v.walk(3.0, -4.0)
    (dx, dy) = r.sent[0][1]
    assert math.isclose(math.hypot(dx, dy), 0.9999) and dx > 0 > dy
    assert walk_vector(0.0, 5.0) == (0.0, 0.9999)
    with pytest.raises(ValueError):
        walk_vector(0.0, 0.0)


def test_unknown_names_are_reported_by_kind(verbs):
    v, _ = verbs
    with pytest.raises(KeyError, match="unknown recipe 'nope'"):
        v.craft("nope", 1)
    with pytest.raises(KeyError, match="unknown item"):
        v.pick_up("nope")
    with pytest.raises(KeyError, match="unknown technology"):
        v.research("nope")
