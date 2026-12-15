"""The input actions of the real GUI client, decoded from tests/fixtures/netcap-verbs.fcap.

The capture is one run of tools/netcap_verbs.py: the real 2.0.77 GUI client joins our
pristine server through the logging proxy while xdotool drives it through every verb a
bot needs. The fixture keeps the handshake and the client heartbeats that carry an
action. tests/fixtures/netcap-verbs-events.json says what was being done when (event
times are the capture's clock). live/LAN_VERBS.md cites these byte offsets.
"""

from __future__ import annotations

import json
import math
from pathlib import Path

import pytest

from live import netproto as P
from live import netverbs_decode as D
from live.udpproxy import C2S, Datagram, read_capture

FIX = Path(__file__).parent / "fixtures"
CAP = FIX / "netcap-verbs.fcap"
EVENTS = FIX / "netcap-verbs-events.json"


@pytest.fixture(scope="module")
def actions():
    return D.client_actions(CAP)


@pytest.fixture(scope="module")
def events():
    return json.loads(EVENTS.read_text())


def named(actions, name):
    return [a for a in actions if a.name == name]


def at(actions, record, name):
    (a,) = [a for a in actions if a.record == record and a.name == name]
    return a


# -- the capture as a whole -------------------------------------------------------------


def test_fixture_is_small_and_has_the_handshake():
    raw = CAP.read_bytes()
    assert len(raw) < 1 << 20
    first = [P.decode(d.data) for d in list(read_capture(CAP))[:4]]
    assert [g.type_name for g in first] == [
        "ConnectionRequest",
        "ConnectionRequestReply",
        "ConnectionRequestReplyConfirm",
        "ConnectionAcceptOrDeny",
    ]
    assert first[2].body.username == b"protobot"
    assert first[2].body.password_hash == first[2].body.server_key == b""


def test_every_action_has_a_layout_and_is_player_zero(actions):
    assert len(actions) > 100
    for a in actions:
        assert a.player == 0, a
        assert not a.unparsed_tail, a
        if a.type >= P.FIRST_ACTION_WITH_DATA:
            assert a.fields is not None, f"no layout for {a.name}"


def test_the_client_never_sends_the_precise_selection(actions):
    names = {a.name for a in actions}
    assert "SelectedEntityChanged" not in names  # MapPosition variant
    assert "SelectedEntityChangedVeryClosePrecise" not in names
    assert {"SelectedEntityChangedVeryClose", "SelectedEntityChangedRelative"} <= names
    assert "SelectedEntityCleared" in names


def test_client_sends_no_crc_and_no_forbidden_action(actions):
    forbidden = {"CheckCRC", "CheckCRCHeuristic", "PlayerJoinGame", "ServerCommand"}
    assert not forbidden & {a.name for a in actions}


# -- each verb: (name, datagram record, offset, tick, data) -------------------------------

PINS = [
    ("OpenCharacterGui", 22, 15, 2327, ""),
    ("CursorTransfer", 23, 15, 2390, "62000100000000000000000001010001"),
    ("CloseGui", 24, 15, 2432, "00"),
    ("ClearCursor", 26, 15, 2489, ""),
    ("SelectedEntityChangedRelative", 32, 15, 2938, "1dddad1a"),
    ("BeginMining", 33, 15, 2956, ""),
    ("StopMining", 35, 15, 3137, ""),
    ("Craft", 53, 15, 3891, "010001000000"),
    ("Build", 58, 15, 4244, "001a000000d8ffff00000010"),
    ("StopDragBuild", 58, 29, 4244, ""),
    ("Build", 64, 15, 4572, "8018000080d8ffff00000010"),
    ("OpenGui", 66, 15, 4715, ""),
    ("StopDragBuild", 66, 17, 4715, ""),
    ("StackTransfer", 68, 15, 4816, "8500010000000000000000000101000100"),
    ("StackTransfer", 69, 15, 4903, "8500010000000000000000000100000400"),
    ("InventoryTransfer", 71, 15, 4989, "8500010000000000000000000101000100"),
    ("CursorTransfer", 72, 15, 5061, "85000100000000000000000001000004"),
    ("CursorTransfer", 73, 15, 5122, "000000000000000000000001000004"),
    ("CursorSplit", 74, 15, 5183, "85000100000000000000000001000004"),
    ("StackSplit", 76, 15, 5319, "8500010000000000000000000100000400"),
    ("InventorySplit", 77, 15, 5406, "8500010000000000000000000101000100"),
    ("DropItem", 90, 15, 6143, "021a000000d8ffff"),
    ("FastEntityTransfer", 97, 15, 6447, "01"),
    ("FastEntityTransfer", 98, 15, 6547, "00"),
    ("RotateEntity", 99, 15, 6650, "00"),
    ("RotateEntity", 100, 15, 6714, "01"),
    ("Pipette", 101, 15, 6767, "04570000000000010000"),
    ("Build", 120, 15, 8562, "00360000000d000004000010"),
    ("RotateEntity", 128, 15, 8991, "00"),
]


@pytest.mark.parametrize(("name", "record", "offset", "tick", "data"), PINS)
def test_pinned_actions(actions, name, record, offset, tick, data):
    a = at(actions, record, name)
    assert (a.offset, a.tick, a.data.hex()) == (offset, tick, data)


def test_pins_agree_with_the_raw_datagram(actions):
    """The offsets are into the datagram: type byte, player delta, then the data."""
    dgrams = list(read_capture(CAP))
    for name, record, offset, _tick, data in PINS:
        raw = dgrams[record].data
        a = at(actions, record, name)
        assert raw[offset] == a.type or raw[offset] == 0xFF  # opt_u16 type
        assert raw[a.data_offset : a.data_offset + len(a.data)].hex() == data


# -- layouts -----------------------------------------------------------------------------


def test_cursor_transfer_names_the_slot_the_player_clicked(actions, events):
    ids = next(e for e in events if e["event"] == "prototype-ids")["items"]
    furnace = at(actions, 23, "CursorTransfer").fields[0]
    assert furnace == D.ItemStackLocation(ids["stone-furnace"], 1, 0, 0, 1, 1, 1)
    chest_slot = at(actions, 72, "CursorTransfer").fields[0]
    assert chest_slot == D.ItemStackLocation(ids["wood"], 1, 0, 0, 1, 0, 4)
    empty = at(actions, 73, "CursorTransfer").fields[0]  # click on an empty chest slot
    assert empty == D.ItemStackLocation(0, None, 0, 0, 1, 0, 4)
    drill = at(actions, 117, "CursorTransfer").fields[0]
    assert drill.item == ids["burner-mining-drill"]


def test_transfers_are_a_location_plus_a_flag(actions):
    for rec, name in ((68, "StackTransfer"), (71, "InventoryTransfer"), (76, "StackSplit")):
        t = at(actions, rec, name).fields[0]
        assert isinstance(t, D.StackTransfer)
        assert t.flag == 0
        assert t.location.kind == 0
    to_chest = at(actions, 68, "StackTransfer").fields[0].location
    from_chest = at(actions, 69, "StackTransfer").fields[0].location
    assert (to_chest.source, to_chest.inventory, to_chest.slot) == (1, 1, 1)
    assert (from_chest.source, from_chest.inventory, from_chest.slot) == (4, 1, 0)


def test_build_parameters(actions):
    furnace = at(actions, 58, "Build").fields[0]
    assert (furnace.x, furnace.y, furnace.direction) == (26.0, -40.0, 0)
    assert (furnace.flag, furnace.extra, furnace.mask) == (0, 0, 0x10)
    chest = at(actions, 64, "Build").fields[0]
    assert (chest.x, chest.y) == (24.5, -39.5)
    drill = at(actions, 120, "Build").fields[0]
    assert (drill.x, drill.y, drill.direction) == (54.0, 13.0, 4)  # one R from north = east


def test_every_left_click_ends_with_stop_drag_build(actions):
    for rec in (58, 64, 120):
        assert at(actions, rec, "StopDragBuild").index == 1
        assert at(actions, rec, "StopDragBuild").tick == at(actions, rec, "Build").tick
    assert at(actions, 66, "OpenGui").tick == at(actions, 66, "StopDragBuild").tick


def test_craft_and_ids(actions, events):
    recipe, count = at(actions, 53, "Craft").fields
    ids = next(e for e in events if e["event"] == "prototype-ids")
    assert (recipe, count) == (ids["recipes"]["wooden-chest"], 1)
    assert ids["items"]["wooden-chest"] == 1


def test_drop_item_is_the_pointer_position(actions):
    x, y = at(actions, 90, "DropItem").fields[0]
    assert (x, y) == (26.0078125, -40.0)  # the pointer was on the furnace at (26, -40)


def test_fast_transfer_direction_byte(actions):
    assert at(actions, 97, "FastEntityTransfer").fields == (1,)  # item in hand: insert
    assert at(actions, 98, "FastEntityTransfer").fields == (0,)  # empty hand: take
    assert at(actions, 99, "RotateEntity").fields == (0,)
    assert at(actions, 100, "RotateEntity").fields == (1,)  # shift+R


def test_close_gui_carries_a_zero_byte(actions):
    assert {a.data for a in named(actions, "CloseGui")} == {b"\x00"}


def test_walk_vectors(actions):
    w = named(actions, "StartWalking")
    assert w
    for a in w:
        assert math.hypot(*a.fields) <= 1.0000001
    # W is (0, -1): y grows south
    assert (0.0, -1.0) in {a.fields for a in w}


# -- ordering: what comes before what ----------------------------------------------------


def test_mining_is_select_then_begin_then_stop(actions, events):
    t0 = next(e["t"] for e in events if e["event"] == "verb:mine-tree")
    seq = [a for a in actions if a.t >= t0 and a.name != "StartWalking"][:5]
    assert [a.name for a in seq] == [
        "SelectedEntityChangedRelative",
        "BeginMining",
        "SelectedEntityCleared",  # the tree is gone
        "StopMining",
        "SelectedEntityChangedVeryClose",
    ]
    assert seq[0].tick < seq[1].tick < seq[3].tick


def test_selection_precedes_the_verbs_that_act_on_it(actions):
    """FastEntityTransfer / BeginMining / OpenGui act on the selected entity, and the client
    has sent a SelectedEntityChanged* for it in an earlier tick (never the same one)."""
    for rec, name in ((97, "FastEntityTransfer"), (81, "OpenGui"), (104, "BeginMining")):
        verb = at(actions, rec, name)
        before = [
            a for a in actions if a.name.startswith("SelectedEntityChanged") and a.tick < verb.tick
        ]
        assert before and before[-1].tick < verb.tick


def test_build_needs_no_selection(actions):
    """The pointer is over open ground when the click lands: nothing selected changes."""
    build = at(actions, 58, "Build")
    near = [a for a in actions if a.name.startswith("SelectedEntity") and a.tick == build.tick]
    assert not near
    after = [a for a in actions if a.tick == build.tick + 1]
    assert [a.name for a in after] == ["SelectedEntityChangedVeryClose"]


def test_q_over_an_entity_is_pipette_and_over_a_stack_is_clear_cursor(actions):
    assert "Pipette" in {a.name for a in actions}
    assert at(actions, 26, "ClearCursor").data == b""
    assert at(actions, 91, "ClearCursor").data == b""


# -- SelectedEntityChanged* semantics ----------------------------------------------------


def test_selection_reference_is_the_previous_selected_position(actions, events):
    """The server keeps the player's last selected position; VeryClose / Relative are
    offsets from it. Starting from (0, 0), every decoded position follows the chain and
    lands on what the script pointed at."""
    ref = (0.0, 0.0)
    chain = []
    for a in actions:
        kind = {
            "SelectedEntityChangedRelative": "relative",
            "SelectedEntityChangedVeryClose": "very_close",
            "SelectedEntityChangedVeryClosePrecise": "very_close_precise",
        }.get(a.name)
        if kind is None:
            continue
        ref = D.selected_position(kind, a.fields[0], ref)
        chain.append((a, ref))
    first = dict(chain)
    # the first selection is made over a GUI: VeryClose(0) from (0, 0) is the window's corner
    assert chain[0][1] == (-7.5, -7.5)
    # the Relative one points at the first tree, whose position the script logged
    tree = next(e for e in events if e["event"] == "verb:mine-tree")["tree"]
    rel = next(r for a, r in chain if a.name == "SelectedEntityChangedRelative")
    assert math.hypot(rel[0] - tree[0], rel[1] - tree[1]) < 0.02
    # after a Build the next selection is a tile of the new building
    furnace = at(actions, 58, "Build").fields[0]
    sel = next(r for a, r in chain if a.tick == at(actions, 58, "Build").tick + 1)
    assert abs(sel[0] - furnace.x) <= 1 and abs(sel[1] - furnace.y) <= 1
    chest = at(actions, 64, "Build").fields[0]
    sel = next(r for a, r in chain if a.tick == at(actions, 64, "Build").tick + 1)
    assert (sel[0], sel[1]) == (chest.x, chest.y)
    drill = at(actions, 120, "Build").fields[0]
    sel = next(r for a, r in chain if a.tick == at(actions, 120, "Build").tick + 1)
    assert abs(sel[0] - drill.x) <= 1 and abs(sel[1] - drill.y) <= 1
    assert len(first) == len(chain)


def test_selected_position_decoders():
    assert D.selected_position("relative", 0x00020003, (1.0, 1.0)) == (1.0 + 2 / 256, 1.0 + 3 / 256)
    assert D.selected_position("relative", 0xFF00FF00, (0.0, 0.0)) == (-1.0, -1.0)
    assert D.selected_position("very_close", 0x88, (10.3, 20.9)) == (10.5, 20.5)
    assert D.selected_position("very_close", 0x00, (10.3, 20.9)) == (2.5, 12.5)
    assert D.selected_position("very_close_precise", 0x8080, (0.0, 0.0)) == (0.03125, 0.03125)
    with pytest.raises(ValueError):
        D.selected_position("nope", 0, (0.0, 0.0))


# -- the layouts LAN_VERBS.md proposes for netproto, against the same bytes ----------------


@pytest.fixture
def proposed(monkeypatch):
    layouts = {
        "CursorTransfer": ("item_loc",),
        "CursorSplit": ("item_loc",),
        "Build": ("i32", "i32", "u8", "u8", "u8", "u8"),
    }
    for name, layout in layouts.items():
        monkeypatch.setitem(P.ACTION_LAYOUTS, P.ACTION[name], layout)


@pytest.mark.parametrize(
    ("name", "record"),
    [
        ("CursorTransfer", 23),
        ("CursorTransfer", 73),
        ("CursorSplit", 74),
        ("Build", 58),
        ("Build", 120),
        ("StackTransfer", 68),
        ("InventoryTransfer", 71),
        ("StackSplit", 76),
        ("InventorySplit", 77),
        ("Craft", 53),
        ("StartWalking", 8),
        ("FastEntityTransfer", 97),
        ("RotateEntity", 99),
    ],
)
def test_netproto_codec_round_trips_the_real_bytes(actions, proposed, name, record):
    cands = [a for a in actions if a.record == record and a.name == name]
    if not cands:  # the walk record number differs; take any walk
        cands = named(actions, name)
    a = cands[0]
    act = P.InputAction(a.type, 0)
    r = P.Reader(a.data)
    act.read_data(r)
    assert r.remaining == 0
    w = P.Writer()
    act.write_data(w)
    assert w.bytes() == a.data


def test_whole_heartbeat_round_trips_with_the_proposed_layouts(actions, proposed):
    for d in read_capture(CAP):
        if d.direction != C2S or d.data[0] & 0x1F != P.C2S_HEARTBEAT:
            continue
        try:
            g = P.decode(d.data)
        except P.UnknownActionData:
            continue  # Pipette, SelectedEntityCleared-style types without a layout
        assert P.encode(g) == d.data


# -- the tolerant decoder on synthetic heartbeats ---------------------------------------


def heartbeat(actions, tick=1000, nxt=1001, flags=0x06, extra=b""):
    w = P.Writer()
    w.u8(P.C2S_HEARTBEAT)
    w.u8(flags).u32(7).u64(tick)
    w.opt_u32(len(actions) << 1)
    prev = 0xFFFF
    for atype, player, data in actions:
        w.opt_u16(atype).opt_u16((player - prev) & 0xFFFF).raw(data)
        prev = player
    w.u64(nxt)
    w.raw(extra)
    return w.bytes()


def test_unknown_action_takes_the_rest_up_to_the_trailer():
    raw = heartbeat([(P.ACTION["SetCombinatorDescription"], 0, b"\x01\x02\x03")])
    seq, nxt, acts = D.decode_heartbeat(raw)
    assert (seq, nxt) == (7, 1001)
    (a,) = acts
    assert a.fields is None and a.data == b"\x01\x02\x03" and not a.unparsed_tail


def test_unknown_action_followed_by_another_is_flagged():
    raw = heartbeat(
        [(P.ACTION["SetCombinatorDescription"], 0, b"\x01"), (P.ACTION["StopMining"], 0, b"")]
    )
    _seq, _nxt, acts = D.decode_heartbeat(raw)
    assert acts[0].unparsed_tail


def test_unknown_action_with_resend_requests_finds_the_trailer():
    w = P.Writer().opt_u32(1).u32(99)  # one resend request: sequence 99
    raw = heartbeat(
        [(P.ACTION["SetCombinatorDescription"], 0, b"\xaa\xbb")], flags=0x07, extra=w.bytes()
    )
    _seq, _nxt, acts = D.decode_heartbeat(raw)
    assert acts[0].data == b"\xaa\xbb"


def test_known_actions_in_one_closure_and_no_data_actions():
    raw = heartbeat(
        [
            (P.ACTION["Craft"], 0, b"\x01\x00\x02\x00\x00\x00"),
            (P.ACTION["StopDragBuild"], 0, b""),
            (P.ACTION["CloseGui"], 0, b"\x00"),
        ]
    )
    _seq, _nxt, acts = D.decode_heartbeat(raw)
    assert [a.name for a in acts] == ["Craft", "StopDragBuild", "CloseGui"]
    assert acts[0].fields == (1, 2)
    assert acts[1].data == b"" and acts[2].fields == (0,)


def test_empty_closures_and_non_heartbeats_are_skipped():
    empty = P.Writer().u8(P.C2S_HEARTBEAT).u8(0x0E).u32(1).u64(5).u64(6).bytes()
    assert D.decode_heartbeat(empty)[2] == []
    grams = [
        Datagram(0.0, C2S, 1, empty),
        Datagram(1.0, C2S, 1, bytes([P.PING])),
        Datagram(2.0, 1, 1, heartbeat([(P.ACTION["StopMining"], 0, b"")])),
    ]
    assert D.client_actions(grams) == []


def test_build_with_an_optional_position_and_bad_masks():
    w = P.Writer().i32(256).i32(512).u8(0).u8(1).u8(1).i32(1).i32(2).u8(0).u8(0x10)
    b = D.build_parameters(P.Reader(w.bytes()))
    assert (b.x, b.y, b.flag, b.mask) == (1.0, 2.0, 1, 0x10)
    w = P.Writer().i32(0).i32(0).u8(0).u8(0).u8(0).u8(0x90)
    with pytest.raises(P.ProtocolError):
        D.build_parameters(P.Reader(w.bytes()))


def test_bad_action_type_is_a_protocol_error():
    w = P.Writer().u8(P.C2S_HEARTBEAT).u8(0x06).u32(1).u64(5).opt_u32(2)
    w.opt_u16(0xFFFF - 1).opt_u16(1)
    with pytest.raises(P.ProtocolError):
        D.decode_heartbeat(w.bytes())


def test_unknown_action_without_a_parseable_trailer_is_an_error():
    raw = heartbeat(
        [(P.ACTION["SetCombinatorDescription"], 0, b"\xaa\xbb")], flags=0x07, extra=b"\xff\xff"
    )
    with pytest.raises(P.ProtocolError):
        D.decode_heartbeat(raw)


def test_unknown_action_with_sync_actions_finds_the_trailer():
    sync = P.Writer().opt_u32(1).u8(P.SYNC["ClientChangedState"]).u8(7).bytes()
    raw = heartbeat([(P.ACTION["SetCombinatorDescription"], 0, b"\x09")], flags=0x16, extra=sync)
    _seq, nxt, acts = D.decode_heartbeat(raw)
    assert acts[0].data == b"\x09" and nxt == 1001
