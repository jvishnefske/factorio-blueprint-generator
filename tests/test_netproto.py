"""live/netproto.py against a real captured session (tests/fixtures/netcap-session.fcap).

The capture is the real 2.0.77 GUI client joining our pristine headless server
through live/udpproxy.py (tools/netcap_session.py), minus all but two map blocks.
"""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from live import netproto as P
from live.udpproxy import C2S, S2C, read_capture

FIX = Path(__file__).parent / "fixtures"
CAP = FIX / "netcap-session.fcap"


@pytest.fixture(scope="module")
def datagrams():
    return list(read_capture(CAP))


@pytest.fixture(scope="module")
def decoded(datagrams):
    return [(d, P.decode(d.data)) for d in datagrams]


def heartbeats(decoded, direction):
    return [
        (d, g.body)
        for d, g in decoded
        if d.direction == direction and isinstance(g.body, P.Heartbeat)
    ]


def test_every_datagram_round_trips(datagrams):
    assert len(datagrams) > 8000
    for d in datagrams:
        assert P.encode(P.decode(d.data)) == d.data


def test_message_types_seen(decoded):
    seen = {(d.direction, g.type_name) for d, g in decoded}
    assert (C2S, "ConnectionRequest") in seen
    assert (S2C, "ConnectionRequestReply") in seen
    assert (C2S, "ConnectionRequestReplyConfirm") in seen
    assert (S2C, "ConnectionAcceptOrDeny") in seen
    assert (C2S, "ClientToServerHeartbeat") in seen
    assert (S2C, "ServerToClientHeartbeat") in seen
    assert (C2S, "TransferBlockRequest") in seen
    assert (S2C, "TransferBlock") in seen
    assert (C2S, "RequestForHeartbeatWhenDisconnecting") in seen


def test_handshake(decoded):
    (req_d, req), (rep_d, rep), (conf_d, conf), (acc_d, acc) = decoded[:4]
    assert isinstance(req.body, P.ConnectionRequest)
    assert req.body.version == P.GAME_VERSION
    assert req.header.msg_id == 0
    assert not req.header.fragmented
    # The reply is a one-fragment reliable message that acks the request's id 0.
    assert rep.header.fragmented
    assert rep.header.last_fragment
    assert rep.header.fragment_id == 0
    assert rep.header.msg_id == 0
    assert rep.header.confirms == [0]
    assert rep.body.client_request_id == req.body.client_request_id
    assert rep.body.max_payload == 508
    assert conf.header.msg_id == 1
    assert conf.body.client_request_id == req.body.client_request_id
    assert conf.body.server_request_id == rep.body.server_request_id
    assert conf.body.username == b"protobot"
    assert conf.body.password_hash == conf.body.server_key == b""
    assert [m.name for m in conf.body.mods] == [
        b"base",
        b"elevated-rails",
        b"quality",
        b"space-age",
    ]
    assert all(m.version == (2, 0, 77) for m in conf.body.mods)
    assert acc.header.confirms == [1]
    assert acc.body.status == 0
    assert acc.body.server_name == b"fbot-protocol"
    assert acc.body.peer_id == 1
    # server log of this session: "nextHeartbeatSequenceNumber(1655) adding peer(1)"
    assert acc.body.first_sequence_number == 1655
    assert acc.body.mods == conf.body.mods
    assert [p.username for p in acc.body.peers] == [b"protobot"]


def test_netclient_constants_match_capture(decoded):
    from live import netclient

    conf = decoded[2][1].body
    assert conf.core_checksum == netclient.CORE_CHECKSUM
    assert conf.prototype_checksum == netclient.PROTOTYPE_CHECKSUM
    assert conf.mods == netclient.MODS
    assert conf.startup_settings == netclient.EMPTY_STARTUP_SETTINGS


def test_client_heartbeats_start_at_accepted_sequence(decoded):
    acc = decoded[3][1].body
    c2s = heartbeats(decoded, C2S)
    assert c2s[0][1].sequence == acc.client_first_sequence_number


def test_server_sends_crc_every_tick_and_client_never_does(decoded):
    """The key-question evidence: CRCs flow server -> client only."""
    crc_types = {P.ACTION["CheckCRC"], P.ACTION["CheckCRCHeuristic"]}
    s2c_crc = []
    for _d, hb in heartbeats(decoded, S2C):
        for c in hb.closures:
            for a in c.actions:
                if a.type in crc_types:
                    s2c_crc.append((c.tick, a))
    assert len(s2c_crc) > 3000
    for tick, a in s2c_crc:
        assert a.name == "CheckCRCHeuristic"
        assert a.player == P.SERVER_PLAYER
        crc, crc_tick = a.data
        assert crc_tick == tick - 1
    for _d, hb in heartbeats(decoded, C2S):
        for c in hb.closures:
            assert not any(a.type in crc_types for a in c.actions)


def test_join_state_machine(decoded):
    states = []
    for _d, hb in heartbeats(decoded, C2S):
        for s in hb.sync_actions:
            if s.name == "ClientChangedState":
                states.append(P.CLIENT_STATES[s.data[0]])
    assert states == [
        "ConnectedWaitingForMap",
        "ConnectedDownloadingMap",
        "ConnectedLoadingMap",
        "TryingToCatchUp",
        "WaitingForCommandToStartSendingTickClosures",
        "InGame",
        "DisconnectScheduled",
    ]


def test_map_ready(decoded):
    ready = [
        s
        for _d, hb in heartbeats(decoded, S2C)
        for s in hb.sync_actions
        if s.name == "MapReadyForDownload"
    ]
    assert len(ready) == 1
    m = ready[0].data[0]
    # server log: "size(822895) auxiliary(134) crc(2001472571)"
    assert (m.size, m.aux_size, m.crc) == (822895, 134, 2001472571)
    assert m.blocks == 1637
    assert m.script_checksums[0][0] == b"level"
    assert ready[0].peer == 1


def test_transfer_blocks(decoded):
    reqs = [g.body for d, g in decoded if isinstance(g.body, P.TransferBlockRequest)]
    blocks = [g.body for d, g in decoded if isinstance(g.body, P.TransferBlock)]
    assert [r.block for r in reqs] == [0, 1]
    assert [b.block for b in blocks] == [0, 1]
    assert all(len(b.data) == P.BLOCK_SIZE for b in blocks)
    assert blocks[0].data.startswith(b"PK\x03\x04")  # the map is a zip


def test_walking_actions_match_key_presses(decoded):
    events = json.loads((FIX / "netcap-session-events.json").read_text())
    keys = [e["key"] for e in events if e["what"] == "walk-keydown"]
    walks = []
    for _d, hb in heartbeats(decoded, C2S):
        for c in hb.closures:
            for a in c.actions:
                if a.name in ("StartWalking", "StopWalking"):
                    walks.append((a.name, a.data, a.player))
    vec = {"d": (1.0, 0.0), "s": (0.0, 1.0), "a": (-1.0, 0.0)}
    expected = []
    for k in keys:
        expected += [("StartWalking", vec[k], 0), ("StopWalking", (), 0)]
    got = [(n, tuple(abs(x) if x == 0 else x for x in v), p) for n, v, p in walks]
    assert got == expected


def test_client_closures_echoed_by_server(decoded):
    c2s = {
        (c.tick, a.name)
        for _d, hb in heartbeats(decoded, C2S)
        for c in hb.closures
        for a in c.actions
    }
    s2c = {
        (c.tick, a.name)
        for _d, hb in heartbeats(decoded, S2C)
        for c in hb.closures
        for a in c.actions
        if a.player != P.SERVER_PLAYER
    }
    assert c2s
    assert c2s <= s2c


def test_steady_state_client_heartbeat_is_one_empty_closure(decoded):
    c2s = [hb for _d, hb in heartbeats(decoded, C2S) if hb.closures]
    empty = [hb for hb in c2s if len(hb.closures) == 1 and hb.closures[0].empty]
    assert len(empty) > 0.9 * len(c2s)
    hb = empty[100]
    assert hb.flags() == P.F_TICK_CLOSURES | P.F_SINGLE_CLOSURE | P.F_ALL_EMPTY
    assert hb.closures[0].tick > hb.next_server_tick  # closures run ahead of the server


def test_build_start_walking_heartbeat_bytes():
    # Datagram 6165 of the capture, rebuilt from fields.
    raw = bytes.fromhex(
        "06064e62fd4a210c000000000000024301000000000000f03f00000000000000001e0c000000000000"
    )
    hb = P.Heartbeat(
        s2c=False,
        sequence=0x4AFD624E,
        closures=[P.TickClosure(3105, [P.InputAction(67, 0, (1.0, 0.0))])],
        next_server_tick=3102,
    )
    assert P.encode(P.Datagram(P.Header(P.C2S_HEARTBEAT), hb)) == raw
    g = P.decode(raw)
    assert g.body == hb


def test_segments_round_trip(decoded):
    segs = [s for _d, hb in heartbeats(decoded, C2S) for c in hb.closures for s in c.segments]
    assert segs
    assert segs[0].type == P.ACTION["UpdateBlueprintShelf"]
    seg = P.Segment(7, b"xy")
    w = P.Writer()
    seg.write(w)
    assert P.Segment.read(P.Reader(w.bytes())) == seg


@pytest.mark.parametrize("v", [0, 1, 0xFE, 0xFF, 0x100, 0xFFFF])
def test_opt_u16(v):
    w = P.Writer().opt_u16(v)
    b = w.bytes()
    assert len(b) == (1 if v < 0xFF else 3)
    assert P.Reader(b).opt_u16() == v


@pytest.mark.parametrize("v", [0, 0xFE, 0xFF, 0x12345678])
def test_opt_u32(v):
    b = P.Writer().opt_u32(v).bytes()
    assert len(b) == (1 if v < 0xFF else 5)
    assert P.Reader(b).opt_u32() == v


def test_reader_errors():
    with pytest.raises(P.ProtocolError):
        P.Reader(b"\x01").u32()
    with pytest.raises(P.ProtocolError):
        P.parse_header(bytes([0x1F]))
    with pytest.raises(P.ProtocolError):  # confirm count > 5
        P.parse_header(bytes([0x02, 0x00, 0x80, 0x06]))
    with pytest.raises(P.ProtocolError):  # trailing bytes
        P.decode(bytes([P.TRANSFER_BLOCK_REQUEST, 1, 0, 0, 0, 9]))


def test_header_fragment_and_confirm_round_trip():
    h = P.Header(
        P.S2C_HEARTBEAT,
        fragmented=True,
        last_fragment=False,
        msg_id=5,
        fragment_id=300,
        confirms=[1, 2],
    )
    b = P.encode_header(h)
    h2, n = P.parse_header(b)
    assert n == len(b)
    assert h2 == h
    # a fragment that is not a whole message stays raw
    g = P.decode(b + b"payload")
    assert g.body == b"payload"
    with pytest.raises(P.ProtocolError):
        P.encode_header(P.Header(P.S2C_HEARTBEAT, confirms=[1]))


def test_unknown_action_layout():
    unknown = next(
        t
        for t in range(P.FIRST_ACTION_WITH_DATA, len(P.INPUT_ACTION_TYPES))
        if t not in P.ACTION_LAYOUTS
    )
    with pytest.raises(P.UnknownActionData):
        P.InputAction(unknown, 0).read_data(P.Reader(b"\0" * 16))
    with pytest.raises(P.UnknownActionData):
        P.InputAction(unknown, 0).write_data(P.Writer())
    with pytest.raises(P.ProtocolError):
        P.has_data(len(P.INPUT_ACTION_TYPES))
    assert not P.has_data(P.ACTION["BeginMining"])


@pytest.mark.parametrize(
    "name,data",
    [
        ("Craft", (5, 1)),
        ("SetupAssemblingMachine", ((12, 1),)),
        ("SetupAssemblingMachine", ((0, None),)),
        ("SelectedEntityChanged", (-3, 7)),
        ("FastEntityTransfer", (0,)),
        ("RotateEntity", (1,)),
        ("StartResearch", (3,)),
        ("CancelCraft", (1, 5)),
        ("StackTransfer", ((7, 1, 0, 0, (1, 3), 0), 1)),
        ("StackTransfer", ((0, None, 0, 2, None, 0), 1)),
        ("ChangeShootingState", (1, 256, -256)),
        ("SelectedEntityChangedBasedOnUnitNumber", (123456789,)),
        ("PlayerJoinGame", (1, 0, 0, b"x", 1, 0)),
    ],
)
def test_action_layouts_round_trip(name, data):
    a = P.InputAction(P.ACTION[name], 3, data)
    tc = P.TickClosure(10, [a])
    w = P.Writer()
    tc.write(w, all_empty=False)
    back = P.TickClosure.read(P.Reader(w.bytes()), all_empty=False)
    assert back == tc


def test_actions_must_be_sorted_by_player():
    tc = P.TickClosure(1, [P.InputAction(1, 2), P.InputAction(1, 1)])
    with pytest.raises(P.ProtocolError):
        tc.write(P.Writer(), all_empty=False)


def test_multi_closure_heartbeat_round_trip():
    hb = P.Heartbeat(
        s2c=True,
        sequence=9,
        closures=[P.TickClosure(1), P.TickClosure(2)],
        sync_actions=[P.SyncAction(P.SYNC["ChangeLatency"], (5,), 0)],
        requests=[3, 4],
    )
    b = P.Writer()
    hb.write(b)
    assert P.Heartbeat.read(P.Reader(b.bytes()), s2c=True) == hb
    hb2 = P.Heartbeat(
        s2c=True, sequence=9, closures=[P.TickClosure(1), P.TickClosure(2, [P.InputAction(1, 0)])]
    )
    w = P.Writer()
    hb2.write(w)
    assert P.Heartbeat.read(P.Reader(w.bytes()), s2c=True) == hb2
    with pytest.raises(P.ProtocolError):
        P.Heartbeat.read(P.Reader(bytes([0x20, 0, 0, 0, 0])), s2c=True)


def test_sync_action_bad_type():
    with pytest.raises(P.ProtocolError):
        P.Heartbeat.read(P.Reader(bytes([P.F_SYNC_ACTIONS, 0, 0, 0, 0, 1, 99])), s2c=False)


@pytest.mark.parametrize(
    "tree",
    [
        bytes([0, 0]),
        bytes([1, 0, 1]),
        bytes([2, 0]) + b"\0" * 8,
        bytes([3, 0, 1]),
        bytes([3, 0, 0, 2]) + b"ab",
        bytes([5, 0, 1, 0, 0, 0, 0, 1, b"k"[0], 1, 0, 1]),
    ],
)
def test_property_tree(tree):
    assert P.read_property_tree(P.Reader(tree)) == tree


def test_property_tree_bad_type():
    with pytest.raises(P.ProtocolError):
        P.read_property_tree(P.Reader(bytes([9, 0])))


def test_request_for_heartbeat_when_disconnecting_round_trip():
    m = P.RequestForHeartbeatWhenDisconnecting(7, [1, 2])
    w = P.Writer()
    m.write(w)
    assert P.RequestForHeartbeatWhenDisconnecting.read(P.Reader(w.bytes())) == m


def test_property_tree_depth_limit():
    nested = bytes([5, 0, 1, 0, 0, 0, 1]) * 200 + bytes([0, 0])  # dict{"" : dict{...}}
    with pytest.raises(P.ProtocolError, match="too deeply"):
        P.read_property_tree(P.Reader(nested))
    shallow = bytes([5, 0, 1, 0, 0, 0, 1]) * 3 + bytes([0, 0])
    assert P.read_property_tree(P.Reader(shallow)) == shallow


def _accept_payload(decoded):
    """The captured ConnectionAcceptOrDeny, as (message type, its body bytes, parsed body)."""
    d, g = next((d, g) for d, g in decoded if isinstance(g.body, P.ConnectionAcceptOrDeny))
    _h, pos = P.parse_header(d.data)
    return g.header.type, d.data[pos:], g.body


def _fragments(mtype, payload, size, msg_id=9):
    chunks = [payload[i : i + size] for i in range(0, len(payload), size)]
    return [
        P.decode(
            P.encode_header(
                P.Header(
                    mtype,
                    fragmented=True,
                    last_fragment=i == len(chunks) - 1,
                    msg_id=msg_id,
                    fragment_id=i,
                )
            )
            + chunk
        )
        for i, chunk in enumerate(chunks)
    ]


def test_reassembler_joins_fragments_in_any_order_and_ignores_duplicates(decoded):
    mtype, payload, parsed = _accept_payload(decoded)
    frags = _fragments(mtype, payload, 40)
    assert len(frags) > 3
    assert all(isinstance(f.body, bytes) for f in frags)
    for order in (frags, frags[::-1], frags[1:] + frags[:1]):
        ra = P.Reassembler()
        got = [ra.add(f) for f in order + order[:2]]  # two duplicates after completion
        done = [g for g in got if g is not None]
        assert done[0].body == parsed
        assert done[0].header.msg_id == 9
        assert not done[0].header.fragmented
        assert all(g is None for g in got[: len(frags) - 1])  # nothing before the last piece


def test_reassembler_passes_whole_datagrams_and_waits_for_missing_pieces(decoded):
    mtype, payload, _parsed = _accept_payload(decoded)
    whole = decoded[3][1]
    ra = P.Reassembler()
    assert ra.add(whole) is whole
    frags = _fragments(mtype, payload, 40)
    assert ra.add(frags[0]) is None
    assert ra.add(frags[-1]) is None
    other = _fragments(mtype, payload, 40, msg_id=11)  # another message does not mix in
    assert ra.add(other[1]) is None


def test_reassembler_drops_the_oldest_incomplete_message_when_full(decoded):
    mtype, payload, _parsed = _accept_payload(decoded)
    ra = P.Reassembler()
    first = _fragments(mtype, payload, 40, msg_id=1)
    ra.add(first[0])
    for mid in range(2, 2 + P.Reassembler.MAX_PENDING):
        ra.add(_fragments(mtype, payload, 40, msg_id=mid)[0])
    assert (mtype, 1) not in ra._parts
    assert len(ra._parts) == P.Reassembler.MAX_PENDING
