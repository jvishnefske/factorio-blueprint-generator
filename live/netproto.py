"""Codec for Factorio 2.0.77's native multiplayer protocol (UDP, deterministic lockstep).

Everything here is decoded from the game binary's serialisers and checked against
real captures (live/udpproxy.py); live/PROTOCOL.md cites the function for each
field and says which fields a capture verified. All integers are little-endian.

Wire primitives (``Serialiser``/``Deserialiser`` in the binary):

- ``opt_u16``: one byte, or ``0xff`` followed by a u16 (``SpaceOptimized<uint16>``)
- ``opt_u32``: one byte, or ``0xff`` followed by a u32
- ``str``: ``opt_u32`` length + bytes (``SerialiserHelper::saveValue<std::string>``)

The decoders return plain dataclasses that re-encode byte-identically
(tests/test_netproto.py round-trips every datagram of the committed captures).
"""

from __future__ import annotations

import struct
from dataclasses import dataclass, field

from live.netproto_names import (
    CLIENT_STATES,
    INPUT_ACTION_TYPES,
    NETWORK_MESSAGE_TYPES,
    SYNCHRONIZER_ACTION_TYPES,
)

# --- message type ids (NetworkMessageType) ---------------------------------
MSG = {name: i for i, name in enumerate(NETWORK_MESSAGE_TYPES)}
PING, PING_REPLY = MSG["Ping"], MSG["PingReply"]
CONNECTION_REQUEST = MSG["ConnectionRequest"]
CONNECTION_REQUEST_REPLY = MSG["ConnectionRequestReply"]
CONNECTION_REQUEST_REPLY_CONFIRM = MSG["ConnectionRequestReplyConfirm"]
CONNECTION_ACCEPT_OR_DENY = MSG["ConnectionAcceptOrDeny"]
C2S_HEARTBEAT = MSG["ClientToServerHeartbeat"]
S2C_HEARTBEAT = MSG["ServerToClientHeartbeat"]
TRANSFER_BLOCK_REQUEST = MSG["TransferBlockRequest"]
TRANSFER_BLOCK = MSG["TransferBlock"]
REQUEST_FOR_HEARTBEAT_WHEN_DISCONNECTING = MSG["RequestForHeartbeatWhenDisconnecting"]
EMPTY = MSG["Empty"]

ACTION = {name: i for i, name in enumerate(INPUT_ACTION_TYPES)}
SYNC = {name: i for i, name in enumerate(SYNCHRONIZER_ACTION_TYPES)}
CLIENT_STATE = {name: i for i, name in enumerate(CLIENT_STATES)}

#: Player index the server's own actions carry (CheckCRCHeuristic etc.).
SERVER_PLAYER = 0xFFFF
#: Bytes of map data per TransferBlock (``MaxPacketSize::BLOCK_SIZE`` at runtime).
BLOCK_SIZE = 503
#: First InputActionType that carries data (``InputAction::noData``: type - 61 < 0x113).
FIRST_ACTION_WITH_DATA = 61


class ProtocolError(ValueError):
    """Bytes that do not parse as the protocol we decoded."""


class UnknownActionData(ProtocolError):
    """An InputAction whose data layout this codec has not decoded yet."""


# --- primitives -------------------------------------------------------------


class Reader:
    def __init__(self, data: bytes, pos: int = 0):
        self.data = data
        self.pos = pos

    def take(self, n: int) -> bytes:
        if self.pos + n > len(self.data):
            raise ProtocolError(f"need {n} bytes at {self.pos}, have {len(self.data) - self.pos}")
        b = self.data[self.pos : self.pos + n]
        self.pos += n
        return b

    def _s(self, fmt: str, n: int):
        return struct.unpack(fmt, self.take(n))[0]

    def u8(self) -> int:
        return self.take(1)[0]

    def u16(self) -> int:
        return self._s("<H", 2)

    def u32(self) -> int:
        return self._s("<I", 4)

    def u64(self) -> int:
        return self._s("<Q", 8)

    def i32(self) -> int:
        return self._s("<i", 4)

    def f64(self) -> float:
        return self._s("<d", 8)

    def opt_u16(self) -> int:
        v = self.u8()
        return self.u16() if v == 0xFF else v

    def opt_u32(self) -> int:
        v = self.u8()
        return self.u32() if v == 0xFF else v

    def str(self) -> bytes:
        return self.take(self.opt_u32())

    def rest(self) -> bytes:
        return self.take(len(self.data) - self.pos)

    @property
    def remaining(self) -> int:
        return len(self.data) - self.pos


class Writer:
    def __init__(self):
        self.parts: list[bytes] = []

    def raw(self, b: bytes) -> Writer:
        self.parts.append(bytes(b))
        return self

    def u8(self, v: int) -> Writer:
        return self.raw(struct.pack("<B", v))

    def u16(self, v: int) -> Writer:
        return self.raw(struct.pack("<H", v))

    def u32(self, v: int) -> Writer:
        return self.raw(struct.pack("<I", v))

    def u64(self, v: int) -> Writer:
        return self.raw(struct.pack("<Q", v))

    def i32(self, v: int) -> Writer:
        return self.raw(struct.pack("<i", v))

    def f64(self, v: float) -> Writer:
        return self.raw(struct.pack("<d", v))

    def opt_u16(self, v: int) -> Writer:
        return self.u8(v) if v < 0xFF else self.u8(0xFF).u16(v)

    def opt_u32(self, v: int) -> Writer:
        return self.u8(v) if v < 0xFF else self.u8(0xFF).u32(v)

    def str(self, b: bytes) -> Writer:
        return self.opt_u32(len(b)).raw(b)

    def bytes(self) -> bytes:
        return b"".join(self.parts)


# --- header (NetworkMessageHeader::save 0x28ce180,
#     UnparsedNetworkMessage::setupHeaderFromDeserialiser 0x28cc8f0)

#: Types that carry no message id unless fragmented (the bitmask 0xb and 5..18 in the header code).
_NO_ID_TYPES = frozenset({0, 1, 3} | set(range(5, 19)))


@dataclass
class Header:
    type: int
    fragmented: bool = False
    last_fragment: bool = False
    random_bit: bool = False  # bit 5: xorshift noise, ignored by the receiver
    msg_id: int | None = None  # 15 bits; present for types 2 and 4 and every fragmented message
    fragment_id: int | None = None  # present iff fragmented
    confirms: list[int] = field(default_factory=list)  # ids of reliable messages being acked

    @property
    def type_name(self) -> str:
        return NETWORK_MESSAGE_TYPES[self.type]


def parse_header(data: bytes) -> tuple[Header, int]:
    r = Reader(data)
    b0 = r.u8()
    mtype = b0 & 0x1F
    if mtype >= len(NETWORK_MESSAGE_TYPES):
        raise ProtocolError(f"bad message type {mtype}")
    h = Header(mtype, bool(b0 & 0x40), bool(b0 & 0x80), bool(b0 & 0x20))
    has_confirms = False
    if not (mtype in _NO_ID_TYPES and not h.fragmented):
        raw = r.u16()
        h.msg_id = raw & 0x7FFF
        has_confirms = bool(raw & 0x8000)
    if h.fragmented:
        h.fragment_id = r.opt_u16()
    if has_confirms:
        n = r.u8()
        if n > 5:
            raise ProtocolError(f"too many confirms {n}")
        h.confirms = [r.u32() for _ in range(n)]
    return h, r.pos


def encode_header(h: Header) -> bytes:
    w = Writer()
    b0 = h.type | (0x40 if h.fragmented else 0) | (0x80 if h.last_fragment else 0)
    b0 |= 0x20 if h.random_bit else 0
    w.u8(b0)
    needs_id = not (h.type in _NO_ID_TYPES and not h.fragmented)
    if needs_id:
        w.u16((h.msg_id or 0) | (0x8000 if h.confirms else 0))
    elif h.confirms:
        raise ProtocolError("confirms need a message id")
    if h.fragmented:
        w.opt_u16(h.fragment_id or 0)
    if h.confirms:
        w.u8(len(h.confirms))
        for c in h.confirms:
            w.u32(c)
    return w.bytes()


# --- handshake --------------------------------------------------------------


@dataclass
class Version:  # ApplicationVersion::save: three opt_u16 + u32 build
    major: int
    minor: int
    sub: int
    build: int

    @classmethod
    def read(cls, r: Reader) -> Version:
        return cls(r.opt_u16(), r.opt_u16(), r.opt_u16(), r.u32())

    def write(self, w: Writer) -> None:
        w.opt_u16(self.major).opt_u16(self.minor).opt_u16(self.sub).u32(self.build)


GAME_VERSION = Version(2, 0, 77, 84539)


@dataclass
class ModID:  # name, version (3x opt_u16), u32 crc
    name: bytes
    version: tuple[int, int, int]
    crc: int

    @classmethod
    def read(cls, r: Reader) -> ModID:
        name = r.str()
        return cls(name, (r.opt_u16(), r.opt_u16(), r.opt_u16()), r.u32())

    def write(self, w: Writer) -> None:
        w.str(self.name)
        for v in self.version:
            w.opt_u16(v)
        w.u32(self.crc)


def read_mods(r: Reader) -> list[ModID]:
    return [ModID.read(r) for _ in range(r.opt_u32())]


def write_mods(w: Writer, mods: list[ModID]) -> None:
    w.opt_u32(len(mods))
    for m in mods:
        m.write(w)


def read_property_tree(r: Reader) -> bytes:
    """A serialised PropertyTree, returned raw (PropertyTree::saveInternal<Serialiser>).

    type u8 (0 none, 1 bool, 2 double, 3 string, 4 list, 5 dictionary, 6 i64, 7 u64),
    any-type flag u8, then the value; strings are ``u8 empty`` + (if not empty) ``str``;
    lists/dictionaries are u32 count + (key string, tree) pairs.
    """
    start = r.pos
    _skip_property_tree(r)
    return r.data[start : r.pos]


def _pt_string(r: Reader) -> None:
    if r.u8() == 0:
        r.str()


MAX_TREE_DEPTH = 64


def _skip_property_tree(r: Reader, depth: int = 0) -> None:
    if depth > MAX_TREE_DEPTH:
        raise ProtocolError("PropertyTree nested too deeply")
    kind = r.u8()
    r.u8()  # any-type flag
    if kind == 0:
        return
    if kind == 1:
        r.take(1)
    elif kind in (2, 6, 7):
        r.take(8)
    elif kind == 3:
        _pt_string(r)
    elif kind in (4, 5):
        for _ in range(r.u32()):
            _pt_string(r)
            _skip_property_tree(r, depth + 1)
    else:
        raise ProtocolError(f"bad PropertyTree type {kind}")


@dataclass
class ConnectionRequest:  # ConnectionRequestMessage::save 0x28cf1f0
    version: Version
    client_request_id: int

    @classmethod
    def read(cls, r: Reader) -> ConnectionRequest:
        return cls(Version.read(r), r.u32())

    def write(self, w: Writer) -> None:
        self.version.write(w)
        w.u32(self.client_request_id)


@dataclass
class ConnectionRequestReply:  # ConnectionRequestReplyMessage::save 0x290ea30
    version: Version
    client_request_id: int
    server_request_id: int
    max_payload: int  # u16; 508 in the capture (the TransferBlock datagram size)

    @classmethod
    def read(cls, r: Reader) -> ConnectionRequestReply:
        return cls(Version.read(r), r.u32(), r.u32(), r.u16())

    def write(self, w: Writer) -> None:
        self.version.write(w)
        w.u32(self.client_request_id).u32(self.server_request_id).u16(self.max_payload)


@dataclass
class ConnectionRequestReplyConfirm:  # ConnectionRequestReplyConfirmMessage::save 0x290e860
    client_request_id: int
    server_request_id: int
    instance_id: int
    username: bytes
    password_hash: bytes
    server_key: bytes
    server_key_timestamp: bytes
    core_checksum: int
    prototype_checksum: int
    mods: list[ModID]
    startup_settings: bytes  # raw PropertyTree

    @classmethod
    def read(cls, r: Reader) -> ConnectionRequestReplyConfirm:
        return cls(
            r.u32(),
            r.u32(),
            r.u32(),
            r.str(),
            r.str(),
            r.str(),
            r.str(),
            r.u32(),
            r.u32(),
            read_mods(r),
            read_property_tree(r),
        )

    def write(self, w: Writer) -> None:
        w.u32(self.client_request_id).u32(self.server_request_id).u32(self.instance_id)
        for s in (self.username, self.password_hash, self.server_key, self.server_key_timestamp):
            w.str(s)
        w.u32(self.core_checksum).u32(self.prototype_checksum)
        write_mods(w, self.mods)
        w.raw(self.startup_settings)


@dataclass
class PeerEntry:
    peer_id: int
    username: bytes
    flags: int
    extra: bytes  # one byte per set flag bit (5 optional u8 fields)


@dataclass
class ConnectionAcceptOrDeny:  # ConnectionAcceptOrDenyMessage::save 0x290df60
    client_request_id: int
    status: int  # 0 = accepted; non-zero = ConnectionRequestStatus refusal
    server_name: bytes
    server_hash: bytes
    description: bytes
    u8_70: int
    opt_74: int
    u32_78: int
    reserved_u64: int  # always written as 0
    server_username: bytes  # "<server>"
    u8_c0: int
    u16_list: list[int]
    peers: list[PeerEntry]
    first_sequence_number: (
        int  # server's next heartbeat sequence number (log: "nextHeartbeatSequenceNumber")
    )
    client_first_sequence_number: int  # the sequence number the client's heartbeats continue from
    peer_id: int  # the peer id the server assigned to this client
    mods: list[ModID]
    startup_settings: bytes
    tail_u16: int

    @classmethod
    def read(cls, r: Reader) -> ConnectionAcceptOrDeny:
        f = [
            r.u32(),
            r.u8(),
            r.str(),
            r.str(),
            r.str(),
            r.u8(),
            r.opt_u32(),
            r.u32(),
            r.u64(),
            r.str(),
            r.u8(),
        ]
        f.append([r.opt_u16() for _ in range(r.opt_u16())])
        peers = []
        for _ in range(r.opt_u32()):
            pid, name, flags = r.opt_u16(), r.str(), r.u8()
            extra = r.take(bin(flags & 0x1F).count("1"))
            peers.append(PeerEntry(pid, name, flags, extra))
        f.append(peers)
        f += [r.u32(), r.u32(), r.u16(), read_mods(r), read_property_tree(r), r.u16()]
        return cls(*f)

    def write(self, w: Writer) -> None:
        w.u32(self.client_request_id).u8(self.status)
        w.str(self.server_name).str(self.server_hash).str(self.description)
        w.u8(self.u8_70).opt_u32(self.opt_74).u32(self.u32_78).u64(self.reserved_u64)
        w.str(self.server_username).u8(self.u8_c0)
        w.opt_u16(len(self.u16_list))
        for v in self.u16_list:
            w.opt_u16(v)
        w.opt_u32(len(self.peers))
        for p in self.peers:
            w.opt_u16(p.peer_id).str(p.username).u8(p.flags).raw(p.extra)
        w.u32(self.first_sequence_number).u32(self.client_first_sequence_number).u16(self.peer_id)
        write_mods(w, self.mods)
        w.raw(self.startup_settings)
        w.u16(self.tail_u16)


@dataclass
class TransferBlockRequest:  # TransferBlockRequestMessage::save 0x28ee8b0
    block: int

    @classmethod
    def read(cls, r: Reader) -> TransferBlockRequest:
        return cls(r.u32())

    def write(self, w: Writer) -> None:
        w.u32(self.block)


@dataclass
class TransferBlock:  # TransferBlockMessage::save 0x28ee3d0: u32 block + BLOCK_SIZE bytes
    block: int
    data: bytes

    @classmethod
    def read(cls, r: Reader) -> TransferBlock:
        return cls(r.u32(), r.rest())

    def write(self, w: Writer) -> None:
        w.u32(self.block).raw(self.data)


@dataclass
class RequestForHeartbeatWhenDisconnecting:  # 0x2908ca0: u32 + opt_u32 count + raw u32s
    value: int
    requests: list[int]

    @classmethod
    def read(cls, r: Reader) -> RequestForHeartbeatWhenDisconnecting:
        v = r.u32()
        n = r.opt_u32()
        return cls(v, [r.u32() for _ in range(n)])

    def write(self, w: Writer) -> None:
        w.u32(self.value).opt_u32(len(self.requests))
        for x in self.requests:
            w.u32(x)


# --- input actions (InputAction::saveUnion 0x20b82c0; switch on type - 61) ----------

_I32x2 = ("i32", "i32")
_ITEM_LOC = "item_loc"
#: Data layout per InputActionType, for the types this codec handles. A layout is a
#: tuple of primitive names; see InputAction docs in live/PROTOCOL.md for sources.
ACTION_LAYOUTS: dict[int, tuple] = {
    ACTION["CloseGui"]: ("u8",),
    ACTION["DropItem"]: _I32x2,
    ACTION["StartWalking"]: ("f64", "f64"),
    ACTION["BeginMiningTerrain"]: _I32x2,
    ACTION["ChangeHeadingRidingState"]: ("f64", "f64"),
    ACTION["CursorTransfer"]: (_ITEM_LOC,),
    ACTION["CursorSplit"]: (_ITEM_LOC,),
    ACTION["Build"]: ("build",),
    ACTION["StackTransfer"]: (_ITEM_LOC, "u8"),
    ACTION["SendStackToTrash"]: (_ITEM_LOC, "u8"),
    ACTION["SendStacksToTrash"]: (_ITEM_LOC, "u8"),
    ACTION["InventoryTransfer"]: (_ITEM_LOC, "u8"),
    ACTION["CheckCRCHeuristic"]: ("u32", "u64"),
    ACTION["Craft"]: ("u16", "u32"),
    ACTION["WireDragging"]: _I32x2,
    ACTION["ChangeShootingState"]: ("u8", "i32", "i32"),
    ACTION["SetupAssemblingMachine"]: ("recipe_quality",),
    ACTION["SelectedEntityChanged"]: _I32x2,
    ACTION["StackSplit"]: (_ITEM_LOC, "u8"),
    ACTION["InventorySplit"]: (_ITEM_LOC, "u8"),
    ACTION["CancelCraft"]: ("u16", "u32"),
    ACTION["CheckCRC"]: ("u32", "u64"),
    ACTION["StartResearch"]: ("u16",),
    ACTION["LaunchRocket"]: ("u8", "u8", "u8"),
    ACTION["ImportBlueprintString"]: ("str", "u8", "u8", "u8"),
    ACTION["UseItem"]: _I32x2,
    ACTION["MoveOnPan"]: ("f64", "f64"),
    ACTION["StartRepair"]: _I32x2,
    ACTION["RemoveCables"]: _I32x2,
    ACTION["SelectedEntityChangedVeryClosePrecise"]: ("u16",),
    ACTION["PlayerJoinGame"]: ("opt_u16", "u16", "u8", "str", "u8", "u8"),
    ACTION["DisplayResolutionChanged"]: ("u32", "u32", "f64"),
    ACTION["PlayerLeaveGame"]: ("u8",),
    ACTION["PlayerVisitedPlanet"]: ("u16",),
    ACTION["UpdatePlayerSettings"]: ("u8",) * 8 + ("u32", "u8"),
    ACTION["SelectedEntityChangedRelative"]: ("u32",),
    ACTION["SelectedEntityChangedBasedOnUnitNumber"]: ("u64",),
}
# The one-byte group (saveUnion cases 0xbd.. share one ``write 1 byte`` arm).
for _case in (
    0xBD,
    0xBE,
    0xC3,
    0xC4,
    0xC5,
    0xC6,
    0xC7,
    0xC8,
    0xC9,
    0xCA,
    0xCB,
    0xCC,
    0xCD,
    0xCE,
    0xCF,
    0xD0,
    0xD1,
    0xD2,
    0xD3,
    0xD4,
    0xD8,
    0xD9,
    0xDA,
    0xDE,
    0xDF,
    0xE1,
    0xE2,
    0xE4,
    0xE7,
    0xE9,
    0xEA,
    0xF0,
    0xF1,
    0xF5,
    0xF7,
    0xF8,
    0x111,
):
    ACTION_LAYOUTS.setdefault(_case + FIRST_ACTION_WITH_DATA, ("u8",))
for _case in (0xDB, 0xDC, 0xDD, 0xE5, 0xED, 0xEF, 0xF4, 0x103, 0x105, 0x106, 0x107):
    ACTION_LAYOUTS.setdefault(_case + FIRST_ACTION_WITH_DATA, ("u32",))
for _case in (0xE3, 0xE6, 0xE8):
    ACTION_LAYOUTS.setdefault(_case + FIRST_ACTION_WITH_DATA, ("u64",))


def _read_item_loc(r: Reader) -> tuple:
    """ClientItemStackLocation::save 0x20b94e0: item (u16 id [+ u8 quality if id]),
    u64, u8 kind, (kind == 0: u8 inventory + u16 slot), u8."""
    item = r.u16()
    quality = r.u8() if item else None
    v64, kind = r.u64(), r.u8()
    inv_slot = (r.u8(), r.u16()) if kind == 0 else None
    return (item, quality, v64, kind, inv_slot, r.u8())


def _write_item_loc(w: Writer, v: tuple) -> None:
    item, quality, v64, kind, inv_slot, last = v
    w.u16(item)
    if item:
        w.u8(quality)
    w.u64(v64).u8(kind)
    if kind == 0:
        w.u8(inv_slot[0]).u16(inv_slot[1])
    w.u8(last)


def _read_build(r: Reader) -> tuple:
    """ActionData::BuildParameters::save 0x20b92a0: i32 x, i32 y (tiles x 256), u8 direction,
    u8 has_position2, [position2: u8 present, then 2 x i32 when present], u8, u8 flags.
    Flag bit 7 announces BlueprintParameters, which the bot never sends."""
    x, y, direction, has2 = r.i32(), r.i32(), r.u8(), r.u8()
    pos2 = None
    if has2 == 1 and r.u8() == 1:
        pos2 = (r.i32(), r.i32())
    mode, flags = r.u8(), r.u8()
    if flags & 0x80:
        raise ProtocolError("Build with BlueprintParameters is not supported")
    return (x, y, direction, has2, pos2, mode, flags)


def _write_build(w: Writer, v: tuple) -> None:
    x, y, direction, has2, pos2, mode, flags = v
    if flags & 0x80:
        raise ProtocolError("Build with BlueprintParameters is not supported")
    w.i32(x).i32(y).u8(direction).u8(has2)
    if has2 == 1:
        if pos2 is None:
            w.u8(0)
        else:
            w.u8(1).i32(pos2[0]).i32(pos2[1])
    w.u8(mode).u8(flags)


def _read_field(r: Reader, kind: str):
    if kind == "build":
        return _read_build(r)
    if kind == _ITEM_LOC:
        return _read_item_loc(r)
    if kind == "recipe_quality":
        recipe = r.u16()
        return (recipe, r.u8() if recipe else None)
    return getattr(r, kind)()


def _write_field(w: Writer, kind: str, v) -> None:
    if kind == "build":
        _write_build(w, v)
    elif kind == _ITEM_LOC:
        _write_item_loc(w, v)
    elif kind == "recipe_quality":
        w.u16(v[0])
        if v[0]:
            w.u8(v[1])
    else:
        getattr(w, kind)(v)


def has_data(action_type: int) -> bool:
    if action_type >= len(INPUT_ACTION_TYPES):
        raise ProtocolError(f"bad InputActionType {action_type}")
    return action_type >= FIRST_ACTION_WITH_DATA


@dataclass
class InputAction:
    type: int
    player: int  # player index (0-based); SERVER_PLAYER for the server's own actions
    data: tuple = ()

    @property
    def name(self) -> str:
        return INPUT_ACTION_TYPES[self.type]

    def read_data(self, r: Reader) -> None:
        if not has_data(self.type):
            return
        layout = ACTION_LAYOUTS.get(self.type)
        if layout is None:
            raise UnknownActionData(f"no layout for {self.name} ({self.type})")
        self.data = tuple(_read_field(r, k) for k in layout)

    def write_data(self, w: Writer) -> None:
        if not has_data(self.type):
            return
        layout = ACTION_LAYOUTS.get(self.type)
        if layout is None:
            raise UnknownActionData(f"no layout for {self.name} ({self.type})")
        for k, v in zip(layout, self.data, strict=True):
            _write_field(w, k, v)


def _read_actions(r: Reader, count: int) -> list[InputAction]:
    actions = []
    prev = 0xFFFF
    for _ in range(count):
        atype = r.opt_u16()
        player = (prev + r.opt_u16()) & 0xFFFF  # delta from the previous action's player
        a = InputAction(atype, player)
        a.read_data(r)
        actions.append(a)
        prev = player
    return actions


def _write_actions(w: Writer, actions: list[InputAction]) -> None:
    prev = 0xFFFF
    for a in actions:
        w.opt_u16(a.type)
        delta = (a.player - prev) & 0xFFFF
        if prev != 0xFFFF and a.player < prev:
            raise ProtocolError("actions must be sorted by player index")
        w.opt_u16(delta)
        a.write_data(w)
        prev = a.player


#: Action types whose segments carry id/player/index/count
#: (SerialiserHelper::saveVector<InputActionSegment> 0x28ea880).
SEGMENTED_WITH_HEADER = frozenset({104, 132, 145, 146, 199, 207, 209, 335})


@dataclass
class Segment:
    """One InputActionSegment: a slice of a large action's serialised data."""

    type: int
    payload: bytes
    id: int | None = None
    player: int | None = None
    index: int | None = None
    count: int | None = None

    @classmethod
    def read(cls, r: Reader) -> Segment:
        t = r.opt_u16()
        if t in SEGMENTED_WITH_HEADER:
            sid, player, index, count = r.u32(), r.opt_u16(), r.opt_u32(), r.opt_u32()
            return cls(t, r.str(), sid, player, index, count)
        return cls(t, r.str())

    def write(self, w: Writer) -> None:
        w.opt_u16(self.type)
        if self.type in SEGMENTED_WITH_HEADER:
            w.u32(self.id or 0).opt_u16(self.player or 0).opt_u32(self.index or 0)
            w.opt_u32(self.count or 0)
        w.str(self.payload)


@dataclass
class TickClosure:  # TickClosure::save 0x28ea620 / TickClosure(Deserialiser&, bool) 0x290d100
    tick: int
    actions: list[InputAction] = field(default_factory=list)
    segments: list[Segment] = field(default_factory=list)

    @property
    def empty(self) -> bool:
        return not self.actions and not self.segments

    def write(self, w: Writer, all_empty: bool) -> None:
        w.u64(self.tick)
        if all_empty:
            return
        w.opt_u32((len(self.actions) << 1) | (1 if self.segments else 0))
        _write_actions(w, self.actions)
        if self.segments:
            w.opt_u32(len(self.segments))
            for seg in self.segments:
                seg.write(w)

    @classmethod
    def read(cls, r: Reader, all_empty: bool) -> TickClosure:
        tc = cls(r.u64())
        if all_empty:
            return tc
        n = r.opt_u32()
        tc.actions = _read_actions(r, n >> 1)
        if n & 1:
            tc.segments = [Segment.read(r) for _ in range(r.opt_u32())]
        return tc


# --- synchronizer actions (SynchronizerAction::load 0x290bd10) ---------------


@dataclass
class SyncAction:
    type: int
    data: tuple = ()
    peer: int | None = None  # S2C only: the peer the action is about (u16 after each action)

    @property
    def name(self) -> str:
        return SYNCHRONIZER_ACTION_TYPES[self.type]


#: Fixed layouts; MapReadyForDownload (5) is parsed by MapReady.read.
SYNC_LAYOUTS: dict[int, tuple] = {
    0: (),
    8: (),
    12: (),
    13: (),
    14: (),  # GameEnd, SavingForUpdate, PlayerDesynced, Begin/EndPause
    1: ("u8",),  # PeerDisconnect: reason
    2: ("str",),  # NewPeerInfo: username
    3: ("u8",),  # ClientChangedState: new ClientMultiplayerStateType
    4: ("u64",),  # ClientShouldStartSendingTickClosures: first tick
    6: ("u8",),
    7: ("u8",),
    9: ("u8",),
    10: ("u8",),
    11: ("u8",),  # progress updates (SmallProgressValue)
    15: ("u64",),  # SkippedTickClosure
    16: ("u64",),  # SkippedTickClosureConfirm
    17: ("u8",),  # ChangeLatency
    18: ("u64", "u8"),  # IncreasedLatencyConfirm
    19: ("u64", "u32"),  # SavingCountDown
}


@dataclass
class ScriptRegistrations:  # ScriptRegistrations(Deserialiser&) 0x290cbc0
    events: list[int]  # vector<u32>
    nth_ticks: list[int]  # vector<u64>
    u64_list: list[int]  # vector<u64>
    flags: tuple[int, int, int]  # three bools

    @classmethod
    def read(cls, r: Reader) -> ScriptRegistrations:
        events = [r.u32() for _ in range(r.opt_u32())]
        nth = [r.u64() for _ in range(r.opt_u32())]
        other = [r.u64() for _ in range(r.opt_u32())]
        return cls(events, nth, other, (r.u8(), r.u8(), r.u8()))

    def write(self, w: Writer) -> None:
        w.opt_u32(len(self.events))
        for v in self.events:
            w.u32(v)
        for lst in (self.nth_ticks, self.u64_list):
            w.opt_u32(len(lst))
            for v in lst:
                w.u64(v)
        for f in self.flags:
            w.u8(f)


@dataclass
class MapReady:
    """MapReadyForDownload (sync action 5): what the client needs to fetch the map.

    Layout: SynchronizerAction::load 0x290bd10 case 5, MapReadyForDownloadAction::save 0x28ec020.
    """

    size: int  # bytes of map data (server log: "size(822895)")
    aux_size: int  # bytes of auxiliary data after the map (log: "auxiliary(134)")
    crc: int  # crc32 of the map file (log: "crc(2001472571)")
    tick: int  # map tick the save was taken at
    u32_a: int
    u32_b: int
    flag_a: int
    flag_b: int
    script_checksums: list[tuple[bytes, int]]  # map<string, u32> (mod name -> checksum)
    script_registrations: list[tuple[bytes, ScriptRegistrations]]
    third_map: list[tuple[bytes, list[bytes]]]  # map<string, vector<string>>

    @property
    def blocks(self) -> int:
        total = self.size + self.aux_size
        return (total + BLOCK_SIZE - 1) // BLOCK_SIZE

    @classmethod
    def read(cls, r: Reader) -> MapReady:
        head = (r.u64(), r.u64(), r.u32(), r.u64(), r.u32(), r.u32(), r.u8(), r.u8())
        checks = [(r.str(), r.u32()) for _ in range(r.opt_u32())]
        regs = [(r.str(), ScriptRegistrations.read(r)) for _ in range(r.opt_u32())]
        third = []
        for _ in range(r.opt_u32()):
            key = r.str()
            third.append((key, [r.str() for _ in range(r.opt_u32())]))
        return cls(*head, checks, regs, third)

    def write(self, w: Writer) -> None:
        w.u64(self.size).u64(self.aux_size).u32(self.crc).u64(self.tick)
        w.u32(self.u32_a).u32(self.u32_b).u8(self.flag_a).u8(self.flag_b)
        w.opt_u32(len(self.script_checksums))
        for k, v in self.script_checksums:
            w.str(k).u32(v)
        w.opt_u32(len(self.script_registrations))
        for k, reg in self.script_registrations:
            w.str(k)
            reg.write(w)
        w.opt_u32(len(self.third_map))
        for k, lst in self.third_map:
            w.str(k).opt_u32(len(lst))
            for x in lst:
                w.str(x)


def _read_sync_actions(r: Reader, s2c: bool) -> list[SyncAction]:
    out = []
    n = r.opt_u32()
    for _ in range(n):
        t = r.u8()
        if t == SYNC["MapReadyForDownload"]:
            data = (MapReady.read(r),)
        else:
            layout = SYNC_LAYOUTS.get(t)
            if layout is None:
                raise ProtocolError(f"bad synchronizer action {t}")
            data = tuple(getattr(r, k)() for k in layout)
        a = SyncAction(t, data)
        if s2c:
            a.peer = r.u16()
        out.append(a)
    return out


def _write_sync_actions(w: Writer, actions: list[SyncAction], s2c: bool) -> None:
    w.opt_u32(len(actions))
    for a in actions:
        w.u8(a.type)
        if a.type == SYNC["MapReadyForDownload"]:
            a.data[0].write(w)
        else:
            for k, v in zip(SYNC_LAYOUTS[a.type], a.data, strict=True):
                getattr(w, k)(v)
        if s2c:
            w.u16(a.peer if a.peer is not None else 0)


# --- heartbeats (ClientToServerHeartbeatMessage::save 0x28e8e70, ServerToClient... 0x290ade0,
#     Heartbeat::saveBase 0x28ea4a0 / loadBase 0x290bbf0)

F_REQUESTS = 0x01
F_TICK_CLOSURES = 0x02
F_SINGLE_CLOSURE = 0x04
F_ALL_EMPTY = 0x08
F_SYNC_ACTIONS = 0x10


@dataclass
class Heartbeat:
    s2c: bool
    sequence: int
    closures: list[TickClosure] = field(default_factory=list)
    next_server_tick: int | None = None  # C2S only (u64 after the closures)
    sync_actions: list[SyncAction] = field(default_factory=list)
    requests: list[int] = field(default_factory=list)  # heartbeat sequence numbers asked for again

    def flags(self) -> int:
        f = 0
        if self.closures:
            f |= F_TICK_CLOSURES
            if len(self.closures) == 1:
                f |= F_SINGLE_CLOSURE
            if all(c.empty for c in self.closures):
                f |= F_ALL_EMPTY
        if self.sync_actions:
            f |= F_SYNC_ACTIONS
        if self.requests:
            f |= F_REQUESTS
        return f

    @classmethod
    def read(cls, r: Reader, s2c: bool) -> Heartbeat:
        flags = r.u8()
        hb = cls(s2c, r.u32())
        if flags & F_TICK_CLOSURES:
            empty = bool(flags & F_ALL_EMPTY)
            if flags & F_SINGLE_CLOSURE:
                hb.closures = [TickClosure.read(r, empty)]
            else:
                hb.closures = [TickClosure.read(r, empty) for _ in range(r.opt_u32())]
        if not s2c:
            hb.next_server_tick = r.u64()
        if flags & F_SYNC_ACTIONS:
            hb.sync_actions = _read_sync_actions(r, s2c)
        if flags & F_REQUESTS:
            n = r.opt_u32()
            hb.requests = [r.u32() for _ in range(n)]
        if flags & ~0x1F:
            raise ProtocolError(f"unknown heartbeat flags {flags:#x}")
        return hb

    def write(self, w: Writer) -> None:
        flags = self.flags()
        w.u8(flags).u32(self.sequence)
        if self.closures:
            empty = bool(flags & F_ALL_EMPTY)
            if len(self.closures) != 1:
                w.opt_u32(len(self.closures))
            for c in self.closures:
                c.write(w, empty)
        if not self.s2c:
            w.u64(self.next_server_tick or 0)
        if self.sync_actions:
            _write_sync_actions(w, self.sync_actions, self.s2c)
        if self.requests:
            w.opt_u32(len(self.requests))
            for q in self.requests:
                w.u32(q)


# --- whole datagrams ---------------------------------------------------------

_BODIES = {
    CONNECTION_REQUEST: ConnectionRequest,
    CONNECTION_REQUEST_REPLY: ConnectionRequestReply,
    CONNECTION_REQUEST_REPLY_CONFIRM: ConnectionRequestReplyConfirm,
    CONNECTION_ACCEPT_OR_DENY: ConnectionAcceptOrDeny,
    TRANSFER_BLOCK_REQUEST: TransferBlockRequest,
    TRANSFER_BLOCK: TransferBlock,
    REQUEST_FOR_HEARTBEAT_WHEN_DISCONNECTING: RequestForHeartbeatWhenDisconnecting,
}


@dataclass
class Datagram:
    header: Header
    body: object  # one of the message dataclasses, a Heartbeat, or raw bytes (fragments)

    @property
    def type_name(self) -> str:
        return self.header.type_name


def decode(data: bytes) -> Datagram:
    """Parse one datagram. Fragments that are not a whole message stay raw bytes."""
    h, pos = parse_header(data)
    if h.fragmented and not (h.fragment_id == 0 and h.last_fragment):
        return Datagram(h, data[pos:])
    r = Reader(data, pos)
    if h.type in (C2S_HEARTBEAT, S2C_HEARTBEAT):
        body: object = Heartbeat.read(r, h.type == S2C_HEARTBEAT)
    elif h.type in _BODIES:
        body = _BODIES[h.type].read(r)
    else:
        body = r.rest()
    if r.remaining:
        raise ProtocolError(f"{h.type_name}: {r.remaining} trailing bytes")
    return Datagram(h, body)


def decode_message(h: Header, payload: bytes) -> Datagram:
    """A whole message from its header and body bytes (also a reassembled one)."""
    r = Reader(payload)
    if h.type in (C2S_HEARTBEAT, S2C_HEARTBEAT):
        body: object = Heartbeat.read(r, h.type == S2C_HEARTBEAT)
    elif h.type in _BODIES:
        body = _BODIES[h.type].read(r)
    else:
        body = r.rest()
    if r.remaining:
        raise ProtocolError(f"{h.type_name}: {r.remaining} trailing bytes")
    return Datagram(h, body)


class Reassembler:
    """Puts the fragments of a split message back together.

    A message that does not fit one datagram (a server heartbeat whose closure carries many
    actions: seen live with 72 in one tick, 508 + 250 bytes) travels as numbered fragments
    that share a message id; the last one has the ``last_fragment`` bit. Before this existed
    the client dropped them silently, the heartbeat never arrived, the server kept sending
    it again inside every later heartbeat, and the session stalled until the server dropped
    it. Fragments of up to `keep` messages are held; older incomplete ones are forgotten."""

    def __init__(self, keep: int = 64):
        self.keep = keep
        self._parts: dict[int, dict[int, bytes]] = {}
        self._last: dict[int, int] = {}
        self._first_header: dict[int, Header] = {}
        self.completed = 0
        self.dropped = 0

    def add(self, d: Datagram) -> Datagram | None:
        """Feed one datagram (as `decode` returns it). A whole message comes back as is, a
        fragment comes back as the whole message once its last piece is here, else None."""
        h = d.header
        if not h.fragmented or not isinstance(d.body, (bytes, bytearray)):
            return d
        mid = h.msg_id if h.msg_id is not None else -1
        self._parts.setdefault(mid, {})[h.fragment_id or 0] = bytes(d.body)
        if h.last_fragment:
            self._last[mid] = h.fragment_id or 0
        if (h.fragment_id or 0) == 0:
            self._first_header[mid] = h
        out = None
        last = self._last.get(mid)
        if last is not None and len(self._parts[mid]) == last + 1 and mid in self._first_header:
            parts = self._parts[mid]
            first = self._first_header[mid]
            payload = b"".join(parts[i] for i in range(last + 1))
            self._forget(mid)
            out = decode_message(
                Header(
                    first.type, False, False, first.random_bit, first.msg_id, None, first.confirms
                ),
                payload,
            )
            self.completed += 1
        while len(self._parts) > self.keep:
            self._forget(next(iter(self._parts)))
            self.dropped += 1
        return out

    def _forget(self, mid: int) -> None:
        self._parts.pop(mid, None)
        self._last.pop(mid, None)
        self._first_header.pop(mid, None)


def encode(d: Datagram) -> bytes:
    w = Writer()
    w.raw(encode_header(d.header))
    if isinstance(d.body, (bytes, bytearray)):
        w.raw(d.body)
    else:
        d.body.write(w)  # type: ignore[attr-defined]
    return w.bytes()
