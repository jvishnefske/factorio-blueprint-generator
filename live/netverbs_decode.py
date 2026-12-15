"""Tolerant decoder for the client -> server InputActions in a capture (.fcap).

``live/netproto.py`` raises ``UnknownActionData`` for an action type without a
layout, and some of its layouts for the inventory verbs are wrong (see
``live/LAN_VERBS.md``). For analysing a capture of the real GUI client that is too
strict, so this module walks every client heartbeat on its own and, for a type it
has no layout for, keeps the raw data bytes instead.

How the length of a raw action is found. A heartbeat is ``flags u8, sequence u32,
closure(s), u64 next_server_tick, [sync actions], [requests]``. A closure is ``u64
tick, opt_u32 (n_actions << 1 | has_segments), actions``. An action is ``opt_u16
type, opt_u16 player delta, data`` (no data for type < 61). Nothing delimits the
data of an unknown type, so it is taken to run to the start of the trailer. When
the heartbeat has neither synchronizer actions nor resend requests the trailer is
exactly the u64 ``next_server_tick``; otherwise every split is tried and the one
whose trailer parses to the end of the datagram and whose next tick is plausible
wins. Actions after an unknown one in the same closure are not reachable (they
are reported as ``unparsed_tail``); register a layout in :data:`LAYOUTS` to get
past it.

A layout is a tuple of field specs: a primitive name of :class:`live.netproto.Reader`
(``"u8"``, ``"u16"``, ``"u32"``, ``"u64"``, ``"i32"``, ``"f64"``) or a callable
``Reader -> value`` (:func:`map_position`, :func:`item_stack_location`, ...).
The layouts registered here are the ones proven by ``tests/fixtures/netcap-verbs.fcap``.
"""

from __future__ import annotations

import math
import os
from collections.abc import Callable, Iterable, Iterator
from dataclasses import dataclass
from typing import Any

from live import netproto as P
from live.netproto_names import INPUT_ACTION_TYPES
from live.udpproxy import C2S, Datagram, read_capture

FieldSpec = str | Callable[[P.Reader], Any]


# -- composite field types ---------------------------------------------------------------


def map_position(r: P.Reader) -> tuple[float, float]:
    """MapPosition: two i32, tiles * 256 (returned in tiles)."""
    return (r.i32() / 256.0, r.i32() / 256.0)


@dataclass(frozen=True)
class ItemStackLocation:
    """ClientItemStackLocation: which stack a transfer action means.

    ``item`` is the ItemPrototype id of what the client sees in the slot (0 = empty
    slot) and ``quality`` the QualityPrototype id (1 = normal; absent for item 0).
    ``unknown`` is a u64 that was 0 in every capture. ``kind`` 0 names a slot:
    ``inventory`` (defines.inventory id) and ``slot`` (0-based); ``source`` says whose
    inventory it is (1 = the player's own, 4 = the entity whose GUI is open)."""

    item: int
    quality: int | None
    unknown: int
    kind: int
    inventory: int | None
    slot: int | None
    source: int


def item_stack_location(r: P.Reader) -> ItemStackLocation:
    item = r.u16()
    quality = r.u8() if item else None
    unknown = r.u64()
    kind = r.u8()
    inventory, slot = (r.u8(), r.u16()) if kind == 0 else (None, None)
    return ItemStackLocation(item, quality, unknown, kind, inventory, slot, r.u8())


@dataclass(frozen=True)
class StackTransfer:
    """ItemStackTransferSpecification: a stack location plus one trailing byte."""

    location: ItemStackLocation
    flag: int


def stack_transfer(r: P.Reader) -> StackTransfer:
    return StackTransfer(item_stack_location(r), r.u8())


@dataclass(frozen=True)
class BuildParameters:
    """Build data of a plain left click (ActionData::BuildParameters::save 0x20b92a0).

    ``direction`` is a 16-step Direction (north 0, east 4, south 8, west 12). ``flag``
    and ``extra`` are the two bytes the real client always sends as 0 and 0, and
    ``mask`` is the option bitmask (0x10 on every GUI click)."""

    x: float
    y: float
    direction: int
    flag: int
    extra: int
    mask: int


def build_parameters(r: P.Reader) -> BuildParameters:
    x, y = map_position(r)
    direction = r.u8()
    flag = r.u8()
    if flag == 1 and r.u8():  # optional MapPosition (never sent by the GUI): present, 2 x i32
        r.i32()
        r.i32()
    extra = r.u8()
    mask = r.u8()
    if mask & 0x80:
        raise P.ProtocolError("Build with BlueprintParameters: not decoded")
    return BuildParameters(x, y, direction, flag, extra, mask)


@dataclass(frozen=True)
class Pipette:
    """PipetteData::save (0x20b9900): ten bytes, not decoded further."""

    raw: bytes


def pipette(r: P.Reader) -> Pipette:
    return Pipette(r.take(10))


#: Data layouts of the verbs this decoder understands. Types missing here fall back to
#: ``live.netproto.ACTION_LAYOUTS`` (except the ones it gets wrong) and then to raw bytes.
LAYOUTS: dict[int, tuple[FieldSpec, ...]] = {
    P.ACTION["CloseGui"]: ("u8",),
    P.ACTION["DropItem"]: (map_position,),
    P.ACTION["Build"]: (build_parameters,),
    P.ACTION["StartWalking"]: ("f64", "f64"),
    P.ACTION["CursorTransfer"]: (item_stack_location,),
    P.ACTION["CursorSplit"]: (item_stack_location,),
    P.ACTION["StackTransfer"]: (stack_transfer,),
    P.ACTION["InventoryTransfer"]: (stack_transfer,),
    P.ACTION["StackSplit"]: (stack_transfer,),
    P.ACTION["InventorySplit"]: (stack_transfer,),
    P.ACTION["Craft"]: ("u16", "u32"),
    P.ACTION["SelectedEntityChanged"]: (map_position,),
    P.ACTION["Pipette"]: (pipette,),
    P.ACTION["SelectedEntityChangedVeryClose"]: ("u8",),
    P.ACTION["SelectedEntityChangedVeryClosePrecise"]: ("u16",),
    P.ACTION["SelectedEntityChangedRelative"]: ("u32",),
    P.ACTION["SelectedEntityChangedBasedOnUnitNumber"]: ("u64",),
    P.ACTION["FastEntityTransfer"]: ("u8",),
    P.ACTION["RotateEntity"]: ("u8",),
    P.ACTION["FastEntitySplit"]: ("u8",),
    P.ACTION["StartResearch"]: ("u16",),
}


def selected_position(kind: str, value: int, ref: tuple[float, float]) -> tuple[float, float]:
    """The map position a SelectedEntityChanged* action means, from the reference position
    ``ref`` (the server's last selected position for that player). [DECOMP]
    ``SelectedEntityChangedData::getMapPosition`` 0x2559830, checked against the
    capture (see live/LAN_VERBS.md).

    ``kind`` is ``"relative"`` (u32: high i16 = dx, low i16 = dy, in 1/256 tile),
    ``"very_close"`` (u8: high nibble = x, low nibble = y, tile centres of the 16 x 16
    tile window whose origin is ``floor(ref) - 8``) or ``"very_close_precise"`` (u16:
    high byte x, low byte y, in 1/16 tile from the same origin)."""
    if kind == "relative":
        dx = (value >> 16) & 0xFFFF
        dy = value & 0xFFFF
        dx -= 0x10000 if dx >= 0x8000 else 0
        dy -= 0x10000 if dy >= 0x8000 else 0
        return (ref[0] + dx / 256.0, ref[1] + dy / 256.0)
    ox, oy = math.floor(ref[0]) - 8, math.floor(ref[1]) - 8
    if kind == "very_close":
        return (ox + (value >> 4) + 0.5, oy + (value & 0xF) + 0.5)
    if kind == "very_close_precise":
        return (ox + (((value >> 8) & 0xFF) + 0.5) / 16.0, oy + ((value & 0xFF) + 0.5) / 16.0)
    raise ValueError(kind)


# -- walking a capture -----------------------------------------------------------------------


@dataclass(frozen=True)
class ClientAction:
    """One InputAction of a client heartbeat, with where it came from."""

    t: float  # capture time of the datagram (unix seconds)
    record: int  # index of the datagram in the capture
    seq: int  # heartbeat sequence number
    tick: int  # tick of the closure it travels in
    index: int  # position in that closure
    type: int
    player: int
    data: bytes  # raw data bytes, exactly as on the wire
    offset: int  # offset of the action's first byte (its type) in the datagram
    fields: tuple | None = None  # decoded by LAYOUTS, None when the type has no layout
    unparsed_tail: bool = False  # more actions follow that could not be reached

    @property
    def name(self) -> str:
        return INPUT_ACTION_TYPES[self.type]

    @property
    def data_offset(self) -> int:
        """Offset of the first data byte in the datagram."""
        return self.offset + len(P.Writer().opt_u16(self.type).opt_u16(0).bytes())


def layout_for(action_type: int) -> tuple[FieldSpec, ...] | None:
    """Our layout, else netproto's, else None (raw)."""
    if action_type in LAYOUTS:
        return LAYOUTS[action_type]
    return P.ACTION_LAYOUTS.get(action_type)


def _read_spec(r: P.Reader, spec: FieldSpec):
    if callable(spec):
        return spec(r)
    return P._read_field(r, spec)


def _trailer_ok(raw: bytes, pos: int, flags: int, tick: int) -> bool:
    """Does ``raw[pos:]`` parse as ``u64 next_server_tick, [sync actions], [requests]``?"""
    try:
        r = P.Reader(raw, pos)
        nxt = r.u64()
        if abs(nxt - tick) > 100_000:
            return False
        if flags & P.F_SYNC_ACTIONS:
            P._read_sync_actions(r, False)
        if flags & P.F_REQUESTS:
            for _ in range(r.opt_u32()):
                r.u32()
        return r.remaining == 0
    except (P.ProtocolError, ValueError, IndexError):
        return False


def _raw_end(raw: bytes, start: int, flags: int, tick: int) -> int:
    """End offset of an unknown action's data that begins at `start`."""
    if not flags & (P.F_SYNC_ACTIONS | P.F_REQUESTS):
        return len(raw) - 8
    for end in range(start, len(raw) - 7):
        if _trailer_ok(raw, end, flags, tick):
            return end
    raise P.ProtocolError("cannot find the heartbeat trailer after an unknown action")


def _read_closure(
    raw: bytes, r: P.Reader, flags: int, rec: int, t: float, seq: int
) -> tuple[int, list[ClientAction]]:
    tick = r.u64()
    if flags & P.F_ALL_EMPTY:
        return tick, []
    n = r.opt_u32()
    out: list[ClientAction] = []
    prev = 0xFFFF
    for i in range(n >> 1):
        off = r.pos
        atype = r.opt_u16()
        player = (prev + r.opt_u16()) & 0xFFFF
        prev = player
        if atype >= len(INPUT_ACTION_TYPES):
            raise P.ProtocolError(f"bad InputActionType {atype}")
        start = r.pos
        if not P.has_data(atype):
            out.append(ClientAction(t, rec, seq, tick, i, atype, player, b"", off, ()))
            continue
        layout = layout_for(atype)
        if layout is not None:
            fields = tuple(_read_spec(r, s) for s in layout)
            out.append(
                ClientAction(t, rec, seq, tick, i, atype, player, raw[start : r.pos], off, fields)
            )
            continue
        end = _raw_end(raw, start, flags, tick)
        more = i + 1 < n >> 1
        out.append(
            ClientAction(t, rec, seq, tick, i, atype, player, raw[start:end], off, None, more)
        )
        r.pos = end
        return tick, out
    if n & 1:  # segments (join-time UpdateBlueprintShelf): nothing a verb needs
        for _ in range(r.opt_u32()):
            P.Segment.read(r)
    return tick, out


def decode_heartbeat(
    raw: bytes, record: int = 0, t: float = 0.0
) -> tuple[int, int, list[ClientAction]]:
    """``(sequence, next_server_tick, actions)`` of one C>S heartbeat datagram."""
    _h, pos = P.parse_header(raw)
    r = P.Reader(raw, pos)
    flags = r.u8()
    seq = r.u32()
    actions: list[ClientAction] = []
    if flags & P.F_TICK_CLOSURES:
        count = 1 if flags & P.F_SINGLE_CLOSURE else r.opt_u32()
        for _ in range(count):
            _tick, acts = _read_closure(raw, r, flags, record, t, seq)
            actions += acts
            if any(a.fields is None and a.type >= P.FIRST_ACTION_WITH_DATA for a in acts):
                break  # an unknown action swallowed the rest of the datagram
    nxt = int.from_bytes(raw[r.pos : r.pos + 8], "little") if r.pos + 8 <= len(raw) else 0
    return seq, nxt, actions


def client_actions(source: str | os.PathLike | Iterable[Datagram]) -> list[ClientAction]:
    """Every InputAction the client sent, in capture order.

    `source` is a path to an .fcap or an iterable of :class:`Datagram`."""
    dgrams = read_capture(source) if isinstance(source, (str, os.PathLike)) else iter(source)
    return list(_iter_actions(dgrams))


def _iter_actions(dgrams: Iterator[Datagram]) -> Iterator[ClientAction]:
    for rec, d in enumerate(dgrams):
        if d.direction != C2S or d.data[0] & 0x1F != P.C2S_HEARTBEAT:
            continue
        _seq, _nxt, acts = decode_heartbeat(d.data, rec, d.t)
        yield from acts
