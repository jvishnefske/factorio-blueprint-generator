"""live/servermem.py: the vtable scan, run against this test process itself."""

from __future__ import annotations

import ctypes
import os
import random
import struct

import pytest

from live import servermem as S

MAPS = """\
55d0c0000000-55d0c0100000 r--p 00000000 fd:00 1 /nix/store/x/bin/.factorio-wrapped
55d0c4000000-55d0c4100000 rw-p 00000000 fd:00 1 /nix/store/x/bin/.factorio-wrapped
55d0c8000000-55d0c9000000 rw-p 00000000 00:00 0 [heap]
7f0000000000-7f0000100000 rw-p 00000000 00:00 0
7f0000200000-7f0000300000 rw-p 00000000 00:00 0 [anon:glibc]
7f0000400000-7f0000500000 r-xp 00000000 00:00 0
7ffd00000000-7ffd00021000 rw-p 00000000 00:00 0 [stack]
"""


def test_writable_private_regions():
    regs = S.writable_private_regions(MAPS)
    assert [(hex(r.start), hex(r.end)) for r in regs] == [
        ("0x55d0c8000000", "0x55d0c9000000"),
        ("0x7f0000000000", "0x7f0000100000"),
        ("0x7f0000200000", "0x7f0000300000"),
    ]


def test_find_qword_aligned_only():
    v = 0x1122334455667788
    blob = b"\0" * 8 + struct.pack("<Q", v) + b"\0" * 3 + struct.pack("<Q", v)
    assert S.find_qword(blob, v, 0x1000) == [0x1008]


def test_plausible_position():
    assert S.plausible_position(256, -256)
    assert not S.plausible_position(1 << 30, 0)


def test_scan_finds_fake_character_in_own_process():
    vptr = 0x00005A5A00000000 | random.getrandbits(28) << 4
    buf = ctypes.create_string_buffer(0x100)
    addr = ctypes.addressof(buf)
    addr += (-addr) % 16
    body = struct.pack("<Q", vptr) + b"\0" * (S.ENT_PROTO_OFF - 8)
    body += struct.pack("<Q", 0x7F0000001000) + struct.pack("<ii", 3 * 256, -5 * 128)
    ctypes.memmove(addr, body, len(body))
    with S.ServerMemory(os.getpid(), vptr=vptr) as mem:
        found = [c for c in mem.characters() if c[0] == addr]
        assert found == [(addr, 3.0, -2.5)]
        assert mem.position(addr) == (3.0, -2.5)
        ctypes.memmove(addr, b"\0" * 8, 8)
        assert mem.position(addr) is None


def test_character_vptr_needs_the_game_binary():
    with pytest.raises(RuntimeError):
        S.character_vptr(os.getpid())  # this python has no _ZTV9Character


def test_decode_item_stacks():
    raw = (
        struct.pack("<IHxx16x", 5, 7)
        + struct.pack("<IHxx16x", 0, 9)
        + struct.pack("<IHxx16x", 3, 7)
    )
    assert S.decode_item_stacks(raw) == {7: 8}


def test_plausible_name():
    assert S.plausible_name(b"iron-plate")
    assert S.plausible_name(b"tree-04")
    assert not S.plausible_name(b"123")
    assert not S.plausible_name(b"Iron")
    assert not S.plausible_name(b"")


def _fake_object(buf_size=0x500):
    buf = ctypes.create_string_buffer(buf_size)
    addr = ctypes.addressof(buf)
    pad = (-addr) % 16
    return buf, addr + pad


def test_proto_name_inline_and_heap():
    keep = []
    buf, addr = _fake_object(0x200)
    keep.append(buf)
    # SSO string at +0x20: ptr -> addr+0x30, len 4, inline bytes
    ctypes.memmove(addr + 0x20, struct.pack("<qq", addr + 0x30, 4) + b"wood", 20)
    name_buf = ctypes.create_string_buffer(b"iron-gear-wheel")
    keep.append(name_buf)
    buf2, addr2 = _fake_object(0x200)
    keep.append(buf2)
    ctypes.memmove(addr2 + 0x8, struct.pack("<qq", ctypes.addressof(name_buf), 15), 16)
    with S.ServerMemory(os.getpid(), vptr=1) as mem:
        assert S._proto_name(mem, addr) == "wood"
        assert S._proto_name(mem, addr2) == "iron-gear-wheel"
        assert S._proto_name(mem, 8) is None


def test_character_inventory_reads_slots():
    keep = []
    slots = ctypes.create_string_buffer(8 + 3 * S.ITEM_STACK_BYTES + 16)
    keep.append(slots)
    base = ctypes.addressof(slots)
    base += (-base) % 8
    arr = base + 8
    ctypes.memmove(base, struct.pack("<Q", 3), 8)
    ctypes.memmove(arr, struct.pack("<IH", 2, 11), 6)
    ctypes.memmove(arr + 2 * S.ITEM_STACK_BYTES, struct.pack("<IH", 4, 11), 6)
    buf, char = _fake_object(S.CHARACTER_MAIN_INV_OFF + 0x40)
    keep.append(buf)
    ctypes.memmove(char + S.CHARACTER_MAIN_INV_OFF + S.INV_SLOTS_OFF, struct.pack("<Q", arr), 8)
    with S.ServerMemory(os.getpid(), vptr=1) as mem:
        assert S.character_inventory(mem, char) == {11: 6}
        ctypes.memmove(base, struct.pack("<Q", 10**6), 8)
        with pytest.raises(RuntimeError):
            S.character_inventory(mem, char)


def test_vtable_ptr_errors():
    with pytest.raises(RuntimeError):
        S.vtable_ptr(os.getpid(), "_ZTV9Character")
    with S.ServerMemory(os.getpid(), vptr=1) as mem, pytest.raises(RuntimeError):
        S.prototype_ids(mem, S.SYM_ITEM_INDEX)
