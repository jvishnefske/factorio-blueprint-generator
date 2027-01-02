"""live.servermem: error paths the existing scan tests miss.

First drafts by a local model (mimo-v2.6 via llama.cpp, card t_61cf6fe0), kept only where
they passed, then reviewed: the /proc lookups go to tmp_path instead of a patched
``Path.read_text``, and the rejected name is really in the memory the reader follows.
"""

from __future__ import annotations

import ctypes
import os
import struct
from pathlib import Path

import pytest

from live import servermem as S


def _buffer(size):
    """A zeroed buffer in this process and a 16-aligned address inside it."""
    buf = ctypes.create_string_buffer(size)
    addr = ctypes.addressof(buf)
    return buf, addr + (-addr) % 16


def test_vtable_ptr_without_the_binary_in_maps(tmp_path, monkeypatch):
    proc = tmp_path / "proc" / "4242"
    proc.mkdir(parents=True)
    (proc / "exe").write_bytes(b"")
    (proc / "maps").write_text(
        "55d0c0000000-55d0c0100000 r--p 00000000 fd:00 1 /usr/lib/libc.so.6\n"
        "55d0c8000000-55d0c9000000 rw-p 00000000 00:00 0 [heap]\n"
    )
    monkeypatch.setattr(S, "Path", lambda p: tmp_path / Path(p).relative_to("/"))
    monkeypatch.setattr(S, "min_load_vaddr", lambda exe: 0)
    with pytest.raises(RuntimeError, match="cannot find the game binary in /proc/4242/maps"):
        S.vtable_ptr(4242, S.CHARACTER_VTABLE)


def test_proto_name_is_none_when_no_field_is_readable():
    obj, addr = _buffer(0x200)  # obj owns the memory at addr until the test returns
    # Every candidate field is (pointer, length) with the pointer outside user space.
    for off in range(0x8, 0x80, 16):
        ctypes.memmove(addr + off, struct.pack("<qq", 1 << 47, 64), 16)
    with S.ServerMemory(os.getpid(), vptr=1) as mem:
        assert S._proto_name(mem, addr) is None


def test_proto_name_rejects_an_upper_case_name():
    name_buf, name_addr = _buffer(0x100)  # each buffer lives until the test returns
    ctypes.memmove(name_addr, b"IRON", 4)
    obj, addr = _buffer(0x200)
    ctypes.memmove(addr + 0x8, struct.pack("<qq", name_addr, 4), 16)
    with S.ServerMemory(os.getpid(), vptr=1) as mem:
        assert S._proto_name(mem, addr) is None
        ctypes.memmove(name_addr, b"iron", 4)
        assert S._proto_name(mem, addr) == "iron"
