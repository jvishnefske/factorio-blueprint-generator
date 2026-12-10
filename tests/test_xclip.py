"""Tests for live/xclip.py — the X CLIPBOARD owner used for blueprint import.

Everything here runs without an X display and without python-xlib: the
selection *policy* (`Atoms`/`convert`) is pure, and `_handle_request` is
exercised against fake requestor/event objects, which is also how the
error paths (a requestor that vanished, a refused target) get covered.
"""

from __future__ import annotations

import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from live.xclip import MAX_DIRECT_BYTES, Atoms, ClipboardOwner, convert  # noqa: E402

ATOMS = Atoms(
    atom=4,
    integer=19,
    string=31,
    targets=300,
    timestamp=301,
    utf8=302,
    text=303,
    plain=304,
    plain_utf8=305,
)
DATA = b"0eNqVkMsKwjAQRf9l1i00fYn5FRGJ7aiBZlLSVCml/27SFhVduZz"


def test_offered_targets_are_unique_and_complete():
    offered = ATOMS.offered()
    assert offered == [300, 301, 302, 303, 31, 304, 305]
    assert len(offered) == len(set(offered))


def test_offered_skips_unavailable_atoms():
    atoms = Atoms(4, 19, 31, 300, 301, 302, 0, 0, 0)
    assert atoms.offered() == [300, 301, 302, 31]


def test_targets_conversion_lists_atoms():
    conv = convert(ATOMS, ATOMS.targets, DATA)
    assert conv is not None
    assert (conv.type, conv.format) == (ATOMS.atom, 32)
    assert conv.value == ATOMS.offered()


def test_timestamp_conversion_reports_ownership_time():
    conv = convert(ATOMS, ATOMS.timestamp, DATA, own_time=123456)
    assert conv is not None
    assert (conv.type, conv.format, conv.value) == (ATOMS.integer, 32, [123456])


@pytest.mark.parametrize(
    ("target", "expected_type"),
    [
        (ATOMS.utf8, ATOMS.utf8),
        (ATOMS.text, ATOMS.utf8),  # TEXT is answered with the type we used
        (ATOMS.string, ATOMS.string),
        (ATOMS.plain, ATOMS.plain),
        (ATOMS.plain_utf8, ATOMS.plain_utf8),
    ],
)
def test_text_conversions_carry_the_data(target, expected_type):
    conv = convert(ATOMS, target, DATA)
    assert conv is not None
    assert (conv.type, conv.format, conv.value) == (expected_type, 8, DATA)


def test_unknown_target_is_refused():
    assert convert(ATOMS, 999, DATA) is None


def test_oversized_text_is_refused_rather_than_truncated():
    assert convert(ATOMS, ATOMS.utf8, b"x" * (MAX_DIRECT_BYTES + 1)) is None
    assert convert(ATOMS, ATOMS.utf8, b"x" * MAX_DIRECT_BYTES) is not None


# -- request serving ---------------------------------------------------------


class FakeRequestor:
    def __init__(self, fail: bool = False):
        self.fail = fail
        self.properties: list[tuple] = []
        self.events: list[object] = []

    def change_property(self, prop, kind, fmt, value):
        if self.fail:
            raise RuntimeError("BadWindow: requestor is gone")
        self.properties.append((prop, kind, fmt, value))

    def send_event(self, ev):
        if self.fail:
            raise RuntimeError("BadWindow: requestor is gone")
        self.events.append(ev)


class FakeEvent:
    def __init__(self, target, prop=42, requestor=None, selection=200, time=7):
        self.target = target
        self.property = prop
        self.requestor = requestor or FakeRequestor()
        self.selection = selection
        self.time = time


def _owner(data: bytes = DATA) -> ClipboardOwner:
    """A ClipboardOwner with the X parts stubbed (no display, no Xlib)."""
    owner = ClipboardOwner.__new__(ClipboardOwner)
    owner.atoms = ATOMS
    owner.data = data
    owner.own_time = 999
    owner.served = owner.refused = owner.errors = 0
    owner.lost = []
    owner._none = 0
    owner._notify = lambda **kw: kw
    return owner


def test_handle_request_writes_text_and_confirms():
    owner = _owner()
    ev = FakeEvent(ATOMS.utf8)
    assert owner._handle_request(ev) is True
    assert ev.requestor.properties == [(42, ATOMS.utf8, 8, DATA)]
    assert ev.requestor.events[0]["property"] == 42
    assert ev.requestor.events[0]["target"] == ATOMS.utf8
    assert owner.stats() == {
        "served": 1,
        "refused": 0,
        "errors": 0,
        "lost": 0,
        "bytes": len(DATA),
    }


def test_handle_request_refuses_unknown_target_with_property_none():
    owner = _owner()
    ev = FakeEvent(12345)
    assert owner._handle_request(ev) is False
    assert ev.requestor.properties == []  # nothing written
    assert ev.requestor.events[0]["property"] == 0  # refusal
    assert owner.refused == 1 and owner.served == 0


def test_handle_request_uses_target_as_property_for_obsolete_clients():
    owner = _owner()
    ev = FakeEvent(ATOMS.string, prop=0)
    assert owner._handle_request(ev) is True
    assert ev.requestor.properties[0][0] == ATOMS.string


def test_handle_request_survives_a_dead_requestor():
    owner = _owner()
    ev = FakeEvent(ATOMS.utf8, requestor=FakeRequestor(fail=True))
    assert owner._handle_request(ev) is False
    assert owner.errors == 1
