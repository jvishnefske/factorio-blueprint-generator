"""Unit tests for live/state.py pure parts: stack decoding, inventory
aggregation, getDirection pattern matching, vtable lookup, offsets cache.

The live reader itself runs in the optional ``-m game`` test
(tests/test_state_game.py) against a real game.
"""

import json
import struct
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from live.state import (  # noqa: E402
    SLOT_BYTES,
    EntityView,
    Snapshot,
    VTableIndex,
    aggregate_inventory,
    chunk_range,
    decode_slots,
    decode_stacks,
    fixed_to_tiles,
    load_offsets,
    parse_direction_getter,
    scan_inventory_offsets,
    vtable_class,
)


def slot(count: int, item_id: int, quality: int = 1) -> bytes:
    """One 24-byte ItemStack: u32 count, u16 item id, u8 quality, padding."""
    raw = struct.pack("<IHB", count, item_id, quality)
    return raw + b"\0" * (SLOT_BYTES - len(raw))


# -- decode_stacks / aggregate_inventory --------------------------------------


def test_decode_stacks_skips_empty_slots():
    raw = slot(50, 7) + slot(0, 0) + slot(3, 7) + slot(12, 9, quality=2)
    assert decode_stacks(raw) == [(7, 50, 1), (7, 3, 1), (9, 12, 2)]


def test_decode_stacks_empty_inventory():
    assert decode_stacks(slot(0, 0) * 80) == []
    assert decode_stacks(b"") == []


def test_decode_stacks_ignores_trailing_partial_slot():
    raw = slot(5, 3) + b"\xff" * 10
    assert decode_stacks(raw) == [(3, 5, 1)]


def test_aggregate_inventory_merges_stacks_of_same_item():
    names = {7: "iron-ore", 9: "wood"}
    inv = aggregate_inventory([(7, 50, 1), (7, 3, 1), (9, 12, 1)], names.get)
    assert inv == {"iron-ore": 53, "wood": 12}


def test_aggregate_inventory_never_drops_unknown_ids():
    inv = aggregate_inventory([(999, 4, 1)], lambda _i: None)
    assert inv == {"item#999": 4}


# -- getDirection prologue patterns (live/STATE.md R2) -------------------------


def test_direction_movzx_disp8():
    # movzx eax, byte [rdi+0x18]; ret
    assert parse_direction_getter(bytes.fromhex("0fb64718c3") + b"\0" * 11) == 0x18


def test_direction_movzx_disp32():
    # movzx eax, byte [rdi+0x118]; ret  (MiningDrill on this build)
    assert parse_direction_getter(bytes.fromhex("0fb68718010000c3") + b"\0" * 8) == 0x118


def test_direction_movzx_no_disp():
    assert parse_direction_getter(bytes.fromhex("0fb607c3") + b"\0" * 12) == 0


def test_direction_xor_eax_means_no_direction():
    assert parse_direction_getter(bytes.fromhex("31c0c3") + b"\0" * 13) is None


def test_direction_endbr64_prefix_is_skipped():
    code = bytes.fromhex("f30f1efa0fb64720c3") + b"\0" * 7
    assert parse_direction_getter(code) == 0x20


def test_direction_frame_pointer_prologue_is_skipped():
    # push rbp; mov rbp, rsp; movzx eax, byte [rdi+0x118]; pop rbp; ret
    # (the live MiningDrill getter on this build — see live/STATE.md)
    code = bytes.fromhex("554889e50fb687180100005dc3cccccc")
    assert parse_direction_getter(code) == 0x118


def test_direction_endbr64_then_frame_pointer():
    code = bytes.fromhex("f30f1efa554889e50fb647105dc3") + b"\0" * 2
    assert parse_direction_getter(code) == 0x10


def test_direction_unknown_prologue_raises():
    with pytest.raises(ValueError):
        parse_direction_getter(bytes.fromhex("4889f8c3") + b"\0" * 12)  # mov rax, rdi


def test_direction_negative_disp_raises():
    with pytest.raises(ValueError):
        parse_direction_getter(bytes.fromhex("0fb647f0c3") + b"\0" * 11)  # [rdi-0x10]


# -- vtable symbol -> class name ----------------------------------------------


def test_vtable_class_plain_names():
    assert vtable_class("_ZTV15ContainerEntity") == "ContainerEntity"
    assert vtable_class("_ZTV7Furnace") == "Furnace"
    assert vtable_class("_ZTV4Tree") == "Tree"


def test_vtable_class_rejects_non_vtable_and_truncated():
    assert vtable_class("_ZN7Surface7getTileE") is None
    assert vtable_class("_ZTV99Short") is None  # length prefix beyond the name


def test_vtable_class_keeps_mangled_tail_for_nested_names():
    assert vtable_class("_ZTVN4Util5TimerE") == "N4Util5TimerE"


def test_vtable_index_containment_lookup():
    idx = VTableIndex([(0x1000, 0x100, "Furnace"), (0x2000, 0x80, "Tree")])
    assert idx.lookup(0x1000 + 16) == "Furnace"  # primary vptr
    assert idx.lookup(0x1000 + 0xF8) == "Furnace"  # secondary vtable inside range
    assert idx.lookup(0x1100) is None  # one past the end
    assert idx.lookup(0x2010) == "Tree"
    assert idx.lookup(0x500) is None


def test_vtable_index_json_round_trip():
    idx = VTableIndex([(0x1000, 0x100, "Furnace")])
    again = VTableIndex.from_json(json.loads(json.dumps(idx.to_json())))
    assert again.lookup(0x1010) == "Furnace"


# -- geometry -------------------------------------------------------------------


def test_fixed_to_tiles():
    assert fixed_to_tiles(256) == 1.0
    assert fixed_to_tiles(-128) == -0.5
    assert fixed_to_tiles(38) == pytest.approx(0.1484375)


def test_chunk_range_covers_the_box():
    xs, ys = chunk_range(0.0, 0.0, 32.0)
    assert list(xs) == [-1, 0, 1]  # floor(-32)>>5 == -1 exactly .. floor(32)>>5
    assert list(ys) == [-1, 0, 1]
    xs, ys = chunk_range(0.0, 0.0, 32.5)
    assert list(xs) == [-2, -1, 0, 1]  # floor(-32.5) == -33 -> chunk -2
    xs, ys = chunk_range(10.0, -40.0, 5.0)
    assert list(xs) == [0]
    assert list(ys) == [-2]


# -- offsets cache ---------------------------------------------------------------


def test_load_offsets_round_trip(tmp_path):
    cache = tmp_path / "state-offsets.json"
    data = {"exe": "/nix/store/x/factorio", "min_vaddr": 0, "syms": {}, "vtables": []}
    cache.write_text(json.dumps(data))
    assert load_offsets("/nix/store/x/factorio", cache) == data
    assert load_offsets("/nix/store/OTHER/factorio", cache) is None  # wrong build
    assert load_offsets("/nix/store/x/factorio", tmp_path / "missing.json") is None
    assert load_offsets("/nix/store/x/factorio", None) is None


# -- snapshot serialization -------------------------------------------------------


def test_snapshot_as_dict():
    snap = Snapshot(
        tick=1234,
        x=1.5,
        y=-2.0,
        inventory={"wood": 4},
        entities=[EntityView(ptr=1, cls="Tree", name="tree-04", x=3.0, y=4.0)],
    )
    d = snap.as_dict()
    assert d["tick"] == 1234 and d["inventory"] == {"wood": 4}
    assert d["entities"][0] == {
        "cls": "Tree",
        "name": "tree-04",
        "x": 3.0,
        "y": 4.0,
        "direction": None,
        "recipe": None,
        "contents": None,
        "fuel": None,
    }


def test_decode_slots_keeps_the_grid_index():
    raw = bytearray(5 * SLOT_BYTES)
    struct.pack_into("<IHB", raw, 0, 7, 11, 1)  # slot 0: 7x item 11
    struct.pack_into("<IHB", raw, 3 * SLOT_BYTES, 50, 22, 1)  # slot 3: 50x item 22
    slots = decode_slots(bytes(raw))
    assert slots == [(0, 11, 7, 1), (3, 22, 50, 1)]


def test_decode_slots_ignores_a_trailing_partial_stack():
    raw = bytearray(SLOT_BYTES + 7)
    struct.pack_into("<IHB", raw, 0, 1, 5, 1)
    assert decode_slots(bytes(raw)) == [(0, 5, 1, 1)]


def test_scan_inventory_offsets_finds_embedded_inventories():
    base = 0x5000_0000
    vtables = {0x1000: "Furnace", 0x2000: "Inventory", 0x3000: "InventoryWithFilters"}

    def class_of(rel):
        return vtables.get(rel)

    blob = bytearray(0x40)
    struct.pack_into("<Q", blob, 0x00, base + 0x1000)  # the entity's own vptr
    struct.pack_into("<Q", blob, 0x10, base + 0x2000)  # an Inventory at +0x10
    struct.pack_into("<Q", blob, 0x20, 0x41)  # not a pointer
    struct.pack_into("<Q", blob, 0x28, base + 0x3000)  # another at +0x28
    struct.pack_into("<Q", blob, 0x30, 1 << 50)  # non-canonical, rejected
    assert scan_inventory_offsets(bytes(blob), class_of, base) == [0x10, 0x28]
    assert scan_inventory_offsets(b"", class_of, base) == []


# -- burner fuel: the inventory behind a pointer --------------------------------


def test_scan_pointer_offsets_finds_pointers_to_wanted_classes():
    from live.state import scan_pointer_offsets

    blob = bytearray(0x40)
    struct.pack_into("<Q", blob, 0x08, 0x7000_0000_1000)  # -> Burner
    struct.pack_into("<Q", blob, 0x18, 0x7000_0000_2000)  # -> something else
    struct.pack_into("<Q", blob, 0x28, 5)  # not a pointer at all
    struct.pack_into("<Q", blob, 0x38, 0x7000_0000_3000)  # -> Burner
    classes = {0x7000_0000_1000: "Burner", 0x7000_0000_2000: "Targeter", 0x7000_0000_3000: "Burner"}
    asked = []

    def pointee_class(ptr):
        asked.append(ptr)
        return classes.get(ptr)

    assert scan_pointer_offsets(bytes(blob), pointee_class, frozenset({"Burner"})) == [0x08, 0x38]
    assert 5 not in asked  # implausible pointers are never dereferenced
    assert scan_pointer_offsets(b"", pointee_class, frozenset({"Burner"})) == []


class SparseMemory:
    """Byte-addressable fake process memory built from (addr, bytes) writes."""

    def __init__(self):
        self.mem: dict[int, int] = {}

    def write(self, addr: int, data: bytes) -> None:
        for i, b in enumerate(data):
            self.mem[addr + i] = b

    def u64(self, addr: int, value: int) -> None:
        self.write(addr, struct.pack("<Q", value))

    def read(self, addr: int, size: int) -> bytes:
        if addr not in self.mem:
            raise OSError(f"unmapped {addr:#x}")
        return bytes(self.mem.get(addr + i, 0) for i in range(size))


def burner_drill_state():
    """The layout measured live: MiningDrill+0x198 an embedded Inventory (the
    mined ore), MiningDrill+0x298 -> Burner, Burner+0x20 the fuel inventory."""
    import live.state as st

    base = 0x5E00_0000_0000
    vt = {"MiningDrill": 0x100, "Inventory": 0x400, "InventoryWithFilters": 0x500, "Burner": 0x600}
    vtables = st.VTableIndex([(addr, 0x80, name) for name, addr in vt.items()])
    mem = SparseMemory()
    ent, burner, proto = 0x7B00_0000_1000, 0x5E6C_0000_2000, 0x5E6C_0000_9000
    ore_arr, fuel_arr = 0x7B00_0000_5008, 0x7B00_0000_6008
    mem.write(ent, bytes(st.ENT_SCAN_BYTES))
    mem.u64(ent, base + vt["MiningDrill"] + 0x10)
    mem.u64(ent + st.ENT_PROTO_OFF, proto)
    mem.u64(ent + 0x198, base + vt["Inventory"] + 0x10)
    mem.u64(ent + 0x198 + st.INV_SLOTS_OFF, ore_arr)
    mem.u64(ent + 0x298, burner)
    mem.write(burner, bytes(st.BURNER_SCAN_BYTES))
    mem.u64(burner, base + vt["Burner"] + 0x10)
    mem.u64(burner + 0x20, base + vt["InventoryWithFilters"] + 0x10)
    mem.u64(burner + 0x20 + st.INV_SLOTS_OFF, fuel_arr)
    mem.u64(proto, 0)  # the prototype is not an object the scan cares about
    for arr, item_id, count in ((ore_arr, 7, 1), (fuel_arr, 9, 5)):
        mem.u64(arr - 8, 1)
        mem.write(arr, struct.pack("<IHB", count, item_id, 0).ljust(st.SLOT_BYTES, b"\0"))

    state = object.__new__(st.State)
    state.base = base
    state.vtables = vtables
    state._read = mem.read
    state._inv_offsets = {}
    state._burner_ptr_offsets = {}
    state._burner_inv_offsets = None
    state._fuels = frozenset({"coal", "wood"})
    state.item_name = {7: "iron-ore", 9: "coal"}.get
    return state, mem, ent, base + vt["MiningDrill"] + 0x10, burner


def test_entity_contents_reads_the_fuel_from_the_burner_object():
    """Live: five coal sat in a burner drill and the read-back said coal=0,
    because the fuel inventory is in the Burner the drill points at."""
    state, _mem, ent, vptr, _burner = burner_drill_state()
    contents, fuel = state.entity_contents(ent, vptr)
    assert contents == {"iron-ore": 1, "coal": 5}
    assert fuel == {"coal": 5}


def test_burner_offsets_are_cached_per_prototype():
    state, mem, ent, vptr, burner = burner_drill_state()
    assert state.burner_pointer_offsets(ent, vptr) == [0x298]
    assert state._burner_inv_offsets is None  # not scanned until a burner is read
    state.burner_inventories(ent, vptr)
    assert state._burner_inv_offsets == [0x20]
    assert len(state._burner_ptr_offsets) == 1
    # same class, another prototype (an electric machine): its own cache entry
    other = 0x7B00_0000_8000
    mem.write(other, bytes(0x400))
    mem.u64(other, vptr)
    mem.u64(other + 0x48, 0x5E6C_0000_A000)
    assert state.burner_pointer_offsets(other, vptr) == []
    assert state.entity_contents(other, vptr) == ({}, {})
    assert len(state._burner_ptr_offsets) == 2


def test_entity_contents_survives_a_burner_that_went_away():
    state, mem, ent, vptr, burner = burner_drill_state()
    state.burner_pointer_offsets(ent, vptr)
    mem.u64(ent + 0x298, 0)  # the pointer was cleared between two reads
    contents, fuel = state.entity_contents(ent, vptr)
    assert contents == {"iron-ore": 1} and fuel == {}
    assert state.burner_pointer_offsets(0xDEAD_0000, vptr) == []  # unreadable entity


# -- the cursor stack and the open GUI (measured live 2026-12-12) ---------------


def player_state(cursor: bytes = b"", gui_type: int = 0, gui_class: str | None = None):
    """A State over fake memory laid out as measured (live/runs/m2/gui-memory.json)."""
    import live.state as st

    base = 0x5E00_0000_0000
    vt = {"ControllerGui": 0x100, "MiningDrillGui": 0x200}
    mem = SparseMemory()
    controller, char = 0x7400_0000_1000, 0x7400_0000_8000
    targeter, cell, gui = 0x5E6C_0000_2000, 0x7400_0000_F000, 0x5E6C_0000_7000
    mem.write(controller, bytes(0x200))
    mem.write(char, bytes(0x600))
    mem.write(targeter, bytes(0x100))
    mem.u64(controller + st.CONTROLLER_CHARACTER_OFF, char)
    mem.u64(controller + st.CONTROLLER_GUI_TYPE_PTR_OFF, cell)
    mem.u64(controller + st.CONTROLLER_TARGETER_OFF, targeter)
    mem.write(cell, bytes([gui_type]) + bytes(7))
    mem.write(char + st.CHARACTER_CURSOR_STACK_OFF, cursor.ljust(st.SLOT_BYTES, b"\0"))
    if gui_class is not None:
        mem.u64(targeter + st.TARGETER_OPENED_GUI_OFF, gui)
        mem.u64(gui, base + vt[gui_class] + 0x10)
    state = object.__new__(st.State)
    state.base = base
    state.controller = controller
    state.vtables = st.VTableIndex([(addr, 0x80, name) for name, addr in vt.items()])
    state._read = mem.read
    state.item_name = {0x62: "stone-furnace", 0x86: "coal"}.get
    return state, mem, controller


def test_cursor_stack_is_decoded_from_the_bytes_measured_live():
    """`02000000 62000132` at Character+0x4D8: two stone furnaces in hand."""
    state, _, _ = player_state(cursor=bytes.fromhex("02000000 62000132"))
    assert state.cursor_stack() == ("stone-furnace", 2)
    state, _, _ = player_state(cursor=bytes.fromhex("14000000 86000132"))
    assert state.cursor_stack() == ("coal", 20)


def test_an_empty_hand_reads_as_none_and_an_unknown_item_is_never_dropped():
    state, _, _ = player_state(cursor=bytes(8))
    assert state.cursor_stack() is None
    state, _, _ = player_state(cursor=slot(3, 0x777))
    assert state.cursor_stack() == ("item#1911", 3)


def test_cursor_stack_needs_a_character():
    import live.state as st

    state, mem, controller = player_state()
    mem.u64(controller + st.CONTROLLER_CHARACTER_OFF, 0)
    with pytest.raises(RuntimeError, match="no character"):
        state.cursor_stack()


@pytest.mark.parametrize(
    ("gui_type", "gui_class"),
    [(0, None), (3, "ControllerGui"), (1, "MiningDrillGui")],
)
def test_gui_type_and_class_are_the_games_own_record(gui_type, gui_class):
    state, _, _ = player_state(gui_type=gui_type, gui_class=gui_class)
    assert state.gui_type() == gui_type
    assert state.gui_class() == gui_class


def test_a_gui_type_cell_that_is_not_a_gui_type_is_an_error_not_no_gui():
    """A layout that moved must fail loudly: 0 would read as "nothing open"."""
    import live.state as st

    state, mem, controller = player_state(gui_type=200)
    with pytest.raises(RuntimeError, match="implausible gui_type"):
        state.gui_type()
    mem.u64(controller + st.CONTROLLER_GUI_TYPE_PTR_OFF, 0x10)
    with pytest.raises(RuntimeError, match="not a pointer"):
        state.gui_type()


def test_gui_class_is_none_when_the_chain_does_not_resolve():
    import live.state as st

    state, mem, controller = player_state(gui_type=3, gui_class="ControllerGui")
    mem.u64(controller + st.CONTROLLER_TARGETER_OFF, 0)
    assert state.gui_class() is None
    state, mem, controller = player_state(gui_type=3, gui_class="ControllerGui")
    targeter = struct.unpack("<Q", mem.read(controller + st.CONTROLLER_TARGETER_OFF, 8))[0]
    mem.u64(targeter + st.TARGETER_OPENED_GUI_OFF, 0x7FFF_0000_0000)  # unmapped
    assert state.gui_class() is None


def test_an_item_id_torn_by_the_game_is_an_unknown_name_not_a_crash():
    """Live 2026-12-12 (run-20261212-095604): a lab placed a moment earlier was
    read mid-write, the slot's item id came out as garbage and the index
    lookup overflowed - which ended a run that was 140 steps in."""
    state, _mem, _ent, _vptr, _burner = burner_drill_state()
    del state.item_name  # the real lookup, over the sparse memory
    state._item_names = {}
    state._proto_arrays = {"item_index": 0x1000}
    state._read = lambda addr, size: (_ for _ in ()).throw(OverflowError("int too large"))
    assert state.item_name(2**63) is None
    state._read = lambda addr, size: b"\x01"  # short read: struct.error
    assert state.item_name(5) is None


def test_an_inventory_cell_that_is_not_a_pointer_reads_as_no_inventory():
    """Live m5-0617 (run-20261214-051756): an assembler's inventory cell held
    a value >= 2**63 three reads running; os.pread raised OverflowError and
    the run died. Such a cell is not an inventory, like a bad slot count."""
    from live import state as st

    mem = {}

    def read(addr, size):
        if addr >= 1 << 63:
            raise OverflowError("Python int too large to convert to C long")
        return mem.get(addr, b"\0" * size)[:size]

    reader = object.__new__(st.State)
    reader._read = read
    for bogus in (0xFFFF_FFFF_FFFF_0000, 0x7FFF_FFFF_FFFF_FFFF, 0x10):
        mem[0x5000 + st.INV_SLOTS_OFF] = struct.pack("<Q", bogus)
        assert reader._inventory_items(0x5000) is None
