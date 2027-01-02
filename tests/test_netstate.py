"""Offline tests of live/netstate.py against a synthetic memory image.

The image is a sparse file whose offsets ARE the addresses, laid out like the
real server (Character -> Surface -> chunk grid -> entity buckets, prototype
arrays, vtables with getDirection stubs), so State's real decoders run on it
unchanged. The real server is exercised by tests/test_netstate_game.py (-m game).
"""

from __future__ import annotations

import os
import struct

import pytest

from live import netstate as N
from live import servermem as SM
from live.state import VTableIndex

BASE = 0x20000  # fake load base of the binary
(
    CHAR_REL,
    SURF_REL,
    TREE_REL,
    CHEST_REL,
    FURN_REL,
    INV_REL,
    BURN_REL,
    BELT_REL,
    BOILER_REL,
) = (0x1000 + 0x800 * i for i in range(9))
VT_SIZE = 0x700
CODE_REL = 0x9000
ITEM_SYM, RECIPE_SYM = 0x7000, 0x7008
ITEMS = {"wood": 1, "coal": 2, "iron-ore": 3, "stone-furnace": 4, "iron-plate": 5}
RECIPES = {"iron-plate": 1}
VTABLES = [
    (CHAR_REL, VT_SIZE, "Character"),
    (SURF_REL, VT_SIZE, "Surface"),
    (TREE_REL, VT_SIZE, "Tree"),
    (CHEST_REL, VT_SIZE, "ContainerEntity"),
    (FURN_REL, VT_SIZE, "Furnace"),
    (INV_REL, VT_SIZE, "InventoryWithFilters"),
    (BURN_REL, VT_SIZE, "Burner"),
    (BELT_REL, VT_SIZE, "TransportBelt"),
    (BOILER_REL, VT_SIZE, "Boiler"),
]
OFFSETS = {
    "exe": "fake",
    "min_vaddr": 0,
    "syms": {
        "get_main_inventory": 0,
        "item_index": ITEM_SYM,
        "quality_index": 0,
        "recipe_index": RECIPE_SYM,
    },
    "vtables": VTABLES,
}


def vptr(rel: int) -> int:
    return BASE + rel + 16


class Image:
    """A bump-allocated memory image in a sparse file (offset == address)."""

    def __init__(self, path):
        self.path = path
        self.wfd = os.open(path, os.O_RDWR | os.O_CREAT)
        self.top = 0x40000

    def close(self):
        os.close(self.wfd)

    def alloc(self, n: int) -> int:
        addr = (self.top + 15) & ~15
        self.top = addr + n
        os.ftruncate(self.wfd, max(os.fstat(self.wfd).st_size, self.top + 0x1000))
        return addr

    def put(self, addr: int, data: bytes) -> None:
        os.pwrite(self.wfd, data, addr)

    def u64(self, addr: int, value: int) -> None:
        self.put(addr, struct.pack("<Q", value))

    def read(self, addr: int, n: int) -> bytes:
        return os.pread(self.wfd, n, addr)

    # -- the binary part: vtables, getDirection stubs, the prototype arrays ------

    def binary(self):
        code = BASE + CODE_REL
        stubs = {
            # movzx eax, byte [rdi+0x10] ; xor eax, eax
            "dir": bytes.fromhex("0fb64710c3"),
            "none": bytes.fromhex("31c0c3"),
        }
        self.put(code, stubs["dir"] + b"\0" * 11)
        self.put(code + 16, stubs["none"] + b"\0" * 13)
        for rel, _size, name in VTABLES:
            stub = code if name in ("Furnace", "TransportBelt") else code + 16
            self.u64(vptr(rel) + 0x4D8, stub)
        self.protos = {}
        self.u64(BASE + ITEM_SYM, self.proto_array(ITEMS))
        self.u64(BASE + RECIPE_SYM, self.proto_array(RECIPES))

    def proto(self, name: str) -> int:
        """A prototype object: an SSO std::string at +0x8 (probed like the real ones)."""
        if name not in self.protos:
            addr = self.alloc(0x80 + 32)
            data = struct.pack("<qq", addr + 8 + 16, len(name)) + name.encode()
            self.put(addr + 8, data)
            self.protos[name] = addr
        return self.protos[name]

    def proto_array(self, names: dict[str, int]) -> int:
        arr = self.alloc(8 * (len(names) + 2))
        for name, idx in names.items():
            self.u64(arr + 8 * idx, self.proto(name))
        return arr

    # -- the world ---------------------------------------------------------------

    def inventory(self, at: int, stacks: list[tuple[str, int]], slots: int = 8) -> None:
        """An Inventory object at `at`: vptr at +0, ItemStack[] at +8 (count at array-8)."""
        arr = self.alloc(8 + slots * 24)
        self.u64(arr, slots)
        for i, (item, count) in enumerate(stacks):
            self.put(arr + 8 + 24 * i, struct.pack("<IHB", count, ITEMS[item], 1))
        self.u64(at + 8, arr + 8)

    def surface(self, chunks: dict[tuple[int, int], int]) -> int:
        """A Surface whose grid holds `chunks` {(cx, cy): Chunk*} (offset 4 on both axes)."""
        s = self.alloc(0x40)
        self.u64(s, vptr(SURF_REL))
        xs = sorted({cx for cx, _ in chunks}) or [0]
        ys = sorted({cy for _, cy in chunks}) or [0]
        off, size = 4, 8
        outer = self.alloc(16 * size)
        for ix in range(size):
            inner = self.alloc(8 * size)
            for (cx, cy), ptr in chunks.items():
                if cx + off == ix:
                    self.u64(inner + 8 * (cy + off), ptr)
            self.put(outer + 16 * ix, struct.pack("<qii", inner, size, off))
        del xs, ys
        self.put(s + 0x18, struct.pack("<qii", outer, size, off))
        return s

    def chunk(self, entities_at: dict[int, list[int]] | None = None) -> int:
        """A Chunk with entity buckets (bucket index -> [Entity*])."""
        ch = self.alloc(0x1638)
        for bucket, ents in (entities_at or {}).items():
            head = 0
            for ent in reversed(ents):
                node = self.alloc(0x28)
                self.u64(node + 8, head)
                self.u64(node + 0x20, ent)
                head = node
            self.u64(ch + 0xC50 + 8 * bucket, head)
        return ch

    def entity(self, rel: int, name: str, x: float, y: float, direction: int = 0) -> int:
        ent = self.alloc(0x800)
        self.u64(ent, vptr(rel))
        self.u64(ent + 0x48, self.proto(name))
        self.put(ent + 0x50, struct.pack("<ii", round(x * 256), round(y * 256)))
        self.put(ent + 0x10, bytes([direction]))
        return ent

    def character(self, x: float, y: float, surface: int, inv: list[tuple[str, int]]) -> int:
        ch = self.entity(CHAR_REL, "character", x, y)
        self.u64(ch + N.CHARACTER_SURFACE_OFF, surface)
        self.put(ch + 0x3C0, b"\0" * 8)
        self.inventory(ch + 0x3C0, inv, slots=10)
        return ch

    def boiler(self, x: float, y: float) -> int:
        """A boiler: its Burner is embedded in the entity and the entity points at it, so the
        fuel inventory is reachable both as an embedded Inventory and through the Burner*."""
        ent = self.entity(BOILER_REL, "boiler", x, y)
        burner = ent + 0x360
        self.u64(burner, vptr(BURN_REL))
        self.u64(burner + 0x20, vptr(INV_REL))
        self.inventory(burner + 0x20, [("wood", 9)], slots=1)
        self.u64(ent + 0x318, burner)
        return ent

    def furnace(self, x: float, y: float) -> int:
        """A stone furnace: ore in an embedded inventory, coal in its Burner, recipe set."""
        ent = self.entity(FURN_REL, "stone-furnace", x, y, direction=4)
        self.put(ent + 0x216, struct.pack("<H", RECIPES["iron-plate"]))
        self.u64(ent + 0x100, vptr(INV_REL))
        self.inventory(ent + 0x100, [("iron-ore", 5)], slots=2)
        burner = self.alloc(0x100)
        self.u64(burner, vptr(BURN_REL))
        self.u64(burner + 0x20, vptr(INV_REL))
        self.inventory(burner + 0x20, [("coal", 3)], slots=1)
        self.u64(ent + 0x200, burner)
        return ent


def strict_pread(fd: int, size: int, addr: int) -> bytes:
    """pread like /proc/<pid>/mem: unmapped (past the image) is an error, not a short read."""
    try:
        data = os.pread(fd, size, addr)
    except (OverflowError, OSError) as exc:
        raise OSError(5, "unmapped") from exc
    if len(data) < size:
        raise OSError(5, "unmapped")
    return data


class FakeState(N.ServerState):
    def _read(self, addr: int, size: int) -> bytes:
        return strict_pread(self.mem_fd, size, addr)


class FakeMemory(SM.ServerMemory):
    """ServerMemory over the Image file: same read/position/characters API."""

    def __init__(self, path):
        super().__init__(os.getpid(), vptr=vptr(CHAR_REL))
        os.close(self.fd)  # this process's own memory: swapped for the image file
        self.fd = os.open(path, os.O_RDONLY)
        self.path = path

    def read(self, addr, size):
        return strict_pread(self.fd, size, addr)

    def _scan(self, value):
        size = os.fstat(self.fd).st_size
        return SM.find_qword(os.pread(self.fd, size, 0), value, 0)


class World:
    """A surface with chunks (0,0) and (-1,-1), a character and some entities."""

    def __init__(self, tmp_path):
        self.img = img = Image(str(tmp_path / "mem.img"))
        img.binary()
        self.tree = img.entity(TREE_REL, "tree-07", 3.5, -4.5)
        self.chest = img.entity(CHEST_REL, "wooden-chest", 6.5, 2.5)
        self.chest_inv = self.chest + 0x100
        img.u64(self.chest_inv, vptr(INV_REL))
        img.inventory(self.chest_inv, [("wood", 12)], slots=16)
        self.furnace = img.furnace(5.0, 5.0)
        self.boiler = img.boiler(8.0, -3.0)
        self.far = img.entity(TREE_REL, "tree-07", 90.5, 90.5)
        self.char = img.character(
            1.0, 1.0, 0, [("wood", 3), ("coal", 5), ("wood", 4), ("stone-furnace", 1)]
        )
        self.chunk00 = img.chunk(
            {0: [self.tree], 1: [self.chest, self.furnace], 2: [self.char], 3: [self.boiler]}
        )
        self.chunk_far = img.chunk({0: [self.far]})
        self.surface = img.surface({(0, 0): self.chunk00, (2, 2): self.chunk_far})
        img.u64(self.char + N.CHARACTER_SURFACE_OFF, self.surface)
        self.mem = FakeMemory(img.path)

    def state(self, tick=None, sleep=lambda s: None):
        st = FakeState(
            os.getpid(), self.mem, BASE, OFFSETS, VTableIndex.from_json(VTABLES), tick, sleep
        )
        return st

    def close(self):
        self.mem.close()
        self.img.close()


@pytest.fixture
def world(tmp_path):
    w = World(tmp_path)
    yield w
    w.close()


# -- chunk grid / surface location ------------------------------------------------


def test_chunk_of_uses_floor_shift():
    assert N.chunk_of(1.0, 1.0) == (0, 0)
    assert N.chunk_of(-0.5, 31.9) == (-1, 0)
    assert N.chunk_of(64.0, -33.0) == (2, -2)


def test_chunk_from_grid_resolves_generated_chunks_only(world):
    read = world.img.read
    assert N.chunk_from_grid(read, world.surface, 0, 0) == world.chunk00
    assert N.chunk_from_grid(read, world.surface, 2, 2) == world.chunk_far
    assert N.chunk_from_grid(read, world.surface, 1, 1) == 0  # inside the grid, ungenerated
    assert N.chunk_from_grid(read, world.surface, 50, 0) == 0  # outside the outer range
    assert N.chunk_from_grid(read, world.surface, 0, 50) == 0  # outside the inner range


def test_chunk_from_grid_rejects_a_non_surface(world):
    # a pointer into the middle of nowhere decodes to a non-pointer grid
    junk = world.img.alloc(0x40)
    assert N.chunk_from_grid(world.img.read, junk, 0, 0) == 0


def test_locate_surface_uses_the_measured_cell(world):
    st = world.state()
    got = N.locate_surface(world.img.read, world.char, st._class_at, 0, 0)
    assert got == world.surface


def test_locate_surface_scans_when_the_cell_moved(world):
    img = world.img
    img.u64(world.char + N.CHARACTER_SURFACE_OFF, 0)
    img.u64(world.char + 0x2A0, world.surface)
    st = world.state()
    assert N.locate_surface(img.read, world.char, st._class_at, 0, 0) == world.surface


def test_locate_surface_skips_wrong_class_and_chunkless_candidates(world):
    img = world.img
    st = world.state()
    # a pointer to a chest (right shape of pointer, wrong class), then a Surface
    # that does not know the character's chunk, then nothing
    img.u64(world.char + N.CHARACTER_SURFACE_OFF, world.chest)
    assert N.locate_surface(img.read, world.char, st._class_at, 0, 0) is None
    img.u64(world.char + N.CHARACTER_SURFACE_OFF, world.surface)
    assert N.locate_surface(img.read, world.char, st._class_at, 1, 1) is None


def test_locate_surface_survives_unreadable_memory(world):
    st = world.state()
    assert (
        N.locate_surface(lambda a, n: (_ for _ in ()).throw(OSError), 1, st._class_at, 0, 0) is None
    )

    def partial(addr, size):
        if size == 16:
            raise OSError("fault in the grid")
        return world.img.read(addr, size)

    assert N.locate_surface(partial, world.char, st._class_at, 0, 0) is None


# -- SurfaceMap -----------------------------------------------------------------------


def test_surface_map_never_caches_an_absent_chunk(world):
    wm = N.SurfaceMap(world.mem)
    assert wm.chunk_ptr(0, 0) == 0  # no surface yet
    wm.set_surface(world.surface)
    assert wm.chunk_ptr(0, 0) == world.chunk00
    assert wm.chunk_ptr(0, 0) == world.chunk00  # cached
    assert wm.chunk_ptr(1, 0) == 0
    # the chunk is generated later: the absent answer was not remembered
    new = world.img.chunk()
    outer, size, off = struct.unpack("<qii", world.img.read(world.surface + 0x18, 16))
    inner, _isize, ioff = struct.unpack("<qii", world.img.read(outer + 16 * (1 + off), 16))
    world.img.u64(inner + 8 * (0 + ioff), new)
    assert wm.chunk_ptr(1, 0) == new
    wm.set_surface(world.surface)  # same surface: cache kept
    assert wm._chunks
    wm.set_surface(world.surface + 8)  # another surface: cache dropped
    assert not wm._chunks


def test_surface_map_names_prototypes(world):
    wm = N.SurfaceMap(world.mem)
    assert wm._proto_name(world.img.proto("iron-plate")) == "iron-plate"
    assert wm._proto_name(0x10) is None


# -- ServerState over the image ---------------------------------------------------------


def test_snapshot_decodes_inventory_entities_position_and_tick(world):
    ticks = iter([100, 101])
    st = world.state(tick=N._CallableTick(lambda: next(ticks)))
    snap = st.snapshot(radius=10.0, contents=True)
    assert (snap.x, snap.y, snap.tick) == (1.0, 1.0, 100)
    assert snap.inventory == {"wood": 7, "coal": 5, "stone-furnace": 1}
    by_name = {e.name: e for e in snap.entities}
    assert set(by_name) == {"character", "tree-07", "wooden-chest", "stone-furnace", "boiler"}
    assert (by_name["tree-07"].x, by_name["tree-07"].y) == (3.5, -4.5)
    assert by_name["wooden-chest"].contents == {"wood": 12}
    assert by_name["wooden-chest"].fuel == {}  # 16 slots: not a fuel inventory
    furnace = by_name["stone-furnace"]
    assert furnace.cls == "Furnace" and furnace.direction == 4
    assert furnace.recipe == "iron-plate"
    assert furnace.contents == {"iron-ore": 5, "coal": 3}
    assert furnace.fuel == {"coal": 3}
    assert by_name["character"].cls == "Character"
    # the Burner lives inside the boiler: its fuel is one inventory, not two
    assert by_name["boiler"].contents == {"wood": 9} and by_name["boiler"].fuel == {"wood": 9}


def test_snapshot_without_contents_and_far_entities(world):
    st = world.state()
    snap = st.snapshot(radius=10.0)
    assert snap.tick is None
    assert all(e.contents is None for e in snap.entities)
    assert "tree-07" in {e.name for e in snap.entities}
    assert all(abs(e.x) < 20 for e in snap.entities)  # the far tree at 90 is out of range
    wide = st.snapshot(radius=120.0, center=(90.0, 90.0))
    assert (wide.x, wide.y) == (90.0, 90.0)  # State's convention: the center is echoed
    assert {(e.x, e.y) for e in wide.entities} >= {(90.5, 90.5)}


def test_inventory_slots_cursor_and_slot_of(world):
    st = world.state()
    assert st.read_inventory() == {"wood": 7, "coal": 5, "stone-furnace": 1}
    assert st.read_slots() == {
        0: ("wood", 3),
        1: ("coal", 5),
        2: ("wood", 4),
        3: ("stone-furnace", 1),
    }
    assert st.slot_of("wood") == 0 and st.slot_of("coal") == 1
    assert st.slot_of("iron-plate") is None
    assert st.cursor_stack() is None
    world.img.put(world.char + 0x4D8, struct.pack("<IHB", 2, ITEMS["coal"], 1))
    assert st.cursor_stack() == ("coal", 2)
    assert [r[:2] for r in st.read_inventory_raw()][0] == (ITEMS["wood"], 3)


def test_slot_extra_id_follows_the_extra_data_pointer(world):
    st = world.state()
    arr = struct.unpack("<Q", world.img.read(world.char + 0x3C0 + 8, 8))[0]
    assert st.slot_extra_id(1) == 0  # no extra-data object
    extra = 0x7000_0000
    world.img.u64(arr + 1 * 24 + 8, extra)
    world.img.u64(extra + 0x20, 4)
    assert st.slot_extra_id(1) == 4
    assert st.slot_extra_id(10_000) == 0  # past the inventory


def test_empty_inventory_array(world):
    world.img.u64(world.char + 0x3C0 + 8, 0)
    st = world.state()
    assert st.read_inventory() == {} and st.read_slots() == {}


def test_implausible_slot_count_is_an_error(world):
    arr = struct.unpack("<Q", world.img.read(world.char + 0x3C0 + 8, 8))[0]
    world.img.u64(arr - 8, 10**9)
    st = world.state()
    with pytest.raises(RuntimeError, match="slot count"):
        st.read_inventory()


def test_pose_and_character_position(world):
    st = world.state()
    assert st.pose.read() == (1.0, 1.0) == st.character_position()
    assert st.surface == world.surface
    world.img.put(world.char + 0x50, struct.pack("<ii", 10 * 256, -3 * 256))
    assert st.pose.read() == (10.0, -3.0)


def test_gui_queries_do_not_exist_on_a_server(world):
    st = world.state()
    with pytest.raises(NotImplementedError):
        st.gui_type()
    with pytest.raises(NotImplementedError):
        st.gui_class()


def test_clienttick_reads_the_clients_server_tick():
    class Client:
        last_server_tick = 42

    assert N.ClientTick(Client()).read() == 42
    Client.last_server_tick = None
    assert N.ClientTick(Client()).read() is None


# -- Character lifecycle -------------------------------------------------------------------


def test_snapshot_is_none_when_the_character_is_gone(world):
    st = world.state()
    assert st.snapshot(radius=5.0) is not None
    world.img.u64(world.char, 0x12345)  # freed: the allocator clobbers the vptr
    assert st.snapshot(radius=5.0) is None
    assert st.character_position() is None
    with pytest.raises(RuntimeError, match="no character"):
        st.pose.read()
    with pytest.raises(RuntimeError, match="no character"):
        st.read_inventory()


def test_respawned_character_is_found_again_at_a_new_address(world):
    st = world.state()
    assert st.snapshot(radius=5.0).x == 1.0
    old = world.char
    world.img.u64(old, 0)
    assert st.snapshot(radius=5.0) is None
    new = world.img.character(7.0, 8.0, world.surface, [("coal", 1)])
    snap = st.snapshot(radius=5.0)
    assert (snap.x, snap.y, snap.inventory) == (7.0, 8.0, {"coal": 1})
    assert st._char == new


def test_the_nearest_of_several_characters_wins(world):
    st = world.state()
    assert st.snapshot(radius=5.0).x == 1.0
    img = world.img
    img.u64(world.char, 0)  # ours is freed; two candidates remain
    img.character(50.0, 50.0, world.surface, [])
    near = img.character(2.0, 2.0, world.surface, [("coal", 2)])
    assert st.snapshot(radius=5.0).inventory == {"coal": 2}
    assert st._char == near


def test_a_character_without_a_surface_is_not_ours(world):
    st = world.state()
    img = world.img
    img.u64(world.char, 0)
    img.character(2.0, 2.0, 0, [])  # no Surface* anywhere in it
    assert st.snapshot(radius=5.0) is None


def test_surface_cell_that_moved_is_rescanned(world):
    st = world.state()
    st.snapshot(radius=5.0)
    other = world.img.surface({(0, 0): world.chunk00})
    # the pointer cell now holds garbage; the Surface is held elsewhere in the entity
    world.img.u64(world.char + N.CHARACTER_SURFACE_OFF, 0xDEAD)
    world.img.u64(world.char + 0x300, other)
    st.snapshot(radius=5.0)
    assert st.surface == other
    # and garbage everywhere leaves the last good surface in place
    world.img.u64(world.char + 0x300, 0)
    st.snapshot(radius=5.0)
    assert st.surface == other


# -- torn reads -------------------------------------------------------------------------------


def test_torn_reads_are_retried_then_succeed(world):
    sleeps = []
    st = world.state(sleep=sleeps.append)
    real = st.read_inventory
    calls = {"n": 0}

    def flaky():
        calls["n"] += 1
        if calls["n"] < 3:
            raise OSError("torn")
        return real()

    st.read_inventory = flaky
    snap = st.snapshot(radius=5.0)
    assert snap.inventory["wood"] == 7 and calls["n"] == 3 and len(sleeps) == 2


def test_persistent_torn_reads_are_raised_when_the_character_is_alive(world):
    st = world.state()

    def broken():
        raise struct.error("torn")

    st.read_inventory = broken
    with pytest.raises(struct.error):
        st.snapshot(radius=5.0, tries=2)


def test_tear_that_is_a_vanished_character_answers_none(world):
    st = world.state()

    def vanish():
        world.img.u64(world.char, 0)
        raise RuntimeError("implausible inventory slot count")

    st.read_inventory = vanish
    assert st.snapshot(radius=5.0) is None


# -- attach ---------------------------------------------------------------------------------------


def test_attach_wires_the_real_pieces(world, tmp_path, monkeypatch):
    monkeypatch.setattr(N, "ServerMemory", lambda pid: world.mem)
    monkeypatch.setattr(N, "load_base", lambda maps, exe, min_vaddr: BASE)
    monkeypatch.setattr(N, "load_offsets", lambda exe, cache: OFFSETS)
    st = N.ServerState.attach(os.getpid(), tick=lambda: 77)
    assert st.snapshot(radius=5.0).tick == 77
    assert st.tick.read() == 77


def test_attach_parses_and_caches_the_symtab_when_there_is_no_cache(world, tmp_path, monkeypatch):
    monkeypatch.setattr(N, "ServerMemory", lambda pid: world.mem)
    monkeypatch.setattr(N, "load_base", lambda maps, exe, min_vaddr: BASE)
    monkeypatch.setattr(N, "resolve_offsets", lambda exe: OFFSETS)
    logs = []
    cache = tmp_path / "offsets.json"
    N.ServerState.attach(os.getpid(), offsets_cache=cache, log=logs.append)
    assert cache.exists() and "parsing symtab" in logs[0]


def test_attach_fails_without_a_binary_or_a_character(world, tmp_path, monkeypatch):
    monkeypatch.setattr(N, "load_offsets", lambda exe, cache: OFFSETS)
    monkeypatch.setattr(N, "load_base", lambda maps, exe, min_vaddr: None)
    with pytest.raises(RuntimeError, match="binary not found"):
        N.ServerState.attach(os.getpid())
    monkeypatch.setattr(N, "load_base", lambda maps, exe, min_vaddr: BASE)
    world.img.u64(world.char, 0)
    closed = []
    real_close = world.mem.close
    world.mem.close = lambda: closed.append(True)
    monkeypatch.setattr(N, "ServerMemory", lambda pid: world.mem)
    with pytest.raises(RuntimeError, match="no Character"):
        N.ServerState.attach(os.getpid())
    assert closed == [True]  # the half-built state released its memory handle
    world.mem.close = real_close


def test_locate_surface_with_a_short_read_finds_nothing(world):
    st = world.state()

    def short(addr, size):
        return world.img.read(addr, 16) if size == N.CHARACTER_SCAN_BYTES else b""

    assert N.locate_surface(short, world.char, st._class_at, 0, 0) is None


def test_an_unmapped_cached_character_is_dropped_and_rescanned(world):
    st = world.state()
    st._char = 1 << 46  # not mapped: reading its head raises OSError
    assert st.character_position() == (1.0, 1.0)
    assert st._char == world.char


def test_a_character_that_dies_between_scan_and_read_is_not_adopted(world, monkeypatch):
    st = world.state()
    monkeypatch.setattr(st, "_find_character", lambda: 1 << 46)
    assert st.character_position() is None
    assert st._char == 0
