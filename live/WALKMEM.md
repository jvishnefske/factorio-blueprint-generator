# WALKMEM — the engine's walkability model, read live from memory

Answer to: *"Is there a readily available representation of where-is-walkable
in game memory, referenceable without memcopy?"* — **Yes.** The engine keeps
tiles, their collision masks, and per-cell entity lists in plain, decodable
structures. We read them read-only through `/proc/<pid>/mem` at ~1 µs per
tile query and ~81 µs per 128×128 window, with 100 % agreement against
oracle ground truth. "Without memcopy" has a hard floor cross-process: one
kernel copy into our own reused buffer (details below).

All facts measured on Factorio Space Age 2.0.77
(`/nix/store/abpw0vjyakaln493j027lqhjp5r3scwq-...`, full `.symtab`, 190 778
symbols, no DWARF), GUI game on a private Xvfb, fresh seed-424242 map, via
`live/walkmem_probe.py` (results: `live/runs/walkmem/probe-results.json`).

## What exists in memory, and the evidence

### Tile grid (per surface)

Decoded from capstone disassembly of
`GameStateAdapter::getTile(Surface const&, TilePosition)` and
`Surface::collideWithTileWithTransitions` /
`Surface::checkTileCollisions` (symbol vaddr 0x153f0b0):

- `Surface+0x18` is an `InfiniteVector<InfiniteVector<Chunk*>>`: outer
  indexed by chunk x, inner by chunk y. Each level is `{data*, i32 size,
  i32 offset}`; element index = coord + offset, valid while
  `0 <= index < size`. Outer elements are 16 bytes inline (the inner
  vector); inner elements are 8-byte `Chunk*`. Chunk coord = tile >> 5
  (arithmetic shift — the engine uses `sar`).
- A `Chunk` is 0x1638 bytes (`operator new` size in `Surface::getChunk`)
  and **starts** with its `ChunkTiles`: 32×32 tiles, 3 bytes each,
  x-major: `tile = chunk + 96*(x&31) + 3*(y&31)`. The tile prototype id is
  the u16 at tile+0 (third byte = variation/flags).
- `Tile::collisionMasks` (`_ZN4Tile14collisionMasksE`, static, 512 KiB) is
  a table of 65 536 u64 `CollisionMask` words indexed by tile id. The
  engine's own walkability test, verbatim from the disassembly:
  `collisionMasks[id] & (queryMask & 0x00ff'ffff'ffff'ffff)` — the top
  byte holds flag bits, stripped before the AND.
- `PrototypeList<CollisionLayerPrototype>::indexToPrototype` (static) maps
  layer index → prototype object; reading each prototype's `std::string`
  name ties mask **bit b** to the data-dump layer **name** at array index
  b+1 (shift 1, established empirically: 7/7 observed tile mask decodes
  then reproduce the dump's layer sets exactly, e.g. water =
  `{doodad, floor, item, player, resource, water_tile}`). Live bit map on
  this build: bit 0 `is_lower_object`, 1 `is_object`, 2 `out_of_map`,
  3 `ground_tile`, 4 `water_tile`, 5 `resource`, 6 `doodad`, 7 `floor`,
  8 `rail`, … 13 `player`, 15 `train`, 19 `lava_tile`, 23 `cliff`, then
  prototype-defined layers (24 `bulk-inserter`, …).

### The one heap pointer: `Surface*`

Everything above is static except the live `Surface*`. It is harvested once
per session with a **one-shot hardware EXECUTE breakpoint** (DR0/DR7, RW=00
LEN=00, `live/hwwatch.py watch_exec`) on a Surface collision method — first
match from `Surface::collideWithTileCommon`, `collideBBWithTileWithTransitions`,
`collideWithTileWithTransitions`, `checkTileCollisions`. While the character
holds a movement key the method runs every tick; on the SIGTRAP (x86 exec
breakpoints fault *before* the instruction) `rdi` holds `this`. The
breakpoint is disabled on the hitting thread immediately (no RF-flag dance,
no code modification, registers read-only).

Measured impact: single hit, the hitting thread was held **35.7 µs**; UPS
60.99 before, 59.49 during the ~2 s arm/harvest/detach window (91 threads
attached), 60.99 immediately after and at the end of the whole probe. The
character is not disturbed (we only read registers; the harvest walk is an
ordinary X key event).

Caveat: the observed CollisionMask argument (`rcx` = 0x0500000000000008)
belongs to whatever check fired first (here a tile-only query: layer bit 3 +
flag bits 56/58), **not** necessarily the character's mask — so the
character mask is built from named layers via the walkmodel profile instead
(`WalkMap.profile_mask`): `{is_object, player, train}` → 0xa002 on this
build.

## Accuracy vs ground truth (oracle on save copies)

192×192-tile spawn rectangle (36 864 tiles, all generated, includes the
spawn lake):

| check | result |
|---|---|
| live tile id ↔ oracle tile name consistency | **100.0 %** (36 864 obs, 7 ids, 0 conflicts) |
| water tiles in sample | 2 269 |
| `blocked_window(profile_mask)` vs data-driven walkmodel | **100.0 %** (2 269 blocked on both sides, identical sets) |
| live mask decode vs data-dump layer sets | 7/7 tile names match exactly |

The id↔name table is per-save (prototype order), learned by correlation
(`IdNameTable`); e.g. this save: 11=water, 12=deepwater, 17..19=grass-1..3,
29=sand-1, 32=red-desert-0.

## Latency (µs, p50/p95, unloaded host)

| operation | p50 | p95 | syscalls |
|---|---|---|---|
| `tile_id(x, y)` (cached chunk ptr) | 0.99 | 1.07 | 1 pread (2 B) |
| `window` 32×32 into preallocated | 5.2 | 5.3 | 1 pread/chunk (3 072 B) |
| `window` 128×128 (25 chunks) | 81 | 83 | 25 |
| `blocked_window` 128×128 (ids + mask LUT) | 117 | 120 | 25 |
| raw pread 3 072 B (bytes returned) | 0.50 | 0.56 | 1 |
| raw preadv 3 072 B into reused buffer | 0.54 | 0.56 | 1 |
| process_vm_readv 3 072 B (ctypes) | 2.16 | 2.23 | 1 |
| process_vm_readv 32 scattered 96 B reads | 13.5 | 13.7 | 1 |

Notes: `pread`/`preadv` tie — the kernel copy dominates and the 3 KiB bytes
object allocation is noise; `process_vm_readv` through ctypes pays ~1.6 µs
of FFI overhead per call (a C extension would close that gap, not worth it).
Scatter-gather (one syscall, 32 remote segments) is *slower* than one
contiguous read — chunks are contiguous, so always read whole chunk rows.

**"Without memcopy", precisely:** `/proc/<pid>/mem` cannot be `mmap`'d
(no `->mmap` in the kernel's proc_mem ops) and `process_vm_readv` always
copies from the game's pages. The floor is therefore **one kernel copy into
a buffer we own** — what we eliminate is every copy *after* that:
`os.preadv` into a preallocated `bytearray` viewed by numpy (zero Python-side
allocations in steady state; `window(out=...)` reuses the caller's array).
True zero-copy needs code inside the game process (injection/LD_PRELOAD) —
excluded as invasive and achievement-unsafe.

## Session persistence

Offsets are symbol-relative (ELF file vaddrs + sizes, never absolute
addresses) and cached per binary path in a small json
(`WalkMap.attach(offsets_cache=...)`). Measured: cold attach (symtab parse
of the 77 MB binary) 224 ms; cached re-attach **1.4 ms**. Unit-tested by
attaching to our own process with the cache pointing at a live numpy array.
Only the `Surface*` itself is per-session (one breakpoint harvest, ~2 s
including the walk).

## Entities (investigated, validated live, not wired in)

Decoded from `Surface::collideWithEntity(BoundingBox const&, CollisionMask,
Entity const*, function<bool(Entity const*)>, ...)` at 0x16096f0:

- The entity index rides the **same chunk grid** at `Surface+0x18` — no
  separate spatial hash object.
- Each `Chunk` holds a 16×16 bucket grid at **`Chunk+0xc50`**: one bucket
  per 2×2-tile cell (global cell = `floor(pos*256) >> 9`), x-stride 128 B,
  y-stride 8 B. A bucket heads an intrusive singly-linked list: `next` at
  node+8, `Entity*` at node+0x20. An entity appears in every cell its
  collision box touches (that is how the engine's own query works).
- The entity's u64 `CollisionMask` is at **`Entity+0x70`**; same layer-bit
  algebra as tiles, flag bit 58 (`colliding_with_tiles_only`) short-circuits
  entity checks.

Live validation (16 chunks = 128×128 tiles around spawn, one sweep):
1 310 node refs / 943 unique entities in **1.02 ms**; **270/270** oracle
trees+rocks (100 %) found in their position cell; the dominant decoded mask
set equals the dump's default tree mask *exactly*
(`{is_lower_object, is_object, item, meltable, object, player, water_tile}`,
289 entities), plus 620 `{resource}` (ore), 6 dead trees (same minus
`meltable`), 15 empty masks (fish/character-adjacent), 13 `{ground_tile}`
(item-on-ground).

**Why `blocked_window` does not include entities:** the bucket tells us an
entity is *near* a cell, but rasterizing blocked tiles needs its exact
bounding box, whose Entity-layout offsets are not yet decoded (the precise
check is a virtual at vtable+0x258); the list walk races the sim thread
(nodes relink when mobs move — reads are guarded but a snapshot, not a
consistent view); and cost scales with entity count (one pread per node),
not window area. Trees/rocks are static and 100 %-recalled, so cell-level
data is trustworthy for them, but the oracle already provides exact boxes.
**Recommendation: live tiles + data-driven profile for terrain; oracle for
entities** (autosave-checkpoint pattern), revisit Entity layout only if
oracle latency ever becomes the bottleneck.

### PathCache / ChunkComponents (engine pathfinding cache)

All machinery exists and is symbol-visible: `PathCache::findPath(MapPosition,
MapPosition, uchar, CollisionMask const&)` 0x150dbd0,
`PathCache::onChunkTileChanged` 0x1602710,
`ChunkComponents::computeNeighborComponents` /
`getOrCompute{Contiguous,Discontiguous}Components` (0x1fe9970, 0x25f7840…).
`PathCache` hangs off the `Map`/`PathFinder` (ctor `PathCache(bool, Map&,
DecayMode)`), reachable by the same breakpoint-harvest trick on
`PathCache::findPath` (`rdi` = `PathCache*`); its records live in a
`std::vector<PathCache::PathCacheRecord>`. `ChunkComponents` per-chunk
connectivity exists but its offset inside `Chunk` was not pinned down in the
time box (the obvious reader, `ChartRenderer::drawChunkComponents`, accesses
it behind a debug flag and virtuals). Not needed: our A* over
`blocked_window` + walkmodel already answers reachability with per-profile
masks, which PathCache cannot (it caches per-mask results for *its* queries).

## How a changed MovementProfile flows through

A jetpack/bionic-legs-style mod changes the character's collision mask
and/or speed, never this code path:

1. `live/walkmodel.py` extracts the profile from the (modded) data dump —
   layers, collision box, running speed, equipment bonus, per-tile speed
   modifiers. `MovementProfile.without_layers("player")` models a
   water-walker/hover profile today.
2. `WalkMap.bit_names()` maps live mask bits to layer *names* once per
   session (validated against known tiles), and
   `profile_mask(bits, profile)` rebuilds the query word — e.g. dropping
   `player` makes `blocked_window` stop reporting water as blocked, with
   zero hard-coded tile lists anywhere.
3. Speed changes (exoskeleton `movement_bonus`, tile `walking_speed_modifier`
   like concrete 1.4) ride the StepModel per-tile multiplier hook from
   Part A; they never touch collision.

## What remains unknown

- `Entity` layout beyond +0x70 (bounding box, position, prototype pointer) —
  needed only to rasterize entity footprints live.
- `ChunkComponents` offset inside `Chunk`; `PathCache` live pointer (method
  known, not exercised).
- Whether the 3rd tile byte's bits matter to collision (engine ignores it in
  every decoded path; we ignore it too).
- Multi-surface (Space Age platforms): the harvest binds to whichever
  surface's collision ran; re-harvest on surface change.

## Files

- `live/walkmem.py` — WalkMap: attach, tile/window/blocked queries, entity
  bucket walk, layer-bit naming, offsets cache. Pure parts unit-tested.
- `live/walkmem_probe.py` — the live measurement run (everything above).
- `tests/test_walkmem.py` — 13 unit tests + `-m game` full live probe.
