# STATE — memory-decoded world state (R1 inventory, R2 entities, M0 reader)

Measurements on Factorio Space Age 2.0.77
(`/nix/store/abpw0vjyakaln493j027lqhjp5r3scwq-...`, full `.symtab`), GUI game on a
private Xvfb, fresh seed-424242 map, lab session (`live/lab.py`). Raw results in
`live/runs/m0/`. All memory access strictly read-only `/proc/<pid>/mem`.

## R1 — character main inventory: PASS

### Layout (decoded from capstone disassembly, verified live)

- `CharacterController::getMainInventory` (0x20a0f00): `return [this+0x170] + 0x3c0`
  → **`CharacterController+0x170` holds the `Character*`; the main inventory is an
  `InventoryWithFilters` embedded at `Character+0x3c0`** (not a pointer).
- `Inventory+0` vptr (live check: `_ZTV20InventoryWithFilters+16`); **`Inventory+8` →
  heap ItemStack array**; the allocation is length-prefixed: **u64 slot count at
  `array-8`** (from `Inventory::~Inventory`: frees `array-8`, scans `count*24` bytes).
  `Inventory+0x10` = u16 bar.
- **ItemStack is 24 bytes**: `+0` u32 count, `+4` u16 item prototype id (0 = empty
  slot), `+6` u8 quality id (1 = normal), `+7` u8 cached stack size (0xff = none),
  `+8` ptr to an owned extra-data object (durability/ammo/spoilage; vcall `[vptr+0x20]`
  on destroy), `+0x10` owner `Inventory*`.
- Character main inventory has **80 slots** on this build.
- id→name: `PrototypeList<ItemPrototype>::indexToPrototype` (0x3c2c8a0) → array of
  prototype ptrs; name read by the walkmem `_proto_name` string probe. 340 item
  prototypes on this map; all names validated against the data dump (339 in dump item
  categories + `selection-tool`). Quality names the same way via
  `PrototypeList<QualityPrototype>` (quality id 1 = "normal").

### Harvest

One-shot hw EXECUTE breakpoint (`live/hwwatch.watch_exec`) on
`_ZNK19CharacterController16getMainInventoryEv` while opening the inventory (E).
1 hit, rdi = CharacterController*, thread held ~35 µs. The function also runs from
HUD logic, so the breakpoint usually fires without any trigger input.

### Validation (live/runs/m0/r1-rounds.json, r1-oracle.json)

11 inventory states across randomized actions (mine iron ×5 durations, chop trees ×2,
craft wooden-chest ×2, place chest, ctrl-click 30 iron into chest, mine chest back):

- decoder ↔ GUI slot occupancy (pixel spatial-variance probe, first 10 slots):
  **11/11 match** (after fixing the old `slot_filled` brightness heuristic, which
  false-negatives on dark icons like the burner-mining-drill).
- decoder ↔ oracle on autosave copies (full name→count equality): **3/3 checkpoints
  match exactly** (A: 4 stacks, B: 5 stacks incl. chest round trip, C: final).
- decoder ↔ CountSensor (iron-ore): agreed on every round until a craft resorted the
  inventory; see finding below.

### Latency (10 000 reads, lab host)

| read | p50 | p95 |
|---|---|---|
| raw slot array (3 preads: data ptr, count, 80×24 B) | 4.8 µs | 11.6 µs |
| full decode to name→count dict | 19.9 µs | 27.5 µs |

Pass criterion was <100 µs: **pass**.

### Findings

- **Crafting (and any sort) reallocates the slot array.** The CountSensor's locked
  address pointed inside the old array and read garbage immediately after a craft
  (value 8.8e8). The R1 reader re-resolves `Inventory+8` on every read and survived.
  Count sensors are only safe between inventory-sorting events.
- **CountSensor can mislock onto slow-drifting counters** (locked a value that crept
  +4/30 s while idle; GUI proved the decoder right). Longer idle rounds
  (`idle_time=4.0`) produced a correct lock.
- `watch_exec`/`watch_writes` left all 91 game threads in ptrace **group-stop** after
  detach (process-directed SIGSTOPs); the game froze and queued every XTEST event.
  Fixed in `live/hwwatch.py`: one `SIGCONT` after detaching. Symptom to recognize:
  all threads in state `T`, screenshots identical, memory reads frozen.
- Headless-loaded saves stash the offline player's character (no `character` entity on
  the surface, `p.character == nil`), but **`LuaPlayer.get_main_inventory()` still
  works** — `live/oracle.py` now reads it unconditionally.

## R2 — built entities: PASS (status not memory-decoded)

### Layout (decoded offline, verified live)

- `Entity+0` vptr → class = entity *type* (`_ZTV15ContainerEntity`, `_ZTV7Furnace`,
  `_ZTV11MiningDrill`, …).
- **`Entity+0x48` = `EntityPrototype*`** (200/200 entities voted this offset; name via
  string probe: "wooden-chest", "tree-04", "iron-ore", …).
- **`Entity+0x50` = MapPosition** (2×int32 fixed-point, tiles×256) — same encoding the
  pose sensors lock; `Entity+0x5c..0x6b` = inline bounding box (4×int32 fixed-point),
  `+0x6c/+0x6e` s16 orientation pair for rotated boxes (from `Entity::collideSimple`).
- `Entity+0x70` u64 CollisionMask (walkmem, unchanged).
- **Direction** is per-class: virtual `getDirection` at **vtable slot +0x4d8**; every
  override is `movzx eax, byte [rdi+OFF]` (MiningDrill 0x118, Furnace 0x210,
  Combinator 0xe0, PipeToGround 0x1d8, …) or `xor eax,eax` (no direction). The offset
  is recovered per class at attach time by pattern-matching the first instructions of
  the function the vtable points at. Directions are 16-step (N=0, E=4, S=8, W=12).
- **Current recipe**: `CraftingMachine+0x216` u16 recipe id (+0x218 quality), id into
  `PrototypeList<RecipePrototype>::indexToPrototype` (0x3c2cfa0). Valid only for
  CraftingMachine subclasses (Furnace, AssemblingMachine); garbage elsewhere.
- **Status is NOT a stored field** — `getStatus` is computed per class (247–1686 byte
  functions). Not decoded; use the oracle for status (memory gives the
  ingredients/fuel/output indirectly later if needed).

### Validation (live/runs/m0/r2-mem-entities.json, r2-oracle.json)

Placed 2 wooden chests, 1 stone furnace, 1 burner drill (rotated once → E) on the live
map, fed the furnace 32 iron-ore and the drill 5 wood, then compared memory vs the
oracle on the next autosave:

- **5/5 entities match exactly** on name, type, position, direction (incl. drill
  direction 4), and recipe (furnace `iron-plate`, set by inserting ore). The
  crash-site-spaceship container also decodes and matches at (-5, -6).
- Torn reads: **0 mismatches** in 10 000 double-reads × 4 entities (proto/pos/bbox
  fields) and **0 set changes** in 1 000 consecutive bucket-grid sweeps (4 chunks,
  0.68 ms/sweep) while a drill was actively mining.
- Entity enumeration rides the walkmem chunk bucket grid (`Chunk+0xc50`), unchanged.

### Caveats

- Mining drills cannot be placed off-resource (2.0): the first placement attempt on
  grass consumed nothing and failed silently; read-back (inventory delta) caught it.
- The bucket walk is still an unsynchronized snapshot: moving entities (biters, the
  character) relink mid-walk. For static built entities no tear was observed.
- `+0x216` recipe read must be gated on class ∈ {Furnace, AssemblingMachine, …}.

## M0 — live/state.py

See module docstring. `State.attach(session, pose=None, tick=None)` harvests
Character* (one hw exec breakpoint) + reuses walkmem offsets; `snapshot(radius)`
returns inventory dict, entities within radius, position, tick in one call.

### Live test (tests/test_state_game.py, run 2026-12-09)

Passed first run, 84.6 s wall total: start-kit inventory decoded, 400+
entities around spawn, two consecutive snapshots byte-identical on static
entities, snapshot p95 under the 5 ms assertion (radius 32), offsets cache
written and reloadable, `assert_pristine` clean.

### Widened R2 validation: 30+ mixed entities — PASS (988/988 exact)

Live lab session (seed 424242): placed 1 burner drill (rotated → E) on the
iron patch, 3 stone furnaces, 4 wooden chests (crafted from hand-mined rock
stone and trunk wood), fed one furnace wood + 8 iron-ore. Memory snapshot
taken right after an autosave, oracle dumped from the autosave copy
(`live/runs/m0/a2-mem-snapshot.json`, `a2-oracle.json`,
`a2-widened-compare.json`):

| set | match |
|---|---|
| built (name, pos, 16-step direction, recipe) | **9/9** (drill dir 4, fed furnace recipe `iron-plate`) |
| resources (name, pos) | **718/718** |
| trees (pos) | **244/244** |
| rocks (name, pos) | **5/5** |
| crash-site wrecks (name, pos) | **12/12** |
| player inventory (full name→count) | exact |

Three bugs found and fixed on the way (all would have bitten every later
milestone):

- **`parse_direction_getter` missed the frame-pointer prologue.** Live
  getDirection overrides start `push rbp; mov rbp, rsp` before the `movzx`
  (R2's earlier 5-entity run happened to validate before this appeared in the
  cache path). Direction read as None for every class. Parser now skips
  endbr64 and/or the frame prologue; unit-tested.
- **`walkmem._proto_name` rejected names containing digits**, so
  `decode_entity` silently dropped every `tree-04`, `tree-04-stump`,
  `crash-site-spaceship-wreck-*-N` (the R2 bucket walk FOUND the pointers —
  226/226 in the probe chunk — but 10 decoded to None and vanished).
  Symptom to remember: memory sees a forest's trunks but no living trees
  while the GUI shows them. Probe now allows digits but still requires a
  letter.
- **Unguarded huge pointers** (`OverflowError` from `os.pread` on garbage
  `EntityPrototype*`) crashed `decode_entity` on raw heap scans; vptr/proto
  are now bounds-checked (`_plausible_ptr`, canonical 47-bit).

Oracle caveat (cost half the first comparison round): a headless-loaded
autosave has no character, so the oracle centers on `force.get_spawn_position`
(≈ (0,0)), NOT on the player; and the headless server finishes pending
chunk-generation stages while it runs, so it can report naturals in areas the
live client has generated but not yet entity-populated (compare only the
intersection of both coverages).

## R3 — placement: PASS (198/200 on target tile = 99.0%)

200 wooden-chest placements on open ground (seed-424242 lab session),
read back with the M0 entity reader, each chest mined back between trials
(`live/runs/m0/r3-placements.json`). Screen mapping used the measured
48.13 px/tile (52.61 zoomed); targets were rings around the standing
character.

| variant | dwell | path | ring | zoom | hit/n |
|---|---|---|---|---|---|
| V1 | 0.30 s | direct | 2-4 | default | 40/40 |
| V2 | 0.15 s | direct | 2-4 | default | 30/30 |
| V3 | 0.60 s | direct | 2-4 | default | 25/25 |
| V4 | 0.30 s | 2-step | 2-4 | default | 25/25 |
| V5 | 0.30 s | direct | 5-7 | default | 23/25 |
| V6 | 0.30 s | direct | 2-4 | in (52.6 px/t) | 30/30 |
| V7 | 0.15 s | direct | 2-4 | in (52.6 px/t) | 25/25 |

- **Zero wrong-tile landings in 200 trials.** Every placement that consumed
  an item landed on the exact target tile, at every dwell from 0.15 s up,
  both mouse paths, both zooms. The historical "cursor scatter"
  (DESIGN.md lessons 1-2) was the uncalibrated PX_PER_TILE=32 (real: 48.1),
  not frame-sampling jitter — at 32 the first furnace landed 1 tile off,
  deterministically.
- The only failure mode (2/200, far ring only): **no placement at all** —
  the click consumed nothing, both caught by the entity-reader read-back.
  Not water, not an entity, within build reach; cause not pinned (transient
  hand/cursor state suspected). A single retry would have recovered: the
  same tiles accepted chests in other trials.
- Ops note: right-click mining WITH a building in hand is ~16 s per chest
  (selection fights the held ghost); with an empty hand it is ~0.9 s.
  Clear the hand (`q`) before mining back.
- Pace: ~1.5 s per verified placement in batch mode (place 5, read back
  each, reclaim 5).

### Screen calibration (needed for any world-tile click)

px/tile at the 1280x720 llvmpipe window, default zoom, measured by phase
correlation against a pose-sensed 3-tile walk: **48.13** (pilot.py's nominal
32.0 is wrong for this setup; MOVER.md's 47.97 was right). First furnace
placement with scale 32 landed 1 tile off; with 48.127 the next 6 placements
all landed exactly on target. Re-confirmed in R4: two blueprint stamps whose
click pixels came from this mapping landed on the intended tile with zero
error.

## R4 — blueprint string import + ghosts: PASS (100/100 ghosts exact), gated by a tech

Blueprint under test: a 10x5 block of 50 stone furnaces built with
`factorio_bot/blueprint.py` (`live/bpimport.furnace_block`), encoded to a
**497-character** string. Clipboard owner: `live/xclip.py` (python-xlib,
owns CLIPBOARD + PRIMARY on the game's own Xvfb). Raw results:
`live/runs/m0/r4-ghosts.json`, `r4-mem-ghosts.json`.

### The vanilla path (and what blocks it early)

| step | result |
|---|---|
| blueprint item in the freeplay start kit | **no** (start kit = 3 items, no blueprint) |
| blueprint item craftable | no recipe; the game gives blueprints from the shortcut bar |
| `ALT+B` (give-blueprint custom input) on a **fresh** map | **works** — an empty blueprint tool appears in the cursor even though the shortcut button is locked (the keybinding is not tech-gated) |
| shortcut bar on a fresh map | only `ALT` (toggle alt-mode); every blueprint shortcut is hidden |
| shortcut-bar config panel (small button right of the bar) | lists Undo/Redo/Copy/Cut/Paste/**Import string**/Blueprint/... all disabled, tooltip: *"This shortcut requires the Construction robotics technology."* |
| blueprint library (`B`) on a fresh map | opens, but has **no import button** (2.0 moved import to the shortcut bar) |
| keybinding for "import blueprint string" | none exists (`base/prototypes/custom-inputs.lua`; the `import-string` shortcut has no `associated_control_input`) |
| in-world `ctrl+V` with a blueprint string on the clipboard | **does nothing** — and our owner saw **0** selection requests, so in-world paste is the internal copy buffer, not a string import |
| `ctrl+V` in any text box (library search) | **reads the X clipboard**: 1 SelectionRequest, 497 bytes served, text visibly in the box |

**So blueprint import is gated behind `construction-robotics` in 2.0.** To
measure the rest of the path, `live/oracle.unlock_techs` built a fixture: a
console-tainted COPY of the seed-424242 save with that technology researched
(2.5 s; the live bot save is never touched, and that copy is lab-only because
its achievements are off).

### With `construction-robotics` researched — full round trip

Shortcut bar → "Import string" (icon: arrow into a dashed square) → dialog with
a text area, a `Paste` button and an `Import` button.

| phase | measurement |
|---|---|
| shortcut click → dialog → `ctrl+V` → Import → blueprint in cursor | **6.7 s** (clipboard served 1 request, 497 B, 0 refused, 0 errors) |
| same via **typed** string (`xdotool type --delay 30`) | **8.5 s** for 497 chars = **58.5 chars/s**; import succeeded |
| click → 50 ghosts on the ground | **18.2 s** wall, both times (the game stalls while creating the ghosts) |
| oracle dump of the autosave copy | 2.3–2.7 s |

### Ghost exactness (oracle dump of an autosave copy)

Two blueprints stamped in one session — the first imported through the
clipboard, the second by typing the same string — then verified against
`dump_map`'s new `ghosts` list (`ghost_name`, position, direction):

| block | import | matched | missing | extra | intended tile | landed center | anchor error |
|---|---|---|---|---|---|---|---|
| 1 | clipboard | **50/50** | 0 | 0 | (12, 4) | (12.0, 4.0) | **(0.0, 0.0)** |
| 2 | typed | **50/50** | 0 | 0 | (43, 4) | (43.0, 4.0) | **(0.0, 0.0)** |

100/100 ghosts matched name + exact position under a single translation, all
direction 0. The click pixel came from the R3 mapping (48.13 px/tile) with a
pose-sensor position: (933, 482) → tile (12, 4) and (917, 482) → tile (43, 4).
A blueprint therefore lands **exactly** where the cursor tile says it will —
no per-entity scatter at all, which is the R3 fallback working as hoped.

### Findings

- **The M0 memory entity reader does not see ghosts.** A `snapshot(radius=40)`
  taken 10 tiles from 50 ghosts returned 560 entities (382 coal, 175 trees,
  the character) and **0** ghost-class entities: `EntityGhost` is not in the
  chunk entity-bucket grid walkmem walks. Ghost verification needs the oracle
  until that storage is decoded (matters for M4's act→verify loop).
- `live/xclip.py` as inherited could not even construct: python-xlib has no
  `X.XA_ATOM`/`X.XA_STRING` (they live in `Xlib.Xatom`), and `close()` called
  `win.set_selection_owner(X.NONE, ...)`, which is a BadAtom — a selection is
  disowned by destroying the owning window.
- Typing scales badly but is usable: 58.5 chars/s ⇒ ~17 s per 1000 chars, so a
  100 kB blueprint-book string would take ~28 minutes. Clipboard first, typing
  only as a fallback for small strings.
- One session **wedged** after a GUI "Save game" followed by a tick/pose scan:
  no tick advance, no input accepted, byte-identical screenshots, but all 91
  threads in `S`/`R` (so *not* the ptrace group-stop of the R1 finding) and the
  process still burning CPU. Recovery was a restart; the final run avoided the
  menu save and verified from a plain autosave instead.
- `assert_pristine` clean on all three live workdirs (no console markers in the
  GUI sessions; the only console use was on the fixture/oracle copies).
