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
