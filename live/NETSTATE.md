# NETSTATE: world state of a headless server, from outside

`live/netstate.py` gives the LAN bot the same observation API on the headless
*server* process that `live/state.py::State` gives on a GUI client, and
`live/netresearch.py` gives it the research/launch/production reader. Facts
below are measured on Factorio Space Age 2.0.77 (the nix-store binary, full
`.symtab`), a pristine seed-424242 server on 127.0.0.1, protocol-only client,
memory read from the parent process (Yama `ptrace_scope=1`: the server must be
our child, as with `live/servermem.py`).

## ServerState

```python
st = ServerState.attach(srv.pid, tick=ClientTick(client), offsets_cache=Path(...))
snap = st.snapshot(radius=24, contents=True)   # live.state.Snapshot, or None
```

`ServerState` subclasses `State`, so item/recipe names, the `_ZTV` class
lookup, direction getters, recipe ids, embedded-inventory and `Burner` decoding,
the entity bucket-grid walk and `process_vm_readv` batching are `State`'s own
code (same binary, layouts in STATE.md / WALKMEM.md). What differs:

| anchor | GUI client (`State`) | server (`ServerState`) |
|---|---|---|
| `Character*` | `CharacterController+0x170`, controller from a hwbp on `getMainInventory` (+ key press) | vtable scan `_ZTV9Character+16` (`servermem`, 0.9 s heap scan), cached; re-validated by one 88-byte read per snapshot |
| `Surface*` | hwbp on `Surface::collide*` while walking | **`Character+0x78`** |
| main inventory | `Character+0x3c0` | same |
| cursor stack | `Character+0x4d8` | same (empty on a fresh server; not exercised non-empty) |
| tick | tick sensor | `NetClient.last_server_tick` (`ClientTick(client)`) |
| pose | pose sensor | `st.pose.read()` = the Character's `Entity+0x50` position |

Public API: `snapshot(radius, center, contents)`, `entities_near`,
`read_inventory`, `read_slots`, `slot_of`, `cursor_stack`, `item_name`,
`recipe_name`, `character_position()`, `.pose.read()`, `.tick.read()`,
`.surface`. `gui_type()` / `gui_class()` raise `NotImplementedError` (no GUI).

### Finding the Surface* (options measured)

1. **Pointer path from the Character (chosen).** Scanning the Character's
   first 0x800 bytes for pointers whose pointee has the `_ZTV7Surface` vptr and
   whose `+0x18` decodes as the chunk grid with the character's own chunk
   non-null yields exactly one cell: `Entity+0x78`. It holds the Surface* in
   every entity class (478 of 478 entities in a radius-60 snapshot: Tree,
   ResourceEntity, Furnace, Boiler, Character, ...). No input, no ptrace,
   one 8-byte read per snapshot; if the cell stops being a Surface the same
   scan runs again (`locate_surface`). Surface vtable + chunk-grid checks make a
   wrong pointer return "none", not garbage.
2. Heap scan for the Surface vptr: 1 hit, the same pointer, 1.18 s. Works,
   but needs no better than (1); kept as a cross-check, not in the code.
3. `hwwatch.watch_exec` on `Surface::collideWithTileCommon...`: not tried on
   the server. It needs a ptrace attach to ~90 threads and a walking character
   to fire; strictly worse than (1) for a server we start ourselves.

### Verified live (real server, `-m game` tests/test_netstate_game.py)

- Entities: the Tree set in radius 64 equals servermem's independent heap-wide
  Tree scan exactly (157/157 at spawn; radius 128: 2296/2296); crash-site wrecks
  (`crash-site-spaceship`, `-wreck-*`), `big-rock`/`huge-rock`, `fish`,
  `iron-ore` resource entities, and the `character` itself are all present.
- Inventory equals `servermem.character_inventory` name for name, before and
  after walking 40+ tiles and mining a tree (wood 1 -> 5); the felled tree is
  gone from the next snapshot; position equals `servermem.position` each time.
- Buildings (name/position/direction/recipe/contents/fuel) against the Lua API's
  own dump, on a FIXTURE save in which the game itself placed a stone furnace
  (smelting), an idle stone furnace, a burner drill, a wooden chest, an
  assembling-machine-1 (gear recipe), a boiler and a belt (the bot cannot place
  things through a verified verb yet; that fixture is console-tainted and is
  only used here). Directions 0/4/12 (and the boiler's 8), recipes
  `iron-plate` / `iron-gear-wheel`, fuel vs contents all agree. A burner
  machine holds one item fewer than inserted (the first goes to the energy
  buffer on tick 1): that is the game, not a decode error.
- Bug found and fixed in `State.burner_inventories`: a boiler's `Burner` is
  embedded in the entity (`Boiler+0x318 -> Boiler+0x360`), so its fuel inventory
  was counted twice (9 wood read as 18). Embedded inventory addresses are now
  skipped. This affects the GUI `State` too.

### Latency (snapshot, this host, 200 samples)

| radius, contents | entities | p50 | p95 |
|---|---|---|---|
| 24, True, spawn (crash site) | 6 | 0.17 ms | 0.28 ms |
| 24, True, in a forest | 65 | 1.5 ms | 4.1 ms |
| 24, True (game test, forest) | 66 | | 3.1 ms |
| 64, True | 637 | 7.0 ms | 13.4 ms |
| attach (cold symtab parse; cached offsets skip it) | | 1.6 s | |
| Character re-scan (only after it vanished) | | 0.9 s | |

### Lifecycle and caveats

- `snapshot()` returns `None` when no Character exists (before join, after
  death). A freed Character loses its first qword to the allocator, so the cached
  address is dropped on the next read and the heap is re-scanned; several
  candidates resolve to the one nearest the last position; a candidate must hold
  a real Surface*. Torn reads (`OSError/struct.error/ValueError/Overflow/Runtime`)
  are retried 3 times, then raised unless the Character is gone (then `None`).
- **Unverified live: Character death/respawn** (no console, cannot kill the bot).
  Covered by the synthetic-image tests only. Leaving the server does NOT remove
  the Character: after `client.leave()` the same Character stayed at the same
  address with the same inventory, and a rejoin (new peer id) re-used it.
- **Tick** is `last_server_tick`: the newest tick closure the client processed,
  not read from server memory (finding the counter needs a differential scan;
  not needed). It trails the server by the closure latency (a few ticks) and
  freezes when the server freezes.
- **Autosave pauses** (`non_blocking_saving=false`, blocking save): across one
  autosave 6807 snapshots showed no stall (max 19.6 ms, no wall gap >0.2 s, the
  client tick never constant for >0.06 s on this ~1 MB map). Memory stays
  readable while the sim thread saves; a very large map would stall the *tick*.
- Resource entities report no `amount` (not decoded). Entity status is not a
  field (use the oracle), as in State.
- `chunk_ptr` never caches an absent chunk (the server generates chunks as the
  bot walks; `WalkMap` caches 0 forever). `WalkMap.attach(pid, st.surface)`
  works on the same pointer when tile/collision queries are needed.

## NetResearch

`NetResearch(server_dir, scratch=None, min_interval=120, settle=1.0, port=None)`
is call-compatible with `actions.AutosaveResearch`: `research()` returns
`(frozenset researched, current | None)` (None before the first autosave),
`.progress` is the oracle's dump (`queue`, `rockets_launched`, `production`,
`ticks`, `progress`, `finished`), `.refresh()`, `.progress_time` (mtime of the
autosave behind it).

- Server side: `server_settings()["autosave_interval"] = N` is **whole minutes
  of game time**; `1` writes `saves/_autosave1.zip` every 60.8 s of game time
  (948 KB on a fresh map; `autosave_slots=1` rewrites one file). `0.25` is
  silently ignored (no autosave in 95 s): 1 is the minimum.
- Each dump boots a headless oracle server on a COPY of the autosave (2.6 s on
  a fresh map) and runs one `/c`. That server needs a UDP port: `port=` swaps
  `oracle.PORT` (default 34997) for the duration, under a lock; the copy
  `oracle-copy.zip` is deleted after every dump.
- Only complete autosaves are read: not the game's `.tmp` name, untouched for
  `settle` s, and a readable zip (an older complete file wins over a newer torn one).
- Verified live: a 1-minute-autosave server, `research()` -> `(frozenset(), None)`,
  `ticks=3643`, `queue=[]`, `rockets_launched=0` (freeplay starts with nothing
  researched); and a fixture autosave with `automation`+`logistics` unlocked
  decodes to a set containing both with `current=None`.
- Resolution is the autosave interval (1 minute of game time at best); research
  *started* by the bot is only visible after the next autosave, exactly like
  `AutosaveResearch` (the engine's `_await_research` already handles that).

## Tests

- `tests/test_netstate.py`, `tests/test_netresearch.py`: offline (synthetic
  memory image over a sparse file; 100 % line coverage of both modules).
- `tests/test_netstate_game.py` (`-m game`, ports 34324-34329): ground-truth
  tree/inventory/walk/mine/latency, the game-placed buildings, an autosave
  read on a live server, and the unlocked-techs fixture.
