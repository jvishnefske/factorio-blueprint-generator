# Live bot: driving a real, achievements-enabled Factorio

Goal: a bot that plays a real GUI instance of Factorio (Space Age 2.0.77)
toward a rocket launch **without disabling achievements**. That constraint
forbids mods, console commands, RCON and the editor — and shapes everything:

- **Act** through synthetic input only: XTEST keyboard/mouse events (xdotool)
  to a vanilla game running as *our child process* on a private Xvfb display.
- **Sense** from outside the game: reading `/proc/<pid>/mem` (debugging our own
  child is allowed under Yama ptrace scope 1), pixel probes on screenshots,
  the game's own logs/autosaves, and an "oracle" that runs script commands
  only against *copies* of saves (tainting a copy costs nothing).
- **Plan** against ground truth from the oracle and the repo's existing
  solver/LP/blueprint stack.

## Components (`live/`)

| file | role |
|---|---|
| `driver.py` | GameSession: Xvfb + vanilla game as child, XTEST input with frame-lag-aware clicking, screenshots, batched pixel probes, pixel-verified GUI state machine (`ensure_ingame`, `gui_state`, `close_guis`, `wait_gui`, `slot_filled`) |
| `oracle.py` | `dump_map(save, …)`: copy the save, run a headless server on the copy, stdin-inject one `/c` dump (sent twice — the server demands confirmation), emit resources/trees/rocks/water/crash-site/built-entities/research as JSON. `assert_pristine` proves the live workdir never saw a command and runs vanilla + Space Age DLC mods only |
| `memscan.py` | cheat-engine-style differential scanning over `/proc/<pid>/mem`. `PoseSensor`: locks the player's MapPosition (int32 fixed-point, tiles×256) in ~32 s/14 passes; absolute `expect` cross-check rejects mirrors living in other coordinate frames. `CountSensor`: locks an inventory stack count via controlled mining bursts (~95 s); an expected-range prior rejects lifetime-statistics counters. Reads are single preads (µs). `walk_to`: closed-loop WASD |
| `nav.py` | `Navigator`: A* over the oracle's obstacle grid (water/trees/rocks/debris, padded), waypoint following with memory-read progress, stuck detection → sidestep → replan |
| `pilot.py` | mid-level primitives: settle, approach-within-reach, mine-at-center, UPS-aware duration scaling (`calibrate_time_scale` from measured walk speed) |
| `mapvision.py` | resource patches from the in-game map view: color segmentation keyed by the game's own prototype `map_colors`, px/tile self-calibrated by walking a measured distance and FFT-phase-correlating the map shift (numpy/scipy only) |
| `mission_first_plates.py` | the vertical-slice mission (below) |
| `vncview.py` / `record.py` | spectator VNC (view-only during missions!) and ffmpeg x11grab capture |

## Verified working (live, on the real game)

- Boot → verified intro dismissal; oracle dump; pose lock (32 s, sub-tile,
  survives the whole session); UPS calibration; A* navigation to targets;
  resource mining with on-screen confirmation; **memory-verified mining**
  (count sensor); crafting via the search dialog with **memory-verified
  ingredient consumption** (stone 8→3); map-vision module (unit-level).
- `assert_pristine` passes after every run: no commands, vanilla+DLC only.

## Open at time of writing

- Placement lands but with intermittent cursor scatter (several tiles) under
  software rendering; current design stops trusting the cursor entirely:
  place best-effort, then read the furnace's exact coordinates from the next
  **autosave via the oracle** (the wood/ore gathering trip hides the 2-minute
  autosave cadence), and feed at the confirmed position. First full
  plates-smelted verdict still pending.
- Feeding (held-stack ctrl-click fast transfer) is not yet independently
  verified; the final oracle verdict covers it indirectly.

## Hard-won lessons (each cost a failed run)

1. **The game samples its cursor per frame.** At llvmpipe frame times
   (50–100 ms), warp-then-click registers at the *previous* cursor position.
   Dwell > 2 frame times before every press (`driver.click`).
2. **A shared VNC viewer fights the bot's cursor.** The spectator's idle
   pointer re-asserts itself mid-sequence. Mission VNC must be `-viewonly`.
3. **Escape cancels, E closes.** Closing an inventory with Escape returns the
   held stack; closing with E keeps it on the cursor.
4. **Crafted items merge into existing stacks.** The freeplay start already
   includes a stone furnace; "the new item is in the last slot" is false.
   Identify stacks by *behavior* (placement preview) or by oracle, not index.
5. **Movement filters can't catch coordinate-frame mirrors** (chart/render
   space): validate scan winners against an absolute expectation.
6. **Rise-on-mine + frozen-on-idle also matches lifetime statistics
   counters**: validate count-sensor winners against an expected stack range.
7. **Open-loop timing fails under UPS jitter** (second game instance, ffmpeg,
   scans): scale durations by measured walk speed, and prefer closed loops
   on memory counts over durations everywhere it matters.
8. **Stale X servers poison later runs**: a leaked Xvfb keeps old windows and
   focus; the driver refuses to join a display it didn't create.
9. **The freeplay intro swallows input until the world renders**: readiness
   and dialog dismissal must be pixel-verified, not log/timer-based.

## Achievement-safety audit trail

Per run: the workdir is fresh; the game binary is the unmodified store path;
mods = base + official DLC; every input is an X event; memory is only ever
*read*; oracle commands touch only copies; `assert_pristine` greps every log
for the command-refusal/usage markers Factorio emits and fails the run on any
hit. The original save file's bytes are asserted untouched by oracle runs.

## Next

- **Symbol-based addressing**: the ELF ships a full `.symtab` (191 k symbols,
  no DWARF). Plan: resolve a named static (e.g. the `GlobalContext`
  singletons), discover a pointer chain to the already-scanned player/
  inventory structures once, persist the offsets, and re-lock in milliseconds
  per session instead of 32–95 s scans; chains also survive save reloads.
- Verified feeding (furnace inventory deltas via a second count sensor or the
  next autosave oracle checkpoint).
- Scale the mission graph toward the LP research plan: burner drills, power,
  labs, science — reusing `factorio_bot`'s solver/LP/blueprints for strategy
  and the autosave-oracle checkpoint pattern for ground truth.
