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
| `mission.py` | the mission IR: steps with their `require`/`expect` conditions as data, tri-state verification (pass / fail / **unknown**), JSON round trip |
| `engine.py` | the executor: observe, act, observe, verify; observed deltas, bounded retries, a JSONL journal and resume |
| `compiler.py` | plan -> mission: ground allocation, hand-craft resolution against the real recipe tree, module building from the solver/layout/LP, the milestone sequence M1..M10 |
| `simworld.py` | the offline model: the same backend protocol, built from the prototype data, so a mission can be executed in minutes instead of hours (logistics idealised - see `SPEEDRUN.md`) |
| `actions.py` | the live backend: every action primitive as an input sequence plus a memory read-back |
| `speedrun.py` | the driver: `compile` / `describe` / `sim` / `live`, with `--resume` off the journal |
| `mission_first_plates.py` | the original hand-written vertical-slice mission (superseded by the compiler, kept as the reference for the GUI flows it proved) |
| `vncview.py` / `record.py` | spectator VNC (view-only during missions!) and ffmpeg x11grab capture |
| `fastinput.py` | `XInput`: persistent python-xlib XTEST connection (0.015 ms/event vs 16.8 ms per xdotool subprocess); `FrameBuffer`: mmap frame grabs from Xvfb `-fbdir` (XWD) in ~2 ms |
| `elfsym.py` | pure-python ELF `.symtab` reader (191k symbols, PIE load-base from maps); finding: no static tick global — game state is heap objects, identifiable by vtable symbols |
| `ticksensor.py` | locks the game tick counter (int32, +1/tick) by differential scan with an ESC-pause discriminator (sim freezes, rendering does not), ~11 s; `wait(tick)` spins the last 2 ticks |
| `poselock.py` | tick-exact lock of the authoritative int32 MapPosition: survivors must satisfy delta == ticks x step (±2/256) over tick-counter-measured hold intervals; ~10 s |
| `tracer.py` / `traceana.py` | software watchpoint: >5 kHz change-only poll of (tick, x, y) + key-event timestamps; analysis in ticks (latency, per-tick steps, jitter) |
| `flowvision.py` | OpenCV ground truth: cv2.phaseCorrelate consensus over 4 sub-windows (character + GUI excluded), px/tile least squares |
| `octile.py` | time-optimal 8-direction leg planning with exact integer tick counts; supercover LOS smoothing of A* paths |
| `tickmover.py` | `TickMover.goto`: octile legs executed by switching XTEST key sets at tick boundaries, chained without stopping, tap-corrected to ~0.05 tile; A* + smoothing over the oracle grid; closed-loop pose-readback fallback when tick bursts are detected; opt-in backend for `Navigator` |
| `lab.py` / `labctl.py` | dev tool: one booted session served over a UNIX socket for iterative measurement without 2-minute reboots |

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
10. **"Tracks every commanded walk" does not prove a variable is the
    position.** A float32 pair survived all 14 differential-scan passes
    (directional moves, idle freezes, axis independence) and still froze
    mid-hold — some follower/scratch variable. The only filter that pins the
    simulation's own MapPosition is tick exactness: delta == ticks x step
    within ±2/256 over an interval measured on the tick counter.
11. **The simulation is exactly deterministic in ticks — exploit it.**
    Per-tick steps are integer fixed-point (38/256 cardinal, 27/256 per-axis
    diagonal), press/release latency is a constant 1 tick each at 60 fps, so
    an N-tick hold displaces exactly N x step. Key timing must come from the
    game's tick counter, never wall clocks: xdotool alone costs one tick per
    event (16.8 ms); a persistent XTEST connection costs 15 µs.
12. **Ground truth needs a save with the player in it.** Freeplay spawns the
    crash site on first player join; a `--create` master has no player and no
    crash site — dump the oracle from a live autosave. And collision
    footprints need bounding boxes, not center points (a big-rock spans 3
    cells; point+pad grids let the mover wedge on "free" cells).
13. **Cell-quantized boxes block both too much and too little.** The
    character's center can legitimately sit in a cell the grid marks blocked
    (the box covers only a sliver of it); snap A* start/goal to the nearest
    free cell or the planner strands itself on a straight-line fallback into
    the real obstacle.
14. **Host stalls make tick bursts, not slow ticks.** CPU contention cannot
    push an early-game sim below 60 UPS (sub-ms ticks); SIGSTOP-style stalls
    make it catch up several ticks per resume, and no input can land on a
    chosen tick inside a burst — the burst quantum is the accuracy floor.
    Detect it (leg issue lag) and finish closed-loop on pose readback.
15. **Keep heavy vision out of the control loop.** One inline phaseCorrelate
    warmup cost 8 ticks of release lateness and GIL-starved the tracer into
    undercounting. Sample frames in a background thread; judge holds by
    displacement (exact fixed point), not by a starved poller.
16. **Enemies are live actors.** A character parked near a nest for a few
    minutes of experiments gets killed, and the defeat dialog pauses the
    simulation (every sensor freezes). Keep clear of nests during long runs.

17. **The engine's own data model beats reconstructing one** (see
    live/WALKMEM.md). Tiles, collision masks, and entity buckets are plain
    structures reachable from one breakpoint-harvested `Surface*`; a tile
    walkability query is ~1 µs vs a multi-second oracle round trip. Decode
    the engine's test (mask AND, flag byte stripped) rather than inventing
    semantics — 100 % oracle agreement came from copying its code path
    exactly.
18. **Hardware EXECUTE breakpoints are cheap, one-shot pointer harvesters.**
    x86 exec breakpoints fault before the instruction, so entry registers
    hold the C++ `this`/args; disable on first hit (no RF dance, no code
    writes). Cost: ~36 µs thread stop, ~1.5 UPS dip for the ~2 s window,
    zero residue. Don't trust harvested *argument* values to identify the
    caller you wanted (any caller trips it first) — derive semantic values
    (the character's mask) from named data instead.
19. **Cache symbol-relative offsets, harvest only true heap pointers.**
    Everything static re-resolves from a per-build json in ~1.4 ms (vs
    224 ms symtab parse, vs the old 32–95 s memory scans); only the one
    heap pointer needs the live game.

## Achievement-safety audit trail

Per run: the workdir is fresh; the game binary is the unmodified store path;
mods = base + official DLC; every input is an X event; memory is only ever
*read*; oracle commands touch only copies; `assert_pristine` greps every log
for the command-refusal/usage markers Factorio emits and fails the run on any
hit. The original save file's bytes are asserted untouched by oracle runs.

19. **The character has collision, including against its own build site.**
    Walking exactly to a target tile and then clicking it places nothing:
    the read-back reported "found character instead" on the first live run
    of a compiled mission. Every action that hovers a tile now stands off
    by a couple of tiles plus half the footprint.
20. **2.0 gates the early game behind trigger technologies, and they cannot
    be queued.** Producing 50 iron plates unlocks steam power (pipes,
    boiler, engine, offshore pump); 10 copper plates unlock electronics
    (circuits, poles, inserters, the lab); crafting a lab unlocks the red
    science pack; a pumpjack touching crude unlocks oil processing. A
    mission has to *do the thing* and then wait for the technology, which
    is now how the compiler emits them.
21. **`construction-robotics` costs blue science.** The blueprint shortcut
    gate found in R4 is therefore not an early-game gate at all: nothing
    blueprint-scale can happen before chemical science, so the whole
    mid-game is hand-placed (which R3 says is fine at 99%).
22. **A shared item pool needs bounded buffers or the fastest consumer
    starves everything.** In the offline model, machines that drew straight
    from the pool left 24 000 spare circuits and one iron plate, and blue
    science never flowed. Inserters topping up four recipes' worth per
    machine - and only while powered - reproduce the real behaviour.

23. **Close the inventory, then let the cursor settle before clicking.**
    A placement click issued right after the inventory closes registers at
    the slot the pointer was on, not the target: the item is consumed and
    the building appears next to the character. Park the cursor on the
    target, wait ~0.8 s (several llvmpipe frames), *then* press.
24. **Do not assert a direction on an entity that has none.** A wooden
    chest's class stores no direction, so the reader returns None and the
    engine reports the step *unverified* rather than passing it - correct
    behaviour that shows up as a false alarm if the mission asks for
    `direction=0` on everything.

## Next

- **Symbol-based addressing**: the ELF ships a full `.symtab` (191 k symbols,
  no DWARF). Plan: resolve a named static (e.g. the `GlobalContext`
  singletons), discover a pointer chain to the already-scanned player/
  inventory structures once, persist the offsets, and re-lock in milliseconds
  per session instead of 32–95 s scans; chains also survive save reloads.
- Verified feeding: the entity-inventory decode is in (`State.entity_contents`),
  but it has not been checked against the oracle on a fed furnace yet (R13).
- ~~Scale the mission graph toward the LP research plan~~ — done by the
  compiler (`live/SPEEDRUN.md`); what remains is calibrating the four GUI
  primitives it cannot yet prove live, routing fluids in the layout engine,
  and a supervisor for multi-hour runs.
