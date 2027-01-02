# Progress: the live run towards a rocket, one milestone per session

Hand-over file. Each session moves the furthest milestone reached **live** forward by one
(or removes the blocker in front of it), records the run, and updates this file. A
milestone counts only when a real run's `report.json` lists it in `milestones_reached`
and the checks behind it read game state. Companion docs: `live/ROADMAP.md` (what each
milestone needs), `live/SPEEDRUN.md` (the engine), `live/DESIGN.md` (lessons).

Last updated: 2027-01-01 (GUI run resumed from M3: death and nests, the console during an autosave; stops at m5-0895-walk, 873/8058; see "GUI run resumed, 2027-01-01"). Earlier: 2026-12-14 (campaign C4 iter 13: the hands' plates come from belted columns of their own, sim M5 passes on the real map, live run from the 222-step checkpoint; iter 12: live M5 2818/5941 from a mid-M5 checkpoint at x10,
stopped at m5-2819-wait, the bus chest nothing feeds live; see "Campaign C4 iter 12"). Earlier: 2026-12-14 (campaign C4 iter 11: live M5 1550/5941 from the M3 checkpoint at x10,
stopped at m5-1551-recipe; see "Campaign C4 iter 11"). Earlier: 2026-12-14 (branch `agy/reactive`: added `live/awaiting.py` wait primitives + `WaitLog`, `timed_sleep` timing seam + report `waits` summary + `[boot]` phase timings, and reactive boot readiness with exact-constant fallbacks for Xvfb, `wait_loaded`, and post-boot tick settle; offline-tested with fakes, live verification pending — see `live/REACTIVE.md`). Prior: 2026-12-13 (session 8, branch `sim-calibration`: the simulator's clock calibrated
against 9 live runs, held-out M1-M3 within -11..+7.7 %, gated in the fast suite; one fresh
live `--through M3` run, M3 at tick 165830; `live/CALIBRATION.md`. Session 7: a rocket launched **in the simulator** on the model map,
default compiler, game time 61412 s; an LP build-order planner behind `--planner lp`. Sim only:
the furthest milestone reached live is unchanged, M5 still stops at m5-0381-wait).

## GUI run resumed, 2027-01-01: biters, the console during an autosave, and where it stands

Furthest milestone reached live is still **M3**. The GUI run (`live/speedrun.py run --through M6
--fast 10 --from-checkpoint M3-run-20261231-142220`) now stops at **m5-0895-walk**, 873 of 8058
steps verified (M5 + M6 plan), game tick 1806393.

| run | from | result | why it stopped |
|---|---|---|---|
| run-20270101-103430 | M3 checkpoint | 710 steps, crash at m5-0718 | a small biter killed the character at (-164, 137); `pose read failed: [Errno 5]` |
| run-20270101-190121 part 1 | M3 checkpoint, nests of the run above (`--enemies-from`) | 753 steps, stopped at m5-0782-wait | a speed command typed during an autosave opened the map; nothing moved after m5-0779 |
| run-20270101-190121 part 2 | its own autosave (same run directory) | 873 steps, stopped at m5-0895-walk | walk target 1.7-1.9 tiles from the nearest cell the navigator calls free, tolerance 1.0 |

What was found and fixed (each with a live A/B from an autosave):

- **Death** (m5-0718): the controller's `Character*` reads `0xbadc0de` or null once the character
  is dead. That is now `CharacterDead`, a fatal stop with the place in `stop_reason`, not a crash.
- **Nests**: an enemy expansion had settled 32-38 tiles from the plan's south-west coal patch
  after the map was read (the fresh map's nearest nest was 160 tiles away). The autosave dump now
  lists nests, the compiler keeps 64 tiles clear of them (the power row's coal comes from the
  east patch), and a walk within 48 tiles of one is refused.
- **Console during an autosave** (m5-0779): text and Return typed while a save blocks the game are
  kept and read as controls after the line has closed: M opened the map, E the ghost-cursor
  picker. Return now waits for a running tick, and the map is seen (`remote`) and Escaped.
- **False accept** (m5-0781): an insert that never happened was accepted because the furnace held
  old plates. Inserts are never accepted on a re-observation now.
- **Oracle port**: every save-copy server used UDP 34997; next to other runs the research reads
  failed (`factorio exited early (code 1)`). Each server gets a free port.

**Current blocker, m5-0895-walk** (not fixed): the plan walks to (107.6, -15.64) to chop the tree
at (107.19, -17.19). That spot is inside the collision box of another tree (107.31, -15.38), which
the compiler allows ("trees do not count"). The navigator blocks a whole cell for any sliver of a
tree's box and never stops on a belt, and the plan had just laid belts at (108..114, -16.5): the
nearest cell it calls free is (108, -18), 1.7-1.9 tiles from the target, and the walk's tolerance
is 1.0. From there the tree to chop is 1.1 tiles away, in reach: the walk fails on a proxy.
Evidence: run.log from 21:46:37, autosaves in the run directory. Next step: either a sub-cell
stand point in the navigator (free if the character's own box clears every obstacle box) or a
walk whose check is "the next action's target is in reach"; A/B on `_autosave3.zip` of the run.

Not handled at all: biters attacking the base (pollution), and a nest that settles beside a site
that is already built (the guard stops the run cleanly, it does not replan). The design for
both, with the measurements behind it, is `live/DEFENSE.md`: replan inside the run for nests,
turrets compiled ahead of the M5 polluters for attacks. Nothing of it is built yet.

The host ran at load 50-150 on 20 cores during these runs (other jobs): part 1 made 2-5 steps a
minute, part 2 about 10.

## LAN bot (branch `lan-bot`, 2026-12-15): the same mission over the network, no window

A protocol-only client (`live/netclient.py`) plays the compiled mission on a pristine headless
server bound to the LAN address; the world is read back from the server's memory
(`live/netstate.py`). Commands and findings: `live/LAN.md`, wire layouts: `live/LAN_VERBS.md`
and `live/PROTOCOL.md`, run it with `python -m live.lan run --through M3`.

Furthest milestone reached by a real LAN run: see the table; reports are kept under
`~/.hermes/cache/scratch/fbot-lan/reports/` (not committed).

| run | through | result | game ticks (M1 / M2 / M3) | recoveries | pristine |
|---|---|---|---|---|---|
| r1 | M1 | 24/24 steps | 8517 | 0 | yes |
| r15 (fresh map, seed 424242) | M3 | 221/221 steps, M1+M2+M3 | 8426 / 44502 / 177867 | 0 | yes |
| r19..r25 (a chain of resumes, `--resume-from`, one fix between each) | M5 | **not reached**: 2210/3130 steps verified, stopped at `m5-2211-wait` (waits 30 min for 24 iron plates the unpowered line cannot make) | M3 at 177867 | 0 / 1 / 12 / 5 / 0 per run (benign: furnaces already full) | yes |
| r26-m5 (resumed from r25-m5 with power repair, commit `fda13c8`) | M5 | **not reached**: 2210/3130 steps verified, stopped at `m5-2211-wait` (42/42 poles placed bridging 2->1 network + 25 unpowered consumers; 2 boiler top-ups burned last 26 coal; chest still held 0/24 iron plates after 4 recoveries, 9027s / 541314 ticks) | M3 (carried from r25) | 4 | yes |
| r16 (from the M3 checkpoint of r15) | M5 | **not reached**: 591/3130 steps verified, stopped at m5-0592-wait by the operator (disk below the 8 GB floor, not a failure) | - | 1 (m5-0397, a tree already felled) | yes |

The GUI bot's best ticks for comparison: 10449 / 50163 / 165931 (it ran at the same game speed).

Verbs proven on a real server (each read back in server memory): walk (tick-exact), mine (tree,
ore, a placed building), craft, hold an item, place with direction, insert (whole stack and an
exact count), take, rotate, research (started and confirmed from the autosave), plus the
set-recipe and launch verbs are written but not yet exercised. See the table in `live/LAN.md`.

Next blocker (see "The M5 plan's logistics" below): none from the bot's side; the plan. M5 is 2500 steps of mostly game-time waits (about 5 verified steps a
minute at game speed 1, so roughly 8 hours); the GUI bot's furthest step was m5-0456 and it
stopped at m5-0381-wait, which this run passed. Resume with
`python -m live.lan run --through M5 --from-checkpoint <checkpoints>/M3-r15 --workdir <new dir>`
when the disk has room (it keeps about 40 MB per run, the host's free space is what ran out).

### The M5 stall (2026-12-15, branch `lan-m5-stall`)

Two runs (r17-m5, r18-m5) stopped at 700/3130 on `m5-0701-insert` (72 copper cable). Cause: that insert is
72 `DropItem` actions in one closure; the server's heartbeat carrying them is larger than one datagram and
arrives in fragments (508 + 250 bytes), which the client dropped; it then asked for the same sequence
number every tick until the server's history had moved past it and it dropped the peer. Fixed by
reassembling fragments (`netproto.Reassembler`, fixture-driven tests, a live `-m game` test) and by
noticing dead sessions (the server tick standing still for 10 s ends the session; `NetSession` joins
again; the engine retries a `SessionLost` after the rejoin). Details and evidence: `live/PROTOCOL.md` 9.1.

Next blockers found by the same run and fixed with evidence first:
- `m5-0848` walk failed 1.58 > 1.5: the target was blocked, the aim point 1.37 away, the walker stopped 0.2
  short of it. `LiveNav` now asks the mover for `tol - gap` at an aim point.
- `m5-0856` walk failed 1.70 > 1.5: the game data says every tree is 1x1, so a thicket blocked whole tiles
  and the nearest free cell was too far. `live/lan.building_size` hands the grid sizes only for buildable
  things; trees and rocks use livenav's per-class boxes.
- `python -m live.lan run --resume-from RUN` continues a run from its newest autosave (journal rolled back
  to the save), which makes each fix cost minutes instead of an hour.
- `crc.bin` in each run directory: (tick, server state hash) per tick, a determinism oracle.

- `m5-1255-wait`: the plan feeds its first boiler by hand a few times and then assumes a coal loop;
  nothing routes coal, so the boiler ran dry and eight assemblers stood still. `NetBackend.power_guard`
  fuels a dry boiler from the coal in hand (before steps once a minute, and after a failed attempt); the
  report counts these as `deviations.power_topups`.
- `m5-1374-seed` and `m5-1591-seed`: the insert into a furnace beside a tree went nowhere. The pointer
  selects the entity whose *selection box* is under it; a tree's is 1.8 x 2.8 and reaches 2.2 tiles up, a
  furnace's is 1.6 wide. `live/selbox.py` (boxes from the game's data dump, `tools/selection_boxes.py`)
  picks a point inside the wanted box that no other box covers. Confirmed live: centre fails, the
  uncovered point inserts.
- `m5-1379`: a long-handed inserter site overlapped by a tree's collision box (0.8 wide) the plan never
  cleared; `do_place` now mines the trees and rocks that overlap its footprint.

### The M5 plan's logistics (the next blocker, found at m5-2211, 2026-12-15)

The compiled mission itself says `layout_gaps: labs, mining-coal, mining-copper-ore, mining-iron-ore,
power` ("logistics not routed, will not flow live"). Step `m5-2211-wait` waits up to 30 minutes for 24
iron plates in the chest at (-30.5, -40.5), the end of an iron line the plan has built (16 electric
drills on the iron patch, 12 furnaces, 163 belts, 38 inserters). Read from the server's memory at that
step: the chest holds 100 coal and no plate; every furnace holds the one seed ore and no fuel; the
power poles form 12 separate groups, and only 5 of 58 are connected to the steam engines (a pole graph
with the small pole's 7.5-tile wire reach), so 25 of the 26 drills and all 50 inserters in range are
unpowered. The plan's pole chain from the plant to the patch and the furnace column is missing. This is
the compiler's layout, not the bot: nothing the executor does fixes it without placing poles the plan
never asked for. Next step: route the poles (and then belts and fuel) in the compiler, or add an
executor repair that bridges pole groups with the poles in hand (the character held 36).

**`r26-m5` result (2026-12-15, PR #45 `fda13c8`):** Resumed from `r25-m5` (`_autosave3.zip`, 2210/3130
verified, tick 1015203). `power_repair` worked: crafted 40 small electric poles (2 in hand) and placed
all 42 planned poles in ~3.8 min (21:29:56–21:33:43), merging 2 pole groups into 1 network and covering
all 25 previously unpowered consumers (`deviations.power_repairs`: 42/42 placed, `groups_after: 1`,
`unjoined: []`). Still stopped at `m5-2211-wait` after 4 recoveries (9027.4 s wall, 541,314 game ticks,
last tick 1,556,761, pristine):
- After placing the last pole at `(105.5, -21.5)`, `before_wait` stayed far from `(-30.5, -40.5)`, so
  attempt 1 timed out with `no entity within 0.6 of (-30.5, -40.5)` until recovery 1 walked back to
  `m5-2210-walk`.
- On recovery 1 the boiler at `(-33.0, -27.5)` was dry; `power_guard` fed 20 coal (22:00:21) and 6 coal
  (22:18:25), exhausting inventory (`0 coal` from 22:26:26 onward). Even with power wired and 26 coal
  burned, `wooden-chest` at `(-30.5, -40.5)` still held `iron-plate=0<24` (the furnace line has no fuel
  and the boiler has no automated coal feed; `layout_gaps` still lists coal/ore/power routing).

What cost the time, so it is not rediscovered:
- the client's heartbeat thread shares the GIL with the bot; heavy Python work stalls it, the
  server skips ticks, and repeated stalls end in a **skip storm** and a drop. The client now
  detects a storm and `NetSession` joins again (the character and inventory are kept);
- an action in a closure the server skipped is dropped silently. `NetSession.flush` waits for
  the server's echo of every action; the echo counter must ignore the actions the server writes
  under our player (`StopMovementInTheNextTick`), or it returns early (that bug looked like
  flaky pick-ups for an hour);
- `ClientItemStackLocation`'s u64 is the id of the stack's extra-data object (a science pack's
  durability): 0 for ordinary items, `ServerState.slot_extra_id` for the rest;
- an offshore pump is only placed with a direction the water allows;
- resuming from a checkpoint whose journal runs ahead of the save replays steps against a
  world that does not have them yet; resume through `--from-checkpoint`, never by hand.

## AZ against the real server (branch `az-real`, 2026-12-15): see `docs/AZ-REAL.md`

`az/real/` plays macro actions of the AZ harness on real headless servers (the LAN bot) and
learns from real returns; the simulator is only a search surrogate corrected by real
transitions. Measured on this host: the compiler's M3 takes **2762 s** on a real server (SimWorld
says 2000), run-to-run std 6 s with one +125 s tail event in eight runs; restarting a server
from a checkpoint costs 4.3 s; fast mode (`game.speed` through RCON) is flagged non-pristine and
only x2/x4 are usable. Real pristine numbers for the scripted reference plan: 1681 s.
Next blocker: M5 needs a macro-world (belts, inserters, assemblers) and the research-confirm wait
(about 57 s per queued technology) shortened; see the "unverified" list in the doc.

## The default command

```sh
cd ~/src/factorio-bot
export PATH=/run/current-system/sw/bin:$HOME/.nix-profile/bin:$PATH
# before: no game of ours may be running, and >10 GB free
ps -eo pid,etime,comm | grep -E 'factorio|Xvfb'; df -h /home
FBOT_RUNS=$HOME/.hermes/cache/scratch/fbot/runs \
  nix-shell -p "python3.withPackages(p:[p.numpy p.scipy p.xlib p.pytest])" \
  --run 'python live/speedrun.py'
```

(`./speedrun` at the repo root is the same command with the nix-shell wrapped around it.)
No arguments: fresh seed-424242 map, private Xvfb, supervised run towards the launch,
recorded. OpenCV is **not** in that environment on purpose - the default path must not
need it. Outputs: the run directory `$FBOT_RUNS/run-<stamp>/` (`run.log`, `report.json`,
`journal.jsonl`, autosaves) and `~/Videos/factorio-speedrun/run-<stamp>/` (`run.mp4`,
`run.srt`, `report.json`; one video only, and only the newest 5 run directories are kept).
`--no-video` turns the recording off (and the live HLS view with it; `--no-stream` turns off only the view, README "Watching a run live");
`--vision-check` (or `FBOT_VISION_CHECK=1`) adds the OpenCV cross-check and needs
`p.opencv4` in the shell **and** `env -u LD_LIBRARY_PATH` (see "Environment traps").

`--through M3` stops after the third milestone (about 45 min); the default goes on to M10.
`--fast N` (off by default) runs the game at `game.speed=N` through the console. That disables
achievements for the run's game, and the report says `fast: N`, `pristine: false`. `--fast 10
--through M3` takes about 16 min. See `live/FAST.md`, and never use it for a pristine run.
A run takes hours; start it with `nohup setsid ... &` and poll `run.log`. Run it from a
copy of the tree (`rsync` to a scratch dir) if you intend to edit the code meanwhile.
When it ends, confirm nothing of ours is left: `ps -eo pid,etime,comm | grep -E 'factorio|Xvfb'`.

## Milestones

Compiled order is M1, M2, M3, M5, M6, M7, M8, M4, M9, M10, derived from the game's requirement
graph by `live/goals.py` (`python -m live.goals` prints the edges and why; `live/ROADMAP.md`
section 6). The second column is the goal's exit predicate: what must be true, not how.
"Steps" are from the mission compiled against the real seed-424242 map (10051 in all).

| M | goal: exit predicate | steps | reached live? | run id | game tick | video |
|---|---|---|---|---|---|---|
| M0 | read-only state API (inventory, entities, pose, tick; now also GUI type and cursor stack) | - | yes (sensor, not a mission stage) | - | - | - |
| M1 | every action primitive verified once by read-back; a machine set to iron plates, >= 8 plates held | 24 | **yes** | run-20261212-010025 | 10449 | `~/Videos/factorio-speedrun/run-20261212-010025/run.mp4` |
| M2 | first plates unattended: a mining drill built, >= 100 iron plates held | 39 | **yes** (0 recoveries) | run-20261212-010025 | 50163 | same file as M1 |
| M3 | an electric generator and a lab built; `automation` and `electric-mining-drill` researched | 211 | **yes** (0 recoveries, twice) | run-20261212-102914 (best); run-20261212-081851 (first) | 165931 (first run: 281760) | `~/Videos/factorio-speedrun/run-20261212-102914/run.mp4` |
| M5 | a machine set to red packs; red packs at >= 85% of plan over 10 min | 2118 | no (furthest: step m5-0381, 380 steps verified) | run-20261212-165128 (resumed from run-20261212-112517) | | |
| M6 | a machine set to green packs; green packs at >= 85% of plan over 30 min | 1035 | no | | | |
| M7 | `oil-processing` researched; plastic and sulfur at >= 85% of what blue at plan needs | 163 | no | | | |
| M8 | a machine set to blue packs; blue packs at >= 85% of plan over 10 min | 6276 | no | | | |
| M4 | `import-string` shortcut unlocked (derived: needs `construction-robotics`, i.e. blue packs, so after M8); a roboport; a construction robot; 50 stamped entities built | 7 | no | | | |
| M9 | `rocket-silo` researched; the silo or its bill of materials held | 228 | no | | | |
| M10 | >= 1 rocket launched | 14 | no | | | |

M2 was reached twice on 2026-12-12, from two fresh maps: run-20261212-010025 (the default
command, table above) and run-20261212-011923 (`--through M2 --vision-check`; M1 at tick
11138, M2 at tick 52060). Earlier M1 runs for comparison: run-20261211-154901 reached M1 at tick 23732 (it spent
15 s per placement, insert and take on a pointer stall, fixed below).

## Sensing: what comes from memory, and what does not (yet)

Owner's rule: memory first; OpenCV is optional ground truth.

| fact | source today | evidence |
|---|---|---|
| tick, pose, inventory (with slots), entities, recipes, entity contents, burner fuel | memory (`live/state.py`, `live/sensors.py`) | `live/STATE.md`, R1/R2 |
| **which GUI is open** (none / character screen / a machine / production ...) | **memory, new**: `*(CharacterController+0x48)` = the game's `gui_type`; `*(Targeter+0x58)` = the GUI object, whose class names it | `live/runs/m2/gui-memory.json`; self-tested at every boot (`live/gui.selftest`) |
| **game menu or technology screen up** | memory says "no opened GUI" and the **tick is frozen**; which of the two it is comes from the pixel classifier (`live/driver.classify_gui`, no OpenCV) | same file: both read gui_type 0 at 0.0 UPS |
| **the stack on the cursor** ("in hand") | **memory, new**: `Character+0x4D8`, one ItemStack | same file, three items |
| a recipe/technology search shows a result | pixels (`GameSession.slot_filled`, ImageMagick probe; no OpenCV). Not in memory as far as we know; the *outcome* (inventory delta, recipe field) is verified from memory | `live/actions.py` do_craft / do_set_recipe |
| research state, production statistics, launch count | the oracle on a copy of the newest autosave (about 2 min latency) | `live/actions.AutosaveResearch` |
| entity status (working / no fuel / ...) | **not available**: computed by the game, not stored (R2) | `live/ROADMAP.md` |
| blueprint ghosts | **not available** from memory (R4); only the oracle sees them | `live/ROADMAP.md` |

Nothing on the default path imports `cv2`. The pixel sensing that remains is plain
ImageMagick probes; if one of those facts ever needs real vision, that step - and only
that step - should require OpenCV and fail with a clear message without it.

## Environment traps (cost time once, written down so they do not again)

- The ambient `LD_LIBRARY_PATH` (an old alsa-lib) breaks the full nix ffmpeg **and**
  `import cv2` ("GLIBC_2.43 not found"). `live/video.py` strips it for ffmpeg; run anything
  that needs OpenCV with `env -u LD_LIBRARY_PATH`.
- `ruff format .` also walks `.claude/worktrees/`; use `ruff format --exclude .claude .`.
- `ps ... | grep '[X]vfb'` over full command lines matches agent sessions whose prompt
  contains the word; match on `comm` instead (see the default command).
- `xdotool mousemove --sync` to the pointer's current position blocks for 15 s.

## Session 1 (2026-12-12)

Starting point: furthest milestone M1; run-20261211-154901 stopped at `m2-0055-smelter`,
"GUI never reached state 'window' (now 'world')".

1. **Recording** (`live/video.py`, commit `290de5f`): on by default, separate niced
   capture process reading Xvfb's screen file, H.264 at 10 fps capped near 1 Mbit/s,
   status line burned in (run id, tick, milestone, step) plus `run.srt`, a time-lapse of
   about a minute per milestone, `report.json` copied beside them, 15 GB retention that
   never deletes the best run of a milestone.
2. **Reproduced** with the default command: run-20261212-003245 died at `m1-0006-insert`
   with the same error (video: `~/Videos/factorio-speedrun/run-20261212-003245/run.mp4`).
3. **Cause** (measured, `live/runs/m2/gui-probes-tooltip.json`): `clear_hand()` parked the
   pointer on the research panel; the panel's tooltip covers (760, 177), one of the two
   pixels `classify_gui()` read for an open window. The open character screen read as
   "world", and each retry pressed E again - closing the screen, then reopening it.
4. **Fix** (commit `c5030a1`): GUI state and the cursor stack now come from memory (table
   above). `hold()` is proven by the cursor stack, `clear_hand()` presses Q only when
   something is held and rests the pointer on the minimap, a GUI that does not open is
   answered by returning to the world view (read back) rather than by another E, and
   `recover()` ends in a state memory confirms. The pixel classifier (boot only now)
   takes 2 of 3 title probes. Tests: `tests/test_gui.py`, `tests/test_gui_state.py`
   (`test_a_tooltip_over_one_probe_does_not_change_the_state` fails on the old
   classifier), `tests/test_actions.py`, `tests/test_state.py`.
5. **Second blocker, same failure family**: "no stone-furnace in the inventory" on a game
   saved with the stack in hand. The cursor stack is not in the inventory array; `hold()`
   now uses a stack that is already in hand.
6. **Speed**: `xdotool mousemove --sync` to the spot the pointer is already on waits 15 s.
   Every placement, insert and take did that. Measured in the lab: placement 19 s -> 4 s,
   insert 20 s -> 4 s. M1 went from tick 23732 to tick 10449.

7. **Not the same click four times** (commit `14947de`): from the third attempt on,
   `recover()` refocuses the window and walks to another side of the target before the
   next try; the supervisor's recoveries use that escalated form and say so in the report.
8. **Result**: run-20261212-010025 (default command, fresh map, no OpenCV installed)
   reached **M2 at tick 50163 with 0 recoveries** (M1 at tick 10449): the M2 checkpoint
   read `iron-plate=107>=100` from memory. Report:
   `~/.hermes/cache/scratch/fbot/runs/run-20261212-010025/report.json`; video (20 min,
   83 MB, 0 dropped frames) and 2-minute time-lapse under
   `~/Videos/factorio-speedrun/run-20261212-010025/`.
9. **`--vision-check`** (`live/visioncheck.py`, commit `f980a28`): OpenCV as a witness for
   four facts - GUI open/closed, entity appeared at the placed tile, character moved as
   far as the screen scrolled, inventory slot occupancy. Tried live on a
   second full run, run-20261212-011923 (`--through M2 --vision-check`, OpenCV installed):
   M2 again (63/63 steps, 0 recoveries, tick 52060), and **78 agreements, 0 disagreements,
   19 unknown** - GUI 46/0/0, inventory slots 21/0/5, placements 8/0/2, pose 3/0/12 (most
   walks are longer than two overlapping frames, which is "unknown", never a guess).
   Tests: 776 pass without OpenCV (50 skipped, all `importorskip("cv2")`), 826 with.

## Session 2 (2026-12-12, later the same night): the M3 blockers

Starting point: furthest milestone M2; run-20261212-010025 stopped at `m3-0090-power`,
the game answering "Cannot build on Sand" to the offshore pump.

1. **The pump site (planner bug).** The game's rule, from the prototype's
   `tile_buildability_rules` and confirmed through the oracle
   (`surface.can_place_entity` for every tile and direction of a 27x41 window on a save
   copy; `tests/data/offshore-pump-rule-2.0.77.json`): the pump stands on a ground tile and
   **all six tiles of the 3-wide, 2-deep block in front of it are water**. The compiler
   asked for a 1x2 strip north of the pump; on this map the lake is to the *west* and no
   such north shore exists near the base. `Compiler._shore_site()` now searches all four
   directions with the real rule and `steam_plant_layout()` turns one drawing of the plant
   to face the water (boiler 2x3 and engine 5x3 when turned); `SimWorld` refuses a pump
   the game would refuse. On the real map the plant is: pump (-34.5, -25.5) facing west,
   pipe (-33.5, -25.5), boiler (-33.0, -27.5) facing east, engine (-29.5, -27.5) lying
   east-west.
2. **How buildings turn (measured in a lab game on a save copy).** R turns the building
   in hand a quarter turn clockwise and the turn is forgotten the moment the stack leaves
   the cursor (put back with Q, or used up); nothing carries over between items. The
   offshore pump cannot be turned at all: it faces the water of the site, and on a corner
   tile with two legal facings the game chose (west over south at (-39, -33), whatever was
   pressed) - so the planner only takes tiles with exactly one legal facing. A boiler
   placed facing east snaps to (integer, half) centres; memory reads directions back as
   placed (the engine as 0 or 4). `do_place` now counts its turns from a fresh pick-up,
   never turns a self-orienting building, and **mines back** a building that landed on
   another tile or facing another way, so the retry starts with the item.
3. **A walk aimed into a building (planner bug, found in the lab run).** The spot to
   stand on for fuelling the boiler was "3 tiles from it towards where I come from" - which
   was inside the steam engine. The compiler now keeps the tiles under what it has placed
   and picks open ground (`Compiler.standing_spot`).
4. **Obstacle boxes in the navigator.** Crash-site wrecks were modelled as one tile; a
   walk slid along `wreck-medium-2` at (-15, -4) for five minutes before it got past. The
   wrecks now have their real collision boxes (`live/livenav.WRECK_BOXES`), and a turned
   building blocks its turned footprint.
5. **The research steps work** (lab on a console-built fixture copy, never a real run):
   60 packs into a lab, `research automation` confirmed by an autosave in 52 s, both
   researches waited out, checkpoint passed. Lab contents are readable from memory
   (`Lab {'automation-science-pack': 56}` and falling), which is a faster "research is
   running" signal than the autosave if one is ever needed.

## Session 3 (2026-12-12): M3 reached, and where the time goes

Starting point: furthest milestone M2; the offshore pump placement of session 2 was fixed
and validated offline but never run live.

### The pump rule, confirmed against the game's own overlay

With an offshore pump in hand the game paints a green corner bracket on every tile where it
can be built (`live/runs/m3/pump-overlay.jpg`). Counted pixel by pixel against the oracle's
`can_place_entity` answer for every land tile in view (`live/runs/m3/pump-overlay.json`):
the three oracle-valid tiles fully in view carry a full bracket (256-304 px), the four
valid tiles cut by the screen edge carry theirs, and none of the other ~140 land tiles has
one (<= 42 px, the bleed of a neighbour's bracket). So the rule is exactly: **the tile is
ground and the 3-wide, 2-deep block of tiles in front of it is all water**, for some
facing. The red 3x2 block under the cursor in that screenshot is the water the pump would
need. Straight shores qualify; diagonal coasts, corners, open water and inland never do.
(The owner's "vertical or horizontal edge" is the visible part of this: a staircase coast
has a dry tile in every 3x2 block.) Tests: `tests/test_compiler.py` (all four facings, a
corner tile, a diagonal coast with a straight shore 40 tiles further, no shore at all ->
`CompileError`, not a retry loop), `tests/test_simworld.py` (the whole oracle window).

### Live result

run-20261212-081851 (default command, `--through M3`): **M3 at tick 281760, 206/206
steps, 0 recoveries**, `researched` = automation, electric-mining-drill (read from the
autosave). Pump placed first try facing west at (-34.5, -25.5)
(`~/Videos/factorio-speedrun/run-20261212-081851/`). The same code with the speed fixes
below, run-20261212-102914: **M3 at tick 165931, 211/211 steps, 0 recoveries**; the pump
frame is `live/runs/m3/pump-placed.jpg` (video 17:52).

### Speed: what the profile said, and what was done (each its own commit)

`live/runs/m3/` has the numbers. Profile of run-20261212-081851 (279k ticks): waits 47 %,
hand mining 18 %, walking 12 %, hand crafting 12 %, per-action overhead the rest. Game time
equals wall time (60 UPS), so these are also seconds/60.

| change (commit) | evidence | before -> after |
|---|---|---|
| fixed pauses in craft/place/insert/take/mine: named constants, ~1/3 of before (`2130308`) | lab benchmark, 10 rounds each, every result read back from memory; pointer-dwell test: 0.03 s dwell landed 8/8 | craft 4.6-5.9 -> 2.9-3.1 s, place 3.2 -> 1.9, insert 4.0 -> 2.6, take 1.4 -> 0.9, mine 1.5 -> 1.2 |
| a wait looks at least once a second (`bca537c`) | seven waits with 5-15 s intervals overshot ~30 s in M1-M3 | not separately measured live |
| harvest shares an order across both drill pairs (`ff18008`) | planner filled pair 1 with 100 plates before pair 2 got any: four serial ~300 s waits | sim: M3 3744 -> 3009 s; harvest waits 335/287/317/317 -> 151/103/133/132 s |
| both M3 techs queued, then waited for (`8028c4c`) | second research sat 2m13s in autosave "confirmation", lab idle. Queueing checked live: the save showed `queue: [logistics, stone-wall]` | (in the M3 figure below) |
| M3 starts the lab on 20 packs and makes the other 20 while it works; 35+5 packs instead of 60 (`a61ff28`) | two techs need 10+25 packs; the lab sat idle through 4 harvest waits and a 300 s hand craft | sim: M3 3009 -> 1999 s |

Live, same seed-424242 map, default command, before -> after (ticks): M1 10998 -> 9474
(-14 %; earlier runs 10449, 11138), M2 54363 -> 46129 (-15 %; earlier 50163, 52060),
**M3 281760 -> 165931 (-41 %)**, wall 4691 s -> 2755 s. The first run shared the host with
my lab benchmarks, which costs it a few percent; the earlier M1/M2 runs bracket that.
The harvest/pack/queue changes went into the run together, so their live effect is
the sum, not itemised; the sim (which tracked the live run's wait/mine/walk/craft totals
within 3-30 %) itemises them.

Checked and *not* worth changing: walking is 1.15-1.4x the straight-line time (the mover
already takes near-shortest paths); a third drill pair (sim: M3 -140 s but M2 +216 s, and
with the pack overlap M3 is worse); `observe()` is a 2 ms memory read, not a cost.

### Past M3: the first M5 steps (run-20261212-112517, default command, still playing)

Started from the committed tree (`fff0db8`) with no `--through`: M3 again at tick 165838
(0 recoveries, third M3 in a row), then M5. At the time of writing it was at
`m5-0330` of 2118 M5 steps (tick ~287k), 1 recovery, no failure family beyond this one:

- `m5-0233-insert` (100 coal into the bus chest) "failed" twice on `coal delta -50 > -100`:
  a ctrl+click moves **one stack** and 100 coal is two stacks of 50. The supervisor saw
  100 coal in the chest and accepted it. `do_insert` now clicks once per stack
  (`live/actions.py`, tested with a stack-limited fake; **not yet run live**).

It is a long run (M5 alone is ~2100 steps at roughly 5 steps/min in the bootstrap loops).
Report: `~/.hermes/cache/scratch/fbot/runs/run-20261212-112517/report.json`, video under
`~/Videos/factorio-speedrun/run-20261212-112517/` when it ends. Check it with
`grep -E "progress|failed|aborted" $FBOT_RUNS/run-20261212-112517/run.log | tail`.

### Bugs the runs found

- `-m slow` (the sim) caught that the new M3 left M5 without packs for `logistics` (it used
  to be the surplus of 60); M5 now supplies its own (`fff0db8`). The slow suite is the
  offline check for any compiler change; run it before a long live run.

- A torn read of game memory (garbage item id right after a lab was placed) raised
  `OverflowError` and ended run-20261212-095604 at step 142; an unknown id is now an
  unknown name and `observe()` reads again before failing (`live/state.py`, `live/actions.py`).
  The shorter post-step settle probably exposed it.
- `.claude/worktrees/` is untracked and not ours; leave it out of commits.

## Session 4 (2026-12-12): one video format, rolling retention of 5

Owner's request: "save a video by default, only one format encoded at realtime" and "make
it rolling so only the last 5 videos are retained in a directory". Video was already on by
default; `run.mp4` (the real-time capture, unchanged) is now the only video.

- **Time-lapse removed** (`live/video.py`): `timelapse_speedup`, `timelapse_cmd`, the second
  ffmpeg pass in `RunRecorder.finish()` and the `timelapse` key of `report.json`'s `video`
  entry are gone; `finish(report_path)` no longer takes a milestone count (so
  `speedrun.milestones_in` went too). A run leaves `run.mp4`, `run.srt`, `report.json`
  (a resumed run adds `run-part2.mp4` etc.; those are real-time parts, not a second format).
- **Retention** (`prune_plan`/`prune`, `VIDEO_KEEP_RUNS = 5`): sort the run directories by
  mtime (name breaks ties; `run-<stamp>` sorts by time), keep the newest 5, delete the rest.
  No byte cap, no "best run per milestone" exemption (the old tests asserted it only
  because the old rule was a byte cap). The one exemption is `keep`, the run being written:
  it stays and holds one of the 5 slots, so the directory still ends at 5 runs.
  `finish()` calls it after the report copy.
  **The owner's earlier M2/M3 videos named in the table above will be deleted** when a run
  on this code finishes (run-20261212-010025, -102914 and -081851 are among the oldest);
  copy any you want out of `~/Videos/factorio-speedrun/` first.
- **Tests** (`tests/test_video.py`): six runs -> oldest deleted; mtime/name order, not how
  far a run got; `keep` outside the newest 5; real directories on disk; an unremovable
  directory is logged; `finish()` on a real ffmpeg recording leaves exactly one `.mp4`, no
  `timelapse.mp4`, no `timelapse` in `report.json`; `finish()` prunes but never deletes its
  own run.
- **Verified** with the real `RunRecorder` (real capture subprocess, real ffmpeg, a
  synthetic screen file instead of Xvfb) on a scratch root holding 7 older run directories
  (`~/.hermes/cache/scratch/video-verify`): three were deleted, five remained, the new run
  directory held `report.json run.capture.log run.ffmpeg.log run.mp4 run.srt run.stats.json`
  (one `.mp4`, 120 frames of h264 at 12.0 s), and `report.json`'s `video` keys were
  `capture, dir, error, parts`.
- **Not done: a live game run.** run-20261212-112517 (M5) was still playing from a snapshot
  copy when this was written, and a second game would break the "no game of ours running"
  rule (the helper CLIs pick the newest Xvfb). The recording path a game uses is the same
  `RunRecorder`; the next real run on this code is the live confirmation. Check it with
  `ls ~/Videos/factorio-speedrun/` (at most 5 directories, one `.mp4` each).

## Session 5 (2026-12-12): the walk into a pocket of drills (m5-0361)

Starting point: run-20261212-112517 (default command, fresh map, `fff0db8`) reached M3 again
(tick 165838) and stopped at `m5-0361-walk` after 360 verified steps:
`walk did not verify after 4 recoveries: at (39.05, 110.95)`, the target being
(37.25, 111.6), with `[mover] shortfall 1.93; replanning` over and over.

**Cause (a planner bug, measured in the game).** The four electric drills placed just before
(m5-0350 (37.5, 109.5), m5-0353 (39.5, 112.5), m5-0356 (34.5, 110.5), m5-0360 (36.5, 113.5))
stand edge to edge around two free tiles, (36, 111) and (37, 111). The standing spot for
the next drill was picked there because it is free ground (`can_stand`), but it is a sealed
pocket: the gaps between the drills' collision boxes (+-1.35 on a 3x3, so 0.3 of a tile)
are narrower than the character (0.4). Evidence:
- The oracle on a copy of the run's last autosave (`live/runs/m5/walled-in-probe.py`):
  `can_place_entity{name="character"}` on a 0.25-tile grid around the spot, plus the drills'
  bounding boxes. Flooding the points a character fits on from open ground never reaches the
  1.5 x 0.5 patch around the target (`tests/data/walled-in-m5-0361-2.0.77.json`).
- The video frame at tick 329189 (`live/runs/m5/m5-0361-walled-in.jpg`): the character
  pinned between the drills at (37.5, 109.5) and (39.5, 112.5).
- Not an entity out of place, a water/cliff tile, a misread or a mover bug: the drills are
  where the mission put them, and the mover did the right thing, which was to stop at the
  nearest reachable ground.

**Fix** (commit `8075e9e`; frame and probe in `a02c583`): `Compiler.standing_spot` takes
a spot only if the character can also walk to it from where it is (`Compiler.can_reach`,
using `live/simworld.walled_in`). That flood-fills the free tiles edge to edge, out to
`POCKET_RADIUS` = 16 tiles. Buildings meeting at a corner leave a 0.3 x 0.3 gap, so a
diagonal squeeze is ruled out too. When nothing in reach is reachable, the old fallback
stands and a note says so (none on the real map). On the real seed-424242 map the old
compiler emitted **33** walled-in walks in M5 alone (m5-0435 and m5-0993... would have
been the next stops); the new one has **0 through M10**. `SimWorld.do_walk` now refuses a
walled-in target as the game does. The old mission fails in the simulator at exactly
`m5-0361-walk`; the new one runs all of M5 (2528 steps). Tile occupancy counts belts as
blocking, which is stricter than the game (belts can be walked over). That only costs a
detour.

Tests: `tests/test_simworld.py` (the four drills, a closed room vs the radius, **the tile model
agrees with the game's own grid on every point a character fits on**, the sim refusing the
walk), `tests/test_compiler.py` (the live scenario: the old code returns (37.25, 111.6) and
fails; the no-reachable-ground fallback), `tests/test_realmap.py::test_m5_on_the_real_map_executes_in_the_simulator`
(`-m slow`, ~100 s; failed at m5-0361-walk on the old compiler).

**Live: run-20261212-165128**, the newest autosave of run-20261212-112517 resumed with the
default command (`speedrun.py run --workdir <copy of the run directory>`). The mission was
recompiled on the fixed code from the same map and starting inventory, and it is
**identical for all 360 steps before m5-0361** (checked step by step). So the resume is
the same game, continuing with the fixed plan. `m5-0361-walk` went to (34.3, 112.5) and
verified in 5 s, the drill at (39.5, 115.5) went down, and 20 more steps verified with
0 recoveries, through `m5-0380`.
Report (`~/.hermes/cache/scratch/fbot/runs/run-20261212-165128/report.json`):
`furthest_milestone` M3, `stopped_at` m5-0381-wait, `stop_reason` "wait did not verify
after 4 recoveries: timed out after 960.0s". It verified 380 steps: 360 earlier, 20 in
this run. Last tick 729962, 5257 s of wall time, one boot, `pristine` passed.
`milestone_ticks` is empty because a resumed run doesn't carry the ticks of milestones
reached before it (they are in run-20261212-112517's report: M1 10017, M2 46834,
M3 165838). Video: `~/Videos/factorio-speedrun/run-20261212-165128/run.mp4`
(88 min, m5-0361 passes about a minute in). The rolling retention deleted the
recordings of run-20261212-003245, -010025 (the M1/M2 video in the table) and -011923
when this run finished.

**The next blocker: `m5-0381-wait`**, "stone-furnace holds iron-plate=89<96" after 960 s, the
same on every recovery. Cause, read from a copy of the newest autosave (tick 561647): the
burner drill at (66, 17) that feeds the furnace at (65, 15) has **no mining target left**.
Its four tiles held 75 + 88 + 177 + 179 = 519 iron ore on the fresh map (`map.json` has
per-tile `amount`), and the M2 bootstrap pair has been taken for more than that over M2-M5.
The other bootstrap drills are close behind: (65, 19) has 97 ore left under its target,
(68, 18) has 48. `SimMap.from_oracle` drops the amounts, so neither the compiler nor the
simulator knows a patch can run out. Fix for the next session: carry `amount` into
`SimMap`, have the simulator deplete it (so the slow suite catches this), and have the
compiler either place the bootstrap pairs on rich tiles or move or replace them once their
ore is spent. Don't raise the wait's timeout.

Also seen, not blocking: one "research read failed: factorio exited early (code 1)" per run
(the progress oracle on an autosave copy; the next read worked). It shows up in both
runs, probably an autosave read while it was still being written.

## Hand-craft policy (branch `handcraft-policy`, 2026-12-12): long hand crafts go to an assembler cell

Offline work only; no live game was run (another run had the host). Compiler, simulator and
CLI; no belts or routing.

**The rule** (`Config.hand_craft_limit`, default **25 s**, `cell_machines` default **8**;
CLI `--hand-craft-limit S`, `--no-hand-craft-limit`; the mission's `meta.hand_craft` and
the run report's `plan.hand_craft_limit_s` record it). Until `automation` is researched
nothing changes: M1-M3 compile step-for-step identically with the policy on or off. After
it, `supply()` measures each shopping item's hand-craft time (its whole recipe tree, for the
count asked, net of stock). Above the limit, an item the assembling machine can make goes to
the **assembler cell**:
- assembling-machine-1s, four to a 7x6 block around one small pole whose supply area
  touches all four, next to the M3 lab, wired to the steam plant's poles (`link_pole` adds
  hops of <= 7.5 tiles when needed). AM2 is not used (it costs steel and automation-2);
- per order: as many machines as bring the machine time down to about the limit; recipe
  via `set_recipe` (machines already on that recipe are preferred); ingredients inserted by
  hand, at most one stack per slot and one output stack per load (bigger orders run in
  rounds); `wait` for the product in the machine, then `take`;
- orders are loaded first and emptied after the rest of the shopping list is hand-crafted,
  so machines and hands overlap. Intermediates go through the same rule (an inserter order
  makes its circuits in the cell if those are over the limit too). The cell's own machines
  and poles are always hand-crafted;
- power: until `power_module()` puts wired boilers on the bus, the cell runs off the
  hand-fuelled M3 boiler, topped up from a coal ledger (to 30 coal projected, so an
  overestimate never overfills the 50-coal slot). **M5 now extends the steam plant before
  the wired electric drills go down**: on the model's ideal grid those drills drained the
  first boiler, which stalled the cell (and, before the policy, that power was gone anyway).

**Simulator** (`live/simworld.py`): a hand-placed electric machine (lab, assembler) is
powered only inside a pole's supply area on a wire network that reaches a generator; a
hand-fed assembler takes nothing without a recipe, only its recipe's ingredients, one stack
per slot, stops at a full output stack, returns its contents when its recipe changes, and
draws only its 1/30 drain when idle. Fixed on the way: a machine loaded with an exact number
of crafts parked at progress 1 - 1e-15 and never finished the last one.

**Numbers** (real seed-424242 map fixture, `tests/data/map-424242-r200.json.gz`, the
compiled mission executed in the simulator; every step verified in every row). "Hand-craft"
is the simulator's time spent hand crafting. "+ GUI estimate" adds what the extra steps
would cost live beyond the simulator's 0.3-0.6 s per action, from the session-3 lab
measurements: insert +2.1 s, take +0.4 s, set_recipe +2.4 s (assumed, not measured),
and -2.8 s per craft step saved.

| plan | M3 s | M3 hand-craft s | M5 s | M5 hand-craft s | M5 steps | M5 + GUI estimate | M1-M5 hand-craft s |
|---|---|---|---|---|---|---|---|
| before (`bf027e2`, old compiler) | 1354 | 256 | 11004 | 1455 | 2317 | 11004 | 1722 |
| policy off (`--no-hand-craft-limit`; includes the power-before-drills reorder) | 1354 | 256 | 10765 | 1388 | 2302 | 10765 | 1655 |
| limit 15 s, 8 machines | 1354 | 256 | 9812 | 350 | 3282 | 10765 | 617 |
| limit 20 s, 8 machines | 1354 | 256 | 9731 | 441 | 3076 | 10469 | 708 |
| **limit 25 s, 8 machines (default)** | 1354 | 256 | **9789** | **518** | 2877 | **10333** | **785** |
| limit 25 s, 4 machines | 1354 | 256 | 9874 | 491 | 2826 | 10360 | 758 |
| limit 30 s, 8 machines | 1354 | 256 | 9944 | 555 | 2796 | 10420 | 822 |
| limit 60 s, 8 machines | 1354 | 256 | 10561 | 878 | 2578 | 10819 | 1145 |

M3 cannot change (the policy starts at `automation`, which is researched at the end of M3).
Against the same plan with the policy off, the default saves 976 s of M5 in the
simulator (-9.1 %) and about 430 s with the GUI estimate, and cuts M5 hand crafting by 63 %
(1388 -> 518 s). Against the old compiler: M5 11004 -> 9789 s. Why 25 s: below 20 s the
extra set_recipe/insert/take steps cost more live than the crafting they save (15 s is
break-even on the estimate). Above 30 s the long items stay in the hands, and 60 s
is worse than off on the estimate. 20 s is best in the pure sim; 25 s is best once the GUI
cost is counted. 4 vs 8 machines is within noise at 25 s. The cell adds ~390 s of
walking in M5 (it stands at the steam plant, 40-95 tiles from where M5 works); a cell nearer
the work, on a pole line, is the obvious next gain.
Measured with `/tmp`-scratch scripts that wrap `SimWorld.do_craft`/`settle` around
`tests/test_realmap.compile_real`; the bench is the same as `test_m5_on_the_real_map_*`.

Tests: `tests/test_handcraft_policy.py` (16): no M5 hand-craft step above the limit (old
compiler: 100 s packs, 90 s cable, 73.5 s belts), long items become cell recipes, policy off
reproduces the old plan, M1-M3 identical, tree timing, stack caps, a 200-belt order executed
in a powered cell in the simulator, multi-round orders free every machine, an order waiting
for machines keeps its ingredients, pole hops, the boiler ledger, no poles -> hands, the CLI
flags and the recorded setting. `tests/test_simworld.py`: pole coverage, a network without
a generator, ingredient/slot/output rules, recipe-change refund, idle drain, exact loads.
`test_m5_on_the_real_map_executes_in_the_simulator` no longer names `m5-0361-walk` (M5 is
renumbered); the four-drill pocket stays covered by its unit tests.

**Slow suite** (`-m slow`, model map unless noted): real-map M5 passes (all of M5 verified);
model M5 passes (44 s wall); model M10 is the same expected xfail as on `bf027e2` (M9's stock
drift, see the xfail reason). Model M8 verifies every step and reaches M8's end at game time
48573 s against 56656 s on `bf027e2` (M5 ends 10201 vs 11745 s). Its last assertion read a
spare roboport off the bus the moment the mission ended, which held only because the old plan
got there late enough for 5 spares to pile up. The new plan takes the mall's first roboport as
it appears, so the test now runs the factory 1800 s more before reading the bus, and passes (24 min wall).

**Not verified live** (nothing here has touched the game): `set_recipe` on an assembling
machine through the GUI, hand inserts into and takes from an assembler, the memory reader's
view of an assembler's input/output contents (the cell's `wait`/`insert` read-backs depend
on it), a placed small pole auto-wiring to the plant poles, the boiler top-up never
overfilling, the M5 reorder, and the per-action GUI costs used in the estimate
(set_recipe's 3 s is a guess). An insert that completes a craft on its own (a one-craft load)
can consume the ingredient before the read-back; live that would need `product` to count the
work in progress.

## Session 6 (2026-12-12): fast mode (`--fast N`)

The owner asked for a flagged FAST MODE that runs the live game at high game speed while the
default stays pristine. Full write-up, benchmark table and run table: `live/FAST.md`.

- **What it is** (`live/fastmode.py`, commit `8e1e851`):
  - `/c game.speed=N` is typed through XTEST, twice (the first `/c` only asks for confirmation),
    and verified on the measured tick rate.
  - The report records `fast`, `pristine: false` and `fast_mode`.
  - The default run types nothing, and tests assert it. Its report now has `fast: null` and the
    audit result as `pristine`.
- **Every wait is on game ticks now, in both modes** (`live/gameclock.py`).
  - Game seconds for waits, polls and timeouts (the 960 s wait is 960 *game* seconds), and for
    crafting, mining, research and the launch.
  - Speed-adjusted seconds for input pauses and GUI settles.
  - Wall time stands in only when the tick is frozen.
  - The sensor bands, the tick scan, the mover thresholds and the research rate limit scale
    with N.
- **Benchmark** (`live/bench_fast.py`, fresh seed-424242 map, N = 1, 2, 4, 6, 8, 10, recording
  on and off):
  - UPS on target up to N=8; 562-594 of 600 at N=10.
  - Mover holds off by at most 7 ticks; every goto inside 0.5 tiles; 0 navigator misses and
    0 GUI misses at every N.
  - Game-time sleeps overshoot by at most 4 ticks. Recording costs nothing measurable.
- **What only showed live at speed**, each fixed with a regression test:
  1. The drop key hands over 0 or 2 items per press at N>=4 (input sampled per frame,
     auto-repeat per tick). Exact-count inserts now run inside a speed-1 window (`8e1e851`).
  2. A furnace finishes its ore before the read-back. `entity_recipe` and `entity_contains`
     take `product` (`70b19f2`, `875f954`).
  3. Under host load a speed restore raised and the step's retry fed the coal twice. The restore
     is now lenient and the speed check is which side of 1.5x the game is on (`bf027e2`).
- **The pristine audit is blind to GUI console commands.** `assert_pristine` greps logs, and a
  GUI game logs no `/c`: run-20261212-202530 typed 80 commands and the audit passed. This was
  already true, and it limits what "pristine: passed" proves for every run. Fast runs are
  reported as not pristine regardless (`4897c47`).
- **Live result** against run-20261212-102914 (speed 1: M3 at tick 165931, wall 2755 s):

  | run | commit | M1 / M2 / M3 tick | wall s | recoveries |
  |---|---|---|---|---|
  | run-20261212-202530 | 875f954 | 46016 / 125806 / 462812 | 925.3 | 0 |
  | run-20261212-205503 | bf027e2 | 33224 / 110576 / 441026 | 975.8 | 0 |

  The default command on the new clocks, run-20261212-204425 (`--through M3`, commit 4897c47),
  reached M3 at tick 165851 in 2768 s with 0 recoveries and `pristine: true`, the same as the
  baseline.

  That is 2.8-3.0x less wall time. It takes 2.7-2.8x *more* game ticks, because the bot's
  per-action overhead is wall time, and at N=10 every second of it is ten seconds of game.
  Highest N with M1-M3 at 0 recoveries: **10**, the top of the tested range.
  - Videos: `~/Videos/factorio-speedrun/run-20261212-202530/run.mp4` and
    `.../run-20261212-205503/run.mp4`. One mp4 each, and the status line burns in wall time,
    tick, game time and `x10`.
  - Reports: `$FBOT_RUNS/<run>/report.json`.
- **Parked, untouched:** belts, routers and layout gaps; the ore-depletion compiler fix
  (`m5-0381-wait`, below).
- **Not run at speed:** anything past M3. The M5 furnace seed steps (they pass `product` now, but
  output inserters can carry the plate away) are the first suspect.

## Session 7 (2026-12-13, branch `rocket-sim`): a rocket in the simulator

Sim only: no live game and no display were used.

**Stage 1: `run("M10")` passes on the model map.** `tests/test_speedrun_sim.py::test_m10_launches_a_rocket`
was an xfail. The xfail blamed "a hand craft whose ingredients the projected stock thought it
still had". **Diagnosed: that was not the cause, so no runtime re-plan was added.** The
abort was `m9-12094-wait` at game 51281 s: the wait for 16 steel-plate in the monitor chest,
with steel at 0.08 on the bus. Taking it apart from a pickled M9 snapshot (2.5 min per
replay instead of 28) gave five causes, one behind the other. None was in the shopping list,
and a shopping-list re-plan could not have made steel appear:

| # | cause (measured) | fix | commit |
|---|---|---|---|
| 1 | The mall made one-off hardware without end. In the 2590 s M9 window, all 6313 steel plates made went to platform foundations (3031), rocket silos (2610), engines (497) and roboports (135). Each limited machine also buffered four crafts (4000 steel parked in the silo machine). | Mall machines get output limits of one set of hardware, set with their recipe (`set_recipe` param `limit`). A limited machine buffers one craft and stops pulling once it is at its limit. | 0c9e08c, 92db2df |
| 2 | The monitor chest showed the first 16 bus kinds by name. M9's bus had 18, so `steel-plate` (17th) was invisible even with 1000 on the bus. | The compiler filters the chest to every item the mission reads from it (10). That is filtered inserters live; it is a `CompileError` if it outgrows the chest. | 0c9e08c, 92db2df |
| 3 | A stamped module's items never left the projected stock. The M4 demo's furnaces stayed "in hand", and a later hand-fed smelter placed two of them. | `_stamp_module` spends the module's items. | 0c9e08c |
| 4 | Construction bots stopped at the first ghost they had no item for (two furnaces), which blocked a whole stamped rocket module. | Bots skip it and build the rest, and bank no credit while idle. | 92db2df |
| 5 | M10's wait reads the silo's rocket parts as contents, which the model never reported. It timed out beside a finished rocket. | A silo reports `rocket-part` in its contents. | 92db2df |

Also fixed on the way, and needed by stage 2: queuing research behind a running technology reset
its progress in the model, and the queue now takes a technology whose prerequisites are queued
ahead (2.0). The simulator is also 1.4x faster (memoised lookups, identical results: the M5
hash did not change).

Result, default compiler, model map: **rocket launched at game time 61412 s (17.06 h)**,
12459/12459 steps verified, 0 failed (run with the commits above, before the research-queue
fix). Milestones (game s): M1 76, M2 547, M3 1763, M5 10232, M6 14501, M7 17599, M8 48305,
M4 48423, M9 51354, M10 61412. Walking 4978 s, hand crafting 2408 s, waiting 41854 s.

- **Slow suite on the final code:** `pytest -m slow` gave 4 passed in 35 min (model M5, model
  M8, model M10, real-map M5).
- **New regression tests** (each fails on the old code): `tests/test_m9_strand.py` (8 at the time, 10 now,
  compiler side) and the M9/silo/research-queue/ghost tests in `tests/test_simworld.py`.

Not live-verified: a limited output chest per mall machine and the filtered inserters on the
monitor chest. Neither exists in the live bot yet (logistics are idealised; recorded as the
`mall-output-limits` layout gap). Reading a silo's rocket parts from memory is also unverified.

**Stage 2: a whole-factory build-order planner, `--planner lp`.** This is behind the flag; the
default is still the fixed milestone order (why below).

- **Model** (`factorio_bot/buildplan.py`): a time-indexed MILP solved by HiGHS through
  `scipy.optimize.milp`, with 40 periods of 30 min. The pieces:
  - Actions are measured from the compiler's own modules (`live/buildorder.py` `Catalogue`):
    a science cell is one final-stage machine; a smelting column 1 plate/s (steel 0.25); a
    drill pair sits on one ore patch with that patch's ore (finite when the map says so) and
    drill slots; also a steam engine and a lab. The one-off blocks come from a reference
    compile of the default: oil (up to 2), mall, blueprint demo, rocket modules, silo.
  - Each action has a cost in plates (resolved down the recipe tree), hand seconds plus 1.5 s
    per entity (measured: 1.6 s per placed entity on the default run), draw, rates, the
    technologies it needs, and a one-off cost for the bus buffers of the intermediates it is
    the first to make.
  - Research progresses within lab capacity as soon as its prerequisites are done, and
    consumes packs as it goes. Character time is cumulative (it can craft ahead), with a round
    trip from the base per site visited.
  - Objective: weighted milestone times, rocket 10. The solve takes about 75 s and is
    deterministic (node limit and gap, no wall clock).
- **Walking**: `order_builds` turns each period into research first, then a nearest-neighbour
  tour of the sites with producers before consumers. That's the TSP-like layer: one visit per
  site per period, or two when a drill must precede its furnace.
- **Front-end**: M1-M3 and the M5 head (logistics, bus chest, coal loop, first wired boiler)
  are the default's. After that the ordered plan is compiled through the same primitives and
  checkpoints; research is queued and only waited for when a build needs it.
- **What executing the plan taught** (each fixed, see commits 242adf0, b151aaf, f9e71b0, 5e3113f):
  - a column built before its drills sent the run to an empty chest;
  - the M3 boiler runs dry, so the plant has to grow first;
  - a block must perform its own trigger (pumpjacks before oil-processing);
  - the oil chemistry needs the whole blue chain unlocked, or it builds no plastic;
  - a 0.1/s green cell is 2 machines running at 0.167/s;
  - one oil block caps blue science, and so the late research;
  - M3's hand-fed lab is no research capacity.

**Comparison, model map (unbounded ore), same commits for both** (5e3113f; game seconds at each
milestone's checkpoint; `python live/bench_planner.py --through M10`):

| planner | M3 | M5 | M8 | rocket | walking s | hand-craft s | waiting s | steps verified |
|---|---|---|---|---|---|---|---|---|
| default | 1762 | 10179 | 21967 | **61538** | 5009 | 2408 | 41949 | 12462 / 12462 |
| lp | 1762 | 9021 | 23596 | **48544** | 6362 | 2888 | 26371 | 13517 / 13517 |
| difference | 0 | -1158 | +1629 | **-12994 (-21 %)** | +1353 | +480 | -15578 | |

- **Where the LP plan wins:**
  - research runs alongside building instead of after it (15578 s less waiting);
  - 34 labs instead of 12, two oil blocks and 5 blue cells, so the last technologies are not
    pack-bound;
  - the M4 demo and the rocket modules go up as soon as their technologies allow.
- **Where it loses:** M8 comes later because green and blue science are built in units, with
  more walking between sites; it also does more hand crafting.
- **Its own estimate was optimistic:** the MILP predicted the rocket at about 37 000 s and the
  run took 48 544 s. The gaps:
  - in-period sequencing;
  - the hand-craft cell's walks;
  - plates the mall drew that the catalogue does not charge;
  - blue science not running at full rate as early as planned.
- **The default compiler at the final commit:** rocket at 61538 s, a little later than the
  61412 s at 8f46aeb, because a pumpjack is now centred on its well and M10 retires the mall's
  one-offs. `pytest -m slow` gave 4 passed in 42 min.

**Finite ore** (`--ore iron-ore=600,copper-ore=700,coal=1600,stone=600` per tile, about the
real seed-424242 map's medians): neither planner reaches the rocket yet.

| planner | M5 | M8 | stopped at | why |
|---|---|---|---|---|
| default | 10112 | 20588 | m8-6757, processing-unit research timed out | science slows as drills' 5x5 areas run dry |
| lp | 9441 | 19755 | m9-8886, no iron plate in the chest | drills' own areas run dry |

The MILP pools a patch's ore. The simulator, like the game, empties each drill's own 5x5 area
first. Neither front-end moves or adds drills when an area is spent: that is the next piece of
work, and the same family as the live m5-0381 blocker. The bootstrap pairs are now never
visited once their ore is spent and the bus makes the plate (f9e71b0, 5e3113f, ce40680). But
they are still over-asked during M2-M5, before the bus exists, which is m5-0381 itself.

**Why the default is not flipped:**
- The LP order beats it at the rocket on one map, the model map, with unbounded ore.
- It has not run on the real seed-424242 map past M3. M5 on the real map is the next check.
- Under finite ore both stop before the rocket.
- Its live-only differences are untested: a long research queue in the game GUI, 34 labs,
  two oil blocks.

Run `python live/bench_planner.py` on the real map before making it the default.

**Tests:**
- `tests/test_buildplan.py` (15, the MILP on toy problems): nothing built before its
  technology, power and labs first, builds paid for out of stock, finite ore and slots, the
  character's time, once-costs, determinism.
- `tests/test_buildorder.py` (13): M1-M3 identical to the default, no build before its
  technology on the real catalogue, research queued only behind its prerequisites, a finite
  patch never over-mined, every checkpoint in the default order for a whole M10 compile, the
  same plan twice, the CLI flag.
- `tests/test_bench_planner.py`.
- A slow `test_the_lp_build_order_launches_a_rocket_sooner_than_the_default`.
- The fast suite's coverage floor (93 %) holds at 95.5 %.

## Campaign C1 (2026-12-13): milestone checkpoints, start a run at a milestone

`live/checkpoint.py` (live/SPEEDRUN.md "Milestone checkpoints"). Every supervised run now
saves `<M>-<run-id>/` (first autosave after the milestone + mission, map, cut journal,
compile config) and `--from-checkpoint DIR` recompiles with today's compiler, refuses if a
reached milestone compiles differently, and skips it. Checked first: the compiled M1-M3
prefix is identical across hash seeds, `--through M3` vs `--through M5`, and against the
run-20261213-185048 mission. All runs below are `--fast 10`, **not pristine**.

| run | started from | result |
|---|---|---|
| run-20261213-213438 | fresh map | M1 tick 39736, checkpoint M1 12 s later; stopped at m2-0056-walk (below) |
| run-20261213-214031 | checkpoint M1-run-20261213-213438 | 25 steps skipped, M2 tick 146969, **M3 tick 476932, 211/211, 0 recoveries**; M2 and M3 checkpoints (M3 by the end-of-run autosave wait) |
| run-20261213-215547 | checkpoint M3-run-20261213-214031, `--through M5` | 211 skipped, 107 M5 steps verified (310/3083, tick 730043, 0 recoveries); stopped at m5-0319-recipe |

Found, not fixed (later items): **m2-0056-walk** - the target is blocked, nav aims at a point
0.69 from it and accepts arrival 0.45 from that, i.e. 1.04 from the target the engine
checks (<= 1.0); earlier runs came in under 1.0 by luck of approach. **m5-0319-recipe** -
assembler recipe GUI open, the red-pack search result shown
(frame at 9:17 of `~/Videos/factorio-speedrun/run-20261213-215547/run.mp4`), the recipe
still reads None after every click.

## Session 8 (2026-12-13, branch `sim-calibration`): the simulator's clock against the game's

Full write-up, tables and plots: `live/CALIBRATION.md` (regenerated by `python -m live.calibrate`).

- **Why:** every planning decision is made in the simulator, nothing checked its clock, and the
  LP planner's own forecast missed its simulated rocket by 31 %.
- **Live run:** run-20261213-185048, the default command `--through M3` on commit 82ca9a9:
  M1 9410, M2 46251, **M3 165830** ticks, 211/211 steps, 0 recoveries, pristine, 2767 s wall
  (`~/Videos/factorio-speedrun/run-20261213-185048/run.mp4`). The journal now records each
  step's game ticks (`tick0`/`tick1`, `live/engine.py`). It is the main held-out run.
- **Pairing:** each run's own `mission.json` is replayed on its own `map.json` through the
  simulator, so 1726 steps of 9 runs pair by id. 6 runs train, 3 are held out by run (speed 1
  and `--fast 10` in both). The runs are now archived in the repo
  (`live/runs/calibration/live/`): the stream run's scratch directory was deleted during the
  session by something else, and that run had to be dropped from the fit.
- **Before:** the simulator is 54 % short over all held-out steps and 27 % short at M3 (it had
  0.2-0.6 s per action; the bot spends 1-3 s of wall time per click-step, x N in fast mode).
- **Fit:** per step kind, NNLS of live game seconds on (simulator physics, game speed,
  constant), speed-1 and fast apart: walk detour 1.21 (1.46 at x10), per-step overhead
  0.45-3.1 wall s (place 1.8, insert 3.1, craft 2.4), research confirmation 81 s, a finished
  technology seen 43.5 s late (autosave). `live/data/sim-calibration.json`, with provenance.
- **After (held out):** -1.2 % over all steps; M1 +6.6/+7.7 %, M2 +1.0/+1.2 %, M3 -5.0 % at
  speed 1; M1 -11 %, M2 +3.1 %, M3 +1.5 % at x10. Training error is the same (-1.5 %).
- **Gate:** `tests/test_calibration.py` replays the fresh held-out mission through today's
  simulator and fails outside M1 +-15 %, M2/M3 +-10 %, all steps +-5 %.
- **Use it:** `python live/speedrun.py sim --calibrated [--speed N]`,
  `python live/bench_planner.py --calibrated`. The default `sim` is unchanged.
- **Decisions:** hand-craft limit 25 s stays (now the calibrated optimum, saving 3.3 % of M5, not
  9 %); LP beats default through M5 by 10-16 % either way (first LP run on the real map); fast
  mode at x10 is reproduced for M3 but gives only 1.9x less wall time in M5, and the calibrated
  model predicts the M5 red-pack rate check fails at x10 (bus saturated, labs idle). On the
  calibrated clock neither planner reaches the rocket: both stop in M9 on plate shortfalls
  (stock drift), so the LP's -21 % at the rocket holds on the idealised clock only. The LP's
  own forecast is 22 % optimistic at the rocket (old clock) and 25 % by M8 (calibrated).
- **Not verified:** nothing past M3 has a live run to its end, so M5+ timings are extrapolated
  (149 M5 steps of run-20261212-112517 are in the training set, -5.6 % calibrated); belts,
  inserters and pipes are still an ideal pool; `set_recipe`, `stamp` and `launch` have no live
  data; fast-mode terms are fitted only at achieved speeds 7.5-9.9.

## Campaign C2 (2026-12-13): finite ore on the real map (m5-0381's family)

**Reproduced offline.** `tests/data/map-424242-r200-ore.json.gz` carries the oracle's per-tile
ore for the fresh seed-424242 map (tick 32; iron patch 651 tiles, 339288 ore). M5 compiled and
run in the simulator on the real map with it waited at `m5-0702-wait` for plates from an empty
bootstrap pair. With unbounded ore, all 2877 M5 steps ran.

**Causes, each fixed with a test that fails on the old code:**
1. The M2 pairs went on the nearest iron, the patch edge: 711 and 842 ore under the two drills.
   Before the electric smeltery exists, the pairs smelt ~1200 plates each (measured
   through M5: 2370 in all), and a fuelled drill mines past its take. Pair sites now go to the
   nearest site with `Config.pair_min_ore` (3000) under the drill, or to the richest sites on a
   patch too poor for that. On the real map that is (57, 21) and (60, 23), with 3383 and
   3004 ore. Unbounded ore picks the same sites as before.
2. Hand mining named ore under the mission's own buildings: 12 of M5's 126 `mine_resource`
   steps (coal under the m5-0444 burner drill, copper under electric drills). In the game the
   cursor selects the building there, and the held button picks the building up. The compiler
   skips built tiles and ore walled in by drills, the simulator refuses a tile under a
   building, and live `resource_tiles` never tries one.
3. The compiler never spent the ore its hands mined, so a later order named an emptied tile.
   It now spends its own map as the hands do, and picks a tile with the order's ore on the free
   tiles in reach (a 14-ore tile had taken a 67-ore order).

Offline, real map with finite ore: M5 runs to the end (2895 steps, 11891 s), and M6 too
(16825 s). M1 is unchanged; **M2/M3 changed**, so the M2/M3 checkpoints of
run-20261213-214031 no longer resume. Use `checkpoints/M3-run-20261213-223312`.

**Live (x10, not pristine): run-20261213-223312**, from `checkpoints/M1-run-20261213-213438`
with `--through M5`. M2 was reached at tick 154137 and M3 at tick 462557, both with 0
supervisor recoveries, and new M2 and M3 checkpoints were written. The run then stopped at
`m5-0333-recipe` (the assembler recipe GUI, the same failure as m5-0319 in C1), after 332
verified steps. Oracle on a copy of its last autosave (tick 785110): the pair drills still hold
3057 and 2678 ore and are mining iron. The video frame at 3:19 shows both pair drills on
dense ore inside the patch. The depletion point itself is not reached live yet: the recipe
bug comes first.

## Campaign C3a (2026-12-13): logistics v1, M5's red packs on real belts

**Why:** the simulator's `connected` pool let M5 pass with no belt between any two blocks, and
the live game has no pool: a live M5 past the recipe bug would have built labs that never see
a pack.

- `live/beltnet.py` traces what is built: belts (straight on and side-loading), undergrounds
  paired by placement order within `max_distance` (the game's rule), splitters, inserters
  (direction = pickup side, reach 1 or 2) and drill outputs turned with the drill. It gives
  networks, a downstream-reachability relation, each entity's input/output links, and the
  problems the game would leave dead (an inserter with nothing on one side).
- `live/simworld.py`: entities placed `belted` take and give items only along those links;
  items go downstream only, at most the belt's items/s per network, 8 items per belt tile,
  and an inserter moves only when a pole wired to a generator covers it.
- `live/beltroute.py`: A* belt routing with underground hops (35 tests, fuzzed).
  `layout.layout_belts_io` exposes each module's lane ports.
- Compiler (`Config.belt_logistics`, on by default): M5's red science and a 12-lab row are
  built belted. The packs ride a routed belt from the assemblers' output lane along the labs
  into a chest, and **the M5 wait and checkpoint read that chest** (no longer the bus chest).
  The modules' poles are chained to the plant by `_wire_chain` (a search; `link_pole`'s greedy
  step stranded behind the smelters). Still on the pool, and marked: *taps* feed the red
  lanes' plates and the labs' later packs from the bus (a filtered chest and an inserter),
  each one a layout gap. Live, a tap is a chest nobody fills yet.
- **Offline, real map, finite ore:** M5 runs in full, with 3105 M5 steps, 0 failures and
  12239 s (11891 s before). 88 packs were on the lab belt at the end. 17 new tests in
  `tests/test_beltnet.py` cover the tracer, the flow, power, throughput, the lab, and the
  compiled M5 chain and its wiring. The checkpoint `M3-run-20261213-223312` still resumes
  (M1-M3 unchanged, 222 steps kept).
- **Found by the slow suite (model map), fixed with tests:** (1) the pole chain topped the
  stock up to one pole per hop and so spent the module's own poles (m5-3050: no pole left);
  it now acquires its own. (2) The labs' later packs, tapped onto the red belt, jammed it:
  the bus never backs up, so the tap filled the belt with green packs and red ones could not
  get on (m8-7281: 12 labs held green and blue packs and no red). Each tapped pack now gets
  its own dead-end belt south of the labs, which backs up and throttles its tap. M10's
  `m9-13126-take` failure was already there before this change (baseline run on 0015bec).
- **Not verified live:** a live M5 still stops at `m5-0333-recipe` first, before any belted
  module is built. Not checked in the game yet: the inserter direction convention, the
  facing an underground exit reads back with, and taps.

## Campaign C4 iter 7 (2026-12-14): the plant grows by belt-fed boiler rows (m5-0753)

**Live failure (run-20261214-051756, oracle at tick 1685108):** M5's `power_module` placed two
boilers and four engines `connected` with no pipe, no wire, no pump and no fuel (the sim
fuelled them off the shared pool and counted the engines wherever they stood), then set
`grid_fed`, so the hand-fed first boiler was not topped up again; all boilers `no_fuel`,
every machine unpowered, m5-0753-wait timed out.

**Fix.** With belt logistics on, the plant grows by real rows (`Compiler.power_row`,
`power_row_layout`): an offshore pump on free shore, a pipe column, boilers end to end
(pipes between, facing away from the water), two engines stacked behind each boiler, a coal
belt with one inserter per boiler, poles covering inserters and engines and chained to the
network, and an electric drill column on coal belted into each row's head. Boot coal (50 per
boiler) goes in after the feed belt exists. Later calls first lay rows behind an existing
row (land behind each row is held for that, and routes keep off it), and only then take new
shore. Sim: a belted boiler is fuelled only by its inserters; a hand-placed engine delivers
only where a pole covers it. Routes keep off the approach tile of the destination's other
ports (the model map's coal lane had walled off the ore port).

**Offline:** real map, finite ore, M5 at speed 1: 0 failures, row boilers working on belt
coal. The first x10 calibrated attempt (boot coal before the belt) stalled at m5-0954 with
every boiler dry - the reason the boot coal now comes last. Model map: M10 compiles again.
**Not run live yet.**

## Campaign C4 iter 8 (2026-12-14): coal columns on real ore; craft the right search result

**Offline, calibrated x10 sim (real map, finite ore), old code:** stops at m5-4345 at game
115335 s with every boiler dry. Ore left under the feed drills: the first power row's
column (109.5,-22.5)/(109.5,-19.5) 0 of 37531/16909 (the second drill stood on the
patch edge), the next row's (109.5,-25.5) on top of the first one's mining area.
**Fix** (`SiteBook.find_column`, `Compiler.belted_feed`): a feed column must hold
`Config.feed_horizon_s` (200000 game s) of its consumer's rate on ore no other drill
mines; nearest such column, else the richest within 32 tiles of the nearest fit; a
column too short for that grows (up to 2n+2 drills). The first row's column is now 6
drills at x 115.5 over 151680 coal (the old two stood over 43132; the best the near
patch offers, so it still falls short of the horizon at full load). Calibrated x10 sim
with the fix: **M5 complete, 0 failures, game 152207 s**; the column's two northern
drills ran out, the other four still hold 132000 coal.

**Live (x10 from the M3 checkpoint, NOT pristine), run-20261214-064456:** 555/5515 M5
steps, stopped at m5-0556-craft: the crafting search for "inserter" shows the burner
inserter first, the bot clicked the first result and made burner inserters (journal
delta `burner-inserter +2`; frame at 26:41 of its run.mp4 shows the three results at x
668/698/728). **Fix:** `live/craftsearch.py` + `live/data/craft-search.json`
(`tools/craft_search.py` from the raw dump and the English locale) lay out the search
results as the game does; the compiler puts the result's `slot` into a craft step
when it is not the first, `do_craft` clicks 30 px per slot, and the simulator crafts
whatever is at the clicked slot. Only M5's inserter crafts carry a slot; M1-M3 are
unchanged. Live run-20261214-072119 (same checkpoint, x10): m5-0556 crafted 2 inserters
first try; stopped at m5-0562-craft (4 of 6 small poles: wood short).

**m5-0397-chop -> m5-0562:** the chop aimed at the tile centre (-30.5, -42.5) of a tree at
(-30.69, -43.0) whose box ends at y -42.60 ("nothing to mine"), and its own check (no tree
within 0.45 of the aim) passed, so the plan counted 4 wood that never came (oracle on a copy
of the run's autosave, tick 1325234: the tree still stands). **Fix:** `SimMap.boxes` (from
the oracle) and `SimMap.aim`: the tile centre when it hits the box, the tree itself
otherwise; the sim refuses a click beside a known box. The M3 checkpoint still resumes.

**Live run-20261214-075355 (x10, NOT pristine):** m5-0397-chop mined its tree first try
(wood +4), m5-0556 and m5-0562 verified, and **the first belt-fed boiler row was built
in the game**: m5-0575..0598 (offshore pump, pipe column, 2 boilers, 4 steam engines, the
coal belt, 2 inserters), every placement verified first try. Stopped at m5-0609-walk
(stopped by hand after 2 of 4 recoveries; m5 verified through m5-0608): m5-0607 had stood
the character in the one-tile gap between the two engine columns to place a pole there,
the gap's poles sealed it, and the walk ended 3.4 tiles short from inside. **Fix:**
`place()` passes its footprint to `walk_to` as `seal`, and a stand spot (the current
position too) must still lead out once that footprint stands (`free_after`). m5-0607
now stands east of the engines; the M3 checkpoint still resumes. Live run-20261214-083517
(328ee97, x10): m5-0604..0613 all verified first try, 0 recoveries (m5-0607 at
(-31.05, -13.18)), 0 recoveries in the whole run; stopped by hand at the time budget after m5-0616.

## Campaign C4 iter 9 (2026-12-14): a chop aimed into the tree in front (m5-0724)

**Live run-20261214-090852 (x10 from the M3 checkpoint, NOT pristine, 353aaf8's parent):**
past iter 8's m5-0616 with no stop. The first row's coal feed column (m5-0681..0722) was
built first try. Then **m5-0724-chop** failed 3 x 90 s with wood +0, and the supervisor
accepted it anyway ("the world already shows the result"). One placement (m5-0597, an
inserter) needed a second try. Stopped by hand at m5-0821 (about 820/5893 M5 steps, tick
1787874) to rerun with the fix, because the plan was 4 wood short from m5-0724 on.

**Cause (frame 41:10 of its run.mp4):** the cursor sat on the trunk of a tree-04 at
(116.94, -11.31). A tree's selection box is [-0.9, -2.2]..[0.9, 0.6] around its trunk
(2.0.77 data dump), so the point lay inside the box of the tree-04 in front, at (116.375,
-9.625). The game selected that tree: its box is drawn in red at screen x 546..633,
y 421..556, which is exactly that tree's box from the character's pose. It was 3.6 tiles
away and out of reach, so nothing was mined. The check was "no tree-01 within 0.45": the
map dump names no tree, every tree is a tree-01 to the compiler, and a standing tree-04
passed it.

**Fix:**
- `SimMap.selected`/`occluded` model the selection boxes. `aim` keeps its old point unless
  another box covers it. In that case it takes the nearest point of its own box that stays
  0.15 tiles clear of every other box.
- Such a mine carries the trunk as `tx`/`ty`. The live action clicks the aim and watches
  the trunk.
- Chop and clear checks look at the trunk with no name. Without a name, `no_entity_at`
  ignores stumps and the character.
- The sim refuses a click the game would hand to another tree.

16 of the 87 M5 mines on the real map move, none in M1-M3, so the M3 checkpoint still
resumes (222 kept).

**CI of the stack (#26/#27) was red:** the model-map slow sims (M5, M8, M10, the M5 goal
window) stopped at m5-4306/4311-walk, "cannot be reached on foot". The stand spot lay
between two belt columns and two underground ends, and the sim and the compiler both
treated every built tile as a wall. In 2.0.77 belts, undergrounds, splitters, loaders and
pipe-to-ground have no `player` layer in their collision mask (the character's mask is
{player, train, is_object}), and the live navigator already walks across them using the
masks it reads from memory. **Fix:** `simworld.walk_over`. The sim's walk and the
compiler's reachability let the character through these tiles; `can_stand` still keeps
it off belts. Model-map M5 in the sim: 0 failures, 5174 steps. On the real map M5 gains
40 walks (stand spots across a belt), none in M1-M3.

**Live run-20261214-095729 (x10 from the M3 checkpoint, NOT pristine, 353aaf8: the
chop fix, not yet walk-over):** m5-0724-chop verified first try. It aimed at (117.49,
-11.36) with the trunk as tx/ty, got wood +4, and the tree-04 at (116.9375, -11.3125) is
gone from memory. m5-0726/0728 followed first try. Report: 840/5893 verified (221 from the
checkpoint + 619), last tick 1794937, wall 2658 s. Stopped at **m5-0848-belt-coal**: a
belt at (101.5, -19.5), the west end of the row's coal belt placed from the east. Attempt 1
placed nothing. In frame 46:09 the cursor is on the minimap and the character is already
at the west end of the new belt, then at (101.98, -19.62) on the belt. The re-approach
east to (104.5, -19.5) ended 2.53 short three times while the belt (direction 12, west)
held it there. On attempt 3 the character itself stood on the target tile ("found
character instead"). Other retries in the run: m5-0679-take and m5-0722-feed-coal (a belt
on the coal patch: "found coal instead"), each passed on attempt 2.

## Campaign C4 iter 10 (2026-12-14): a dead tree one tile over (m5-0848), pipes, the LP's M5

**m5-0848-belt-coal (run-20261214-095729, frames 46:07-46:10):** the belt preview at the
target is red, and the game's tooltip reads **"Dead grey trunk is in the way"**. The trunk
stands at (100.69, -18.94), so the map files it under tile (100, -19). Its collision box
(oracle: x 100.09..101.29, y -19.54..-18.34) reaches into the belt's tile (101, -20).
`clear_block` only mined trees filed under the block's own tiles, and the sim checked
placements the same way, so the sim placed the belt. The character then ended up on its
own belt because attempt 3's re-approach spot, east of the target at (104.5, -19.5), was on
the belt just laid. The belt carried it to its end, onto the target tile. Iter 9's reading
("it was carried along before attempt 1") was wrong: attempts 1-2 were refused by the tree.
**Fix:** `SimMap.covering(tile)` lists every tree or rock whose box reaches into a tile,
with a 0.1 inset (what a building's own box stops short of). `natural_in` (so `clear_block`)
and the sim's `do_place` use it. Maps without oracle boxes are unchanged. `reapproach`
takes the next side whose spot is off every belt, splitter or loader in memory. The M3
checkpoint still resumes (222 kept, 0 dropped). The new plan mines the trunk first
(m5-0847-clear).

**m8-10034 (CI slow job, model M8/M10, "no pipe in the inventory"):** a power row's
`acquire` asked for 64 pipes and 16 steam engines, and both went to the cell. The pipe
order was emptied first. The steam-engine order's second round (10 of 16 fit a machine)
then topped its pipes up from the projected stock, which now held the 64 new pipes, and
put 30 of them into its machine (m8-9987). The row ran out on its 35th pipe. **Fix:**
`supply()` hides the rest of its list from each order while that order is emptied. A
fast test reproduces it: 34 of 64 pipes before the fix.

**LP slow test (CI m5-1472-wait, here m5-1481-wait):** the LP ordered red science before
the copper column of the same period. `milestone_ready("M5")` only asked for the science
module and the labs, so the 20-pack wait went out with only iron on the bus (snapshot:
bus copper 0, the red machines `no-ingredients`) and timed out after an hour. **Fix:** a
pack milestone is ready only when every plate its recipe tree is made of is on the bus.
The LP mission's M5 passes in the sim again (game 11431 s to M6).

**Live, all x10 from checkpoints, NOT pristine.**
- run-20261214-113419, from `M3-run-20261213-223312`: 846/5941 verified (625 new), 0
  recoveries up to the new m5-0847-clear. That step aimed at the tile centre (100.5, -18.5)
  with tol 0.45. The live action looks for its target within tol of the aim unless the step
  names the trunk, and the trunk stands 0.48 off, so "nothing to mine" x 3 x 4 recoveries.
  **Fix:** the mine carries tx/ty when the trunk is further than tol from the aim, and the
  sim refuses the old step.
- That run's newest autosave was cut into a checkpoint with `checkpoint.write_checkpoint`
  (`checkpoints/M3-run-20261214-113419`; it resumes with 845 kept).
  run-20261214-122215 from it: **m5-0847-clear verified first try** (the trunk gone from
  memory), **m5-0849-belt-coal, the belt at (101.5, -19.5), verified first try**, 0
  recoveries to m5-0889. Then m5-0890-walk: the stand spot read blocked, and livenav's
  `nearest_free` chose (78.70, -19.70) on the west-running coal belt, which carried the
  character away (shortfalls at x 76, 72, 69). A supervisor retry got it through. The
  run reached 1030 verified (tick 2186920, 3 recoveries), then the same thing happened at
  m5-1034-walk. I stopped it by hand. **Fix:** `LiveNav` keeps the belt cells it reads (belts,
  splitters, loaders): still walkable for routing, never the fallback goal.
- `checkpoints/M3-run-20261214-122215` (1033 kept). run-20261214-124344 from it (051eaed):
  **m5-1034-walk verified first try** (0.91 from the goal). Then m5-1037-insert: the row
  boiler at (-36.5, -18.0) already held 5 coal from its belt inserter, its fuel slot holds
  one stack, 45 of 50 went in, and the step wanted all 50 out of the hand. **Fix (offline,
  not run live):** the boot coal is `fill_to` 50, checked by coal being in the boiler.
  Stopped by hand at m5-1041 (1040 verified, tick 2315337).

**Not done:** the sim still takes more than one stack into a burner's fuel slot. With that
cap added, model-map M5 stops at m5-0873-insert ("stone-furnace's fuel slot is full"):
the compiler overfuels furnaces as well. That is the next sim fix (cap + compiler
`fill_to` wherever fuel goes into a burner that may already hold some).

## Campaign C4 iter 11 (2026-12-14): a burner's fuel slot is one stack; the drop key is counted

**m5-1037 live:** verified first try in run-20261214-142137 (from
`checkpoints/M3-run-20261214-122215`, x10, NOT pristine): the row boiler is topped up to 50
(`fill_to`, b4f5bda).

**Sim fuel-slot cap (m5-0873):** the simulator took any count of coal into a burner. The
game's boilers, furnaces and burner drills have one fuel slot of one stack. A hand insert
moves what fits and leaves the rest in the hand. `SimWorld.fuel_room` now caps it. With the
cap, model-map M5 stopped at m5-0873-insert: the harvest rounds charged the first iron
furnace its burn plus a spare each round. It burnt less while it idled and ended up
holding 50 coal. **Fix:** the compiler keeps `fuel_bound`, the most coal each hand-fuelled
burner can hold if it burnt none. A plain count insert goes out only while that bound fits
the stack. Past that the burner is topped up to the round's need (`fill`, `fill_to`), and the
check is that coal is in it. Belted burners are always topped up to a level. M1-M3 keep
their plain counts, so `M3-run-20261213-223312` still resumes (222 kept, 0 dropped). Model
M5 in the sim with the cap: 5174/5174 verified.

**m5-1097 / m5-1105 (live, run-20261214-142137):** a drop-key insert pressed Z `count`
times blind. Inside `precise()` some presses hand over two. 21 of 20 gears went into the
first drill assembler, and the second got the last 19. It could make 3 of its 4 drills, so
m5-1105-wait could never pass. The supervisor had accepted m5-1101 because there were gears
in the machine. That run had 11 of 21 Z inserts over the count (42/40, 44/40 coal ...).
**Fix:** `LiveBackend._drop` presses until memory says the order is complete. The count is
the inventory array plus the cursor stack: when the hand runs out the game refills it from
the inventory, so the first version, counting the cursor alone, put **86 of 50** copper ore
into a furnace (run-20261214-143935, m5-1128; m5-1147 then had none).

**Live, x10, NOT pristine, all from `checkpoints/M3-run-20261214-122215`:**
- run-20261214-142137 (b4f5bda tree): m5-1037 verified; stopped by hand at m5-1105-wait (above).
- run-20261214-143935 (29a04cc): m5-1097 20/20, m5-1101 20/20, **m5-1105-wait verified
  first try** (4 drills), 1146 verified, 2 recoveries; stopped by hand at m5-1147 (the refill bug).
- run-20261214-150100 (55849b5): m5-1096 put 13 of 12 circuits in, so m5-1105-wait failed
  again (3 of 4 drills). Every over-count of the counted loop was exactly one, on the last
  item. A press whose count had not shown within 0.3 s was taken as swallowed and pressed
  again. **Fix:** 1 s settle, and every press that moves anything other than one is logged.
- run-20261214-151557 (41fbd27): **m5-1105-wait verified first try**, then 1550/5941 verified
  with 1 recovery (tick 3267692). Stopped by hand at **m5-1551-recipe**: `set_recipe` asks
  for `inserter`, and memory reads `burner-inserter` after every click (3 attempts x 4
  recoveries). `do_set_recipe` always clicks the picker's first result, and the search for
  "inserter" lists the burner inserter first. That is the craft-search bug of m5-0556
  (`live/craftsearch.py`), now in the recipe picker.

Z inserts over their count: 11 of 21 open-loop (by up to 4); 2 of 25 counted with the
0.3 s settle (6/5, 3/2). In run-20261214-151557, run.log shows **7 presses that moved 2**
(m5-1047, m5-1049 x3, m5-1056 x3). Real doubles happen at "speed 1", and they all came
while the slow suite was loading the host. FAST.md's lab table saw only 1 per 0.09 s press
at N=1. Likely: under CPU load the game runs more than one tick per rendered frame, and the
held key repeats per tick. A count cannot take a double on the last item back.

**Next:** (1) m5-1551: `set_recipe` must click the recipe's own slot in the picker
(`craftsearch.layout` / `result_slot` give column and row; the picker's pitch is still to be
measured from a frame with the picker open). The sim must model the picker as it models
the crafting search. (2) The drop key's double on the last item under load: no tests or
other jobs on the host during live drop presses, or a measured hold that a frame cannot
repeat. (3) The supervisor accepted m5-1101 (19 of 20 gears) on "state holds on
re-observation". An item_delta shortfall should not be accepted that way.

## Campaign C4 iter 12 (2026-12-14): the recipe picker's slot and spelling; the bus chest is sim-only

**m5-1551-recipe (070b6eb).** An assembler's recipe picker lays out search results like the
crafting grid: 10 to a row at 30 px, but only recipes the machine can craft. The frame at
48:58 of run-20261214-151557 shows "inserter" listing the burner inserter, the inserter and
the long-handed inserter at x 505, 535 and 565. `do_set_recipe` always clicked the first.
**Fix:** the compiler records the machine at each spot (`machine_at`) and emits the picker
`slot` (`craftsearch.picker_unlocked` + `result_slot`). The action moves its click by
`CRAFT_PITCH`. The sim sets whatever sits at the clicked slot, so a missing slot now fails
offline.

**m5-1653-recipe (b26d806).** The picker showed "Nothing found" for "long handed inserter"
(run-20261214-164200, 9:31): the game's search does not read the hyphen in "Long-handed" as a
space. **Fix:** `craftsearch.query` types the English name as the game spells it, for both
craft and set_recipe. The model matches the whole text, not word by word, so it predicts
that miss.

**Live, x10, NOT pristine.** Mid-M5 checkpoints were cut from autosaves with
`checkpoint.write_checkpoint`:
- run-20261214-164200, from `M3-run-20261214-151557` (1550 kept): **m5-1551 verified first
  try**, through the change-recipe path. Then 1652/5941, stopped at m5-1653 (above).
- run-20261214-165427, from `M3-run-20261214-164200` (1652 kept): **m5-1653 verified first
  try**. Then **2818/5941 verified with 1 recovery**, stopped by hand at **m5-2819-wait**.
  m5-1659's first attempt was lost to an autosave: the click landed in the save's freeze and
  no machine GUI opened. The attempt loop recovered it.
- New checkpoint `M3-run-20261214-165427` holds 2818 verified steps.

**m5-2819-wait, the next blocker.** The wait asks for 24 iron plates in the bus chest at
(-30.5,-41.5), and it held 0 for the whole 1800 s. That chest (`Compiler.bus_chest`, placed
`connected=True` at m5-0400 with filters coal / copper-plate / iron-plate) is a simulator
abstraction: `SimWorld._bus_window` fills any connected container from the shared pool. Its
docstring says "Live, each filter is one filtered inserter off the bus", but nothing within
6 tiles of the chest is ever placed. Live it holds the 100 coal inserted by hand at m5-0404 and no plates.
Every M5 take from it (m5-2821 onwards, ~60 takes) depends on this.

**Next:** build the bus chest's feed for real. Either a filtered inserter per item, fed
from the smelter columns' plate belts (C3's beltnet routing), or put the takes on the
smelter output belts / furnaces themselves. The sim must stop filling "connected"
containers that nothing feeds (REFUSE what the game refuses).

**Other:** the model-M5 sim test (`test_m5_automates_red_science`) fails its 4 h bound at
14442 s, the same number on the parent commit (older than this iteration).

## Campaign C4 iter 13 (2026-12-14): the hands' plates come from belted columns, not the bus chest

**m5-2819-wait (8df01f9).** In run-20261214-165427 the run took every crafting plate out of the
monitor chest: 46 iron takes (1704 plates) and 12 copper takes (266 plates). That chest is
`connected`, which means the simulator fills it from the shared pool. Nothing fills it in the
game. **Fix:** M5 builds one belted smelting column per plate for the hands
(`Compiler.hand_feeders`, `HAND_ALLOWANCE` = 1 plate/s, four stone furnaces). Each column has
its own belted ore and coal drills, and its plate lane ends in a chest through an inserter
(`chest_sink`). `plate_source` sends every plate take to that chest. Two more changes came out
of it:
- A belted smelter no longer marks its plate as being on the bus.
- `_wire_chain` keeps poles off the tile in front of a belted module's input port. A coal
  column's pole had stood on the copper column's ore-lane entry.

On the model map the hand columns' drills use up ore that M10 needs. There the compile runs
again without them and records a layout gap.

**Offline:** on the real map with finite ore, M5 runs in the sim with 7794 steps, 21987 game s
and 0 failures. No M5 take reads a connected chest. The new tests in `tests/test_beltnet.py`
fail on the old code.

**Live:** M5 now differs from m5-0406 onward, because coal and power are sized for the new
columns. Only `M3-run-20261213-223312` (222 steps kept) can resume it. In the live compile the
first hand chest is placed at about m5-2401.
run-20261214-181058 (x10, NOT pristine) from that checkpoint verified 455/8500 with 0 recoveries
up to m5-0455. Then m5-0456-insert (5 stone furnaces into the cell assembler) failed: "could not
put stone-furnace back: it is still on the cursor". It failed at 18:29:58, the same second as an
autosave, and every retry of m5-0457 failed the same way. **Next:** fix m5-0456, then resume from
the new checkpoint `M3-run-20261214-181058` (453 kept) and carry the run past m5-2401 and
m5-2493 (the first hand take). The hand columns are not verified live yet.

## Next

Session 8 (calibration): the simulator's clock is now checked against the game
(`live/CALIBRATION.md`). Use `speedrun.py sim --calibrated` for timing decisions. On that clock
M9 strands on plate shortfalls in both planners (fix the compiler's stock projection), the LP
catalogue still uses idealised constants, and a live `--fast 10` M5 would fail its first rate
check (packs saturate the bus once research is done).

Session 7 (sim only): the model map now reaches a rocket. The default compiler launches at
61538 s and `--planner lp` at 48544 s. Next in the simulator:
1. Drills that move or grow when their 5x5 area is spent (finite ore stops both planners
   today; the same family as m5-0381).
2. `bench_planner.py` on the real seed-424242 map.
3. Then decide whether `--planner lp` becomes the default.

Live is unchanged: M5 still stops at m5-0381-wait.

Session 6 added `--fast N` (see above). It can cut the wall time of M5 iterations by about 3x,
but it has only been proven through M3, and its runs are never pristine.

The m5-0361 walk blocker is gone (session 5). M5 now stops at `m5-0381-wait`: the iron
under the first bootstrap drill is used up (see session 5 for the numbers and the
fix). Do that next: per-tile ore amounts into `SimMap` and the simulator, then the compiler.
Then resume or restart. A resume needs the mission recompiled into a copy of the run
directory and checked as identical up to the step it resumes at; `--resume`
alone replays the old `mission.json`. Expect more new failure families in M5 (electric
drills, belts and inserters, a bus chest, power for a real factory). Before a long run: no
game of ours running, `df -h /home` > 10 GB, run from an `rsync` copy of the tree.

Still on the table for speed (sim-measured, not done): the M2 hand-mined 60 coal (120 s)
and the two 50-plate waits could overlap with hand mining for M3; a second lab would cut
the 350 s of research by about half; research confirmation still waits for an autosave
(about two minutes) - the lab's pack count in memory is a faster "research is running"
signal.

## Video retention by disk pressure (replaces "newest 5")

Owner's request: "increase video storage to delete only when the harddrive is near full."

- `live/video.py`: `VIDEO_KEEP_RUNS` is gone. `VIDEO_PRUNE_ABOVE = 0.90` (used fraction of the
  filesystem holding the video root, df's definition `used/(used+avail)`; prune only above it) and
  `VIDEO_PRUNE_TARGET = 0.85` (delete oldest-first until at or below). Oldest = mtime, name
  breaking a tie. Never deleted: the newest run, the run being written, and a `keep` set
  (best/milestone runs; `--keep RUN` on the CLI). If those alone cannot reach the target the plan
  stops short and the log says "nothing is deletable". Space freed per run is its allocated
  blocks (`dir_bytes`), so the plan is pure (`prune_plan(runs, used, free, ...)`) and the
  filesystem is read once (`prune(..., usage=shutil.disk_usage)`).
- Overrides: `FBOT_VIDEO_PRUNE_ABOVE` / `FBOT_VIDEO_PRUNE_TARGET` (env), `--above` / `--target`.
  Needs `0 < target <= above <= 1`; `--above 1` disables pruning.
- CLI: `python -m live.video prune [--dry-run] [--keep RUN]...` (root: `FBOT_VIDEOS`, default
  `~/Videos/factorio-speedrun`); `capture` is unchanged. `finish()` still calls `prune()` after the
  report copy, with its own run protected.
- **Heads-up**: if the disk is already above 90% when a run finishes, the new default starts
  deleting then. Run `python -m live.video prune --dry-run` first to see the list; set
  `FBOT_VIDEO_PRUNE_ABOVE=1` to switch it off until you have copied out what you want.

## AZ harness: self-play + MCTS on a macro-world (docs/AZ.md)

Owner's request: an AlphaZero-style guided self-play and MCTS training harness (ROCm, Adam),
a custom ANN that infers in under 10 ms p90, stateless first. Everything is in `az/` and
`live/azinfer.py`; the design, the measured latency table, the ROCm recipe and the results
are in `docs/AZ.md`. The default runtime path stays numpy-only: `tests/test_az_runtime_imports.py`
asserts no runtime module loads torch.

- A0: SimWorld is too slow to search (40-51 ms to clone, 20-30 ms per primitive), so search runs
  on `az/macro.py` (108 actions, ~40 us per step) calibrated against SimWorld (`az/calib.py`:
  0 refusals in 6068 actions, plan-time error -0.05% mean, 0.45% worst) and every plan is
  judged by replay (`az/executor.py`, `az/validate.py`).
- Baseline: the compiler's M1-M3 mission finishes both technologies at 1999.9 s of SimWorld
  game time on the real map (`world.COMPILER_M3_S`, pinned by a test).

## C10 step 1: mission route metrics baseline (`live/routemetric.py`, 2026-12-20)

`live/routemetric.py` measures per-milestone and total walk count, straight-line distance,
short walks (<3 tiles), revisits (within 4 tiles of one of the last 12 stops), and long
round trips (>=20 tiles returning within 4 tiles of a stop departed in the last 12 walks).
Wired into `live/speedrun.py` (`write_report`) and `live/lan.py` (`report.json` under
`route_metrics`). Baseline on the seed-424242 compiled M1-M5 mission (3130 steps):

| milestone | walks | distance (tiles) | short (<3t) | revisits (<=4t / last 12) | round trips (>=20t) |
|---|---:|---:|---:|---:|---:|
| M1 | 6 | 299.1 | 1 | 1 (16.7%) | 0 |
| M2 | 10 | 501.1 | 1 | 4 (40.0%) | 2 |
| M3 | 44 | 2960.6 | 12 | 29 (65.9%) | 20 |
| M5 | 948 | 22856.6 | 482 | 793 (83.6%) | 168 |
| **total** | **1008** | **26617.5** | **496** | **827 (82.0%)** | **190** |

## C10 step 2: route-aware reordering of build layers (`live/routeopt.py`, 2026-12-20)

The compiler stands `3 + size/2` tiles from each placement and re-walks whenever the next
target is closer, so a belt laid along the character's heading cost one walk per tile.
`live/routeopt.py` post-processes the compiled mission: each *dependency layer* (a maximal run
of `walk`/`place` steps of one milestone, none with a `require`) holds independent
placements, so its walks are dropped and re-planned: greedy stand points that cover the most
remaining placements within reach (never on a site of the layer, standable, not walled in),
the layer's final position kept so later steps' reach assumptions hold, and a layer rewritten
only when the route is shorter or has fewer walks at <=10% (+2 tiles) more distance.
`Config.route_opt` (default on) switches it; the planned compiler's reference compile (the MILP
catalogue) runs with it off. Result recorded in `mission.meta["route_opt"]`.

Same offline compile (`python -m live.speedrun compile --through M5`, seed 424242, nauvis-like
sim map; note the step-1 baseline above came from a different map read), before -> after:

| metric | before | after |
|---|---:|---:|
| steps | 3235 | 2767 |
| walks | 1093 | 625 |
| distance (tiles) | 10807.8 | 9861.4 |
| short walks (<3t) | 552 | 134 |
| revisits (<=4t / last 12) | 900 (82.3%) | 451 (72.2%) |
| round trips (>=20t) | 105 | 85 |

## C12 cheap transfers (tolerance inserts) - offline part

`live/cheapinsert.py` plans an insert as stack / half / drop ops that land in
`[want, want + slack]`; `LiveBackend._cheap_insert` runs them with one
inventory read per round. `--cheap-inserts on` (default off) enables it;
`--half-transfer on` additionally uses ctrl+right and stays off: what
ctrl+right does with a held stack (round-up rule, where the rest goes) has NOT
been probed on a real game yet (the HALF.md table, S = 1,2,5,11,50,51,100).
Steps with `exact: true` keep the old per-item path. The run report records
`insert_steps` (presses and seconds per insert step). Not done: the live probe,
the sim model of the rule, the M3->M5 live comparison against 53 s/insert step.
