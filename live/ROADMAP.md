# Roadmap: from first plates to rocket launch (achievements on)

Status: written 2026-12-09, updated 2026-12-10 after the mission compiler, the execution
engine and the offline model landed (branch `speedrun-executor`). Nothing here is a claim
that the bot can do these things today. "Verified" means checked live or by test;
"offline" means executed against the model in `live/simworld.py`, which idealises
logistics; "assumed" means not yet checked. Companion docs: `live/SPEEDRUN.md` (the
engine), `live/DESIGN.md` (what exists), `live/MOVER.md`, `live/WALKMEM.md`, top-level
`DESIGN.md` (planner).

## 1. Goal and constraints

Goal: one unattended run, vanilla Space Age 2.0.77 (base + official DLC only), from a fresh
freeplay map to a launched rocket, with achievements still enabled.

Hard constraints (inherited, do not relax without the owner):
- Game is our child process on a private Xvfb; input is XTEST only.
- Memory access is read-only. No console commands and no mods in the live game. Oracle
  commands run only on copies of saves. `~/.factorio/saves` is never touched.
- Real time: no `game.speed`, because that needs a command. One launch means hours of wall clock.

Open definition (decide before M9): what counts as "launch". Vanilla victory needs a satellite
on a rocket; in Space Age the launch also carries cargo to a platform. Assumed: the first
`rocket-launched` event. Confirm with the owner.

## 2. Where we are (honest inventory)

| Layer | State |
|---|---|
| Planner (`factorio_bot`): tech state, LP/solver, belt layout, blueprint string, research plan to `rocket-silo` | Exists, unit-tested, headless e2e verifier (`verify/e2e.py`) exists. The LP handles oil, cracking and fluids; with per-planet resources (added 2026-12-10) a Nauvis plan makes its own sulfuric acid instead of importing Vulcanus'. The *layout* engine still cannot route pipes. |
| Mission compiler + execution engine (`live/mission.py`, `live/engine.py`, `live/compiler.py`) | **New (2026-12-10).** A plan compiles to an ordered mission of individually verified steps; the engine observes, acts, observes again and verifies, with bounded retries, a journal and resume. The full run (M1..M10) compiles to ~8900 steps, of which 8753 execute verified offline.
See `live/SPEEDRUN.md`. |
| Offline model (`live/simworld.py`) | **New.** The same mission executed against a model built from the prototype data, in minutes instead of hours. Idealises logistics (one item pool, one pool per fluid, bounded machine input buffers); everything else - fuel in joules, craft times, research costs, trigger techs, the silo's 50 parts - comes from the data. |
| Boot, input, vision (`driver`, `fastinput`) | Verified: boot, intro dismissal, XTEST input, pixel-verified GUI states. |
| Sensing (`ticksensor`, `poselock`, `walkmem`) | Verified: tick, position, tiles and collision at about 1 us/tile. |
| Movement (`tickmover`, `nav`) | Verified on open ground: 110/110 moves within 0.25 tile. Weak: dense forest (1 of 40 failed), the demo's 2 of 12 moves failed without the obstacle grid, and bursty low UPS needs the closed-loop fallback. |
| Actions | All of them now exist as verified primitives in `live/actions.py` (craft, place, rotate, mine, mine_resource, insert, take, set_recipe, research, stamp, launch), each acting and then being checked against a fresh memory read. Live-exercised: walk, tree mining, crafting through the search dialog (M1 live run, 2026-12-10). Placement verified at 198/200 in R3; the first live run of the compiled mission found the character standing *on* its own build site, now fixed with a stand-off. Blueprint import + ghosts verified (R4) but locked behind `construction-robotics`. `set_recipe`/`research`/`stamp`/`launch` pixel constants are unconfirmed (`actions.NEEDS_CALIBRATION`). |
| Knowledge of world state | Inventory (with slot indices) and entities come from the M0 memory reader (`live/state.py`): a full snapshot in under 5 ms, validated 988/988 against the oracle. Entity *inventories* are now decoded too (embedded `Inventory` objects, found by their vtable), which is what makes insert/take/fuel verifiable - live-unvalidated so far. Research state, entity status and blueprint *ghosts* are still oracle-only (autosave copy, about 2 min latency). |

Summary: movement, low-level sensing, read-only world state and single-entity placement are
good. The missing executor is built: the whole run compiles, and everything through M8 plus
the blueprint milestone executes verified against the model. What is unproven is the live
GUI choreography for entity configuration (recipes, research, blueprint import), the last
stretch of the end game offline (the hand-craft plate budget), and the reliability of the
sensor locks over hours. Everything blueprint-scale still waits for `construction-robotics`
- which, newly measured, costs chemical science, so it cannot happen before M8.

## 3. Analysis: what a full run needs that we do not have

### 3.1 Observation (the biggest gap)
The planner reasons about the whole factory. The bot sees a position and a few counters.
Needed, read-only:
- **Inventory**: all slots, any item, instantly. Today: one slow-locked sensor per item.
  Candidate: the character's inventory object, reachable with the same
  breakpoint-harvest method as `Surface*` (`walkmem`). Layout unknown.
- **Entities near and anywhere**: type, position, direction, recipe, status, contents.
  WALKMEM.md found live entity lists (270 of 270 trees and rocks) but the entity
  bounding-box and field layout is undecoded.
- **Research**: queue, progress, finished set. Candidate: memory (force object), or a GUI read.
- **Events that end runs**: biter damage, character death, low power, a blocked belt.

### 3.2 Actions
Each needs a primitive with a read-back check (act, observe, retry or fail loudly):
craft, place at an exact tile and direction, rotate, pick up, insert or take items,
set a recipe, set a filter, queue research, mine entities, fast-transfer.
Cursor scatter on placement is the open problem (DESIGN.md lessons 1 and 2, and "Open at
time of writing").

### 3.3 Building at scale: blueprints
Hand-placing thousands of entities is not plausible. The planner already emits blueprint
strings. The vanilla route: import the string through the blueprint GUI, place the ghosts,
and let the character build them from inventory (ghosts build within reach). Measured in
R4 (2026-12-09): (a) **works** — our own X client owns the CLIPBOARD and the game reads it
on ctrl+V in the import box, 497 chars in 6.7 s, ghosts exact to the tile; (b) **false, and
it is the real blocker** — the import-string shortcut (and every other blueprint shortcut)
is locked until `construction-robotics`, so no blueprint pipeline before that tech, even
though `ALT+B` still yields a blueprint item; (c) still unverified (R5). The typed-string
fallback also works (58.5 chars/s), so (a) has a backup.

### 3.4 Planner gaps
- **Fluids**: the solver treats fluids as external inputs and the layout does not generate
  oil processing, steam power, or fluid recipes. Rocket silo needs rocket fuel, LDS and
  rocket control units, so it needs oil. Biggest planner blocker.
- **Resource logistics**: mining outposts, belt or rail lines from far patches, patch depletion.
- **Power**: generation scaling over time, fuel supply, pole coverage.
- **Defence**: biters. Freeplay enemies are on. Pollution attacks begin within the first hour.
- **Model drift**: the plan assumes ideal throughput. Reality drifts, so we need
  measure, compare and replan.

### 3.5 Time and compute
A human speedrun is about 2 to 3 hours. A bot will be slower, and late-game bases can
drop UPS. Our tick-exact mover degrades below 60 UPS (documented). The recorder and sensors
cost CPU. Expect a many-hour run, so crash recovery (resume from an autosave) is part of the
design.

## 4. Blockers (ordered)

1. ~~No generic world-state reader~~ — **done** (M0 `live/state.py`: inventory + entities
   + pose + tick in one snapshot). Still missing from memory: research state, entity
   status, and blueprint ghosts (all oracle-only).
2. ~~Placement is not reliable~~ — **done** (R3: 99.0% on the exact tile, misses detected
   by read-back). Configuration (feeding, recipes, filters) is still unverified.
3. Blueprint import works (R4) but needs `construction-robotics`, and
   `construction-robotics` costs **chemical science** (prerequisite chain through
   `robotics`), so the blueprint pipeline cannot run before blue science: M4 moves after
   **M8**, not after M3. Everything before that is hand-placed, which R3 says is fine
   (198/200 on the exact tile). Ghost-building speed (R5) is still unmeasured.
4. ~~Planner cannot produce fluids, oil, steam power or the silo's inputs~~ — **half
   done**. The LP plans the whole fluid chain (crude -> refining -> cracking -> plastic,
   sulfur, acid, solid and rocket fuel) and, with `gd.planet_resources("nauvis")`, imports
   nothing but ore, coal, crude and water. What is still missing is the *layout* half: the
   layout engine cannot route pipes, so fluid modules are emitted as machine grids with
   their recipes set and recorded in `mission.meta["layout_gaps"]`.
5. ~~No mission compiler~~ — **done** (`live/mission.py` + `live/engine.py` +
   `live/compiler.py`; the whole run compiles to 4974 verified steps, and
   `live/simworld.py` executes it offline). See `live/SPEEDRUN.md`.
6. No defence or survival logic. Nothing in a compiled mission fights biters.
7. No crash recovery or run supervision for multi-hour runs. The engine's journal makes a
   run *resumable* (`speedrun.py live --resume`), but nothing restarts the game from an
   autosave or re-locks the sensors on its own.
8. Research state is not readable from memory, only from an autosave through the oracle
   (~2 min latency). Without `--research` every research step comes back *unverified*.

## 5. Risks to experiment on and validate

Each: what could be wrong, the experiment, pass criterion, and what we do if it fails.

| # | Risk | Experiment | Pass | If it fails |
|---|---|---|---|---|
| R1 | Character inventory layout cannot be found like `Surface*` | Breakpoint-harvest on an inventory function (symbols exist in `.symtab`), decode slots, compare to the GUI and a count sensor | 100% match on 10 randomized inventories, read under 100 us | Keep count sensors for the 5 to 10 items that matter, read the rest from GUI pixels |
| R2 | Entity layout is undecodable or races the sim thread | Decode bounding box and type for built entities on a save copy, read twice and compare, ground truth from the oracle | 100% agreement with the oracle on position/type/recipe, no torn reads in 1e4 reads | Use the oracle on 30 s autosaves plus local screenshots for local verification |
| R3 | Cursor scatter makes placement unreliable | Place 200 entities across varied tiles, measure landing error against the oracle, vary dwell, mouse path and zoom | 99% on target tile, any miss detected by read-back | Place via blueprint ghosts, which carry their own positions |
| R4 | Blueprint import without console is not possible | Put a string on the Xvfb clipboard (own X client owning the selection), ctrl+V into the import dialog, place and inspect ghosts | Round trip of a 50-entity blueprint, ghosts at exact tiles | Type the string via XTEST (measure time), else restrict to hand-placed small modules |
| R5 | Ghost-building by the character is too slow or needs items we lack | Time to build a 100-entity ghost set with items in inventory | Under 3 min per 100 entities | Prebuild in stages, batch crafting, build while moving |
| R6 | Achievements get disabled by something we do | Audit each step (map-gen settings, blueprint import, any dialog). The Steam flag is visible on the save: check a copy for the "achievements disabled" marker after each new technique | No marker after a full milestone run | Drop the technique, or the owner accepts non-achievement runs |
| R7 | Biters end runs | Run 3 hours unattended on 3 seeds with the minimal defence plan, record deaths and attacks | Survives 3/3 | Move to a settings change (verify that it does not disable achievements: R6), turret clusters near polluters |
| R8 | UPS collapse in mid/late game breaks mover timing | Run a 150-machine base on the host, log UPS and mover error | Mover error p95 under 0.25 tile at 30 UPS | Closed-loop only mover in late phases (already built, measure it) |
| R9 | The planner's fluid/oil design is wrong | Headless e2e on save copies: build the oil blueprint, run 10 min, measure outputs against the plan | Within 15% of planned rate | Use proven community blueprints as fixed modules, parametrised only by count |
| R10 | Plan drift compounds | Run M5 and M6 with a measure-and-compare loop and inject a fault (starve an input) | Detects within 2 min, recovers or stops with a diagnosis | Add per-stage throughput sensors, shorter checkpoint cycle |
| R11 | Multi-hour run reliability (leaks, X, sensor re-lock after reload) | 6 hour soak with a no-op/idle-walk workload and periodic save/restore | No crash, sensors re-lock in under 5 s after a game restart | Supervisor that restarts the game from the latest autosave and re-resolves cached offsets |
| R12 | Silo needs an unplanned resource quantity | Dry-run the research plan and silo bill of materials in the planner: total plates, time, power | Matches a human-speedrun order of magnitude | Revisit the strategy before building anything |
| R13 | Entity inventories cannot be decoded, so insert/take/fuel stay unverifiable | Scan an entity for vptrs into `_ZTV...Inventory...` tables, decode with the R1 ItemStack layout, compare against the GUI and the oracle after feeding a furnace | Contents match the oracle on 10 fed entities | Verify feeding indirectly from the furnace's recipe field and the player's inventory delta |
| R14 | The compiled mission is incoherent (not enough ore/power, wrong tech order) and only a live run would show it | Execute the same mission offline against a data-derived model (`live/simworld.py`) and require every step to verify | M1..M10 all verified offline, rocket launched | Shorter milestones, oracle checkpoints every stage |

### Status (measured; details and raw data in `live/STATE.md` + `live/runs/m0/`)

- **R1 inventory — PASS (2026-12-09).** Character main inventory decoded from
  memory (`Character+0x3c0`), 11/11 GUI matches and 3/3 oracle checkpoints
  exact; full decode 19.9 µs p50 (criterion <100 µs). Count sensors retired.
- **R2 entities — PASS (2026-12-09).** Name/position/direction/recipe decoded;
  **988/988** entities exact against an oracle dump on a built-up map, 0 torn
  reads in 1e4 double-reads. Entity *status* is computed code, not a field —
  still oracle-only.
- **R3 placement — PASS (2026-12-09).** 200 placements, **198/200** on the
  exact target tile (99.0%), **0** wrong-tile landings; the 2 misses placed
  nothing at all and were caught by read-back. The old "cursor scatter" was an
  uncalibrated screen scale (48.13 px/tile, not 32).
- **R4 blueprint import — PASS with a gate (2026-12-09).** Clipboard ownership
  on our own Xvfb + `ctrl+V` in the game's "Import string" dialog imports the
  planner's 497-char string in 6.7 s; stamping it puts **100/100 ghosts** at
  exactly the blueprint positions with **0.0 tile** anchor error (two blocks:
  one clipboard-imported, one typed). Typed fallback works and costs 58.5
  chars/s. **But every blueprint shortcut — including "Import string" — is
  locked until `construction-robotics` is researched** ("This shortcut
  requires the Construction robotics technology"), so the blueprint pipeline
  (M4) cannot start before that tech; `ALT+B` does still hand out a blueprint
  item pre-tech. Ghosts are invisible to the M0 memory reader, so ghost
  verification is oracle-only for now.

## 6. Intermediate goals

Each milestone has a measurable exit test and a saved game as a fixture. Keep an autosave
from every completed milestone so later work restarts from there (a save copy placed in a
fresh workdir boots as a new session): the cheapest way to iterate on late stages without
replaying hours.

Milestones are **goals** (what must be true), not procedures: each one is a predicate over
state the sensors and the simulator both read (techs researched, items held, entities
built, production over a window, rockets launched). *How* to get there is the compiler's
business. The goals, their predicates and their order live in `live/goals.py`;
`python -m live.goals` prints the DAG with the reason for every edge.

| M | Goal | Exit predicate | Derived prerequisites (direct; all) |
|---|---|---|---|
| M0 | Read-only state API (a sensor, not a goal) | R1, R2 pass; snapshot under 5 ms; matches oracle on a save copy | - |
| M1 | Verified action primitives | a machine set to `iron-plate`; >= 8 iron plates held. (Each primitive verified by read-back is a property of the mission log, not of game state.) | none |
| M2 | First plates, unattended | a mining drill built; >= 100 iron plates held | M1 |
| M3 | Electric power and the first research | an electric generator and a lab built; `automation` and `electric-mining-drill` researched (a lab only runs powered, so the research is the power proof: entity status is not readable) | M2; M1, M2 |
| M5 | Red science automated | a machine set to `automation-science-pack`; red packs produced at >= 85% of plan over 10 min | M3; M1-M3 |
| M6 | Green science, sustained | a machine set to `logistic-science-pack`; green packs at >= 85% of plan over 30 min | M5; M1-M3, M5 |
| M7 | Oil products | `oil-processing` researched; plastic and sulfur at >= 85% of what blue science at plan needs, over 10 min | M6; M1-M3, M5, M6 |
| M8 | Blue science automated | a machine set to `chemical-science-pack`; blue packs at >= 85% of plan over 10 min | M7; M1-M3, M5-M7 |
| M4 | Blueprint pipeline | the `import-string` shortcut unlocked; a roboport built; a construction robot held; a stamped blueprint's 50 entities standing at their tiles (R4, R5) | M8; M1, M3, M5-M8 |
| M9 | Rocket silo researched, materials stocked | `rocket-silo` researched; the silo or its full bill of materials held | M8; M1, M3, M5-M8 |
| M10 | Rocket launched | >= 1 rocket launched (and R6: no console, achievements on) | M9; M1, M3, M5-M9 |

**How the order is derived.** Each predicate's techs, items and entities are expanded
through the game data (`factorio_bot/data/game-data.json`): tech prerequisites, research
unit costs, trigger techs, the lab that research runs in, the generator every electric
entity needs, the tech unlocking each recipe, the machine each recipe needs, ingredients,
the drill or pump for each resource, and the tech gating each GUI shortcut.
Goal G requires goal H when G needs something H's predicate asserts: a tech H researches
(*implied*), an item H produces at a rate (*implied* when G needs it at a rate, *supply*
when G needs a finite amount), or an item H holds / an entity H has built (*delivery*).
Implied edges must be acyclic; a supply or delivery edge that would close a cycle is
reported instead of kept (the bootstrap: M3 needs red packs, the only goal automating them
is M5, which needs M3's `automation`, so M3 makes them by hand). Topological sort,
tie-break: among goals whose prerequisites are placed, the lowest number first.

The derived order is `M1, M2, M3, M5, M6, M7, M8, M4, M9, M10`, the same sequence the
compiler used by hand, but now each adjacency has a reason or is shown not to need one:

- **M4 after M8 is derived**: the `import-string` shortcut is locked until
  `construction-robotics` (the game's shortcut prototype says so), and that research costs
  100 `chemical-science-pack`, which M8 produces.
- **M4 before M9/M10 is not a requirement**: neither the silo, its research, nor the
  rocket parts need construction robotics. Nothing requires M4; it sits before M9 only by
  the tie-break.
- **M1 before M2** is a *delivery* edge only (M1's predicate has a stone furnace set to
  iron plates; M2's plates are smelted in one), not a capability dependency.
- **M3's `electric-mining-drill`** is required by no later goal: the cheapest drill that
  can sustain an ore rate is the burner drill.
- **M9 does not need purple or yellow science**: in 2.0 `rocket-silo` costs red, green and
  blue only, so that wording is gone.
- M5 before M6, M6 before M7, M7 before M8, M8 before M9 are all real (research of the
  next stage eats the packs the previous one makes; blue packs take sulfur at a rate).

Known gaps between these predicates and what the compiler checks today: the compiler's
M6 rate check uses a 10-minute window (the goal: 30), its M7 checkpoint checks the
refinery's recipe rather than plastic and sulfur rates, its M9 checkpoint does not check
the silo's materials, and its M4 demo stamps 10 entities (the goal: 50). R7 (three
seeds), R9 and R10 are tests of the method, not state, so they are not in the predicates.

Estimated order of difficulty: M0 and M1 are the foundation and are the next work, M4 is
the largest unknown for scaling, M7 is the largest planner change.

### What the compiler emits, and where it has been executed

The compiler (`live/compiler.py`) emits the milestones in the order derived by
`live/goals.py` (above): `M1, M2, M3, M5, M6, M7, M8, M4, M9, M10`. The step counts and modelled game time
below are from the offline model (`live/simworld.py`), which executes the identical mission
with the identical read-back contracts. "Offline" is not "live": it idealises belts,
inserters and pipes (see `live/SPEEDRUN.md`).

| M | steps | offline result |
|---|---|---|
| M1 | 31 | all verified, 1.3 min modelled; also **run live** (see below) |
| M2 | 71 | all verified, 9.5 min modelled, 100 iron plates collected |
| M3 | 157 | all verified, 38 min modelled, `automation` + `electric-mining-drill` researched |
| M5 | 1728 | all verified, 3.1 h modelled, red packs **at the planned rate** |
| M6 | ~2400 | all verified, green packs at rate |
| M7 | ~2700 | all verified, crude flowing, chemistry built and configured |
| M8 | 4430-8700 | **all verified**, 12-17 h modelled, blue packs at rate, 33 technologies, the mall built and a roboport standing |
| M4 | +13 | **all verified**: a blueprint stamped and built by construction bots |
| M9, M10 | 8935 total | **8753 of 8754 attempted steps verified**; strands waiting for iron plates to hand-craft with (`live/runs/sim/m10-offline-run.json`) |

The whole run is about 5100 steps: ~2200 placements, ~390 inserts, ~320 hand crafts,
~220 waits, ~180 takes, ~165 resource-mining bursts, ~110 clearings, 40 recipe settings,
28 researches, 5 blueprint stamps, 11 checkpoints and one launch.

Each milestone from M5 on ends with a **rate check** (`production_delta` over a 10-minute
window at 85% of the planned rate), which is the roadmap's "within 15% of plan" exit test
expressed as a verifiable condition rather than a note.

Six plan-level bugs came out of running it offline, each of which would have cost a live
evening: a per-pack smeltery that starved the later science (the shared pool drains to the
first consumer), machines with unbounded input buffers (same cause, finer grain), machines
with no output backpressure (13 000 spare transport belts while blue science ran at a third
of plan), late hardware with no hand route (an electric furnace needs plastic), a mall that
needed an electric furnace to build the electric furnaces, and a blueprint stamped before
any roboport existed to build its ghosts.

### Live runs of a compiled mission (2026-12-10)

Eight `-m game` runs of the compiled M1 mission against a real game, each one compiled
against the *real* map (oracle dump of a fresh seed-424242 save) and executed through the
engine. Raw results: `live/runs/m1/m1-live-runs.json`.

**Verified live, by read-back:** boot and intro dismissal, the tick lock, the pose lock,
the M0 state attach, **walk** (tick-exact mover, checked against the pose sensor), **tree
mining** (closed loop on the memory entity reader), **crafting** through the character
screen's recipe search (checked by the inventory delta), and **placement on the exact
target tile** (checked by the entity reader).

**Found live — five bugs no offline run could have shown:**

1. The compiler walked the character *onto* its own build site; the character's collision
   blocks the placement. The read-back said it exactly: "no wooden-chest within 0.6 of
   (4.5, 4.5) (found character instead)". Fixed with a stand-off on every action that
   hovers a tile.
2. A placement click issued right after the inventory closes registers at the *old* cursor
   position (the inventory slot): the item is consumed and the building appears next to the
   character. Fixed by parking the cursor on the target and letting the game sample it for
   several frames before pressing (DESIGN.md lesson 1, one layer deeper).
3. Asserting `direction=0` on a wooden chest is unverifiable — its class stores no
   direction, so the memory reader returns None and the engine honestly reported the step
   *unverified*. The compiler now only asserts a direction when it asked for one.
4. A world click mapped from a *drifting* pose lands on the wrong tile. Fixed by releasing
   the movement keys and waiting for two agreeing pose reads before mapping any click.
5. Inserting one item per right-click does nothing on the real game. Switched to the
   ctrl+click fast transfer that `mission_first_plates` had already proven; an *exact*
   insert count is now an open calibration item.

**Still open:** the tick and pose locks are flaky run to run (3 of 8 runs lost one of them,
one of those while a simulator run shared the host — DESIGN.md lesson 14). A multi-hour run
needs them to re-lock reliably, which is R11's territory. insert, take, rotate and the
furnace recipe read-back have not yet run live.

## 7. Method (how we avoid fooling ourselves)

- Separate two questions. Does the plan work? Test it headless on save copies, where
  commands are allowed, so planner bugs do not cost live hours (`verify/e2e.py`). Can the bot
  execute it? Test live, vanilla, achievement-safe.
- Every action returns an observed delta. A silent success is never accepted.
- Every milestone ends with an oracle checkpoint on a save copy and the `assert_pristine`
  audit.
- Failure budget: if an experiment misses its pass criterion after two honest attempts, record the
  result in this doc and switch to the listed fallback, instead of continuing to tune.
- Keep results in `live/runs/` as JSON, so claims here can be rechecked.

## 8. Next three steps

1. **Finish the M1 live run on an idle host.** Three primitives are verified live; the
   remaining ones in that mission (insert, take, rotate, and the furnace recipe read-back)
   have never run against the game. Nothing else should be running while it does, because
   the pose lock fails under tick bursts.
2. **Calibrate the four GUI primitives** (`actions.NEEDS_CALIBRATION`: set_recipe,
   research, stamp, launch) in a lab session, and add entity-inventory validation against
   the oracle (R13) while a furnace is being fed.
3. **Route fluids in the layout engine** (blocker 4's remaining half) so the oil and
   chemistry modules stop being machine grids, and give the run a supervisor that restarts
   from an autosave (blocker 7).

## 9. Decisions needed from the owner

- The run researches `construction-robotics` even though the silo does not need it (3000
  of about 16000 lab-seconds), purely to unlock the blueprint pipeline and the bots that
  build ghosts. Worth it, or should M4 be dropped from a speedrun?
- The offline model idealises logistics. Is a green simulator run an acceptable gate for
  starting a multi-hour live attempt, or should every module get a headless
  throughput test on a save copy first (R9-style)?

- Definition of "launch" (see section 1) and whether non-achievement runs are acceptable as
  a fallback.
- Whether blueprint import by clipboard is acceptable under the "no console, vanilla input"
  rule. It uses only a vanilla GUI path, but it is new surface for R6.
- Compute budget: a multi-hour unattended run on this host (Rainier) with the GPU shared.
