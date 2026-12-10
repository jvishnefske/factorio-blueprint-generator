# Roadmap: from first plates to rocket launch (achievements on)

Status: analysis, written 2026-12-09 on branch `tick-mover`. Nothing here is a claim that
the bot can do these things today. "Verified" means checked live or by test, "assumed"
means not yet checked. Companion docs: `live/DESIGN.md` (what exists), `live/MOVER.md`,
`live/WALKMEM.md`, top-level `DESIGN.md` (planner).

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
| Planner (`factorio_bot`): tech state, LP/solver, belt layout, blueprint string, research plan to `rocket-silo` | Exists, unit-tested, headless e2e verifier (`verify/e2e.py`) exists. Outputs a plan and blueprints; nothing executes them. |
| Boot, input, vision (`driver`, `fastinput`) | Verified: boot, intro dismissal, XTEST input, pixel-verified GUI states. |
| Sensing (`ticksensor`, `poselock`, `walkmem`) | Verified: tick, position, tiles and collision at about 1 us/tile. |
| Movement (`tickmover`, `nav`) | Verified on open ground: 110/110 moves within 0.25 tile. Weak: dense forest (1 of 40 failed), the demo's 2 of 12 moves failed without the obstacle grid, and bursty low UPS needs the closed-loop fallback. |
| Actions | Mining with memory-verified counts, crafting via search dialog with verified ingredient use. Placement verified: 198/200 on the exact target tile once the screen scale was calibrated (R3). Blueprint import + ghost stamping verified (R4), but locked behind `construction-robotics`. Feeding unverified. Only one vertical-slice mission (`mission_first_plates`), with its plates-smelted verdict still pending. |
| Knowledge of world state | Inventory and entities come from the M0 memory reader (`live/state.py`): a full snapshot in under 5 ms, validated 988/988 against the oracle. Research state, entity status and blueprint *ghosts* are still oracle-only (autosave copy, about 2 min latency). |

Summary: movement, low-level sensing, read-only world state and single-entity placement are
good. What is unproven is configuring entities (feeding, recipes, filters) and verifying it,
and everything blueprint-scale has to wait for `construction-robotics`.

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
3. Blueprint import works (R4) but needs `construction-robotics`, and ghost-building by
   the character is still unmeasured (R5), so scaling beyond hand building is blocked
   until the bot can research that tech — i.e. M4 moves after M3.
4. Planner cannot produce fluids, oil, steam power or the silo's inputs.
5. No mission compiler: nothing turns a `Plan` into ordered live actions with checkpoints.
6. No defence or survival logic.
7. No crash recovery or run supervision for multi-hour runs.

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

| M | Goal | Exit test |
|---|---|---|
| M0 | Read-only state API: inventory, entities in radius, research state, tick, position, in one module with a `snapshot()` | R1, R2 pass; snapshot under 5 ms; matches oracle on a save copy |
| M1 | Verified action primitives (place, rotate, pick up, insert, take, craft, set recipe, queue research), each returning the observed delta | 200 mixed actions, 99% verified correct, failures detected, never silent |
| M2 | First plates, unattended: burner drills on ore feeding furnaces, fuel loop | 100 plates in a furnace stack with no human input, verified by M0 |
| M3 | Power plus lab: steam power, one lab, hand-fed red science, first tech finishes | Research `automation` completes, verified |
| M4 | Blueprint pipeline: planner string to ghosts to built entities (needs `construction-robotics`, see R4) | R4 and R5 pass; a 50-entity blueprint built at the right tiles |
| M5 | Red science automated at a planned rate | 10 min measured within 15% of plan |
| M6 | Green science plus expanding mining and smelting; defence v1 | 30 min soak, survives 3 seeds (R7), mining depletion handled |
| M7 | Oil: crude, refinery, plastic, sulfur, steam/solar power scaling | R9 pass; plastic and sulfur at planned rate |
| M8 | Blue science and the mid-game bus | Chemical science pack at rate; plan drift loop (R10) active |
| M9 | Purple and yellow science, high-tier research, rocket silo researched | `rocket-silo` researched, bill of materials for the silo in the chests |
| M10 | Silo built and rocket launched | Launch event observed; run log shows no console use and achievements still enabled (R6) |

Estimated order of difficulty: M0 and M1 are the foundation and are the next work, M4 is
the largest unknown for scaling, M7 is the largest planner change.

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

1. M1 action primitives with observed deltas (insert/take/set recipe/rotate on top of the
   verified place + mine), since R1–R4 removed the sensing and placement unknowns.
2. Finish `mission_first_plates` to a verified verdict, which also becomes the M2 fixture.
3. Re-plan M3/M4 around the R4 gate: `construction-robotics` has to be researched before
   any blueprint work, so M3 (power + lab + first tech) now carries that tech, and R5
   (ghost-building speed) can only be measured after it.

## 9. Decisions needed from the owner

- Definition of "launch" (see section 1) and whether non-achievement runs are acceptable as
  a fallback.
- Whether blueprint import by clipboard is acceptable under the "no console, vanilla input"
  rule. It uses only a vanilla GUI path, but it is new surface for R6.
- Compute budget: a multi-hour unattended run on this host (Rainier) with the GPU shared.
