# Biters: what the live bot does about nests and attacks (design)

Card t_0490c7d9. Status: **design, nothing here is built yet** except what PR #71 already
does (a dead character and a walk into a nest end the run with a reason; the compiler keeps
64 tiles clear of the nests it is told about). This document decides what comes next and in
what order, from measurements on copies of live autosaves. The scripts and their raw output
are in `tools/spikes/biters/` (`results/`); the tables below are read from those files.

All experiments ran on the oracle's save-copy server with console commands, so they are
tainted by construction and touch no run directory. Each arm ran **once**; none of this is a
distribution. Horizons are short (27-98 game minutes for the attack arms).

## The answer in one paragraph

Replan **and** defend, for different hazards. Enemy *expansion* is the hazard the bot has
actually met: handle it by re-reading the nests from the run's own autosaves and recompiling
the unplayed part of the plan inside the run, instead of stopping for a human. *Attacks on
the base* have not happened in any live run so far, because the burner-stage factory makes
almost no pollution; they start within about a quarter of a game hour once the M5 plant
runs at full duty, and an undefended base is then mostly gone ten minutes later. That is
too fast for a reactive answer on a sensor that reports once per autosave, so the defence
has to be compiled into the plan ahead of the M5 power and drill block: research
`gun-turret`, then two turrets per 32-tile cell of the factory. Keeping expansion away with
cheap "stake" buildings does not work and is dropped.

## What was measured

### 1. The live runs so far: no attack, almost no pollution, steady expansion

`threat_spike.py` on the M3 checkpoint and on five autosaves of the two runs that resumed
from it (`results/threat.json`):

| save | game h | evolution | nests | buildings | nearest nest to a building | polluted chunks | spawners in pollution | buildings lost |
|---|---|---|---|---|---|---|---|---|
| M3 checkpoint | 2.07 | 0.029 | 313 | 17 | 170 | 0 | 0 | 0 |
| run-103430 autosave | 7.23 | 0.096 | 340 | 75 | 135 | 3 | 0 | 0 |
| run-190121 part 1 | 6.80 | 0.090 | 333 | 101 | 130 | 1 | 0 | 0 |
| run-190121 end | 8.33 | 0.109 | 342 | 133 | 130 | 0 | 0 | 0 |

- Total pollution on the surface never exceeded 10.2 units. No building was damaged or
  lost, and no enemy unit stood within 32 tiles of one. "Biters attacking the base" is a
  forecast for M5 onward, not something a run has hit.
- Expansion added 20-29 nests in about 6.3 game hours. The two runs started from the same
  checkpoint and got nests in different places (one at (-181, 164) beside the south-west
  coal patch, the other at (-68, 170) and (322, 60)). A nest list from an earlier run, or
  from the fresh map, does not predict this run's: only this run's newest autosave does.
- At the end of run-190121 the nearest nest to any located step of the M5+M6 plan was 100
  tiles away; 791 of 7102 located steps were within 128 tiles of one. One more expansion in
  the wrong place puts plan steps inside the 64-tile clearance.
- Evolution follows the time term alone so far: `e = 1 - 1/(1 + 4e-6 * game_seconds)` gives
  0.107 at 8.3 h against 0.109 measured. On that term alone: 0.20 at 17 h, 0.26 at 24 h,
  0.41 at 48 h. The expansion cooldown is `lerp(60 min, 4 min, 2e - e^2)`, about 49 game
  minutes at e = 0.1, and it shortens as evolution rises. The bot's pace is part of the
  threat: run-190121 had 873 of 8058 steps verified at 8.3 game hours.

### 2. Pollution from the planned factory: attacks come fast at full duty, not at a third

`pollution_spike.py` emits, every game second at each polluting machine site of the
compiled M5+M6 mission (155 sites; prototype rates, 1140 per minute in all; the plan through
M3 is 78), what that machine would emit at full duty. Terrain, trees and spawners behave as
in the game. Started from the run-190121 part 1 autosave (101 buildings), except the first
two rows, which ran on a later autosave of the same run (192 buildings):

| arm | emission / min | turrets | first attack seen | buildings lost | when | biters killed | magazines used |
|---|---|---|---|---|---|---|---|
| third | 376 | 0 | none in 98 min | 0 | - | - | - |
| full | 1140 | 0 | between 12.5 and 24.4 min | 55 of 192 | by 24.4 min | - | - |
| t0 | 1140 | 0 | 16.5 min | 7, then 71 of 101 | 16.5 min, 26.6 min | 0 | - |
| t1 | 1140 | 20 (1 per cell) | 16.8 min | 9 of 101, and 1 turret | 26.1 min | 96 | 23 (and 100 lost with the turret) |
| t2 | 1140 | 40 (2 per cell) | 15.9 min | **0** of 101 | through 36.6 min | 102 | 40 of 4000 |

The state is sampled every 30 s of wall time (1.5-4 game minutes), so the times are the
first sample that showed the event. "No spawner in pollution" at one sample is weak
evidence: a spawner absorbs what reaches it.

- At a third of full duty the cloud stopped growing (about 2770 units over about 128 chunks
  from minute 67 on) and never reached a spawner. Between 376 and 1140 per minute there is
  a threshold below which this base is not attacked at all. Where it lies is not measured.
- At full duty, arm t0 showed its first polluted spawner at 13.7 minutes and its first
  lost buildings at 16.5 minutes. The run reads an autosave every 2 game minutes and a dump
  takes seconds, so a sensor can see the cloud coming but cannot buy enough time to
  research, craft and place turrets after the first alarm.
- All attackers were small biters (evolution 0.09-0.13). Ammunition is not a constraint at
  this stage: about 1 magazine per game minute for the whole base, 0.2-0.4 per kill.
- Pollution also drives evolution: the full-duty arm rose 0.092 to 0.117 in 26.6 minutes,
  about five times what the time term alone gives. Medium biters (from e = 0.2) arrive
  hours earlier than the time-only forecast once M5 runs. Turret sizing against them is
  **not** measured.

### 3. Stakes do not keep expansion away

`stake_spike.py`: expansion cooldown cut to 30 game seconds, every 6th chunk in both axes
given wooden chests, about 230k ticks, share of the new nests by chunk distance to the
nearest stake chunk. The setup command ran twice in the staked arms, so they had about 2
and about 14 chests per stake, not 1 and 8.

| arm | new nests | same chunk | 1 chunk | 2 chunks | 3 chunks |
|---|---|---|---|---|---|
| no stakes (virtual grid), 79k ticks | 133 | 1.5 % | 18.0 % | 42.9 % | 37.6 % |
| no stakes (virtual grid), 225k ticks | 397 | 3.0 % | 15.9 % | 41.6 % | 39.5 % |
| ~2 chests per stake | 357 | 2.8 % | 14.3 % | 31.1 % | 51.8 % |
| ~14 chests per stake | 347 | 0.3 % | 6.9 % | 30.5 % | 62.2 % |

Buildings bias the choice (the game scores a candidate chunk `1 / (1 + 0.1 * buildings
nearby + ...)`, `map-settings.lua`), they do not exclude it: with 14 chests a nest still
settled in a staked chunk, and a third of all nests within 2 chunks. Two chests change
nothing measurable. Not worth plan steps. What it does say: a *dense* site (a drill field
has dozens of buildings) is a less likely target than open ground, so "a nest beside a site
that is already built" should be rarer than "a nest on a site still to be built".

## Hazards and what handles each

| | hazard | seen live | handled today (PR #71) | decision |
|---|---|---|---|---|
| H1 | the character walks into nest range | yes, 1 death | walk refused inside 48 tiles, fatal stop | keep |
| H2a | a nest settles on or near a site not built yet | yes | stop; a human restarts with `--enemies-from` | **replan inside the run** (slice 2) |
| H2b | a nest settles beside a site already built | no | stop | experiment first, then abandon-and-rebuild (slice 5) |
| H3 | pollution brings attack groups to the base | no (forecast: at M5) | nothing | **defence compiled into the plan** (slice 4), sensor (slice 1) |
| H4 | the character dies anyway | yes | fatal stop with a reason | **resume from the last autosave with a live character** (slice 3) |

Not in scope: clearing nests (no weapon that wins at this tech), walls, and modelling
combat in `simworld`. The simulator stays ignorant of enemies except for two refusals it
can state exactly: no site inside the nest clearance (done), and no polluting block without
its defence block (slice 4). Whether a defence *holds* is judged on the real game only.

## Slices, in order

Each is one card and one PR, with fakes for the unit tests and one live or save-copy check
named below. Slices 1-3 do not depend on each other's logic but all edit
`live/supervisor.py` and `live/speedrun.py`, so they land in sequence.

### Slice 1: threat sensor (no behaviour change)

- `oracle._THREAT_LUA` beside `_NESTS_LUA` in the progress dump (it is already excluded
  from the headless backend's per-observe fields): per nest the pollution at its position;
  player-force losses by entity name and kills (`get_kill_count_statistics`), damaged
  buildings (count and the 20 nearest the centroid), enemy units within 32 tiles of a
  building, evolution, total pollution and polluted-chunk count. `threat_spike.py` is the
  working prototype of every field.
- `live/threat.py`, pure: `assess(progress, previous) -> Threat(level, facts)` with levels
  `calm`, `cloud_near` (a polluted chunk within 2 chunks of a spawner), `absorbing` (a
  spawner stands in pollution: attack groups are being paid for), `under_attack` (losses
  grew, or a damaged building, or units within 32 tiles of one).
- The supervisor logs a level change once and the report gets `threat`: the level, the tick
  it was read at, first-seen ticks per level, losses by name. Nothing acts on it yet.
- Check: the dump on `saves` of run-20270101-103430 and run-20270101-190121 reads `calm`
  with the numbers of table 1; on a save produced by `pollution_spike.py` (t0 arm, stopped
  after the first losses and saved) it reads `under_attack`. Time the dump: the whole-surface
  unit search must not push a progress read past about 5 s.

### Slice 2: replan inside the run when a nest is in the way (H2a)

- `Supervisor(replan=...)`: a callback `replan(step, reason) -> Mission | None`, called when
  the engine reports a fatal `HazardError` (not `CharacterDead`; give `FatalError` a `kind`
  so the supervisor does not parse text). At most 3 per run, each recorded in the report
  (`replans`: step, nest, steps kept, steps dropped, compile seconds).
- `speedrun.py` supplies it: `rig.research.refresh()`, merge the nests of the newest
  autosave into `map.json` (`read_nests`, which never forgets a nest), recompile with the
  run's own `config` through the same milestone, keep every verified step whose fingerprint
  is unchanged (`checkpoint.step_fingerprint`), roll the others out of the journal, save
  `mission.json` (the old one kept as `mission-replan-N.json`), set `rig.nests`.
- It returns `None`, and the run stops as it does today, when: the compile fails or reaches
  a lower milestone than before; a dropped step belongs to a milestone the run had reached
  (that is H2b: its machines stand where the plan no longer goes); or an unverified step of
  the new mission is still inside `NEST_GUARD` of a known nest.
- Look ahead, so the character is not sent across the map first: after each progress read
  with more nests than before, check the positions of the unverified steps against the
  nests; any inside `NEST_CLEARANCE` triggers the same replan before the next step.
- The game keeps running during the compile (minutes for a long plan). Acceptable: between
  steps the character stands at its last work site, which the guard already judged safe.
- Check: unit tests with a fake compiler and journal (kept/dropped/refused cases, the cap).
  Live A/B on `_autosave3.zip` of run-20270101-103430 with the nests withheld at start: main
  stops at m5-0718-walk, the branch replans there, the coal comes from the east patch and
  the run continues past m5-0718 (this is the recompile PR #71 did by hand; it reports 202
  steps inside 64 tiles before, 0 after, M1-M3 byte-identical).

### Slice 3: a death is resumed, not reported (H4)

- On `CharacterDead`: pick the newest autosave in which the character is alive and farther
  than `NEST_GUARD` from every nest of the *newest* autosave (the dump has the character's
  position; add `has_character` to the progress dump). Restart from it by the path a game
  crash already uses (`rig.restart_from_autosave`, `rollback_journal`), then run the slice 2
  replan before the first step. At most 2 per run; none left, or no such autosave: stop as
  today.
- The three autosave slots cover about 6 game minutes. If the character walked for longer
  than that inside biter range the resume has no safe save; the look-ahead of slice 2 is
  what makes that unlikely. Keep one extra copy of the newest autosave at every milestone
  and at every replan as the fallback.
- Check: fakes for the choice of save; live, boot `_autosave3.zip` of run-20270101-103430
  with no nests known (the character dies at (-164, 137), measured in PR #71) and see the
  run come back from an earlier autosave and replan around the nest.

### Slice 4: defence compiled ahead of the polluters (H3)

- Compiler: a `defence` block emitted before the first block whose polluters take the
  plan's nameplate emission over a threshold. Start with a threshold of 300 per minute
  (the M3 plan is 78 and was never attacked; 376 spread over the M5 sites never reached a
  spawner; nothing between is measured, so this is a setting to tune, recorded in
  `mission.meta["defence"]`). The block researches `gun-turret` (10 automation science
  packs, prerequisite `automation-science-pack`: available from M3), then for every 32-tile
  cell that will hold a polluter or holds a building: 2 gun turrets (40 iron plate and 10
  copper plate each with the gears) and 10 magazines each (4 iron plate a magazine). Cells
  are added as later blocks add polluters. For the M5+M6 plan of run-190121 that is 40
  turrets: 1600 iron plate and 400 copper plate, and 400 magazines (1600 iron plate more).
- `simworld` refuses a polluting placement in a cell whose defence is not placed, so a plan
  that forgets the block fails in the simulator instead of at minute 16 of the live attack.
  It models nothing else about enemies. `mission.meta["pollution_per_min"]` by milestone.
- Upkeep, driven by the slice 1 dump (turret count and magazines per turret join it): a
  lost turret is re-placed and a turret under 5 magazines is topped up to 10, as repair
  steps the supervisor inserts between plan steps. With `under_attack` and losses still
  growing after two reads the run stops with that as its reason; it does not keep building
  into an attack.
- Checks, in this order because the first can change the numbers above:
  1. Sizing on the real game, not the emulation: `pollution_spike.py` arms t0/t1/t2 for 3
     game hours each, three repeats, plus the same at evolution 0.25 and 0.4 (set on the
     copy) to learn when firearm magazines and 2 per cell stop being enough.
  2. The bot builds it: on a save copy, the turret place and magazine insert verbs against
     the oracle (turret entity present, `get_item_count` as inserted).
  3. Live from the M3 checkpoint at x10 through the first electric drills with the sensor
     on: the report's `threat` section says whether an attack came and what it cost.
- The emission lever is free and should be used: the third-duty arm was never attacked.
  Anything the compiler already does to stop machines that have nothing to do (unfuelled
  burner drills, furnaces without ore) lowers the real emission below nameplate; the live
  number comes from slice 1's `total_pollution` and decides whether the threshold moves.

### Slice 5: a nest beside a site that is already built (H2b)

Experiment before design, because no run has produced the case: on a copy of a run-190121
autosave, create a spawner and worms 30 tiles from a built drill field, then (a) run the
game forward and record whether the nest's biters attack the unpolluting buildings at all,
and (b) run the slice 2 replan with that nest and read what it drops. Expected design, to be
confirmed or replaced by that evidence: the site is written off (its steps leave the plan,
its machines stay where they are and are not walked to), the recompiled plan rebuilds the
capacity elsewhere, and the existing missing-item repair crafts the machines the journal
says the character still holds. If (a) shows the buildings are left alone, writing off is
only needed for sites the character must keep visiting (hand-fed ones).

## Risks this design does not retire

- Every number above is one trial; the t1/t2 difference (9 lost against 0) in particular.
- The emulation pollutes at plan sites where no building stands yet, so attackers went for
  the existing base. Real attacks target the polluters themselves; the per-cell turret
  layout follows the polluters for that reason, and check 4.1 is what tests it.
- Medium biters and spitters: unmeasured. Firearm magazines may stop being enough around
  e = 0.2-0.3, which pollution brings forward. Slice 4 check 1 sizes it; piercing rounds
  need `military-2` and steel.
- A replan costs a compile (minutes) and may move a site far away. If replans cluster, the
  cap stops the run rather than thrash.
- Autosave latency (2 game minutes plus the dump) bounds every reaction here. Memory-read
  sensing of enemy units or of building health would remove it and is not designed.
