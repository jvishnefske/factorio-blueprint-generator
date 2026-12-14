# The speedrun engine: compiling a run and executing it verifiably

What this adds to the stack that already existed (planner in `factorio_bot/`,
boot/input/sensing in `live/`): a path from *a plan* to *ordered actions that
are each proven to have happened*, and a way to test that path without burning
hours of real game time.

```
factorio_bot            live/compiler.py          live/mission.py
  solver   ─┐                                       Mission
  lp        ├─► what to build, in what order ─────► [Step: params,
  layout   ─┘   and from which materials             require, expect]
                                                        │
                                   ┌────────────────────┴───────────────────┐
                                   ▼                                        ▼
                          live/simworld.py                          live/actions.py
                          offline model                             real game, XTEST
                                   └────────────────────┬───────────────────┘
                                                        ▼
                                                 live/engine.py
                                        observe → act → observe → verify
                                        journal, bounded retries, resume
```

## The five pieces

| file | role |
|---|---|
| `mission.py` | The IR. A mission is a flat list of steps; each step carries `require`/`expect` **conditions as data**, so the whole thing round-trips through JSON and the *same* predicates are checked live and offline. Verification is tri-state: pass / fail / **unknown**, and unknown is never success. |
| `engine.py` | The executor. Per step: observe, check preconditions, perform, observe again, evaluate expectations, record the observed inventory/entity delta. Bounded retries through the backend's `recover` hook, one JSON line per step, `--resume` skips what a previous process already verified. |
| `compiler.py` | Plan → mission. Allocates ground (`SiteBook`), resolves hand crafting against the real recipe tree down to mined ore and smelted plates, sizes mining/power/labs from the LP, and emits one verified step per action. |
| `simworld.py` | The offline model. Same backend protocol as the live bot, built entirely from `game-data.json`: hand crafting, mining, burner fuel in joules, machines at `speed/recipe.energy`, the steam chain, labs against real research costs, trigger techs, the silo's 50 parts. |
| `actions.py` | The live backend. The input sequences (which slot to click, when ctrl is held, how long to dwell) plus the memory read-back that proves each one landed. |

## Why a simulator at all

The roadmap separates *does the plan work* from *can the bot execute it*
(ROADMAP §7). The simulator answers the first question in seconds instead of
hours, against the same mission the live bot would run. It has caught real
compiler bugs that would each have cost a live evening:

- a furnace load sized in ore while the wait was expressed in plates;
- coal arithmetic that under-mined by one item per round;
- a drill placed off its resource (consuming nothing — the 2.0 rule);
- a blueprint stamp attempted before `construction-robotics`;
- research queued on a trigger tech, which the game never accepts.

It is explicit about what it idealises: **logistics**. Belts, inserters and
pipes are not simulated; entities flagged `connected` share one item pool and
one pool per fluid. So a green simulator run means *the resources, the tech
order and the rates are coherent*, not *the belts are right*.

**Logistics v1 (campaign C3).** Entities placed `belted` are off that pool:
`live/beltnet.py` traces the belts, undergrounds (paired by placement order,
as the game pairs them), splitters, inserters (facing their pickup) and drill
outputs actually built, and the simulator moves their items only downstream
along those links, at most a belt's rated items/s per network, 8 items per
belt tile before it backs up, and only while the inserter has a pole wired to
a generator. M5's red science and labs are built this way (`Config.belt_logistics`):
the red packs ride a belt routed by `live/beltroute.py` from the assemblers'
output lane along a row of 12 labs into a chest, which is what the M5 wait and
checkpoint read, and every belted module's poles are chained to the plant
(`Compiler._wire_chain`). Red science's plates come by belt too (C3b): each
plate lane has its own belted stone-furnace column sized for red science alone
(`smelting-*-red`), whose ore and coal lanes are fed by columns of electric
drills (`SiteBook.drill_column`, `Compiler.belted_feed`); a belted burner's
inserters load its fuel slot off the belt. What still comes off the pool is
marked: a *tap* (a chest on the bus filtered to the item, plus an inserter onto
the lane) feeds the labs' later packs (green, blue), and each tap is a layout
gap. Live, a tap is a chest nobody fills.
Its clock is calibrated against live runs (`live/CALIBRATION.md`,
`speedrun.py sim --calibrated`): as it stands it is about 27 % short of the
game at M3 because it leaves out the bot's per-action GUI time. A connected
chest mirrors that pool, which keeps the conditions live-checkable —
`entity_contains` on a chest is something the memory reader can answer.

## The verification contract

Every step must carry at least one expectation; `Mission.validate()` refuses a
mission that does not, so "the action ran, so it worked" cannot be expressed.
The conditions that matter in practice:

| condition | what it proves | observable live? |
|---|---|---|
| `item_delta` | exactly this much left/entered the player's inventory | yes (R1) |
| `has_item` | an absolute floor in the inventory | yes (R1) |
| `entity_at` | the entity is at that tile, facing that way | yes (R2) |
| `entity_recipe` | the machine is configured to that recipe | yes (R2) |
| `entity_contains` | the entity holds the items we put in | yes (entity inventory decode) |
| `no_entity_at` | it is gone (mined) | yes (R2) |
| `near` | the character arrived | yes (pose lock) |
| `researched` / `researching` | the technology state | **oracle only** (autosave, ~2 min) |
| `rockets_launched` | the finish line | oracle / our own count |
| `produced` | cumulative production for rate checks | oracle only |

Anything in the "oracle only" rows comes back **unknown** without a reader
attached, and the engine reports those steps as `unverified` — counted apart
from both success and failure.

## Ordering the milestones, as the game actually gates them

Two findings moved the roadmap's milestone order:

1. **2.0 trigger technologies gate the early game.** Producing 50 iron plates
   unlocks steam power (and with it pipes, the boiler, the engine and the
   offshore pump); 10 copper plates unlock electronics (circuits, poles,
   inserters, the lab); crafting a lab unlocks the red science pack; a
   pumpjack touching crude oil unlocks oil processing. None of them can be
   queued in a lab, so the mission has to *do the thing* and then wait.
2. **`construction-robotics` costs chemical science.** R4 measured that every
   blueprint shortcut, including "Import string", is locked until that
   technology; its prerequisite chain runs through `robotics`, which needs
   blue science. So the blueprint pipeline (M4) cannot run before M8, and
   everything up to blue science is hand-placed — which is fine, because R3
   put 198/200 hand placements on the exact target tile.

The compiler therefore emits `M1, M2, M3, M5, M6, M7, M8, M4, M9, M10` and
builds every module as individual verified placements until
`construction-robotics` exists, after which it can stamp a blueprint instead.

## Where the run actually gets to

Offline, executing the compiled mission against the model (every step
verified by read-back, `pytest -m slow` - 4 passed in 35 min):

| through | steps | modelled time | result |
|---|---|---|---|
| M1 | 31 | 1.3 min | all verified |
| M2 | 71 | 9.5 min | all verified, 100 iron plates |
| M3 | 172 | 38 min | all verified, first two technologies |
| M5 | 1769 | 3.2 h | all verified, red science **at the planned rate** |
| M8 | ~4400-8700 | 12-17 h | all verified: blue science at rate, 33 technologies, the
  mall built and the first roboport standing |
| M4 | +~40 | — | all verified: a blueprint stamped and built by construction bots |
| M10 | 12459 | 17.06 h | **all verified, rocket launched at game time 61411 s** (2026-12-13) |

Live, through the same engine (eight runs, `live/runs/m1/m1-live-runs.json`):
boot, the tick lock, the pose lock and the M0 attach come up, and **walk, tree
mining, crafting and placement on the exact target tile verify against
memory**. Five bugs came out of those runs that no offline run could have
shown - the character standing on its own build site, a click registering at
the cursor's previous position, an unverifiable direction assertion on a
chest, a click mapped from a drifting pose, and right-click inserts doing
nothing - all fixed, each written up in `live/ROADMAP.md` and DESIGN.md's
lessons. insert, take, rotate and the furnace recipe read-back have not yet
run live; the sensor locks are flaky enough (3 of 8 runs lost one) that a
multi-hour attempt needs them hardened first.

### How M10 was closed (2026-12-13)

M9 used to strand waiting for plates in the monitor chest, and the plan was a
runtime re-plan of the hand-craft shopping list. Measured from a pickled M9
snapshot, the strand was not in the shopping list at all (live/PROGRESS.md,
session 7, has the table):

- the mall made rocket silos and platform foundations until the bus held ten
  stacks of each, eating every steel plate (now: output limits of one set);
- the monitor chest showed only the first 16 bus kinds by name, and
  steel-plate was the 17th (now: the chest is filtered to what the run reads);
- a stamped module stayed in the projected stock;
- the bots stopped at the first ghost they had no item for;
- a silo's rocket parts were invisible to the M10 wait.

Earlier causes, each fixed in turn and each visible only by executing the
mission:

| cause | symptom |
|---|---|
| per-pack smelteries | later science starved; the shared pool drains to the first consumer |
| unbounded machine input buffers | same, finer grain |
| no output backpressure | 13 000 spare belts while blue science ran at a third of plan |
| hardware with no hand route | the mall needed an electric furnace to build electric furnaces |
| blueprint stamped before a roboport | a field of ghosts nobody could build |
| power sized per module | 18 MW of factory on a 6 MW plant - and inserters are electric, so machines *starved* rather than merely slowed |
| steel columns not counted as iron consumers | 5 iron plates each; the base ate every plate it made |
| ore demand not accumulated | the drills only ever grew for the newest module |

## The build-order planner (`--planner lp`)

The default compiler builds the milestones in a fixed order and researches one
technology at a time. `live/buildorder.py` replaces everything after M3 with a
plan from `factorio_bot/buildplan.py`, a time-indexed MILP (HiGHS via
scipy.optimize.milp) over build actions measured from the compiler's own
modules:

| action | unit | what the MILP knows about it |
|---|---|---|
| science cell (red/green/blue) | one final-stage machine | plate cost and hand seconds (resolved down to plates), entity count x 1.5 s, draw, rates; the bus buffers its intermediates fill once |
| smelting column (iron/copper/steel) | 1 plate/s (steel 0.25) | as above; runs whenever it stands |
| drill pair | 2 drills on one ore patch | the patch's ore (finite when the map says so) and drill slots |
| steam engine | 900 kW | supply |
| lab | 1 | lab speed, draw |
| oil, mall, blueprint demo, rocket modules, silo | the default compiler's blocks | cost, buffers, techs, rates |

Periods of 30 min; character time is cumulative (it can craft ahead), with a
round trip from the base per site visited; research progresses within lab
capacity as soon as its prerequisites are done and consumes packs as it goes;
nothing is built before its technologies. The objective is the weighted sum of
the milestone times (rocket 10, the rest 0.5-2). `order_builds` turns the
solution into one list: research queued first, then a nearest-neighbour tour,
producers before consumers. The front-end compiles that list with the same
primitives and checkpoints, queuing research and waiting only when a build
needs it. Trade-offs are listed in the module docstring; the comparison with
the default is in live/PROGRESS.md.

## Known gaps, in one place

- **Fluid layout.** The LP plans oil, cracking, sulfur and acid correctly (and
  with per-planet resources it no longer imports Vulcanus' acid into a Nauvis
  plan), but `layout.py` cannot route pipes. Fluid modules are emitted as
  machine grids with their recipes set and verified, and the module is listed
  in `mission.meta["layout_gaps"]` — those need a pipe layout before a live
  run can expect them to flow.
- **Research read-back** is oracle-only, so research steps are `unverified`
  without `--research`.
- **Ghosts are invisible to memory** (R4), so a `stamp` step's own read-back
  cannot be trusted live; the following wait, on built entities, is the gate.
- **GUI calibration**: `set_recipe`, `research`, `stamp` and `launch` use pixel
  constants that have not been confirmed on this host
  (`actions.NEEDS_CALIBRATION`). Read-back means a wrong constant fails the
  step loudly.
- **No defence and no supervision yet** (roadmap blockers 6 and 7): nothing in
  the compiled mission fights biters or restarts the game from an autosave.
- **No runtime replanning**: see the open failure above.
- **Roboport coverage is not modelled**: the offline model counts roboports
  globally, so a stamped module far from one looks fine offline and would stay
  a field of ghosts live.

## Running it

```sh
# compile and inspect, no game involved
python live/speedrun.py describe --through M3

# execute offline (seconds to minutes)
python live/speedrun.py sim --through M8 --report live/runs/sim-m8.json

# the MILP build order instead of the fixed one; both side by side
python live/speedrun.py sim --planner lp --report /tmp/lp.json
python live/bench_planner.py --through M10        # add --ore iron-ore=600,... for finite ore

# execute against a real game
python live/speedrun.py live --through M1 --workdir /tmp/fbot-run --mover
```

Live needs the X/numpy environment the rest of `live/` uses:

```sh
nix-shell -p "python3.withPackages(p:[p.numpy p.scipy p.xlib p.pytest])" \
  --run 'python -m pytest tests/test_speedrun_game.py -m game -q -s'
```

## Milestone checkpoints (`live/checkpoint.py`)

Every supervised run (`speedrun.py` / `run`) writes a checkpoint when it reaches a
milestone, into `$FBOT_CHECKPOINTS/<M>-<run-id>/` (default
`~/.cache/factorio-bot/checkpoints`; `--checkpoints DIR` overrides): `save.zip` is the
first autosave written after the milestone (nothing is typed into the game for it), with
`mission.json`, `map.json`, `journal.jsonl` cut at the save, and `checkpoint.json`
(milestone, run, compile config, `fast`, `pristine`). A run that ends at its last
milestone waits up to 150 game seconds for that autosave. Checkpoints share a 4 GB budget;
the oldest go first, never the newest of a milestone.

```sh
# start at the M3 checkpoint, play today's compiled mission from there
python live/speedrun.py --from-checkpoint $FBOT_CHECKPOINTS/M3-run-<stamp> --through M5 --fast 10
```

`--from-checkpoint` recompiles with the current compiler against the checkpoint's map and
config, then refuses (exit 2, before booting) if any step of a milestone the checkpoint
reached is compiled differently now: the save was built by that plan and no other. Verified
steps past the milestone are skipped only where unchanged. A checkpoint from a fast run
needs the same `--fast` (the save keeps `game.speed`), and a run resumed from a
non-pristine checkpoint is reported `pristine: false`. The report's `from_checkpoint`
names the checkpoint; milestones it lists include the ones inherited from it.
