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
order and the rates are coherent*, not *the belts are right*. A connected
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
verified by read-back, `pytest -m slow`):

| through | steps | modelled time | result |
|---|---|---|---|
| M1 | 31 | 1.3 min | all verified |
| M2 | 71 | 9.5 min | all verified, 100 iron plates |
| M3 | 172 | 38 min | all verified, first two technologies |
| M5 | 1769 | 3.2 h | all verified, red science **at the planned rate** |
| M8 | ~4400 | ~12 h | all verified, blue science at rate, 29-33 technologies, the
  mall and the first roboport standing |
| M10 | ~7300 | — | **strands in M9** (see below) |

Live, through the same engine: boot, tick lock, pose lock, the M0 reader,
then **walk, tree mining and crafting verified against memory**; the first
placement failed with a diagnosis only read-back could give ("found character
instead" — the compiler had walked onto its own build site), now fixed.

### The open failure, precisely

M9 strands on a hand craft whose ingredients the compiler *projected* it still
had. The compiler's stock is a static projection; the factory's item pool is
shared and dynamic, so after thousands of steps the two disagree. Mining,
smelting and plates are already immune (they top themselves up, and plates are
taken from the monitor chest, which is a runtime check). Hand-crafted
intermediates are not.

The fix is a **runtime repair**, not more compile-time arithmetic: when a
craft's read-back shows a shortfall, re-derive the shopping list from the
observed inventory and splice in the steps that fill it. The engine already
detects the condition precisely (`craft` fails with `item_delta` short), which
is the hard part; what is missing is a replanning hook. An attempt to
pre-empt it by re-crafting every intermediate unconditionally just moved the
failure earlier, which is the evidence that the repair has to be driven by
observation rather than by the projection.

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

# execute against a real game
python live/speedrun.py live --through M1 --workdir /tmp/fbot-run --mover
```

Live needs the X/numpy environment the rest of `live/` uses:

```sh
nix-shell -p "python3.withPackages(p:[p.numpy p.scipy p.xlib p.pytest])" \
  --run 'python -m pytest tests/test_speedrun_game.py -m game -q -s'
```
