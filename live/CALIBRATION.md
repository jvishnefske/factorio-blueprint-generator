# Simulator calibration: how far the model's clock is from the game's

Every planning decision (the LP build order, the 25 s hand-craft limit, the fast-mode
choices) is made in the simulator (`live/simworld.py`). This file is the evidence for how far
its clock is from the live game's, what was fitted to close the gap, and what is still not
modelled. Everything below the generated marker is rewritten by

```sh
nix-shell -p "python3.withPackages(p:[p.numpy p.scipy p.matplotlib])" \
  --run 'python -m live.calibrate'          # tables, plots, dataset from the run dirs
#       python -m live.calibrate --fit      # refit the constants on the training runs
```

which reads every run under `~/.hermes/cache/scratch/fbot/runs/` and
`~/.hermes/cache/scratch/fbot-stream-runs/`. Outputs: `live/runs/calibration/` (`report.json`,
`dataset.json.gz` with every paired step, `steps-by-kind.png`, `milestones.png`, and the
held-out missions under `heldout/`) and the constants in `live/data/sim-calibration.json`.
`python live/speedrun.py sim --calibrated [--speed N]` and `python live/bench_planner.py
--calibrated` run any mission on the calibrated clock; the default `sim` is unchanged.

## Method

1. **Data.** 9 live runs (1726 paired steps) whose code has today's GUI pauses: 6 for
   training, 3 held out **by run** (a step split would leak: steps of one run share a map, a code
   revision and a host load). Each split has speed-1 and `--fast 10` runs:
   - train: run-20261212-095604, -102914, -112517 (M1-M3 and 149 M5 steps), and the fast
     runs -201444, -204422, -205503;
   - held out: run-20261212-204425 (speed 1), -202530 (`--fast 10`), and
     **run-20261213-185048**, a fresh `--through M3` run on this branch's code (82ca9a9, the
     default command; M1 9410, M2 46251, M3 165830 ticks, 211/211 steps, 0 recoveries,
     pristine), the first run whose journal carries game ticks per step.

   The other 14 run directories are left out, each with its reason in the generated list
   (old GUI pauses before 2130308, no journal, resumed runs, fast-mode bugs since fixed).
   A tenth run, the stream run run-20261212-194009 (M2), was in the first fit, but its
   directory (`~/.hermes/cache/scratch/fbot-stream-runs/`) was deleted by something outside
   this work during the session; the constants were refitted without it (they moved by
   <2 %). Since then every run in the split is **archived in the repo**
   (`live/runs/calibration/live/<run>.json.gz`, 220 KB for nine: journal without the entity
   deltas, the report fields used, the progress/start lines of `run.log`, the mission), and
   `python -m live.calibrate` rebuilds everything from the archive when the scratch
   directories are gone. The archive leaves out the map: the seed-424242 fixture replays
   every archived run identically to its own `map.json` (checked step by step, both clocks).
2. **Pairing.** A run directory holds the mission it executed, the map it ran on and its
   start state, so `replay()` runs the *same* mission through the simulator on the *same*
   map and every step pairs by id, whatever the compiler did since. Live game time per step
   comes from the journal's `tick0` (new, commit 82ca9a9) or, for older runs, from
   `run.log`'s progress lines: each 10-step block's exact tick count, shared over its steps
   by wall duration. On the fresh run that estimate is within 0.1 s per step of the exact
   ticks (generated section).
3. **Model.** `live game seconds = b x physics + S x a (+ c)` per step kind, where `physics`
   is what the simulator already computes (straight-line walk at running speed, recipe
   mining and crafting time), `S` is the run's game speed (1, or the measured UPS / 60 in
   `--fast`), `a` is wall seconds of clicks, GUI settles and read-backs, and `c` is a
   game-time latency (the autosave a research step waits for). Non-negative least squares
   per kind, on speed-1 and fast runs apart (a fast run's actions spend more *wall* time
   each: speed changes around exact-count inserts, more mover corrections). Research has too
   few steps for that and is fitted on both modes at once, which also separates its GUI time
   (scales with S) from its autosave latency (does not). Waits are not fitted per step: they
   come out of the factory model; the one wait term is the autosave latency before a
   finished technology (lab or trigger) is seen, fitted as the mean residual of the
   calibrated replay on the training runs' research waits.
4. **The calibrated simulator** (`SimWorld(calibration=..., speed=N)`) spends the overhead
   *before* each action (an engine `prepare()` hook), as live: spent after it, a read-back
   at speed 10 saw a burner drill that had already burnt its coal, and the retry fed it the
   furnace's coal (`test_a_fast_calibrated_read_back_sees_the_world_right_after_the_action`).

## What the simulator models, and what it does not

| time component | in the game | simulator as it was | calibrated |
|---|---|---|---|
| walking | game ticks; the mover's path is 1.21x the straight line at speed 1 (1.46x at x10) | straight line at running speed | detour factor + per-walk overhead |
| hand mining / crafting | game ticks at recipe time | recipe time, exact | x1.05 / x1.01 (x1.25 / x1.01 at x10) + per-step overhead |
| clicks, GUI settles, read-backs | **wall** seconds: N game seconds each at speed N | 0.2-0.6 s per action | fitted per kind, x speed |
| research confirmation | the next autosave (every 2 game minutes) | instant | 81 s per research step |
| a finished technology seen | the next autosave | instant | 43.5 s later (lab and trigger techs) |
| machines, drills, furnaces, labs | game ticks | modelled (rates, fuel, power) | same |
| waits | until the condition reads true, polled about once a second | the factory model, polled once a second | same, but the factory has run through the overheads first |
| game freezes (autosaves, tech screen) | wall time, no ticks | - | - (ticks are what is compared) |
| belts, inserters, pipes | real logistics | **not modelled**: one ideal pool | not modelled |

## Result in one paragraph

On the held-out runs the simulator as it was is **54 % short** of the live game over all
paired steps (it modelled physics and almost none of the bot's per-action time: inserts,
places and takes are 90-97 % short, walks 47 %), and **26.7 % short at M3** (1999 vs 2727 game
s). Calibrated, it is **-1.2 %** over all held-out steps, **M1 +6.6 / +7.7 %, M2 +1.0 /
+1.2 %, M3 -5.0 %** on the two speed-1 runs and **M1 -11.0 %, M2 +3.1 %, M3 +1.5 %** on the
`--fast 10` run, against -1.5 % on the training steps (no sign of overfitting: the held-out
error is the training error). Rank correlation per step rises from 0.52 to 0.92. The claim in
PROGRESS.md that the simulator "tracked the live run's wait/mine/walk/craft totals within
3-30 %" was roughly right for those four kinds before calibration (wait -5 %, mine -26 %, walk
-47 %, craft -65 % held out) but left out the ~7 s per step of GUI work that makes up most of
the gap.

## The gate

`tests/test_calibration.py` (fast suite) fails if the committed constants, the committed
paired dataset or **today's simulator** leave the stated tolerances on the held-out runs:

| quantity (held-out runs, calibrated simulator) | tolerance | now |
|---|---|---|
| M1 milestone time | +-15 % | +6.6, +7.7, -11.0 % |
| M2 milestone time | +-10 % | +1.0, +1.2, +3.1 % |
| M3 milestone time | +-10 % | -5.0, -5.0, +1.5 % |
| all paired steps, total | +-5 % | -1.2 % |
| per kind total: walk, mine_resource, craft | +-10 % | -3.9, -0.2, -3.7 % |
| per kind total: insert, place, take, wait | +-15 % | +10.4, -9.0, -0.2, -7.9 % |

`test_the_calibrated_simulator_still_reproduces_a_held_out_run` re-runs the simulator on the
fresh held-out run's archived mission (about 8 s; the other two held-out runs under `-m slow`), so a
change to simworld's timings that moves M1-M3 out of tolerance fails the fast suite. The
tolerances live in `live/data/sim-calibration.json` next to the constants; a refit keeps them.

## Decisions re-evaluated on the calibrated clock

All on this branch's code, `python live/speedrun.py sim --through M5 ... [--calibrated]`;
"real map" is the seed-424242 fixture (`tests/data/map-424242-r200.json.gz`, unbounded ore),
"model map" the default `SimMap.nauvis_like()`. Game seconds at the M5 checkpoint. These runs
used the first fit (with the stream run, before the refit); the refit moved no constant by
more than 2 % (walk detour 1.2063 -> 1.2051, place 1.835 -> 1.849 s, mine_resource 0.996 ->
0.919 s per step), well inside the differences the decisions turn on.

**Hand-craft limit (25 s): unchanged.**

| limit | M5 as-is | M5 calibrated | calibrated, set_recipe at craft's 2.43 s | set_recipe steps |
|---|---|---|---|---|
| off | 12863 | 16589 | 16603 | 5 |
| 15 s | 11692 | 16421 | 16737 | 141 |
| 20 s | **11609** | 16152 | 16398 | 107 |
| **25 s** | 11674 | **16036** | **16206** | 74 |
| 30 s | 11833 | 16166 | 16313 | 65 |
| 60 s | 12455 | 16635 | - | 24 |

The idealised simulator preferred 20 s (the 25 s choice rested on a hand-made GUI estimate);
the calibrated one prefers 25 s outright, with or without a GUI cost for `set_recipe` (the one
cell action with no live data). The policy's saving is smaller than claimed: -553 s of M5
(-3.3 %) against no limit, not -9 %, because every extra cell step costs real GUI time.

**LP vs default build order through M5: unchanged.** Model map: LP 9021 vs default 10179
as-is (-11.4 %), 12738 vs 14216 calibrated (-10.4 %). Real map (first time the LP order ran
there): LP 9917 vs 11674 as-is (-15.0 %), 13525 vs 16036 calibrated (-15.7 %). M3 is the same
for both (1762/1999 as-is, 2254/2587 calibrated, model/real).

**LP vs default to the rocket (model map): not decidable on the calibrated clock yet.**

| planner | clock | M3 | M5 | M8 | rocket | stopped at |
|---|---|---|---|---|---|---|
| default | as it was | 1762 | 10179 | 21967 | 61538 | - |
| lp | as it was | 1762 | 9021 | 23596 | 48544 | - |
| default | calibrated | 2254 | 14216 | 30929 | - | m9-12436-craft: "short of iron-plate: 17 < 20" |
| lp | calibrated | 2254 | 12738 | 32875 | - | m9-13102-take: "wooden-chest holds no iron-plate" |

Through M8 the ranking holds (LP wins M5 by 10 %, loses M8 by 6 %, as before). Neither
reaches the rocket on the calibrated clock: both stop in M9 on a plate shortfall, the
projected-stock drift family of session 7 (the compiler predicts the bus stock on the ideal
clock; with the factory running through the bot's real GUI time, the mall and the cells have
drawn plates the plan still counts). So the -21 % at the rocket is a result of the idealised
clock only. Making M9 robust to timing is a compiler task and was not done here.

**The LP planner's own forecast** (generated tables below): against its run on the old clock it
is 22 % pessimistic at M5 and 22-24 % optimistic at M9/M10 (37988 vs 48544 s: the "31 %" of
PROGRESS.md is the same gap measured from the forecast's side), and exact at M8. Against its
run on the calibrated clock it is 6 % optimistic at M5 and 25 % optimistic by M7/M8: the MILP's
own time constants (1.5 s per placed entity, straight-line walks at 8.9 tiles/s,
`factorio_bot/buildplan.py`, `live/buildorder.py`) are the same idealisations the simulator
had. Feeding the fitted per-kind overheads and walk detour into the catalogue is the obvious
next step; it was not done here.

**Fast mode (`--fast 10`): the M3 result is reproduced; past M3 it pays less, and the M5 rate
check would fail.** The calibrated model puts M3 at x10 at 7756 game s (live 7644, +1.5 %),
i.e. about 780 s of game-running wall time against 2587 at speed 1 (3.3x; live 2.8-3.0x with
freezes and boot). On the real map through M5 it predicts 80196 game s to the red-pack rate
check at x10 against 15622 at speed 1: **5.1x the ticks for 1.9x less wall time** (8101 s vs
15622 s), because M5 is about 3000 GUI-bound steps. And the run stops there: in that much game
time every red-pack technology is finished, the 12 labs are idle, the bus holds its cap of
2000 packs, the science cell is output-full, and `m5-3058-rate-automation-science-pack`
measures 0 packs in its 10-minute window. That is a prediction for a live `--fast 10` M5 run
(the rate checks assume something consumes the packs), not something fixed here. N=10 stays
the highest N validated live; the fast-mode constants were fitted at achieved speeds of 7.5-9.9,
so nothing here says anything about other N.

**Finite ore (the live map's real amounts): the simulator reproduces the live M5 blocker.**
Every real-map M5 replay on the run's own `map.json` (which carries per-tile amounts) stops at
a wait for iron plates in a bootstrap furnace (e.g. `m5-0698-wait`: "stone-furnace holds
iron-plate=17<24"), the m5-0381 family that stopped the live run. That is the next piece of
work either way, and it is not a timing question.

<!-- calibrate:tables:begin (python -m live.calibrate rewrites this) -->
Generated by `python -m live.calibrate` at code 7726af4.

### Per action kind (game seconds per step)

**train** (uncalibrated -> calibrated):

| kind | n | live mean s | sim mean s | sim err | cal mean s | cal err | cal bias s | cal MAE s | rank corr sim / cal |
|---|---|---|---|---|---|---|---|---|---|
| ALL | 1093 | 20.28 | 10.16 | -49.9% | 19.96 | -1.5% | -0.31 | 5.34 | 0.53 / 0.94 |
| mine_resource | 123 | 39.98 | 30.90 | -22.7% | 39.96 | -0.0% | -0.02 | 4.99 | 0.92 / 0.98 |
| walk | 270 | 14.50 | 8.11 | -44.0% | 14.41 | -0.6% | -0.09 | 5.00 | 0.74 / 0.85 |
| wait | 108 | 34.34 | 34.79 | +1.3% | 31.78 | -7.5% | -2.56 | 11.47 | 0.60 / 0.80 |
| insert | 200 | 18.24 | 0.50 | -97.3% | 18.10 | -0.8% | -0.15 | 5.39 | - / 0.79 |
| craft | 142 | 24.56 | 7.90 | -67.8% | 24.51 | -0.2% | -0.05 | 5.73 | 0.46 / 0.97 |
| place | 106 | 10.21 | 0.40 | -96.1% | 10.21 | +0.0% | 0.00 | 3.38 | - / 0.83 |
| research | 7 | 107.58 | 0.60 | -99.4% | 107.56 | -0.0% | -0.02 | 24.07 | - / 0.79 |
| take | 93 | 5.11 | 0.50 | -90.2% | 5.08 | -0.4% | -0.02 | 2.10 | - / 0.82 |
| mine | 17 | 5.61 | 1.80 | -67.9% | 5.58 | -0.6% | -0.04 | 0.45 | 0.33 / 0.98 |
| checkpoint | 21 | 2.67 | 0.20 | -92.5% | 2.64 | -1.0% | -0.03 | 0.40 | - / 0.81 |
| rotate | 6 | 4.15 | 0.40 | -90.4% | 4.11 | -1.0% | -0.04 | 0.33 | - / 0.94 |

**heldout** (uncalibrated -> calibrated):

| kind | n | live mean s | sim mean s | sim err | cal mean s | cal err | cal bias s | cal MAE s | rank corr sim / cal |
|---|---|---|---|---|---|---|---|---|---|
| ALL | 633 | 20.69 | 9.47 | -54.2% | 20.43 | -1.2% | -0.26 | 6.06 | 0.52 / 0.92 |
| mine_resource | 69 | 35.44 | 26.37 | -25.6% | 35.36 | -0.2% | -0.08 | 5.24 | 0.84 / 0.94 |
| walk | 150 | 15.71 | 8.40 | -46.6% | 15.10 | -3.9% | -0.61 | 5.31 | 0.69 / 0.88 |
| craft | 84 | 27.46 | 9.74 | -64.6% | 26.44 | -3.7% | -1.03 | 7.09 | 0.61 / 0.98 |
| insert | 123 | 18.50 | 0.50 | -97.3% | 20.42 | +10.4% | 1.92 | 5.92 | - / 0.82 |
| wait | 69 | 29.82 | 28.48 | -4.5% | 27.46 | -7.9% | -2.35 | 12.11 | 0.56 / 0.74 |
| research | 6 | 114.50 | 0.60 | -99.5% | 113.49 | -0.9% | -1.01 | 22.71 | - / 0.83 |
| place | 51 | 10.98 | 0.40 | -96.4% | 9.99 | -9.0% | -0.99 | 4.36 | - / 0.82 |
| take | 57 | 5.77 | 0.50 | -91.3% | 5.76 | -0.2% | -0.01 | 2.70 | - / 0.82 |
| mine | 9 | 4.94 | 1.93 | -60.8% | 5.07 | +2.8% | 0.14 | 0.17 | 0.53 / 0.99 |
| checkpoint | 12 | 2.16 | 0.20 | -90.7% | 2.27 | +5.0% | 0.11 | 0.25 | - / 0.82 |
| rotate | 3 | 3.16 | 0.40 | -87.3% | 3.32 | +5.1% | 0.16 | 0.17 | - / 0.87 |

### Paired step totals per milestone (all paired steps, M5 is run-20261212-112517's first 149 M5 steps)

| split | milestone | n | live total s | sim err | cal err | rank corr sim / cal |
|---|---|---|---|---|---|---|
| train | M1 | 144 | 1891 | -69.8% | +9.4% | 0.45 / 0.92 |
| train | M2 | 234 | 5780 | -42.9% | +2.6% | 0.35 / 0.93 |
| train | M3 | 566 | 11807 | -57.4% | -4.4% | 0.53 / 0.93 |
| train | M5 | 149 | 2685 | -18.2% | -5.5% | 0.83 / 0.93 |
| heldout | M1 | 72 | 938 | -69.6% | -6.3% | 0.52 / 0.93 |
| heldout | M2 | 117 | 2558 | -35.5% | +5.4% | 0.47 / 0.90 |
| heldout | M3 | 444 | 9599 | -57.7% | -2.5% | 0.52 / 0.92 |

Block estimate vs exact journal ticks (run-20261213-185048, 211 steps): MAE 0.1 s per step; per-kind totals checkpoint +3.7%, craft -1.3%, insert +0.0%, mine +0.0%, mine_resource -0.0%, place +0.2%, research +3.9%, rotate +0.0%, take -0.2%, wait +0.1%, walk -0.6%; start tick 2214.9 estimated vs 2216.0 exact.

### Per milestone (game seconds from the first step, live ticks / 60)

| run | split | speed | ticks | milestone | live s | sim s | sim err | cal s | cal err |
|---|---|---|---|---|---|---|---|---|---|
| run-20261212-202530 | heldout | 9.92 | blocks | M1 | 697 | 95 | -86.4% | 621 | -11.0% |
| run-20261212-202530 | heldout | 9.92 | blocks | M2 | 2027 | 645 | -68.2% | 2090 | +3.1% |
| run-20261212-202530 | heldout | 9.92 | blocks | M3 | 7644 | 1999 | -73.8% | 7756 | +1.5% |
| run-20261212-204425 | heldout | 1.00 | blocks | M1 | 121 | 95 | -21.5% | 129 | +6.6% |
| run-20261212-204425 | heldout | 1.00 | blocks | M2 | 735 | 645 | -12.3% | 743 | +1.0% |
| run-20261212-204425 | heldout | 1.00 | blocks | M3 | 2727 | 1999 | -26.7% | 2589 | -5.0% |
| run-20261213-185048 | heldout | 1.00 | exact | M1 | 120 | 95 | -20.7% | 129 | +7.7% |
| run-20261213-185048 | heldout | 1.00 | exact | M2 | 734 | 645 | -12.1% | 743 | +1.2% |
| run-20261213-185048 | heldout | 1.00 | exact | M3 | 2727 | 1999 | -26.7% | 2589 | -5.0% |
| run-20261212-095604 | train | 1.00 | blocks | M1 | 124 | 95 | -23.2% | 129 | +4.2% |
| run-20261212-095604 | train | 1.00 | blocks | M2 | 737 | 645 | -12.5% | 743 | +0.7% |
| run-20261212-102914 | train | 1.00 | blocks | M1 | 121 | 95 | -21.1% | 129 | +7.0% |
| run-20261212-102914 | train | 1.00 | blocks | M2 | 732 | 645 | -11.8% | 743 | +1.5% |
| run-20261212-102914 | train | 1.00 | blocks | M3 | 2728 | 1999 | -26.7% | 2589 | -5.1% |
| run-20261212-112517 | train | 1.00 | blocks | M1 | 125 | 95 | -23.9% | 129 | +3.3% |
| run-20261212-112517 | train | 1.00 | blocks | M2 | 739 | 645 | -12.7% | 743 | +0.6% |
| run-20261212-112517 | train | 1.00 | blocks | M3 | 2722 | 1999 | -26.6% | 2589 | -4.9% |
| run-20261212-201444 | train | 9.88 | blocks | M1 | 570 | 95 | -83.3% | 618 | +8.5% |
| run-20261212-201444 | train | 9.88 | blocks | M2 | 1897 | 645 | -66.0% | 2084 | +9.9% |
| run-20261212-204422 | train | 7.50 | blocks | M1 | 474 | 95 | -79.9% | 498 | +5.0% |
| run-20261212-204422 | train | 7.50 | blocks | M2 | 1801 | 645 | -64.2% | 1751 | -2.8% |
| run-20261212-205503 | train | 8.82 | blocks | M1 | 477 | 95 | -80.1% | 565 | +18.5% |
| run-20261212-205503 | train | 8.82 | blocks | M2 | 1766 | 645 | -63.5% | 1937 | +9.7% |
| run-20261212-205503 | train | 8.82 | blocks | M3 | 7274 | 1999 | -72.5% | 7172 | -1.4% |

### Fitted constants (live/data/sim-calibration.json)

| term | speed 1 | --fast | unit |
|---|---|---|---|
| walk detour | 1.2051 | 1.4603 | x straight line |
| hand mining | 1.0556 | 1.2488 | x recipe time |
| hand crafting | 1.011 | 1.0117 | x recipe time |
| overhead: checkpoint | 0.675 | 0.55 | wall s per step |
| overhead: craft | 2.438 | 4.589 | wall s per step |
| overhead: insert | 3.088 | 5.464 | wall s per step |
| overhead: mine | 0.789 | 0.851 | wall s per step |
| overhead: mine_resource | 0.919 | 1.643 | wall s per step |
| overhead: place | 1.849 | 2.589 | wall s per step |
| overhead: research | 8.054 | 8.054 | wall s per step |
| overhead: rotate | 0.563 | 0.83 | wall s per step |
| overhead: take | 0.847 | 1.481 | wall s per step |
| overhead: walk | 0.48 | 1.273 | wall s per step |
| research confirmation | 81.1 | 81.1 | game s per research step |
| research seen after | 43.5 | 43.5 | game s after a tech finishes |

### Not modelled

- belts, inserters and pipes: logistics are an ideal shared pool (live/SPEEDRUN.md); nothing past M3 has a live run with a mission that ran to its end, so M5+ is unvalidated
- retries and supervisor recoveries: only their average cost per kind is in the constants
- game freezes (autosaves, the technology screen): wall time with no game ticks
- the boot and sensor locks before the first step (game ticks before step 1)
- set_recipe, stamp and launch: no live data (no run got past M3 with one); they keep the default 0.2 s overhead

### Runs left out

- run-20261211-142736: no journal
- run-20261211-143212: no journal
- run-20261211-144236: old GUI pauses (before 2130308); aborted at step 1
- run-20261211-145154: old GUI pauses (before 2130308); aborted in M1
- run-20261211-152500: old GUI pauses (before 2130308)
- run-20261211-154901: old GUI pauses (before 2130308); xdotool 15 s pointer stall
- run-20261212-003245: old GUI pauses (before 2130308); aborted in M1
- run-20261212-010025: old GUI pauses (before 2130308)
- run-20261212-011923: old GUI pauses (before 2130308); --vision-check
- run-20261212-081851: old GUI pauses (before 2130308)
- run-20261212-165128: resumed from an autosave: no start state to replay from
- run-20261212-193710: no journal
- run-20261212-193756: fast mode, aborted in M1 on the drop-key bug (fixed in 8e1e851)
- run-20261212-194009: lost: the stream run's directory (~/.hermes/cache/scratch/fbot-stream-runs) was deleted outside this work on 2026-12-13, before the archive existed
- run-20261212-200208: fast mode, aborted in M1 on the recipe race (fixed in 70b19f2)

### LP planner forecast vs its own simulated run (model map, simulator as it was)

The MILP's clock starts 3787.6 s into the run (end of the M5 head); its goal times are 30-minute period ends.

| milestone | MILP forecast s | simulated s | forecast error |
|---|---|---|---|
| M5 | 10987.60 | 9020.60 | +21.8% |
| M6 | 14587.60 | 13104.10 | +11.3% |
| M7 | 18187.60 | 19555.20 | -7.0% |
| M8 | 23587.60 | 23596.50 | -0.0% |
| M4 | 25387.60 | 25201.40 | +0.7% |
| M9 | 34387.60 | 44973.00 | -23.5% |
| M10 | 37987.60 | 48543.90 | -21.7% |

### LP planner forecast vs its own simulated run (model map, calibrated)

The MILP's clock starts 4781.3 s into the run (end of the M5 head); its goal times are 30-minute period ends.

| milestone | MILP forecast s | simulated s | forecast error |
|---|---|---|---|
| M5 | 11981.30 | 12737.80 | -5.9% |
| M6 | 15581.30 | 18648.10 | -16.4% |
| M7 | 19181.30 | 25784.50 | -25.6% |
| M8 | 24581.30 | 32875.30 | -25.2% |
| M4 | 26381.30 | 35916.30 | -26.5% |
| M9 | 35381.30 | - | - |
| M10 | 38981.30 | - | - |
<!-- calibrate:tables:end -->
