# AZ-TRACES: live-bot traces across changing map seeds, and the AlphaZero net trained on them

The owner's request: *"Change map seed each epoch but log the seed. Don't make assumptions about
what signals the training will find but we do need a signal in order to train an epoch. Create
some traces from the live bot and use to train on alpha net."*

What this adds (package `az/traces/`, tests `tests/test_az_traces_*.py`):

| piece | module | what it is |
|---|---|---|
| trace format v1 | `format.py` | raw, wide episode records: writer, reader, validator |
| recorder | `record.py`, `hook.py` | observes the LAN bot from outside; no edit to `live/` |
| collection | `collect.py`, `jobs.py`, `plans.py` | one episode per pool job: compiler mission, scripted macro plan, perturbed macro plans |
| seeds | `seeds.py`, `feasibility.py` | the recorded per-epoch seed rule, the held-out seeds, an offline playability screen |
| signal finding | `features.py`, `labels.py`, `signal.py` | versioned extractors, candidate label families, the signal test with null baselines |
| training | `dataset.py`, `train.py` | arrays for the heads that passed; torch/ROCm trainer with auxiliary heads, runtime npz unchanged |
| epoch loop | `epochs.py`, `run.py` | seed -> collect -> test -> train -> evaluate, restartable ledger, every line carries the seed |
| live check | `check.py` | the net against what the bot really did on held-out traces |
| live GUI runs | `gui.py`, `backfill.py` | the GUI bot's runs as traces: recorded live, and converted from old runs (section 13) |
| pretraining | `macromap.py`, `pretrain.py` | GUI traces as the net can read them: cut at M3, clock-scaled, primitive steps as macro labels |

## 1. The trace format (version 1)

One directory per episode. The streams are RAW; features and labels are derived offline, so a
signal nobody thought of can be tried on old traces without playing again.

A directory holds one attempt. A collect job that is run again (interrupted, preempted, retried)
starts the game over, so it removes the earlier attempt's trace files and `result.json` first and
records from step 0; nothing is appended to or resumed from a partial trace.

| file | content |
|---|---|
| `header.json` | `format_version`, `trace_id`, `seed`, `map_gen`, `game` (version/build), `pristine`, `speed`, `plan` (`id`, `kind` = compiler / scripted / perturbed, `through`, `n_steps`, `perturbation` edits, `macro_actions`), `code` (git sha, dirty, base note), `host` (load average, `MemAvailable`, concurrent Factorio processes at start), `recorder` (sampling periods, `capabilities`, `unavailable`), `role` (train / heldout / feasibility), `epoch` |
| `steps.jsonl` | one record per engine step: `step`, `kind` (the primitive), `params`, `milestone`, `status`, `outcome` (accepted / recovered / failed / deviation), `attempts`, `wall_s`, `tick0`, `tick1`, `detail`, `delta` (inventory change in full, built entities as rows, natural ones as counts), `snap_before`, `snap_after`, `deviations`, `macro` (index, action id, label) |
| `snapshots.jsonl.xz` | the world at every step boundary, from server memory: `tick`, `pos`, full `inventory`, `cursor`, every built entity with `name cls x y dir recipe contents fuel`, counts of natural entities, resource entity counts and the nearest 64 resource tiles, `research` (researched, current, queue, progress, production, age) |
| `ticks.npz` | `crc_tick`/`crc` (the server's state hash of EVERY tick, uint32), `pos_tick`/`pos_x`/`pos_y` (the character every 6 ticks) |
| `echo.jsonl.xz` | the action echo: every input action the server ran, all players, with tick, player and action name and data |
| `events.jsonl` | milestone-step events, echo-source changes, notes |
| `macro.npz` | macro plans only: the 172-float vector and the 108-bit mask before each macro action, action ids, real start/end seconds, ok |
| `final.json` | how it ended, `milestone_ticks`, the supervisor's report (per-step list and paths removed), recorder error count |

No usernames, tokens or absolute paths are written: every string goes through `format.scrub`
(home and scratch paths become `$HOME`/`$SCRATCH`), and `validate` fails a trace in which
`/home/`, an e-mail fragment or a password/token marker appears.

**What the recorder cannot read** (written into every header, `recorder.unavailable`):
crafting progress of machines and the amounts in resource tiles are not decoded from server
memory (no verified offset); electric pole groups are derived offline from pole positions
(`features.pole_groups`), not from the game's network ids; research progress is only as fresh
as the newest autosave (the oracle read), with its age recorded.

`python -c "from az.traces import format as f; print(f.validate(DIR))"` validates a trace.

## 2. Recording without touching the bot

`live/lan.py` and `az/real/rig.py` build their session and engine inside `run()` and offer no
observer for ticks or step boundaries (the supervisor's observer only reaches the
checkpointer). `hook.taps()` wraps, for the duration of one run, `live.netsession.NetSession`
(to set `crc_sink`), `live.engine.Engine` and `az.real.env.Engine` (to bracket `run_step`).
The subclasses call `super()`; the recorder's work is in `try` blocks and a failure is counted
in `final.recorder_error_count`, never raised. **Missing hooks to ask for in `live/`:** a
session/engine observer in `live/lan.py`, and `crc_sink` on the base-branch `NetClient` (it
exists only on the lan-m5-stall branch, PR #43; without it a trace has no CRC stream and says so).

## 3. Seeds

* Epoch seed = first acceptable draw of `random.Random("az-traces-seed-stream-v1")`
  (`1 + randrange(10**7)`) that is not held out, not used by an earlier epoch and passes the
  offline screen. The draws examined are written to the ledger (`seed-chosen`) BEFORE the epoch
  collects; a restart reuses the recorded choice.
* `seeds.HELD_OUT` (6 seeds) are the first screened draws of a second stream
  (`az-traces-heldout-stream-v1`); never trained on (the epoch refuses one, and
  `signal.check_split` raises on any overlap).
* The screen (`feasibility.screen_mission`): the compiler aims its first chop at a tile centre;
  the server's tree can stand 0.5-0.7 tiles away and the executor accepts only 0.45. Measured:
  it predicts exactly the three seeds whose first chop failed live (T0 below). It does not
  predict a walk that stalls on an obstacle; a seed that passes can still fail live, and that
  is recorded as data (L2_success, L4).

## 4. Candidate label families (`labels.py`) and extractors (`features.py`)

Extractors (versioned): `raw-counts-v1` (130 floats: time, position, inventory counts over a
fixed vocabulary, entity counts per name, fuel and contents totals, pole-group statistics,
research state, natural/resource counts) and `az172-v1` (the az/real 172-float macro vector,
passed through from `macro.npz` for macro traces and derived best-effort from the raw snapshot
for compiler traces, plus two flags). Families, each a pure function trace -> (rows, labels,
mask):

L1_action (primitive kind), L1_macro (macro action id), L2_to_next_milestone, L2_to_end,
L2_success, L3_next_inventory, L3_next_entities, L3_next_power, L4_step_recovered,
L5_wall_ratio (wall seconds per game second), L5_step_ticks.

## 5. The signal test (`signal.py`)

For each (family x extractor): probes (ridge / L2 logistic / a small Adam-trained MLP, the
better chosen by a validation split BY SEED) are fitted on the training seeds and scored on the
HELD-OUT seeds against three nulls: the constant (train mean / class prior), the step-index-only
probe (how far along the mission is, milestone tag, primitive kind), and label-shuffled
controls. **SIGNAL** needs all of: skill vs the best of the first two nulls above the margin
(0.02); the lower end of a one-sided 95 % seed-block bootstrap interval of the per-seed skill
above 0; the probe's held-out loss below the 5th percentile of the shuffled controls. Fewer than
3 held-out seeds or too few rows -> INSUFFICIENT; a family with one class or no rows ->
DEGENERATE. Tests: a planted signal gives SIGNAL, pure noise gives NO-SIGNAL, a label that is a
function of the step index gives NO-SIGNAL, overlapping seeds raise.

Only pairs that pass on `az172-v1` feed the net (its input is the 172 vector); a pass on the
wide extractor alone is reported and not trained.

## 6. Training (`dataset.py`, `train.py`)

The net is az/model.py's 256x3 residual MLP (n_in 172, 108 actions), policy and value heads
unchanged, so the npz still loads in `live/azinfer.py` (extra `aux.*` arrays and `trace_meta`
are ignored by the numpy runtime net). Heads fed by the passing families: value <- L2_to_end,
policy <- L1_macro, every other passing family -> an auxiliary head on the trunk. Adam,
weight decay 1e-4, global gradient clip 1.0, warm-up + cosine learning rate, warm start from the
previous epoch's npz; all hyperparameters are written to the ledger and the metrics file.
Training runs in a ROCm torch subprocess (`nix-shell --impure -p 'python3.withPackages(p:[p.torchWithRocm p.numpy])'`).
With `--device cpu` the subprocess is the plain CPU torch build (`p.torch`): importing the ROCm
build opens the GPU and blocks while another process holds it (section 13.5).

## 7. Running it

```sh
export PATH=/run/current-system/sw/bin:$HOME/.nix-profile/bin:$PATH
export PYTHONPATH=<dir with reactivex>
R=~/.hermes/cache/scratch/fbot-az-traces/traces-root ; LAN=~/.hermes/cache/scratch/fbot-az-traces/lan
# held-out corpus (once), then the epochs
nix develop -c python -m az.traces.jobs heldout --root $R --lan-root $LAN --workers 6
nix develop -c python -m az.traces.run epochs --root $R --lan-root $LAN --code <tree> --epochs 8
nix develop -c python -m az.traces.run report --root $R
nix develop -c python -m az.traces.run check --root $R --npz $R/ckpt/epoch-08.npz
touch $R/STOP    # finish what is running, start nothing new
```

## 8. T0: can the LAN bot play a new seed? (measured 2026-12-15, 6 seeds, pristine, 6 concurrent)

Code: this branch merged with PR #43 (lan-m5-stall @ a3a98f1: fragmented heartbeats, dead-session
rejoin, `crc.bin`), as a throwaway local merge (not pushed). Map extraction = the oracle's read of
a copy of the seed's fresh save (radius 300); compile = `compile_furthest(..., "M3")`.

| seed | map extract | compile | steps planned | steps verified | recoveries | M1 tick | M3 tick (autosave-stamped) | result |
|---|---|---|---|---|---|---|---|---|
| 424242 | 3.3 s | 0.2 s | 221 | 221 | 1 | 8546 | 178045 | complete, wall 2955 s |
| 222 | 3.4 s | 0.07 s | 227 | 227 | 0 | 7711 | 154442 | complete, wall 2561 s |
| 11 | 3.7 s | 0.07 s | 222 | 2 | 5 | - | - | stuck at `m1-0003-craft`: the chop found no tree (see below) |
| 3333 | 3.4 s | 0.03 s | 217 | 2 | 5 | - | - | same |
| 44444 | 3.2 s | 0.05 s | 227 | 2 | 4 | - | - | same |
| 555555 | 3.7 s | 0.06 s | 223 | 10 | 4 | - | - | walk `m1-0011` stopped 19.8 tiles short, four recoveries, no way round |

All six compile through M3 (no seed lacked coal/ore near spawn). The three chop failures are one
cause: the compiler aims the first chop at the tile centre of the nearest tree
(`mine(x=-51.5, y=-17.5, tol=0.45)`), the tree stands at (-51.06, -17.81), 0.54 tiles away, so
the executor reports "nothing to mine", the supervisor accepts the step because "the world
already shows the result" (no tree at the aim point) with no wood gained, and the next step
(a wooden chest, 2 wood) can never be crafted. Seed 424242 happened to have a tree within 0.45.
`feasibility.screen_mission` reproduces this offline in under a second per seed and predicts
all three (and passes 424242, 222 and 555555). Seeds that fail are not hidden: this branch just
does not spend an epoch on a seed the screen rejects, and logs every rejected draw.

The M3 tick is the supervisor's stamp (the first autosave read after the research finished,
up to ~190 s late, docs/AZ-REAL.md), so it is used only as a milestone label; step ticks are exact.

## 9. The corpus (measured; `docs/az-traces/corpus-index.jsonl`)

60 traces, 14 seeds, 48.2 MB, all valid (`format.validate` = no problems), all pristine, all with
the CRC stream (code = this branch + PR #43 @ a3a98f1, merged locally). Recorded with up to 6
instances of mine at a time; the header's host load at start: 1-minute load average 0.6 / 1.5 /
10.4 (min / median / max), `MemAvailable` never below 48 GB, other jobs' Factorio processes
included in the neighbour count (3-13).

| role | plan kind | traces | episodes that reached their goal | mean / max size | mean steps |
|---|---|---|---|---|---|
| held-out (6 seeds) | compiler | 6 | 6 | 1.15 / 1.25 MB | 228 |
| held-out | scripted | 6 | 3 | 0.64 / 0.78 MB | 95 |
| train (8 epoch seeds) | compiler | 16 | 14 | 0.99 / 1.16 MB | 208 |
| train | scripted | 8 | 7 | 0.66 / 0.86 MB | 96 |
| train | perturbed | 24 | 17 | 0.68 / 0.89 MB | 94 |

**Cost of one trace.** A full compiler M3 trace is ~1.1 MB (steps 0.15 MB, snapshots 0.1 MB after xz,
`ticks.npz` 0.55 MB, echo 0.04 MB, final report 0.03 MB) for 46-50 game minutes, one wall minute
per game minute (the game runs at x1). A scripted macro trace is ~0.65 MB for 19-32 minutes. Budget:
< 2 MB per compiler trace, < 1.5 MB per macro trace (all 60 are inside). The wall time of an
episode is the game time plus ~1 minute of start-up and shutdown. Recorder overhead on the bot
was not isolated (see "unverified"); the recorder's own work is a memory read of a few ms per step
and a 10 Hz position read.

Failures are in the corpus on purpose: the failed scripted/perturbed plans stop at a walk that
ends 1-2 tiles short of its tolerance (`m0-0086-walk ... 1.53 > 1.5`), and epoch 7's seed
(9812002) blocked the compiler's walk at step 100 (four recoveries) and every macro plan at its
first long walk: a real, seed-dependent bot failure, not an infrastructure one.

**Correction (2027-01-01): the macro plans of this corpus were compiled on the wrong map.**
`az/executor.py` gave its compiler the seed-424242 fixture map whatever seed was played; only
the site plan (where the drills, furnaces and the plant go) came from the seed's own map. So
every step the compiler derives from terrain (which trees and rocks to clear, the standing
spots of walks) was seed 424242's. A later collection made it plain: on five of five
other seeds the first `clear` aimed at a tree that stands on 424242 only and the game answered
"nothing to mine at (58.5, 79.5)" (seed 2688415; the map has no tree or rock within 3 tiles of
any of the five aim points). The failed and short walks above may have the same cause; that
was not re-measured. Fixed: a `SitePlan` carries the map it was planned on, the executor
compiles on a copy of it, `az.real.episode --seed N` plans on seed N's map, and the env
refuses a plan whose drills and mining tiles are not on the game's own ore
(`sites.plan_mismatch`). Macro traces recorded before this fix, on seeds other than 424242,
hold steps aimed by another map: their failures are this bug's, not the bot's.

## 10. The epochs (`docs/az-traces/epochs.jsonl`, one line per event, every line has the seed)

Held-out seeds (never trained on): 7940352, 3615044, 2688415, 1338112, 1149434, 8538615 (12
traces). Epoch seeds from the recorded stream; "skipped" counts draws examined that were already
used or rejected by the screen. 400 Adam steps per epoch, lr 3e-4, weight decay 1e-4, clip 1.0,
batch 256, ROCm (the Vega) in a torch subprocess, 3-4 s of training each.

| epoch | seed | traces (reached goal) | train seeds | SIGNAL pairs of 22 | trained heads | wall |
|---|---|---|---|---|---|---|
| 1 | 7480452 | 6 (6) | 1 | 0 (20 INSUFFICIENT: one training seed, 2 DEGENERATE) | NO-SIGNAL, no update | 44 min |
| 2 | 3199272 | 6 (5) | 2 | 9 | value, L3 x3, L5_step_ticks | 43 min |
| 3 | 1856594 | 6 (5) | 3 | 12 | + policy (L1_macro), L1_action | 45 min |
| 4 | 4914620 | 6 (5) | 4 | 13 | policy, L1_action, L3 x3, L5 x2 (no value: L2_to_end not SIGNAL) | 49 min |
| 5 | 6230493 | 6 (5) | 5 | 15 | all of the above + value | 45 min |
| 6 | 5333838 | 6 (6) | 6 | 14 | same | 45 min |
| 7 | 9812002 | 6 (0) | 7 | 12 | no value | 18 min |
| 8 | 1279941 | 6 (6) | 8 | 13 | no value | 45 min |

Held-out loss of each trained head, new net / the warm-start net / the constant predictor (the
policy and L1_action are cross-entropy, the rest MSE on standardised targets; `improved` =
better than the previous epoch's net; full numbers in the ledger):

| head | epoch 2 | epoch 3 | epoch 5 | epoch 8 |
|---|---|---|---|---|
| value (tanh, T_SCALE units) | 0.066 / 0.438 / 0.095 | 0.059 / 0.066 / 0.091 | 0.061 / 0.191 / 0.085 | not trained |
| policy (L1_macro), top-1 | - | 0.302 / 4.04 / 3.54, 0.913 | 0.110 / 0.145 / 3.50, 0.984 | 0.101 / 0.108 / 3.48, 0.984 |
| aux L1_action (compiler primitive), top-1 | - | 1.70 / 2.70 / 1.97, 0.36 | 1.32 / 1.49 / 1.96, 0.48 | 1.15 / 1.19 / 1.96, 0.51 |
| aux L3_next_power | 0.32 / 0.85 / 0.84 | 0.29 / 0.32 / 0.84 | 0.25 / 0.27 / 0.83 | 0.23 / 0.24 / 0.87 |
| aux L3_next_entities | 0.24 / 0.35 / 0.34 | 0.25 / 0.25 / 0.36 | 0.25 / 0.25 / 0.36 | 0.24 / 0.24 / 0.36 |
| aux L5_step_ticks | 1.00 / 1.13 / 1.13 | 1.04 / 1.04 / 1.18 | 0.96 / 0.99 / 1.14 | 0.90 / 0.90 / 1.11 |

Checked against the ledger flags (`improved_vs_prev`, `beats_const`, held-out rows): in epochs 2-8
every trained head beat the previous epoch's net and the constant predictor on the held-out
seeds, with three exceptions: epoch 4's L5_wall_ratio head did not beat the constant (2.500 vs
2.493, it did improve on the previous net), epoch 6's value head was no better than the previous
net (0.062 vs 0.061), and epoch 7's policy was slightly worse than before (0.108 vs 0.105, still
far under the constant 3.49). Most epoch-to-epoch gains after epoch 3 are small (1-10 %): the
large steps are epoch 2 (value, power, entities) and epoch 3 (policy, L1_action).

### What signal was found, and what was null

Measured on the 6 held-out seeds (seed-block bootstrap, step-index and shuffled nulls), epoch 8
(`docs/az-traces/epoch-08.txt`), skill = 1 - probe loss / best null loss:

* **SIGNAL, every epoch from 2 on, in both extractors:** L3_next_entities (skill 0.58-0.73),
  L3_next_power (0.70-0.90), L3_next_inventory (0.24-0.50), L5_step_ticks (0.64-0.67): given the
  state and the step about to run, the next-state change and the duration are predictable far
  beyond "how far along the mission". Caveat: the step's kind and parameters are part of the
  input (they are known at decision time), so part of this is "what the primitive will do".
* **SIGNAL from epoch 3 on:** L1_macro (policy imitation of the macro plans: skill 0.91 on the 172
  vector) and L1_action (the compiler's primitive from the state: 0.33-0.38). L1_macro is
  imitation of one scripted plan with small edits, not a discovery about the game.
* **SIGNAL in some epochs only:** L2_to_end (outcome-to-go on the 172 vector in epochs 2, 3, 5, 6;
  NOT in 4, 7, 8) and L5_wall_ratio (wall time per game second, 172 vector only, epochs 4, 5, 6, 8).
  At epoch 8 L2_to_end has a very negative skill against the step-index null: the failed
  episodes (end = the moment of failure) make the end time seed-dependent, and the probe
  overfits to the training seeds.
* **NULL in every epoch:** L2_to_next_milestone, L2_success (the compiler plan reached M3 in
  almost every episode; the label is nearly constant), L4_step_recovered (rare positives: the
  constant's log-loss is 0.027; the probe never beats it).
* **Epoch 1 is INSUFFICIENT, not a measured null:** one training seed cannot be split by seed
  for the probe's validation, so the test refuses to rule (and the epoch changes no weights).

Which pairs feed the net: only SIGNAL pairs on `az172-v1`. Pairs that pass on `raw-counts-v1`
alone (L1_macro at epoch 3, L1_action at epoch 2) are reported and not trained.

## 11. T5: the net against what the bot really did (held-out traces only; `check-epoch-*.json`)

No claim that the net plays better. 320 macro actions of the 6 held-out scripted traces, 1369
primitive steps of the 6 held-out compiler traces, 1937 snapshots:

| net | macro action: top-1 / top-3 / mean rank (of ~62 legal) | compiler primitive (14 kinds): top-1 / top-3 | time-to-go: MAE net / constant / step-index line, rank corr. |
|---|---|---|---|
| epoch 2 | 0.02 / 0.05 / 25.8 (policy untrained) | - (no head) | 269 s / 620 s / 310 s, 0.78 |
| epoch 3 | 0.73 / 0.79 / 8.6 | 0.31 / 0.70 | 317 s / 620 s / 310 s, 0.76 |
| epoch 5 | 0.78 / 0.79 / 9.2 | 0.45 / 0.83 | 299 s / 620 s / 310 s, 0.75 |
| epoch 8 | 0.78 / 0.79 / 5.1 | 0.49 / 0.87 | 556 s / 620 s / 310 s, 0.49 |

* The policy head agrees with the action the bot actually took 78 % of the time on seeds it never
  saw, but its mean log-probability of the real action (-4.6) is worse than uniform over the legal
  actions (-4.1): it is confident and wrong when it is wrong. It imitates one reference plan.
* The value head tracks the real remaining time well when it is trained on it (epoch 2: 269 s
  error, rank correlation 0.78, against 620 s for the constant). **It got worse after epochs
  4/7/8, where L2_to_end was not SIGNAL and the value head was not in the training mix:** the
  shared trunk moved for the other heads and the value read-out drifted (epoch 8: 556 s, 0.49).
  Training only the heads that pass lets a head that did not pass decay; keeping a
  frozen-value or a replay of the value rows would fix it. Not done.

## 12. Deviations from the brief, unverified, next blocker

1. The first epoch has one training seed and so cannot pass the signal test (INSUFFICIENT);
   epoch 1 is recorded as NO-SIGNAL, and the 8 epochs include it.
2. The shuffle control permutes whole label sequences between training traces by default
   (`shuffle="traces"`); a within-trace shuffle rejected a real planted signal in the synthetic tests.
   `shuffle="within"` exists. The step-index null uses more terms than the brief (progress powers,
   milestone tag, primitive kind) because the simpler one was too weak.
3. Rows are subsampled to 3000 train / 6000 test per pair.
4. The 172-vector for compiler traces is partial (pairs, smelters and counters stay at the prior);
   only macro traces carry the full vector.
5. Collection uses a screened seed stream: draws the offline screen rejects (the first chop
   would fail) are skipped and logged (2 of the 3-9 draws per epoch). Seed 555555 passed the
   screen and failed in navigation; seed 9812002 (epoch 7) too. The held-out set was chosen with
   the same screen.
6. The held-out scripted plan failed on 3 of 6 seeds; failures are data and stay in.
7. The epoch run used the lan-m5-stall code (#43, now merged to main) as a local merge, so the
   corpus' CRC stream exists; on the az-real base alone a trace would have none and say so.
8. Unverified: recorder overhead on the bot's timing (no paired run with and without it; the
   first T0 runs were unrecorded and cannot be compared seed for seed); the crafting-progress and
   resource-amount fields (not decoded); `-m game` coverage is one prefix of a scripted plan.
   The signal test was exercised on 8 train / 6 held-out seeds; its margins and the bootstrap with 6
   blocks are coarse. The SIGNAL verdicts are about prediction from a state, not about play strength.
9. Next blocker: the value head decays when its family drops out of the passing set; and a
   learner that uses the policy/value to *choose* actions needs a real paired evaluation
   (docs/AZ-REAL.md), not an offline agreement number.

## 13. Live GUI runs as traces, and pretraining on them

The owner's request: *"record live factorio and use as input to pre train nn"*. Sections 1-12 record
the LAN bot on a headless server. The GUI bot (`live/speedrun.py`, `LiveBackend` on a real
Factorio window, usually `--fast 10`) was not recorded at all: its runs left a video, a run log
and a report.

### 13.1 Recording (`az/traces/gui.py`)

`speedrun.py run` now records every run as a trace (on by default; `--no-trace` turns it off,
`--trace-dir` / `$FBOT_TRACES` say where, default `~/.cache/factorio-bot/traces/<run-id>`; a
resumed run writes `<run-id>-partN`). The recorder is an **engine observer**:
`live/engine.py` got one more event, `on_observe(view)`, fired with every `WorldView` the engine
reads, next to the existing `on_step_start` / `on_step_end`. `GuiTraceObserver` keeps the first
and the last view of a step as its `snap_before` / `snap_after` and **reads nothing itself**: no
memory read, no screen grab, no key. On the bot's thread an event is a reference assignment and a
queue put; turning views into records and writing them is the recorder thread's work. Those three
method names are part of the `subscribe` surface of the common `GameBackend`
(`live/backend.py` `OBSERVER_EVENTS`, docs/BACKENDS.md), so the same recorder subscribes to any
backend's `Observers` unchanged (tested).

The format is section 1's, with these differences (all stated in the header):

| | LAN trace | GUI trace |
|---|---|---|
| `header.backend` | absent (= LAN) | `"gui"` |
| `header.speed`, `pristine` | 1.0, true | the `--fast N` speed and false for a fast run |
| snapshots | read from server memory by the recorder, radius 48 | the engine's own views, radius 24; `"source": "observed"`; no `cls` per entity (built / natural / resource by the game data's names); no cursor |
| `steps.jsonl` | as section 1 | plus `verdict`, `checks` (each verify condition with its verdict and what was seen), `game_s`, `wall0`, `looks`, and `video` |
| `ticks.npz` | CRC of every tick, position every 6 ticks | no CRC; positions at the engine's looks only |
| `echo.jsonl.xz` | every input action | none (no protocol client): the action is the step |
| `events.jsonl` | step-in-milestone | plus the supervisor's `milestone` events |
| `final.json` | supervisor report | the speedrun report (no step list, no paths), `recoveries`, `stopped_at`, `stop_reason`, `recorder_overhead`, `video` |

**Video pairing.** Every step carries `video: {file, t0, t1, frame0, frame1}`: seconds from the
first frame of `run.mp4` and the frame index at the capture's rate (10 fps), from the wall
clock of the step's start and end and the recorder's start time. A step gets no link while the
capture process is not running.

**Header seed.** A fresh map is seed 424242 (`live/lab.py`); a run on `--save` records the seed
given with `--trace-seed`, or `-1` with `map_gen.seed_known = false`.

### 13.2 What the recorder costs the bot (measured)

Three measurements, 2027-01-01, on a machine under heavy unrelated load (load average 60-160):

1. **Inside every trace**: `final.json` `recorder_overhead` is the time the observer's own calls
   took on the bot's thread, and the CPU time of the recorder thread. Five complete M1-M3 runs at
   game speed 1 (214-223 steps, 430-446 snapshots, 42-55 minutes of wall time each): 0.072 s,
   0.080 s, 0.084 s, 0.117 s and 0.145-0.222 s (the two earliest, before the `scrub` fast path)
   on the bot's thread, mean 48-145 us per call, worst single call 14-40 ms (a thread switch
   under load, not work); recorder thread 0.63-0.89 s of CPU per run; 0 recorder errors. That is
   under 0.01 % of the run.
2. **Paired real runs**, same save (seed 424242), same commit, through M3 at speed 1, three with
   `--no-trace` and two recorded, run side by side: game tick at M3 173541 / 165923 / 173111
   without the recorder (mean 170858), 173376 / 173055 with it (mean 173216). The difference
   (+1.4 %) is smaller than the spread of the unrecorded runs among themselves (4.6 %):
   **no slowdown is measurable on the real game.** Five runs are not enough to bound it tighter.
3. **Worst case without a game**: `python -m az.traces.gui bench` runs a 300-step mission on a
   fake backend that never waits, with 1200 entities in every view: 2748 us per step
   unrecorded, 2988 us recorded (+240 us, 9 %; the unrecorded rounds alone spread 1351 us under
   the load), of which 3.6 us are the observer's calls and the rest is the recorder thread
   taking the interpreter (1.4 ms of CPU per step). A real step takes seconds, so this is the
   bound, not the expectation.

A trace is 230-250 kB for an M1-M3 run. A recorder that fails says so once in the log
(`no training trace for this run` / `did not close cleanly`) and the run goes on.

Found while measuring: `format.scrub` compiled its regular expressions on every string; a
snapshot has hundreds. A string without a `/` now returns at once (recorder thread 14 s -> 0.7 s
of CPU per run). And `live/video.py` refuses a `--video-dir` outside its allowed roots only
inside the capture process, which then dies without the run noticing: the first three recorded
runs (g1-g3) pointed at a video that does not exist. The recorder now gives no link while the
capture process is not alive; those three traces had their links removed.

### 13.3 Backfill (`az/traces/backfill.py`)

`python -m az.traces.backfill --runs ~/.cache/factorio-bot/runs --videos ~/Videos/factorio-speedrun
--archives live/runs/calibration/live --out OUT --report OUT/backfill.json` converts finished
runs. The steps come from `journal.jsonl` (or the copy of the step list in `report.json` when the
work directory is gone), their parameters from `mission.json`, else the run log, else the video
subtitles; the video offset of a step is the subtitle that first names it. The world at each step
boundary is **reconstructed** from the run's own observed deltas (inventory: summed deltas,
re-based on every sighting of the character, whose contents are the whole inventory; entities:
added minus removed; research: the technologies a `researched` check of the run saw). What was in
view before the run (or a resumed part) began is not in a delta and so not in the reconstruction;
every such snapshot says `"source": "reconstructed"`.

**Result on this machine (2027-01-01): 7 of 17 runs usable, 3544 steps, 3536 of them with a video
offset.**

| run | steps | source | note |
|---|---|---|---|
| run-20261214-150100 | 150 | report step list | M5 part only (resumed from an M3 checkpoint) |
| run-20261214-151557 | 597 | report step list | M5 part only |
| run-20261214-164200 | 104 | report step list | M5 part only |
| run-20261214-165427 | 1168 | report step list | M5 part only |
| run-20261214-181058 | 235 | report step list | M5 part only |
| run-20261231-142220 | 801 | journal | M1-M5 from a fresh map, fast 10; 793 steps with a video offset |
| run-20270101-103430 | 489 | journal | M5 part only; 1 inventory sighting disagreed with the deltas |

Unusable, and why: run-20261212-112628 has no journal and no step list in a report (run log and
saves only); eight calibration archives (run-20261212-095604, -102914, -112517, -201444,
-202530, -204422, -204425, -205503) are slim journals with no game ticks and no observed deltas
per step; run-20261213-185048 has game ticks but no observed deltas. The inventory never went
negative in any reconstruction; it was re-based on a character sighting 15-348 times per run;
120-593 entity removals per run were of entities never seen added (they stood before the run or
the resume began), which is the stated limit of the reconstruction.

For the **net**, only one backfilled run counts (run-20261231-142220, its M1-M3 part, 221
steps): the other six are M5 play after a checkpoint resume, beyond the macro goal. They remain
valid traces for anything that learns past M3.

### 13.4 From GUI traces to something the net can learn (`pretrain.py`, `macromap.py`)

The net's world ends at the macro goal (M3), its clock is the pristine LAN bot's, and its policy
head speaks 108 macro actions. Three adjustments, each written into the dataset's
`meta.pretrain`:

1. `through_view(trace, "M3")`: the M1-M3 part of a GUI trace. Time "to the end" is then time
   to the goal; a run that never reached M3 is an incomplete episode (truncation penalty, as for
   a failed LAN episode). A run that starts after M3 (every checkpoint resume) has nothing the
   net can read.
2. `time_scales`: a GUI trace's seconds times (median M1-M3 duration of the complete LAN
   compiler traces / the GUI trace's own). A calibration of the whole episode, not a measurement
   of where the GUI bot is slower.
3. `macromap.macro_action`: `mine_resource`, `craft`, `research` and `wait` steps are a macro
   action on their own (count and seconds snapped to the nearest option the macro world offers);
   walks, placements, inserts and takes are parts of composite macro actions and get no label.
   Label family `L1_macro_mapped` (not in `labels.FAMILIES`: the epoch loop is unchanged); its
   rows go to the policy head with the mapping's own action set as the mask, because a derived
   172-vector has no legality mask.

Nothing trains without section 5's signal test: `python -m az.traces.pretrain signal` runs it
over the registered families plus `L1_macro_mapped`, and `pretrain dataset` builds heads only for
the pairs that passed.

### 13.5 The experiment: does pretraining on GUI traces help? (measured 2027-01-01)

Everything below ran on the real game; nothing is SimWorld. Scratch data:
`~/.hermes/cache/scratch/fbot-t4ac3` (not in the repo).

**Data.** GUI: 5 recorded runs (4 complete M1-M3 at speed 1 on seeds 424242, 7480452, 3199272,
1856594; one stopped in M1) + the one backfilled run with an M1-M3 part = 6 views, 1124 steps,
4 seeds. LAN (sections 2-8, collected again for this experiment because no earlier corpus or
checkpoint exists on this machine): 3 training seeds (7480452, 1981967, 6400026; 17 traces,
1432 steps; 5 of 6 compiler runs reached M3) and the 6 held-out seeds (12 traces, 1450 steps;
4 of 6 compiler runs reached M3). Two more GUI runs (seed 424242) were recorded afterwards
for the overhead pairing and are not in the numbers below.

**Signal test, train = GUI views only, test = LAN held-out seeds** (`pretrain signal
--gui-only`; 8 of 24 pairs pass):

| family | extractor | rows train/test | skill | boot lo | verdict |
|---|---|---|---|---|---|
| `L1_macro_mapped` (policy, behaviour cloning) | az172-v1 | 307/288 | 0.308 | 0.242 | SIGNAL |
| `L1_macro_mapped` | raw-counts-v1 | 307/288 | 0.454 | 0.410 | SIGNAL |
| `L2_to_end` (value) | az172-v1 | 1124/1450 | 0.110 | -0.041 | **NO-SIGNAL** |
| `L2_success` | az172-v1 | 1124/1450 | 0.129 | 0.019 | NO-SIGNAL (not under the shuffle null) |
| `L3_next_inventory`, `L3_next_power`, `L5_step_ticks` | both | 1124/1450 | 0.18-0.75 | > 0 | SIGNAL |

So the GUI traces carry a **policy** signal that transfers to unseen seeds of the LAN bot (held-out
accuracy of the pretrained net 26.4 % over 36 mappable actions, loss 2.36 against 3.48 for the
constant), and **no value signal**: four seeds and five complete episodes do not predict time to
the goal on other maps, even after the clock scaling. The value head was therefore not
pretrained, by the rule of section 5. With LAN training seeds the same value family passes
(skill 0.084, boot lo 0.007, 3 seeds) and the macro policy family has too few rows
(157 < 200: INSUFFICIENT), so the LAN-only net has a value head and an untrained policy head.

**Nets** (`az/traces/train.py`, 400 steps, width 256, 3 blocks, CPU):

| net | trained on | heads |
|---|---|---|
| `gui-pretrain` | GUI views | policy (307 rows) + 3 aux |
| `lan-base` (the comparison: this experiment's "current epoch") | LAN train | value + 5 aux |
| `gui-then-lan` (the candidate) | `lan-base`'s data, warm-started from `gui-pretrain` | value + 5 aux, policy carried from pretraining |

Held-out value loss: `lan-base` 0.0487, `gui-then-lan` 0.0494 (constant 0.0878). Pretraining did
not improve the value head offline.

**Paired real evaluation** (`az.real.episode --net X --sims 64`, pristine, seed 424242, 6 pairs
side by side, a failed episode counts 7200 s, `stats.paired_decision`):

| | reached the goal | time counted | moves | what it played | game seconds at the end |
|---|---|---|---|---|---|
| `gui-then-lan` (pretrained) | 0 of 6 | 7200 s each | 138-141 | 1 `mine`, 137-140 `wait(20)` | 3005-3012 (cut off at `--max-game-s`) |
| `lan-base` | 0 of 6 | 7200 s each | 160 | 3 `mine`, 1 `build_pair`, 156 `wait(10)` | 1711-1743 (move limit) |
| scripted reference plan (1 episode, same setup) | yes | 1696.2 s | 52 | `az/guide.py` | 1731.7 |

`paired_decision`: n = 6, mean gain 0.0 s, 90 % interval [0.0, 0.0], p = 1.0, 0 wins: **not
significant, no promotion.** All 12 episodes were pristine and none failed for an
infrastructure reason.

**Pretraining on the GUI traces did not help on the real game.** Neither net plays: both wait
out the episode, the pretrained one slightly more passively (one action that is not a wait
against four). The behaviour-cloned policy head predicts the bot's mine / craft / research /
wait steps on unseen seeds, but a search that must also place, feed and connect machines gets
no prior for those from it (the composite macro actions have no label in a primitive trace),
and a value head trained on 1432 states of scripted runs does not tell progress from waiting.
Both nets are far below the scripted plan, so the tie says nothing fine about pretraining;
it says a net from this little data, with or without GUI traces, is not a player.

**What this does not show.** The comparison net is a 3-seed reproduction, not the 8-epoch net of
section 8 (its checkpoint is not on this machine). One evaluation map. The policy labels cover
the four primitive kinds that are a macro action alone (61 of ~220 steps per run).

**Also found** (reported to the card, not fixed here): `--device cpu` still ran the trainer in
the ROCm torch shell, whose import blocks in the kernel's DRM driver while another process
holds the GPU (fixed here: `epochs.CPU`); `--fast 10` could not be reached under this load
(`FastModeError`), so the recorded runs are speed 1; a collect job that is interrupted and
played again appends its steps to the first attempt's `steps.jsonl` (4 held-out scripted traces
failed `validate` with "record N has index 0"); the research-progress oracle of concurrent runs
shares one port ("research read failed: factorio exited early" in every concurrent run, retried);
the scripted and perturbed macro plans fail on most seeds at their first `clear`
("nothing to mine").
