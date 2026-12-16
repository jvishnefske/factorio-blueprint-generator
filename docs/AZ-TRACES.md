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

## 1. The trace format (version 1)

One directory per episode. The streams are RAW; features and labels are derived offline, so a
signal nobody thought of can be tried on old traces without playing again.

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
