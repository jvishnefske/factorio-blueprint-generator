# AZ: AlphaZero-style self-play + MCTS for the speedrun bot

> Everything below is measured in the simulator and its macro-world surrogate. The follow-up
> that trains and judges against the real headless server is `docs/AZ-REAL.md`.

A harness that trains a small, stateless policy/value network by guided self-play and
MCTS on a fast abstract model of the game, and judges every plan it finds by replaying
it in SimWorld. Offline tooling: the bot's default runtime path stays numpy-only.

| piece | file | imports torch? |
|---|---|---|
| macro-world (fast surrogate of SimWorld) | `az/macro.py`, `az/sites.py`, `az/world.py` | no |
| replay of macro actions in SimWorld (the judge) | `az/executor.py`, `az/validate.py` | no |
| macro vs SimWorld agreement | `az/calib.py` | no |
| PUCT MCTS | `az/mcts.py` | no |
| numpy inference (the runtime path) | `live/azinfer.py` | **never** (test) |
| torch net, checkpoint, npz export | `az/model.py` | yes |
| self-play workers, guide, behaviour cloning | `az/selfplay.py`, `az/guide.py` | no |
| replay buffer, lr schedule, CSV log | `az/replay.py` | no |
| training (Adam) | `az/train.py` | yes |
| the loop, the learning-curve plot | `az/loop.py`, `az/curve.py` | loop: yes |
| latency benchmark | `az/bench_infer.py` | optional |

`tests/test_az_runtime_imports.py` imports every runtime module in a fresh interpreter
and asserts `torch` was not loaded, and AST-scans the tree: only `az/model.py`,
`az/train.py`, `az/loop.py` and `az/bench_infer.py` may mention it.

## 1. Feasibility (A0), measured

**Environment.** SimWorld on the real seed-424242 map (`tests/data/map-424242-r200*`,
finite ore), compiled and run step by step (`live/compiler.py`, 3130 steps through M5).
Measured on this machine (i5-13600K), idle except for the measurement:

| state | `copy.deepcopy(world)` | pickle round trip | pickle size | sharing `gd`+`map` |
|---|---|---|---|---|
| M1 (95 s, 2 entities) | 40 ms | 11 ms | 0.74 MB | 0.08 ms |
| M3 (2001 s, 16 entities) | 41 ms | 12 ms | 0.75 MB | 0.30 ms |
| M5 (12055 s, 876 entities) | 51 ms | 13 ms | 0.92 MB | 10.7 ms |

A primitive step through the engine costs 17-47 ms on average (walk 31, place 24,
craft 42, mine_resource 46) and a `wait` 119 ms on average (up to 6 s); `advance(60 s)`
on the M5 factory is 181 ms. The 40 ms clone is the cost of copying the game data and
the 7000-tree map; a smart clone that shares them is cheap at M1/M3, but the *step* is
what dominates: a macro action is 3-6 primitives plus a wait, so ~100-300 ms, and a
search of 64 simulations per move would need 6-20 s per move.

**Decision: a compact macro-world.** (`az/macro.py`) A state is a handful of floats and
tuples (clone 0.26 us); a step plus legality mask is ~40 us. SimWorld stays the judge:
`az/executor.py` replays any macro plan through the compiler's own emitters
(`walk_to`, `place`, `insert`, `take`, `emit(... expect ...)`) on a fresh SimWorld and
every step must verify.

**Calibration** (`python -m az.calib`): random legal plans, the macro-world's clock
against SimWorld's after every action.

| run | plans | actions | refused by SimWorld | mean plan-time error | worst plan |
|---|---|---|---|---|---|
| fit (seed 3, no overhead) | 60 | 2968 | 0 | +0.88% | 1.4% |
| validation (seed 4, fitted per-kind overhead) | 60 | 3100 | 0 | -0.05% | 0.45% |

The fitted overhead (`macro.FITTED_OVERHEAD`, seconds per action kind) covers the short
walks between entities and tree clearing the model does not draw.

**Not modelled** (the macro-world is M3-only): belts, inserters, assemblers, finite-ore
depletion, any milestone past M3. The mask is conservative: a masked-in action has
never been refused by SimWorld in the 6000+ calibration actions, and an action SimWorld
would refuse makes the plan *not count* (`ReplayError`).

## 2. The task, the action space, the reward

**Task.** From the fresh-game start kit (a burner drill, a stone furnace, one wood)
to M3: both `automation` and `electric-mining-drill` researched. The compiler's own
M1-M3 mission reaches that at **1999.9 s** of game time on this map in SimWorld
(`world.COMPILER_M3_S`, pinned by a test).

**Actions** (108, `macro.ACTIONS`; the compiler's primitives at the granularity the
mission uses them, each walking to its site first):

| kind | parameters | count |
|---|---|---|
| `mine` | resource (iron, copper, coal, stone) x amount (3..60) | 36 |
| `craft` | furnace, drill, pump, boiler, engine, pole, lab, red science x amounts | 20 |
| `build_pair` / `build_smelter` | iron / copper | 4 |
| `build_power`, `build_lab` | pump+pipe+boiler+engine / lab (+2 poles for the first) | 2 |
| `fuel_pairs` | site x coal per entity | 12 |
| `fuel_boiler` | coal | 4 |
| `load` | smelter kind x ore (5..50), coal chosen by the compiler's `fuel_for` rule | 14 |
| `take` | pairs / smelters x iron / copper | 4 |
| `insert_packs`, `queue` | all packs into the labs; queue a technology | 3 |
| `wait` | 5..240 s | 9 |

The legality mask encodes the primitive's preconditions: items in hand, recipes unlocked
(the 2.0 trigger techs: 50 iron plates -> steam power, 10 copper plates -> electronics,
crafting a lab -> the red science pack), site slots free, coal for the load, plates to
take, power before a lab, packs before a queue. At least one action is always legal until
the goal (`wait`).

**Reward.** Each action's reward is minus the game seconds it took, divided by
`T_SCALE = 3600`; they sum to minus the time to the milestone. An episode cut off at
160 actions or 7200 s gets an extra -1. There is no shaping at all: nothing rewards entity
counts or anything farmable. **Value target** = the discounted-free return to go, i.e.
normalised time-to-go, clipped to [-1, 0].

**Features** (`macro.features`, 172 floats = 64 state + the 108-bit legality mask; counts
are `log1p(x)/5`): 0 time/3600; 1-8 location one-hot; 9-24 inventory (iron/copper ore, coal,
stone, wood, iron/copper plate, furnace, drill, pump, boiler, engine, pole, lab, packs, pipe);
25-29 researched (steam, electronics, pack, automation, e-drill); 30-31 queued; 32 labs/2; 33
power built; 34 boiler coal; 35 packs in labs; 36 research progress; 37-48 per kind (iron,
copper): pairs built, min drill fuel, min furnace fuel, plates waiting in pairs, smelters
built, plates waiting in smelters; 49-50 smelter ore and fuel; 51 moves/160; 52-53 plates made;
54 lab crafted; 55 automation progress; 56-63 reserved (zero).

## 3. The network (A1)

Stateless: `f(x) -> (policy logits over 108 actions, value)`, no recurrence, no history.
`NetConfig(n_in=172, n_actions=108, width=256, n_blocks=3, act="relu")`: input linear, 3
pre-activation residual blocks `x + W2 relu(W1 relu(x))` (no normalisation layers, so the
numpy path is matmul + bias + relu), a policy head and a `tanh` value head. The mask is
applied outside the weights (`-1e9` on illegal logits). The second linear of each block is
zero-initialised.

| size (F=172, A=108) | parameters | FLOPs/state |
|---|---|---|
| 128 x 2 | 102 253 | 203 008 |
| **256 x 3 (used)** | 467 053 | 930 304 |
| 384 x 4 | 1 291 117 | 2 575 104 |
| 512 x 4 | 2 245 741 | 4 482 048 |

Export: `az.model.export_npz` -> float32 `.npz` (`in.w`, `b{i}.w1`, ..., `pol.w`, `val.w`,
config as JSON); `live/azinfer.py` loads it with numpy only and matches torch to 1e-4
(`tests/test_az_model.py`, random non-zero weights, relu and silu, single and batched,
masked and unmasked). fp16-weight and int8 variants were measured and rejected: fp16 is
~12x slower per call (the upcast costs more than the matmuls), int8 is 2x slower and
less accurate (docstring of `live/azinfer.py`).

### Measured latency (A1)

Idle machine apart from the owner's running Factorio (load average 1.7; i5-13600K, 20
threads), `OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1`, F=172, A=108, float32, 2000 timed
calls after 200 warmup calls, `time.perf_counter_ns`, `python -m az.bench_infer`
(raw JSON: `lat_*.json` under the scratch root). Batched rows are the time for the whole
batch; GPU rows include host->device, device->host and `synchronize`.

| net (params, FLOPs/state) | path | batch | p50 ms | p90 ms | p99 ms |
|---|---|---|---|---|---|
| **256x3 (467 053, 0.93 M)** | **numpy (runtime)** | **1** | **0.032** | **0.035** | **0.039** |
| | numpy | 64 | 0.514 | 0.524 | 0.543 |
| | torch CPU | 1 / 64 | 0.172 / 0.559 | 0.175 / 0.568 | 0.182 / 0.588 |
| | torch on the Vega (ROCm) | 1 | 0.230 | 0.233 | 0.238 |
| | torch on the Vega (ROCm) | 256 | 0.549 | 0.554 | 0.570 |
| 128x2 (102 253, 0.20 M) | numpy | 1 / 64 | 0.015 / 0.133 | 0.015 / 0.136 | 0.018 / 0.154 |
| | torch on the Vega | 1 / 256 | 0.250 / 0.291 | 0.252 / 0.296 | 0.257 / 0.306 |
| 384x4 (1 291 117, 2.58 M) | numpy | 1 / 64 | 0.083 / 1.328 | 0.105 / 1.350 | 0.111 / 1.392 |
| | torch on the Vega | 1 / 256 | 0.275 / 0.542 | 0.279 / 0.547 | 0.285 / 0.561 |
| 512x4 (2 245 741, 4.48 M) | numpy | 1 / 64 | 0.134 / 2.272 | 0.169 / 2.314 | 0.180 / 2.464 |
| | torch on the Vega | 1 / 256 | 0.304 / 0.634 | 0.308 / 0.641 | 0.313 / 3.245 |

Every path is at least 40x inside the 10 ms p90 budget and the numpy single-state path,
the one the bot would run, is 140x inside the 5 ms target. **256x3 is the chosen size:**
the smallest that is not obviously under-parameterised for 108 actions (the 128x2 is
2x faster, but there is no pressure to shrink it); 512x4 would still fit. The Vega gives
no advantage at batch 1 (0.23 ms against 0.03 ms numpy: transfer and launch) and 2-4x
per state at batch 256 (2.1 us against 8.1 us at 64 on the CPU). With default (all)
threads, batch-64 numpy p99 grows to 5.4 ms from 0.54 ms (BLAS thread contention), which
is why workers and the benchmark pin one thread; single-state numpy is unaffected.


## 4. Search, self-play, training (A2, A3)

`az/mcts.py`: PUCT with min-max-normalised Q (returns are unbounded), batched leaf
evaluation with virtual loss, root Dirichlet noise over legal actions only, a decaying
guide prior (`(1-b) P + b onehot(guide action)`), single-agent returns, seeded
determinism, no transposition table. 43 tests including a toy game with a known optimum
where greedy fails.

`az/selfplay.py`: workers (spawned processes, numpy only) play episodes with the numpy
net and write `(features, visit-count policy, normalised time-to-go)` shards under
`<run>/replay/`, capped at 2 GiB and refusing to write below 6 GiB free
(`az/replay.py`). **Iteration 0 is guided**: the scripted reference plan
(`az/guide.py`) is followed with random deviations (eps 0.15) and every visited state is
labelled with the guide's next action and the time-to-go of following the guide from
there; the net is behaviour-cloned on that, and later iterations add a PUCT bonus on the
guide's action (nearest on-plan state) that halves every iteration. A uniform evaluator
cannot start the loop: it values every non-terminal leaf 0, so search prefers the
shortest actions (measured: 0% of episodes reached M3 with it, with or without the guide
bonus).

`az/train.py`: Adam (`weight_decay` is its L2 term), warmup + cosine lr, global gradient
clipping 1.0, loss = cross-entropy(policy, visit counts) + MSE(value), 5% held out,
plain CSV log; checkpoint `.pt` + `.npz`. `az/loop.py`: self-play with the incumbent ->
train a candidate on the newest shards -> evaluate candidate against incumbent on a fixed
seed set by mean game time to the milestone -> promote only if better by `--margin`
(default 1%) and no less often successful.

## 5. How to run each stage

```sh
export PATH=/run/current-system/sw/bin:$HOME/.nix-profile/bin:$PATH
# tests (no torch): the fast suite
nix develop -c python -m pytest -m "not game and not slow"
# macro-world vs SimWorld agreement over random plans (single process, ~3 minutes)
nix develop -c python -m az.calib --plans 60 --length 25 --seed 3 --from-reference --fit overhead.json
# the whole loop on the GPU (see the ROCm recipe), then the judge
ROCM='python3.withPackages(p:[p.torchWithRocm p.numpy])'
nix-shell --impure -p "$ROCM" --run "PYTHONPATH=$PWD python -m az.loop --root RUN --iterations 10"
nix develop -c python -m az.validate RUN            # replay best_plan.json in SimWorld
nix develop -c python -m az.curve RUN --reference 1394.2
# latency table (stop other work first; OMP_NUM_THREADS=1 matters for p99)
OMP_NUM_THREADS=1 nix-shell --impure -p "$ROCM" --run \
  "PYTHONPATH=$PWD python -m az.bench_infer --n-in 172 --n-actions 108 --json lat.json"
```

## 6. ROCm recipe (A0d)

`gfx900` (Vega 10, PCI 0x6863, 16 GiB) is not an officially supported ROCm target, but the
nixpkgs build (torch 2.11.0, HIP 7.2.53211) ships `gfx900` kernels
(`torch.cuda.get_arch_list()` starts `['gfx900', 'gfx906', ...]`). **No
`HSA_OVERRIDE_GFX_VERSION` or any other variable is needed.** The exact command:

```sh
export PATH=/run/current-system/sw/bin:$HOME/.nix-profile/bin:$PATH
nix-shell --impure -p "python3.withPackages(p:[p.torchWithRocm p.numpy])" \
  --run "PYTHONPATH=$PWD python -m az.loop --root RUN"
```

The first call substitutes 70 paths (5.4 GiB download, 13.4 GiB unpacked, ~9 minutes, all
from cache.nixos.org, nothing built); repeats start in seconds. The device reports as
"AMD Radeon Vega Frontier Edition", `gfx900:xnack-`, 64 CUs, 16 368 MB.

Proof it trains (probe, 300 Adam steps of a 3-block residual MLP on random data, lr 1e-3,
weight decay 1e-4, one-cycle schedule, clip 1.0): loss 5.74 -> 4.88 (the floor for random
soft targets is ln 128 = 4.85); 1.5 ms per step; GPU vs CPU forward max |diff| 1.4e-6 and
gradient 7.5e-8 from the same initialisation. `az/loop.py` itself trains on this device
(`device: cuda (AMD Radeon Vega Frontier Edition)` in the run logs).

`ollama ps` showed no model loaded before, during or after; peak torch allocation was
77 MiB of 16 GiB. **Not measured:** training while ollama holds a model resident (VRAM is
shared); the loop never touches the service.


## 7. Results (A4): M3 on the real map

All times are game seconds to "both `automation` and `electric-mining-drill` researched",
from the fresh-game start kit, on the real seed-424242 map with finite ore. The last
column is what SimWorld measured when the plan was **replayed step by step through the
compiler's verified primitives** (`python -m az.validate`); every plan below verified.

| plan | actions | macro-world | SimWorld replay | vs compiler |
|---|---|---|---|---|
| the compiler's own M1-M3 mission (221 steps) | - | - | **1999.9** | baseline |
| scripted reference plan (`az/guide.py`) | 52 | 1395.1 | 1394.2 | -30.3% |
| learned net + MCTS (128 sims, 8-16 fixed seeds; net0 of runs 1, 2 and 3) | 52 | 1395.1 | 1394.2 | -30.3% |
| best self-play episode, run 1 (iteration 8) | 60 | 1359.0 | 1362.4 | -31.9% |
| best self-play episode, run 2 (iteration 12) | 52 | 1361.2 | **1357.5** | **-32.1%** |
| best self-play episode, run 3 (iteration 14) | 51 | 1369.2 | 1365.4 | -31.7% |

Raw artifacts (scratch root `~/.hermes/cache/scratch/fbot-az/`): `run{1,2,3}/loop.csv`
(learning curve), `train.csv`, `best_plan.json`, `validate.json`, `curve.png`, `ckpt/*.npz`.

**What this does and does not show.**

- The learned net with MCTS reaches M3 in **1394.2 s against the compiler's 1999.9 s**
  (same map, same start kit, same SimWorld, replayed). But it is the behaviour-cloned
  net: its plan is action-for-action the scripted reference plan, which is itself 30%
  faster than the compiler's mission (the mission's M1 is a primitive exercise, with trips
  for three coal at a time and a chest demo). So the 30% belongs to the plan structure in
  `az/guide.py`, **not to learning**.
- **Learning did not improve on its guided start.** Across three runs (10 + 20 + 16 completed
  iterations) no candidate ever beat the incumbent on the fixed-seed evaluation by the
  promotion margin; candidate evaluations sit at 1395-1398 s (one 1414 s, one 2121 s
  early in run 1: drift, rejected by the gate). The evaluation search is deterministic, so
  its 8-16 "seeds" return identical times: the seed set gives no variance estimate.
  Larger searches did not help either (net0 at 64/256/1024 simulations, flattened priors,
  c_puct 3, or rollout values from the guide: all 1395.1 s).
- **Self-play with exploration noise does find faster plans**: 1357-1369 s in SimWorld,
  2.2-2.6% under the reference. The changes are small and plausible (less stone mined,
  coal and copper loads rearranged, one spare craft dropped). They are exploration wins
  and the loop did not turn them into a better policy. Likely cause: the value head's
  error (RMS ~0.01-0.1 in units of 3600 s, i.e. 30-400 s) is larger than the 14-34 s
  differences the search would have to resolve. Untested fixes: a larger value weight and
  longer training, ranked-reward outcomes, many more episodes per iteration.
- Compute: an iteration (96-384 self-play episodes on 16 processes, 600-800 Adam steps on the
  Vega, 8-16 evaluation episodes) takes 50-90 s on a quiet machine (the first run took 5x
  longer until the workers were pinned to one BLAS thread: load average 65 otherwise); 22 448
  behaviour-cloning samples train in ~7 s on the GPU. Replay under the scratch root
  stayed under 1 GiB (cap 2 GiB).

M5 was not attempted: the macro-world models M3 only (see section 1).

## 8. Unverified

- **M5 and later milestones.** No macro-world for belts, inserters, assemblers; the loop has
  only run on M3.
- **No live run.** Everything is macro-world and SimWorld; the replay is of the compiler's
  verified steps, whose live behaviour is what live/ROADMAP.md already tracks.
- **GitHub CI for the new jobs.** The `az-torch` job and the `--extra az` install were
  checked locally (`uv sync --locked --dry-run` resolves both; the same torch 2.15.0+cpu
  wheel runs the torch tests here at 99% coverage) but not run on GitHub.
- **Training next to a resident ollama model** (the Vega's VRAM is shared): never measured.
- **KSM.** The latency table and the self-play timings were taken before a reboot with
  `/sys/kernel/mm/ksm/run` not recorded; after the reboot it reads 0. Single-process
  numpy/torch timings are unlikely to depend on it, but it is not proven.
- **The "no improvement" explanation** (value-head resolution) is a hypothesis; the fixes
  listed above were not run. Run 3 (elite selection, `--keep-best 0.2`) was cut at
  iteration 16 of 20 by a machine reboot; its CSV and best plan up to then are intact.
- **Statistical power.** Three runs, one map, one start kit, deterministic evaluation.

