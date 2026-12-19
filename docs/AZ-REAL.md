# AZ-REAL: AlphaZero-style learning against the REAL headless Factorio server

The owner's instruction: *"i don't trust the simulation; if you want alpha zero to be efficient
run self play against headless."* In this harness the truth is the real game: every number
that decides anything below (time to a milestone, research, promotion) was measured on a real
headless Factorio 2.0.77 server driven by the LAN protocol bot (`live/lan.py`,
`live/netexec.py`, `live/netverbs.py`). The macro-world of `docs/AZ.md` is used only as a
**search surrogate** that every real transition corrects; it is never the evaluator and never
a promotion gate.

**In one paragraph.** On a real pristine server the compiler's M1-M3 mission needs 2761 s (the
simulator said 2000) with a run-to-run std of 6 s; the scripted reference plan needs 1683 s
(surrogate: 1395). A surrogate corrected by real transitions (action durations 22 s -> 3-4 s RMS
off) searched out a plan that five real paired pristine pairs confirm as **77 s (4.6 %)
faster than the reference, p = 0.031, 5 of 5 pairs, 90 % CI [73, 81] s: 1607 s, 41.8 % under the
compiler**. A second proposal the surrogate rated 59 s faster was real-equal (-1.5 s, p = 0.75)
and was not promoted; no net was promoted (the learned net reproduced its starting plan). Real
branching and M5 were not attempted.

Machine state while measuring: other jobs of the owner were running (a LAN M5 run, the
capacity test's instances, QEMU/nix builds). Load average at the start was 69/41/18 (1/5/15 min)
and fell to ~2 within 30 minutes; during the 4 + 4 + 2 concurrent episodes below the host had
50-57 GB `MemAvailable` and one of our servers took 5-6 % of a core. The numbers include that
background.

## 1. Measurements that decide the design (R0, R1)

All of these are real: a headless server per run on `127.0.0.1`, the LAN bot, pristine unless a
row says "x N" (RCON `game.speed`, flagged non-pristine, `audit.pristine = false`). Raw files:
`~/.hermes/cache/scratch/fbot-az-real/{r0,r0-analysis,r1,ep}/`.

### R0: how noisy is the real game? (the compiler's M1-M3 mission, same plan, same seed-424242 map)

Eight runs of `python -m live.lan run --through M3` (four at a time, then two and two), each from
the same freshly created template save. 221/221 steps verified in every run, 0 recoveries.

| metric (game seconds from the character's first control unless stated) | n | mean | std | min | max |
|---|---|---|---|---|---|
| M1 as the supervisor stamps it (from server tick 0, control comes at ~14 s) | 8 | 146.9 | 8.9 | 136.6 | 157.4 |
| M3 as the supervisor stamps it (autosave-quantised) | 8 | 2970.5 | 43.3 | 2948.6 | 3076.9 |
| **M3 finish, extrapolated from the autosaves** (exact tick) | 8 | **2776.6** | **43.3** | **2754.3** | **2882.8** |
| the same without the one outlier (run 8) | 7 | 2761.5 | 6.1 | 2754.3 | 2773.4 |

* **Not bit-identical**: no step's tick is the same in all eight runs (they differ already
  at step 1, by 2-3 ticks). The spread then grows to ~6-7 s through M1-M2 and stays there until the
  last step.
* **The supervisor's own M3 tick is a bad clock**: it is the first autosave read *after* the
  research finished, 190 s late (autosave every 2 game minutes, oracle read on top). The finish
  tick used here is the line through the research progress of the last two autosaves before the
  end (`az.real.measure.extrapolate_finish`): progress is linear while the lab is fed, so the line
  reaches 1.0 on a whole tick (checked: every estimate lies inside its autosave bracket).
* **Tail event**: run 8 finished 125 s late with no recovery (a navigation attempt that stopped 45
  tiles short plus longer waits). So a real comparison needs a test that does not mind one bad
  pair (the paired sign-flip test below), and pairs are run side by side.
* The real mission is **2762 s against the 1999.9 s SimWorld predicts** for the same plan (+38 %).

Same-plan noise of the *macro* plans (reference plan of `az/guide.py`, 52 actions), same map:

| setting | runs | goal time, game s |
|---|---|---|
| pristine (x1) | 2 | 1681.5, 1680.7 |
| x2 (RCON, non-pristine) | 3 | 1784.4, 1718.9, 1781.6 |
| x4 (RCON, non-pristine) | 5 | 1954.7, 1948.4, 2013.3, 1960.0, 1968.2 |

Two facts follow. (1) Pristine is almost deterministic (0.9 s apart); the fast settings add
bot latency in *ticks* (the bot waits in wall time) and transport recoveries: +6 % at x2, +16 %
at x4, and 25-40 s of scatter. A fast-mode time is only comparable with a fast-mode time.
(2) The surrogate predicts 1395 s for this plan; the real game needs 1681 s pristine. Where the
286 s go: two `queue` actions that wait for an autosave to confirm the research (+114 s, the
bot's own cost, not the game's), mining (+99 s), the rest +50 s, the final wait -20 s.

**What resolution the real game allows.** Pristine plan-to-plan differences of a few seconds
are resolvable (σ of one plan ≈ 1-7 s), the 14-34 s differences the previous harness could not
resolve in its value head are 2-30 σ. The test below needs 5 pairs at least (the exact paired
sign-flip test cannot go below p = 1/2^n: 1/16 at n = 4).

### R1: what branching costs (from the M3 checkpoint, 3.2 MB save)

| item | measured |
|---|---|
| restart a server from a milestone save: process up / bot joined / state attached | 0.9 s / +0.75 s / +1.9 s = **4.3 s** |
| bot reconnect (close + join + read the character) | 0.08 s + 0.76 s + 0.0001 s = **0.9 s** (UPS unchanged after) |
| save (`/server-save`, RCON) | 0.6 s, 3.25 MB |
| ticks per wall second, idle server + bot: x1 / x2 / x4 / x8 / x16 | 60.0 / 120.0 / 239.4 / 477.7 / 946.3 (0 rejoins, bot CPU 1.4-1.9 % of a core) |
| wall seconds per game hour | 3600 / 1800 / 900 / 450 / 228 |
| resources of one episode at x1 | server 0.39 GB RSS, 5-6 % of a core; bot 0.14 GB, 2.5 % |
| a whole reference-plan episode (52 actions) | 1747 s wall at x1; 875-908 s at x2; 506-522 s at x4 |

The game does not run at the idle rate while the bot works: at **x8** every one of three
episodes dropped the bot (the client's heartbeat thread starves during path planning, the server
removes the peer: "wants a heartbeat that we don't have", then rejoins are refused with status
14 for 30+ s); **x4** loses about one episode in three to a skip storm (the pool replays such an
episode, `az/real/episode.py`); **x2** and **x1** lost none. Episodes per hour with four
workers: x1 ≈ 8 (reference plan) or 5 (compiler plan), x2 ≈ 15, x4 ≈ 28 minus replays.
Memory is no limit (a worker is ~0.55 GB). The capacity test (PR #44, open while this ran)
reports 58 stable headless instances at 60 UPS (stopped by its own 30 GB budget), so the
allowed half would be 29 workers; **4 were used throughout**, so episodes per hour above are
for 4 and scale linearly to that many.

### R2: what to search in (the decision)

* A real MCTS node is a save: restart is cheap (4.3 s) but one **continuation** is minutes to
  half an hour of game time, so tree search over real states is out; a root of K real
  continuations (option B) is affordable but needs the executor's bookkeeping (compiler state,
  placed entities) reconstructed at the fork, which R0 shows is not needed to resolve a signal.
* The real outcome of one plan has σ ≈ 1-7 s pristine; plan changes the search finds are tens of
  seconds. A paired real evaluation of 6 pairs resolves a 5-10 s gain at p < 0.05.

**Chosen: (A) MuZero/Dyna.** PUCT runs *inside the surrogate*, corrected by every real
transition (`az/real/surrogate.py`: per-kind `extra = alpha * model_dt + beta`, fitted by Adam
on real action durations, plus the per-step state correction of `az/real/obs.py`); the chosen
macro action is executed for real (`az/real/env.py`); value targets are the real
return-to-go (`az/real/agent.real_returns`); the policy/value net is warm-started and trained
on real shards only; **promotion is decided by real paired pristine episodes**
(`az/real/stats.paired_decision`: one-sided exact sign-flip test, p < 0.05, plus a 90 %
percentile-bootstrap interval of the mean gain wholly above the minimum gain), never by the
surrogate. Real branching at checkpoints (B) is left as the next step: the restart cost makes it
cheap, and `live/checkpoint.py` already saves at milestone boundaries.

## 3. The real environment (G2): `az/real/env.py`

`RealEnv.reset()` boots a fresh seed-424242 headless server (pristine unless a speed is
asked for), joins the LAN bot and returns the 172 features; `step(action)` plays one of the
108 macro actions through the compiler's own primitives (`az/executor.py`, with
`az/real/world.RealWorld` standing in for SimWorld) on the real server and returns the real
next state, the real elapsed game seconds, `ok`/`failure` and the engine's recovery count.

**State mapping** (`az/real/obs.py`). After every real action the surrogate's predicted
state is *corrected*: these fields are overwritten with what the server's memory shows, the
rest keep the surrogate's propagated value.

| feature(s) | source on the real server | note |
|---|---|---|
| 0 time | game tick of the bot's session / 60 | exact |
| 1-8 location | nearest planned anchor to the character within 9 tiles | the surrogate's "where I last was" is a site, the server only has coordinates |
| 9-24 inventory | `ServerState.read_inventory()` (character memory) | exact |
| 25-27 steam / electronics / pack unlocks | the surrogate's trigger rules (50 iron plates made, 10 copper, lab crafted), OR-ed with autosave readings | the game grants them instantly; the autosave reader sees them up to one reading late |
| 28-31 automation / e-drill researched, queued | autosave reader (`live/netresearch.py`), exact via RCON in the flagged fast mode | **lag**: pristine readings are 20 s of wall time apart at best |
| 32-35 labs, power, boiler fuel, packs in labs | entities found at the executor's own placement positions (fuel slot, pack slot) | boiler/drill/furnace fuel is whole items; the item being burnt is not readable |
| 37-50 pairs / smelters (count, fuel, ore, plates) | entity contents at the executor's recorded positions | fuel seconds reconciled into the band `[n, n+1) * s_per_item` |
| 36, 55 research progress | **not readable** between autosaves: the surrogate's integration is kept | |
| 52, 53 plates made | not readable (production statistics live in the force): surrogate count corrected by plates seen | |
| 51 moves | counted by the env | |
| 64-171 legality mask | the surrogate's mask on the corrected state, minus actions the real server refused since the inventory/research last changed | see below |

**Legality.** There is no server-side "is this action legal" oracle. The mask is the
surrogate's preconditions evaluated on the *real* inventory and machine contents (so "hold 10
coal", "a furnace with 6 plates to take" are the server's facts); research unlocks are the
only lagging input. The fallback is try-observe-mask-learn: a step whose primitive does not
verify ends the episode with a failure reason, and the refused action stays masked until the
inventory or the researched set changes (`RealEnv.refused`).


**Agreement on one real state** (`python -m az.real.agreement`, pristine server, the first 14
actions of the reference plan, then the 172 features of the corrected real state against the
uncorrected surrogate's rollout of the same 14 actions; raw: `fbot-az-real/agree/agreement.json`):

* the 108-bit **legality mask is identical** (0 differing bits) and 164 of the 172 features are
  equal to 1e-6; inventories are identical item by item;
* the real clock is **459.7 s against the surrogate's 393.8 s** (the 14 actions took 66 s longer in
  the real game: feature 0, 0.0183 in units of 3600 s);
* the other seven differing features are all consequences of those 66 s or of whole-item fuel
  reading: smelter ore 0.0 against 0.105 (feature 49: the real smelter had already smelted what the
  surrogate still held), plates made iron 0.815 against 0.833 (52), copper smelter plates (48),
  iron-pair plates (40), iron furnace fuel seconds (39) and smelter fuel (50) within 0.007,
  copper plates made (53) within 0.003. Max absolute difference 0.105, mean 0.0024.

Features the real server cannot give directly: 36 and 55 (research progress between
autosaves), 52 and 53 (production totals), the fractional burning fuel of 34, 38, 39, 44, 45
and 50; and 51 (`moves`, counted by the env). The table above says what stands in for each.

## 4. The pool (G3): `az/real/pool.py`, `az/real/ledger.py`

One job = one subprocess `python -m az.real.episode` that owns a headless server and a bot on
its own ports (`36000 + slot`, oracle `36100 + slot`, RCON `36200 + slot`) and directory under
the run root. The pool starts a job only when `MemAvailable - 2 GB >= 14 GB`, closes the newest
worker below 10 GB (the capacity test's thresholds; `guard()` is a pure function), reads a
`STOP` file every tick, and signals only processes it started: it stores `(pid, start time)`
at spawn and re-reads `/proc/<pid>/stat` field 22 before each signal, so a recycled pid is never
hit. Workers run with one BLAS thread. Every final outcome is one fsync'd line of
`ledger.jsonl` (a torn last line is ignored, a new record never glues to it); an interrupted
job is requeued, a finished one is never replayed. When the capacity test's orchestrator
reaches main this module is the one to swap (same `Job`/`Pool` shape); until then the cap was
4 workers.

## 5. The learning loop (G4): `az/real/loop.py`

```
bootstrap  adopt the measured pristine reference episodes; fit the surrogate's correction on
           their traces; behaviour-clone net0 (corrected-surrogate guide play + their REAL samples)
iteration  collect   8 episodes, x4, guide-biased search (PUCT, 64 sims) in the corrected
                     surrogate, executed for real; value target = real return-to-go
                     x 0.857 (pristine / x4 reference ratio, measured)
           refit     the surrogate's correction on every PRISTINE real transition (Adam)
           train     candidate = incumbent warm-started on all real shards (Adam, ROCm)
           evaluate  6 pairs, candidate vs incumbent, PRISTINE, side by side; greedy search
           promote   only on a significant real paired win
final      confirm   incumbent vs the scripted reference plan, pristine pairs
```

The collection runs fast because it only produces training data; every number that can
promote a net or be reported as an improvement is pristine. The surrogate is corrected by
real data in two ways: per action kind (`Residual`, seconds) and per state (the
`obs.correct` overwrite); its legality learned one fact from a real refusal (a fuel slot holds
50 coal; `CorrectedGame.legal_mask`).

**Statistics.** `stats.paired_decision(candidate, incumbent)`: gain = incumbent - candidate per
pair; p = exact paired sign-flip test of "mean gain > 0" (2^n sign patterns, n <= 16;
20000 seeded flips above); the (1 - 2 alpha) percentile-bootstrap interval of the mean gain
must lie above `min_gain_s` (2 s); promote only if p < alpha = 0.05. Effect size is Cohen's
d_z of the pair differences. A failed or cut-off episode counts as 7200 s, so it loses.

## 6. Results (G5), all real pristine unless marked

Everything here is game seconds from the character's first control to "both `automation` and
`electric-mining-drill` researched" on a real headless server, the seed-424242 map, measured by
the autosave-progress extrapolation of section 1 (a pristine tick-exact clock). Fast-mode
(x4) episodes only produced training data and are not in this table.

| plan, played for real | n | mean s | std s | min - max | notes |
|---|---|---|---|---|---|
| the compiler's own M1-M3 mission (R0) | 7 (+1) | 2761.5 | 6.1 | 2754.3 - 2773.4 | the 8th run: 2882.8 (a tail event) |
| scripted reference plan (`az/guide.py`) | 8 | 1683.4 | 3.7 | 1680.4 - 1689.9 | surrogate (uncorrected): 1395 |
| net0 + search in the corrected surrogate (net and candidate net, iteration 1) | 4 | 1689.0 | 0.2 | 1688.7 - 1689.3 | the same plan as the reference to +5 s |
| **plan found by search in the corrected surrogate (round 1)** | 6 | **1607.0** | 4.0 | 1602.9 - 1611.3 | surrogate (corrected) predicted 1658.9 |

**Real paired confirmation of the round-1 plan** (5 pairs played side by side, pristine,
candidate vs the reference plan): candidate 1604.1, 1611.3, 1602.9, 1603.3, 1609.4 s;
reference 1689.9, 1682.5, 1682.0, 1680.4, 1681.4 s; **mean gain 77.1 s (4.6 %)**, 90 %
percentile-bootstrap CI [73.1, 81.3] s, 5 of 5 pairs won, exact paired sign-flip p = 0.031
(the smallest possible with 5 pairs), Cohen's d_z = 13. Promoted by `stats.paired_decision`.
That is 41.8 % under the compiler's real 2761.5 s. The plan skips one copper smelter cycle
and brings the copper smelter forward (`fuel_pairs`, `mine`, `build_smelter(copper)` reordered);
the surrogate said -16 s, the real game gave -77 s: the surrogate ranks plans, it does not
predict the size of the win (its corrected prediction of the reference was 1675 against 1683
real, and 1659 against 1607 for the new plan).

What learned and what did not:

* **The surrogate's correction learned the real game.** RMS error of an action's duration against
  the real one: 21.9 s (uncorrected) -> 2.5 s on the first 96 real actions (in sample), 12.5 s
  -> 3.7 s over the 852 real actions of the whole run. The corrected game predicts the reference
  plan to within 8 s (1675 against 1683); the uncorrected one is 288 s off.
* **The net did not improve.** Iteration 1 collected 8 episodes at x4 with noisy search (four reached
  the goal in 1963-2319 x4-seconds; two wandered to the 3000 s cut-off; one hit the fuel-slot
  refusal that is now masked; one lost the link on a 40-ore insert four times),
  trained a candidate (400 Adam steps on 511 real samples, ROCm) and evaluated it against
  net0 pristine: the first two pairs (4 episodes) gave 1688.7/1689.3 and 1689.1/1688.9 s, the
  **same plan**; the remaining four pairs were not played (a decision documented under
  deviations). No net was promoted.
* **Search in the real-corrected surrogate found a real improvement the net-evaluation loop
  did not**, and one real paired confirmation was enough to establish it. Rounds 2-4 (the
  surrogate refitted on 852 real actions; round 2 against the reference, rounds 3-4 against the
  new best plan, round 4 with a 2x longer, deeper search) found no plan predicted at least
  3 s (round 4: 1.5 s) better.
* **Round 5 is the counter-example that keeps the claim honest.** A search led by the net
  retrained on all real shards (and the best plan as the guide prior) proposed a 53-action plan
  the corrected surrogate rated **59 s faster** (1576.6 against 1635.4). Played for real next to
  the best plan it looked 11 s faster (1603.1 against 1614.2, one pair); the paired
  confirmation (4 of 5 planned pairs, stopped when it was clear) gave candidate 1612.3, 1611.9,
  1604.0, 1602.9 against the best plan 1603.2, 1611.7, 1607.2, 1602.8: **mean gain -1.5 s,
  90 % CI [-6.0, +1.6], 1 of 4 pairs won, p = 0.75: not promoted.** The surrogate's predicted
  ranking is not trustworthy beyond a few seconds, and a single screening pair is not evidence
  (the pristine scatter of one plan is 4 s, and the control itself moved from 1614.2 to
  1603.2 between two runs of the same plan).

| round | search | plans proposed (>= min gain) | played | real result |
|---|---|---|---|---|
| 1 | PUCT x 512 episodes, net0, guide = reference | 1 (predicted -16 s) | 1 + control, then 5 pairs | **-77.1 s, p = 0.031, 5/5, promoted** |
| 2 | same, surrogate refitted on the real traces so far | 0 | - | - |
| 3 | guide = the promoted plan, refit on 852 actions | 0 | - | - |
| 4 | 1024 episodes x 96 sims | 0 | - | - |
| 5 | net retrained on all real shards | 1 (predicted -59 s) | 1 + control, then 4 pairs | -1.5 s, p = 0.75, not promoted |

(a second set of three plans proposed in round 5 by a pool that was started by mistake, all
predicted at 1170 s, never ran: their episodes died on a port clash within 2 s and their
ledger records were retracted. The `plans.jsonl.with-bogus-round5` file next to the run keeps
the original line.)

**The learning curve in real game seconds** (the best pristine plan known after each stage;
episodes counted from the loop's ledger plus R0):

| stage | real episodes so far | best real plan, s | what it is |
|---|---|---|---|
| compiler mission, 8 real runs | 8 | 2761.5 | the baseline the brief asks for |
| scripted reference plan (surrogate said 1395) | 8 + 8 | 1683.4 | 39.0 % under the compiler |
| iteration 1: net evaluation | + 12 (8 collected at x4, 4 evaluated) | 1688.7 | equals the reference; no net promoted |
| round 1: plan found by search in the corrected surrogate | + 12 (2 screened, 10 confirmed) | **1607.0** | **41.8 % under the compiler, 4.6 % under the reference** |
| rounds 2-5 | + 10 (all round 5) | 1607.0 | nothing better confirmed |

The loop's ledger has 36 final episodes (28 pristine, 8 at x4; 17.6 game hours in 14.3 hours of
worker wall time), plus the 8 R0 compiler runs and about a dozen reference/probe episodes played
before the loop started.

## 7. How to run each stage

```sh
export PATH=/run/current-system/sw/bin:$HOME/.nix-profile/bin:$PATH
# reactivex is not in the dev shell: uv pip install --target <dir> reactivex ; PYTHONPATH=<dir>
LAN=~/.hermes/cache/scratch/fbot-az-real/lan      # base/ (template save), map/, state-offsets.json

# the fast suite (no game)
nix develop -c python -m pytest -m "not game and not slow"
# the real-server test (needs the game): FBOT_AZ_LAN_ROOT=$LAN ... pytest -m game tests/test_az_real_game.py

# R0: the compiler's mission, N times (each run needs its own --port AND --oracle-port)
FBOT_LAN_ROOT=$LAN nix develop -c python -m live.lan run --through M3 --bind 127.0.0.1 \
  --port 36001 --oracle-port 36101 --workdir ROOT/run1 --fresh --checkpoints ROOT/ckpt
# (a watcher that copies each ROOT/runN/game/saves/_autosave*.zip into ROOT/runN/autosaves/ gives
#  the tick-exact finish:)
nix develop -c python -m az.real.probe ROOT --brackets --workdir W --oracle-port 36300
nix develop -c python -m az.real.measure r0 ROOT --out OUT

# R1: branching costs from a milestone save
nix develop -c python -m az.real.probe $LAN --save M3.zip --work W --out r1.csv --speeds 2,4,8,16

# one real episode (the pool's unit of work), pristine; the scripted reference plan
nix develop -c python -m az.real.episode --workdir W --root $LAN --port 36001 \
  --oracle-port 36101 --reference
#   non-pristine fast mode adds:  --speed 4 --rcon-port 36201
# real vs surrogate features on one real state:
nix develop -c python -m az.real.agreement --root $LAN --workdir W --port 36001 \
  --oracle-port 36101 --moves 14 --out agreement.json

# the learning loop (torch on the Vega through ROCm; workers are numpy-only subprocesses)
ROCM='python3.withPackages(p:[p.torchWithRocm p.numpy])'
nix-shell --impure -p "$ROCM" --run "PYTHONPATH=$PWD:<reactivex dir> python -m az.real.loop \
  --root ROOT --lan-root $LAN --workers 4 --speed 4 --time-scale 0.857 --iterations 1 \
  --seed-external EP/ref1 EP/ref2 --seed-shards EP/shards"          # net iterations
nix-shell --impure -p "$ROCM" --run "PYTHONPATH=$PWD:<reactivex dir> python -m az.real.loop \
  --root ROOT --lan-root $LAN --workers 4 --iterations 0 --plan-rounds 5 --plan-k 3 \
  --plan-pairs 5 --plan-episodes 128 --plan-sims 96"                 # plan rounds
touch ROOT/STOP      # finish nothing new: running episodes are closed, the ledger stays valid
nix develop -c python -m az.real.report ROOT    # every episode and every plan round as tables
```

Pristine versus fast mode: an episode is pristine when no console command reached the server
(`result.json` -> `pristine`, `audit.pristine`: `live.oracle.assert_pristine` over the logs).
`--speed N` opens RCON and sets `game.speed`, so its record says `pristine: false`, its ledger
meta says `speed: N`, and the loop never mixes it into a comparison, a promotion or the
surrogate's fit (`fit_fast` is off); fast episodes only generate training data, their value
targets scaled by the measured pristine/x4 ratio 0.857.

## 8. Deviations from the brief

1. **Rebase**: onto main (23 commits ahead of PR #42): one conflict
   (`pyproject.toml` coverage sources, both sides kept).
2. **The net-versus-net evaluation was cut at 2 of 6 pairs** (iteration 1): the first four
   pristine episodes showed candidate and incumbent playing the same plan to within 0.5 s, the
   other eight would have cost 60 more minutes of four workers for a result that could not
   differ. The remaining capacity went to what found the improvement: plan rounds
   (`Loop.plan_round`): search in the corrected surrogate, play the best new plans for real,
   confirm a screened winner in 5 paired pristine episodes. Net promotion needs 5-6 pairs
   (exact sign-flip floor) and was therefore never decided; no net was promoted.
3. **Pool**: the capacity test (PR #44) was not on main, so `az/real/pool.py` is the thin pool
   behind the same `Job`/`Pool` shape (its start/close thresholds are that test's); cap 4
   workers throughout (plus the oracle's transient headless runs); PR #44's orchestrator is
   the one to swap in once merged.
4. **Research is observed through autosaves** (the one source the pristine server has): finish
   times are an extrapolation of the research progress between two autosaves, validated by
   lying inside every autosave bracket and by 8 reference runs 3.7 s apart; the supervisor's own M3
   stamp (190 s late) is not used.
5. **Real branching (B) is not implemented**; M5 was not attempted (the macro-world models M3 only).
6. **Fast mode** was used for the collection of one iteration only and never for a decision; x8
   and above were measured unusable, and x4 loses the link in about one episode in three
   (replayed up to three times by `az.real.episode`).
7. **`live/lan.py` and `live/netserver.py` got one option each** (`--oracle-port`,
   `extra_args`); nothing else of main was changed apart from the executor's `world=`/`engine=`
   parameters.
8. **Process slips, disclosed**: for about two minutes a second loop process was alive next to
   the first (my restart did not wait for the old search to end), so up to six episodes were
   started against the cap of four; four of them died on the port clash within 2 s (retracted
   in the ledger), the two real ones (round 5 screening) were played on while it lasted. Main
   moved by five commits during the run (rebased onto it at the end: one `PROGRESS.md`
   conflict); the rebased branch is `az-real-rebased` because force-pushing `az-real` (PR #46's head) was
   not permitted in this session.
9. A stale `plans.jsonl` record (round 2 "no new plan") was written by the old loop process
   while it was being stopped; it is a genuine search result (kept).

## 9. Unverified

* **M5 and later**: no macro-world for belts, inserters, assemblers; nothing here touches them.
* **Whether the improvement holds on other maps/seeds**: one map (seed 424242), one start kit.
* **Real branching from a mid-episode save** (restart cost is measured, the executor
  bookkeeping at a fork is not built).
* **Net learning**: the policy/value net did not beat its behaviour-cloned start in the one
  iteration evaluated; the improvement found is the surrogate's correction plus search.
* **x8 and faster** (the heartbeat thread of the client starves during path planning).
* **GitHub CI for the new jobs** (`az-torch` now also runs `test_az_real_learn.py` and
  `test_az_real_loop.py`); they were run locally against the CPU torch wheel and the ROCm build.
* **A concurrency above 4** (the capacity test's safe N was not available).
* **p = 0.031 is the floor of five pairs**; a smaller true gain would need more pairs.
