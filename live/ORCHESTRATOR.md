# Bot orchestrator: a job queue with preempting save/resume

`live/orch/` runs many headless Factorio games (live/HEADLESSBACKEND.md) as jobs:
compiled missions, traced missions and policy rollouts. Jobs have priorities.
A higher-priority job that finds no free slot **preempts** a lower one: the victim
is saved at an exact tick, stopped (not killed) and put back in the queue, and later
continues from that save. The game it ends with is identical to an uninterrupted run.

```
python -m live.orch daemon                      # foreground; SIGTERM = drain
python -m live.orch submit job.json             # or: submit --kind mission --mission m.json ...
python -m live.orch status                      # job, prio, state, tick, ticks/s, slot, ckpts, preemptions
python -m live.orch tail JOB [-f]               # the worker's log
python -m live.orch results > results.csv       # finished jobs: milestones, ticks, wall, commit
python -m live.orch pause|resume|cancel JOB
python -m live.orch reprioritise JOB 8
python -m live.orch drain                       # checkpoint everything and stop the daemon
python -m live.orch events [JOB]
python -m live.orch checkpoints JOB
python -m live.orch config
python -m live.orch daemon --http 8650 [--lan]  # status page; 127.0.0.1 unless --lan
```

Root: `$FBOT_ORCH_ROOT`, default `<headless root>/orch`
(`~/.hermes/cache/scratch/fbot-headless-backend/orch`). Every game save under it
is console-tainted (achievements off) and stays inside it: the headless backend's
confinement refuses `~/.factorio`, the live runs and the speed-track library.

## Pieces

| module | role |
|---|---|
| `db.py` | the state: one SQLite file (WAL). Tables `jobs`, `runs`, `checkpoints`, `events`, `kv` |
| `spec.py` | job spec validation; `Config` (`<root>/config.json` over defaults, CLI flags over both) |
| `scheduler.py` | the policy, pure: queue order, aging, which jobs start, which are preempted |
| `daemon.py` | the only long-lived writer: applies CLI requests, watches workers, carries out plans, recovers after a crash |
| `runner.py` | how workers are started, adopted after a daemon restart, and signalled (by recorded PID, after checking the PID's command line still names the run directory) |
| `protocol.py` | daemon <-> worker: `run.json` in, `events.jsonl` + `exit.json` out, signals |
| `worker.py` | one attempt of one job: boot or resume a game, play, checkpoint at step boundaries |
| `ckpt.py` | the headless checkpoint format, verification, rotation |
| `rollouts.py` | built-in rollout entry points (`idle`: the throughput benchmark, `observe_every`) |
| `verify.py` | determinism evidence: diff two jobs' final worlds and journals |
| `cli.py`, `report.py`, `http.py` | the command line, shared status/results rows, the optional status page |

## Jobs

A job spec is JSON (`spec.py` documents every key):

```json
{"kind": "mission", "name": "m3-a", "priority": 5,
 "mission": "/path/m3.json", "through": "M2",
 "budget": {"ticks": 216000, "wall": 3600}, "max_preemptions": 20,
 "checkpoint_every_ticks": 36000, "seed": 424242}
```

- `mission`: a compiled mission (`"mission": path`, or `"compile": {"through": "M3",
  "oracle": "auto"}`, which dumps the seed's map once per root and runs
  `speedrun.py compile`), optionally sliced by `through` or `milestones`. The worker
  freezes it into `<job_dir>/mission.json` at the first attempt; every later attempt
  and every checkpoint refers to that file by hash.
- `trace`: a mission with a per-tick trace (`<job_dir>/trace.jsonl`: tick, x, y,
  walking direction, crafting queue size, mining). main's `live/tracer.py` is the GUI's
  memory-poll watchpoint and does not apply to a headless game, so this is a hook
  in the backend's tick handler. The rows live in the game's `storage` until they
  are drained at a step boundary, so a resumed trace has no gap and no repeat.
- `rollout`: `"entry": "module:function"`, called as `function(backend, budget)`.
  `budget.point()` between actions is where it may be checkpointed, preempted or
  stopped by its budget. `budget.state` is its own dict and survives a preemption,
  `budget.args` is the spec's `args`. This is the hook for the neural work.
- `start_from`: any job's checkpoint directory; a new job starts on that game (its
  own clock, journal and budget start there). This is how the throughput runs use a
  built-up M3 factory.

Each job gets a directory `<root>/jobs/<id>/` holding `mission.json`, `journal.jsonl`,
`final.json` (the final `WorldView`), `trace.jsonl`, `checkpoints/`, and
`runs/<attempt>/` with that attempt's `run.json`, `events.jsonl`, `exit.json`,
`worker.log` and `game/` (the server's write directory, `TAINTED.txt`).

## State machine

```
                 submit
                   |
                   v
   +---------->  QUEUED  <---------------------------- lost worker / daemon crash
   |               |                                    (re-queued, resumes from its
   |               | slot free (or freed by preemption)  newest checkpoint)
   |               v
   |   +------>  RUNNING  -------------------------------> DONE / FAILED
   |   |         |  |  |
   |   |  victim |  |  | pause                 cancel (any non-terminal state)
   |   |         v  |  v                           |
   |   |  PREEMPTING|  PAUSING -> PAUSED           v
   |   |         |  |              | resume    CANCELLING -> CANCELLED
   |   |         v  |              v
   |   +---- PREEMPTED <-----------+ (with a checkpoint; QUEUED without)
   |  slot free     ^
   |                | drain (SIGTERM / `drain`): checkpoint, no preemption counted
   +--- resume -----+
```

- PREEMPTING, PAUSING and CANCELLING still hold their slot: the worker is asked
  (SIGUSR1 / SIGINT) to stop at its next step boundary, checkpointing first unless
  cancelled. The daemon never kills a worker for being slow; after
  `preempt_warn_seconds` it logs a `warn` event.
- A terminal outcome (the worker finished while being asked to stop) wins over the
  request.

## Scheduling

- **Slots**: `slots` games at once, default *cores - 4* (16 on this 20-core host).
  Capped by CPU only, never by memory (owner's rule). Config value or `daemon --slots`.
- **Order**: effective priority, highest first, then submission time (FIFO within
  a priority; a preempted job keeps its submission time and goes ahead of newer jobs
  of its priority).
- **Aging** (starvation protection): a waiting job gains one priority level per
  `aging_seconds` (default 900) since it was last queued, capped at 9. Running jobs
  do not age.
- **Preemption**: for each waiting job that no free or freeing slot covers, the
  victim is a RUNNING job of lower base priority than the waiter's effective one that
  has run at least `min_run_seconds` (anti-thrash, default 20) and has been preempted
  fewer than its `max_preemptions` times. Lowest priority goes first, then the most
  recently started (least unsaved work). One victim per waiting job; a job being freed
  is never counted twice.

## Save / resume (the core)

A checkpoint is taken only **between two engine steps**. The headless server runs
paused and only advances by explicit `game.ticks_to_run`, so between two console
commands no tick passes. `game.server_save` there is the state at exactly the tick
the engine last saw.

`<job_dir>/checkpoints/<tick>-<reason>-r<run>/`:

| file | what |
|---|---|
| `save.zip` | the game, saved paused at the boundary; verified (every member's CRC) before use |
| `journal.jsonl` | the Engine journal up to the boundary: every step played so far with its verdict |
| `mission.json` | the frozen mission (its sha256 is in the manifest; a resume onto a different plan is refused) |
| `backend.json` | backend state that is not in the save: the clock origin (start tick), approach walks, trigger grants, the rollout's state |
| `manifest.json` | format, job, tick, reason, `next_step` (the resume point), steps played and verified, the last milestone, the job's start tick and wall time used so far, trace offset, compile settings, provenance, the sha256 of every file |

Written to a temporary directory and renamed, so a directory with a manifest is
complete. Reasons: `preempt` (asked to stop: preemption, pause, drain), `milestone`
(the boundary after a milestone completes), `periodic` (every `checkpoint_every_ticks`
game ticks, default 36000 = 10 game minutes), `final`.

**Resume** = a new server on a copy of `save.zip`, the tick handler installed again
(a handler registered from the console is not part of a save), the backend's counters
restored from `backend.json`, the journal restored to the checkpoint's, and
`Engine.run(mission, resume=True, start_at=next_step)`. `start_at` is new in the
engine: the steps before it were played (verified, failed or skipped) and are not
replayed, and no walk back is inserted, because the save's pose is exact.

**Rotation**: the newest `keep_checkpoints` (default 3) per job plus every milestone
checkpoint are kept; older ones are deleted, manifest first. The newest is never
deleted. A stop that lands on a milestone boundary is written as that milestone's
checkpoint, so it is kept too. Two checkpoints on one tick (two milestones ending
together) get a `-2` suffix.

**Relation to live/checkpoint.py** (the GUI runs' C1 milestone checkpoints): the same
idea and the same file names for save, journal and mission. The source differs. A GUI
checkpoint copies the game's own autosave after the fact and has to cut the journal
at the save's mtime. A headless one is taken *at* a step boundary with the game
paused, so it needs no cut and its tick is exact. The GUI's recompile-and-compare
resume is not used: a headless resume plays the frozen mission, checked by hash.

## Crash safety

- A job's state moves only through committed transactions. A checkpoint is on disk
  (renamed into place) before the worker reports it.
- Workers outlive a daemon restart. On start the daemon adopts every recorded worker
  whose PID is alive and whose command line names its run directory, and re-reads its
  events from the start (idempotent). If the old daemon died before it wrote the PID,
  the worker's own `worker.pid` (written first thing) or a `/proc` search for the run
  directory finds it, so it is adopted, not doubled. A worker that is gone is finished
  from its `exit.json`, or marked `lost` and re-queued.
- A worker holds an exclusive lock on its job directory for its whole life. If
  something still holds it, a second worker backs off at once (outcome `preempted`,
  so the job is retried) instead of writing the same journal and checkpoints.
- A job resumes from its newest checkpoint that verifies. Before every start the
  daemon registers checkpoints that are on disk but were never reported (a worker
  killed between the rename and its event). A checkpoint that fails verification is
  moved aside (`.corrupt-<name>`) and taken out of the rotation. A checkpoint that a
  waiting or running job names as `start_from` is never rotated away.
- A worker killed after its final checkpoint but before its `exit.json` resumes from
  the final checkpoint, which carries the result: it reports that result and plays
  nothing.
- The game server dies with its worker (`PR_SET_PDEATHSIG`), so a worker killed with
  -9 leaves no game behind. The daemon also SIGKILLs a lost worker's recorded server
  PID if it still runs and is provably ours.
- `SIGTERM` to the daemon = drain: every running job is checkpointed and stopped and
  left PREEMPTED (no preemption counted); the next daemon resumes them.
- Children are only ever signalled by a PID the orchestrator recorded, after checking
  its `/proc/<pid>/cmdline`. Never `pkill -f`.

## The live (GUI) bot

Not implemented, by design. The interface allows it: a `live` job kind is reserved
(`spec.py` rejects it until a runner exists), and the daemon only talks to the
`Runner`/`Handle` protocol (`runner.py`). A live runner would be a second Runner that
accepts one job at a time and needs a display (Xvfb). Its preemption would be the
existing C1 milestone checkpoint (`live/checkpoint.py`): stop at a milestone, keep the
autosave, resume with `speedrun.py --from-checkpoint`. A GUI run cannot be stopped at
an arbitrary step boundary with an exact tick, so its resume is the GUI's
recompile-and-compare path, not this one.

## Determinism evidence

Measured 2026-12-14 on the real game (Factorio 2.0.77 headless, seed 424242), with
the M1+M2 mission compiled against the real map (63 steps, ends at tick 39794).
"Identical" means `live/orch/verify.py` finds no difference in the final world (tick,
every entity with position, direction, status, recipe, inventories and fuel, the
character's inventory and position, research) or in any step's journal record
(status, verdict, attempts, observed inventory/entity delta, and the game tick at the
step's first and last look). Wall-clock fields are not compared.

| run | interruptions | result |
|---|---|---|
| `tests/test_orch_game.py::test_random_preemptions_and_pauses_leave_the_game_identical` | 6 cycles at random ticks (seeded): 3 real preemptions by a priority-9 job taking the only slot, 3 pause + resume; 7 attempts | identical to the straight run |
| `test_four_slots_and_a_high_priority_arrival_preempt_exactly_one` | 4 jobs in 4 slots, a priority-8 arrival preempts exactly one (the most recently started) | all four identical to the straight run |
| `test_kill_9_of_daemon_and_workers_loses_nothing_beyond_the_last_checkpoint` | daemon and both workers killed with -9 at least 1500 ticks past a periodic checkpoint; servers died with their workers; a new daemon re-queued both | both identical; resumed from the newest checkpoint |
| same test, drain part | SIGTERM to the daemon mid-run: checkpoint, PREEMPTED, exit 0; a new daemon finished it | identical |
| worker-level experiment (`/tmp`, not a test) | 6 preempt/resume cycles by SIGUSR1 at random target ticks | identical |
| `test_a_trace_is_the_same_row_for_row_after_a_pause` | trace job (M1) paused and resumed | trace file identical row for row |

**Where runs differed before the fixes (both found by these comparisons):**

1. *A 4-tick offset in every step and in the final tick* between two runs, from the
   very first step. A fresh server runs unpaused from its boot until the first console
   command pauses it, which took 13 ticks in one run and 17 in the other. Fix: a fresh
   game is run on to tick 600 before setup (`HeadlessBackend.new_game`). Not caused by
   preemption at all: two straight runs differed the same way.
2. *The first console command ran twice after a resume.* The old server code always
   sent the first command twice, to answer the achievements warning. A checkpoint save
   is already tainted, so the server ran the command both times. Now it is repeated only
   when the server asks.

**What makes it work:** the server only advances on `ticks_to_run`, so a save taken
between commands is at an exact tick. Factorio's simulation is deterministic and a
save/load round trip is exact (the RNG state is in the save; checked separately by
drawing from `game.create_random_generator()` after a save/load). Resuming plays from
the exact step boundary (`start_at`) and inserts no extra action. The backend's
per-tick handler keeps all its state in the save's `storage`.

**Trace caveat:** the trace has one row per `on_tick` event. When the tick handler
ends a tick run early (a walk arrived, the crafting queue drained), the game raises
`on_tick` again for that tick number when stepping resumes, so that tick has two
identical rows (7 of 5889 rows in M1). This is deterministic. De-duplicate by tick if
you need one row per tick.


## Throughput

Measured 2026-12-14 with `tools/orch_bench.py`, through the orchestrator itself (an
in-process daemon, real worker processes, one game per slot).

**The factory**: M1..M3 compiled against the real seed-424242 map, played as one
mission job: 211/211 steps verified, 122412 ticks, 102 s wall. Its final checkpoint
holds 6 stone furnaces, 3 burner drills, an offshore pump, a boiler, a steam engine,
a pipe, 2 poles and a lab, with automation, automation-science-pack,
electric-mining-drill, electronics and steam-power researched. That is the whole M3
milestone (M3 is "first power and research"), so it is small.

**The run**: N `live.orch.rollouts:idle` jobs started from that checkpoint in N slots,
36000 ticks (10 game minutes) each, in chunks of 600 ticks. Per game = ticks /
seconds spent stepping (boot excluded). Aggregate = total ticks / the longest game's
stepping time.

| map | games | per game, ticks/s (median, min-max) | aggregate ticks/s | x real time, aggregate |
|---|---|---|---|---|
| M3 factory | 1 | 1467 | 1467 | 24 |
| M3 factory | 8 | 809 (800-814) | 6404 | 107 |
| M3 factory | 16 | 547 (543-549) | 8684 | 145 |
| empty map | 1 | 1436 | 1436 | 24 |
| empty map | 8 | 764 (757-769) | 6059 | 101 |
| empty map | 16 | 563 (558-566) | 8925 | 149 |

**Caveat: the host was shared.** The campaign's live GUI game was running at the same
time: about 7 cores of software rendering, its ffmpeg capture, and an unrelated Java
process. Load average was about 30 on 20 cores before the bench and 69 at its end.
The 8- and 16-game rows are therefore lower bounds. The earlier, quieter measurement
of the headless backend (live/HEADLESSBACKEND.md) got about 1700 ticks/s per game
and 12.8k aggregate for 16 empty maps. The M3 factory steps at the same speed as the
empty map: with 16 entities the map itself (chunks, pollution, enemies) dominates the
cost. A larger factory has not been measured. Memory: about 0.4 GB per game,
uncapped by design.

A mission job is slower than pure stepping. M1..M3 ran at about 1200 ticks/s overall
(122412 ticks in 102 s, boot included), against about 1450 for pure stepping. The
difference is the console round trips of every observe and action.

## Tests

Fast (no game, run in CI; 206 orchestrator tests, every `live.orch` module at
97-100% line coverage):

| file | what |
|---|---|
| `test_orch_scheduler.py` | the pure policy: FIFO within a priority, order, aging, max_preemptions, min run time, victim choice, no double preemption |
| `test_orch_db.py` | schema, WAL, CHECK constraints, schema-version guard, requests on terminal jobs, two connections |
| `test_orch_daemon.py` | the daemon on a virtual clock over `tests/orch_fakes.py` (an in-process FakeRunner that writes real checkpoint files): preemption and exact resume tick, pause/resume/cancel/reprioritise, drain, rotation, recovery after a simulated kill -9 (disk-only checkpoints, adopted workers, vanished workers), corrupt checkpoints, `start_from` protection |
| `test_orch_runner.py` | ProcessRunner with a real child process: start, poll, signals, adopt, crash = lost, PID ownership, adopting a worker whose PID was never recorded |
| `test_orch_worker.py` | the worker on a fake game that saves real zips: straight run, preempt/resume identical to straight, crash after a checkpoint, cancel, tick and wall budgets across preemptions, trace rows across preemptions, rollouts and their state, `start_from`, the job lock, final-checkpoint resume |
| `test_orch_contract.py`, `test_orch_verify.py` | spec/config validation, checkpoint format, protocol, the determinism diff |
| `test_orch_cli.py`, `test_orch_http.py` | every subcommand and error path; the status page and its endpoints, HTML escaping, loopback binding |

Real game (`-m game`, also `slow`; about 6 minutes): `tests/test_orch_game.py`, the five
runs listed under determinism evidence plus a check that every surviving checkpoint
verifies. `tests/test_headless_game.py` (10) covers the backend itself.

```
pytest -m "not game and not slow" -n 8 --cov        # fast suite, coverage floor 95
pytest -m game tests/test_orch_game.py              # needs the nix store Factorio
```

