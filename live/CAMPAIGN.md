# factorio-bot 24-hour campaign (state file; each run reads and updates it)

Started: see `campaign.log`. Owner's goal: get the live bot past M5 and as far toward the rocket as it goes,
by iterating on specific milestones from saved checkpoints. Sim is a tool, the live game is the truth.

## Standing rules (every iteration)
- Work in the worktree ~/src/factorio-bot-campaign (branch `campaign`, long-lived) or a branch off fbg/main per task
  (`campaign/<task>`). Never touch ~/src/factorio-bot (main tree). Start each iteration: `git fetch fbg`, rebase on fbg/main.
- Achievement-safe: vanilla game as our child on a private Xvfb, XTEST input, memory READ-ONLY, oracle only on save COPIES,
  never touch ~/.factorio/saves, `--fast N` allowed only for iteration (<= N=10, flagged non-pristine).
  A Factorio process the user started (GNOME session, any pid not started by us) is NOT ours: never kill it.
  Kill only PIDs you started; never `pkill -f`. Before a live run: no game of ours running, >10 GB free (`df -h /home`).
- One task per iteration; foreground chunks under 10 min or background + poll; never end the turn while a job runs.
- Tests for every new code path, fast suite green, ruff (--exclude .claude), coverage floor holds. Commit often.
- Delivery: when a task's tests are green, push the branch to remote `fbg`, open a PR (base main) with label
  `hermes-automerge`, then continue on the next task from the newest fbg/main. Never push main, never force-push.
- Reports: a milestone counts only if a live run's report.json lists it. Videos on by default; look at frames.
- Update THIS file at the end of every iteration: tick the task, one-paragraph result with evidence (run id, commit,
  numbers), the next blocker. Keep it short. If blocked, write why, and move to the next task.
- Disk: keep checkpoints under ~/.hermes/cache/scratch/fbot/checkpoints (cap 4 GB total; delete the oldest non-best).

## Backlog (in order; skip items already done on fbg/main)
- [x] C1 CHECKPOINTS: save a game checkpoint (the autosave zip + the mission/journal state needed to resume) when each
      milestone is reached live, into fbot/checkpoints/<M>-<run-id>/, and `speedrun.py live --from-checkpoint <dir>`
      (or equivalent) that starts a run at that milestone with the compiled mission's remaining steps. A test for the
      step-skipping logic, a live check that a resumed M3 checkpoint continues into M5 with state verified.
- [x] C2 FINITE ORE: carry per-tile ore amounts into the compiler and simworld; drills are placed/relocated on
      remaining ore and the bootstrap pairs hand over before depletion (the live m5-0381 stall: drill at (65,15) exhausted).
      Sim M5 on the real map with finite ore must pass; then prove it live from the M3 checkpoint.
- [~] C3 LOGISTICS v1 (M5): split. C3a DONE (iter 3), C3b DONE (iter 5, PR #23: smelters -> red lanes, drills
      -> smelters, coal on its own drilled lane, plate taps gone). Left: C3c live check, BLOCKED on C4's m5-0223
      (no live M5 gets past its first step); do it as part of C4's next live run (labs' green/blue taps stay).
      Original text: route belts from electric drills to the smelter columns and between blocks (smelters ->
      red science -> labs), power poles reaching every block; emit them as ordinary place steps with a sim that models
      belt/inserter flow and REFUSES what the game refuses. No more "connected pool" for M5's chain. Verify live: items
      actually move (plates counted at the far end by memory reads), red packs reach the labs.
- [~] C4 LIVE M5 at x10 from the M3 checkpoint: iterate (reproduce failure -> fix cause with a test -> rerun) until
      `m5-red-automated` is reached in a report.json. Verify assembler-cell steps (set_recipe, insert/take on assemblers,
      [iter 4: set_recipe new+change fixed (PR #22); iter 6: m5-0223 resume pose (PR #24), m5-0454 boiler,
      m5-0558 wait out of sight, m5-0224 dead tick mirror, m5-0617 bad inventory pointer (PR #25); live M5
      now 752/5121; iter 7: m5-0753 fixed offline (belt-fed boiler rows, PR #26), NOT run live;
      next: live run from the M3 checkpoint, and the x10-sim stall at m5-4345 (row coal column runs dry);
      iter 8: m5-4345 fixed offline (x10 sim M5 passes), m5-0556/m5-0397/m5-0609 fixed live (PR #27),
      first boiler row built live; next: carry the live x10 run on past m5-0616;
      iter 9: m5-0724 (chop into the tree in front) fixed + verified live, belts walkable (model m5-4311),
      PR #31, live 840/5893; next: m5-0848 (carried along its own belt) and model M8/M10 m8-10034 pipe;
      iter 10: m5-0848 (tree box one tile over) + m5-0847 + m5-0890/1034 (belt as goal) verified live,
      m8-10034 pipes + LP m5-1481 fixed offline, m5-1037 boot coal fixed offline, PR #32, live 1040/5941;
      next: m5-1037 live, sim fuel-slot cap (model m5-0873 furnace overfuel);
      iter 11: m5-1037 verified live, sim fuel-slot cap + compiler fill_to (model M5 5174/5174), drop key
      counted in memory (m5-1097/1128/1096), m5-1105 verified live, PR #33, live 1550/5941;
      next: m5-1551-recipe (picker clicks its first result: burner-inserter for inserter);
      iter 12: m5-1551 picker slot + m5-1653 picker spelling fixed and verified live, PR #35, live 2818/5941;
      next: m5-2819-wait, the bus chest is a sim-only connected pool nothing feeds live (C3c work);
      iter 13: m5-2819 fixed offline (hand plate columns, PR #37), real finite M5 sim 7794 steps 0 fail; live
      from the 222 checkpoint reached 455/8500 then m5-0456 stone-furnace stuck on cursor (autosave same second);
      next: m5-0456 cursor, then carry on to ~m5-2401 (first hand chest) from M3-run-20261214-181058]
      memory reads of assembler contents) and record which are real.
- [ ] C5 M6 (green science, growing mining/smelting) the same way, from the M5 checkpoint.
- [ ] C6 M7 (oil) and M8 (blue science) as far as the time allows: pipes/fluids layout is the next router.
- [ ] C8 TICK TRACE + STALL DETECTOR (owner asked for it; do it ALONGSIDE live runs, not instead of C2b/C4). Step 1,
      cheap, do first: a per-tick trace recorder for live runs, built on the merged live/tickstream.py + live/events.py
      (B1 core): one compact file per run (e.g. trace.jsonl.gz / npz in the run dir, NOT the video archive) with, per game tick
      or per N ticks: tick, pose, inventory deltas, entity-content/fuel diffs, held keys/clicks sent, current step id, gui
      state. Reads only (memory read-only), runs in the recorder thread so it can never slow the run, off by default
      cost: < 1 % of a tick; flag `--trace`/default on if cheap. Tests with a fake tick source. Step 2: a rule-based STALL
      detector over the event stream (no net yet): "no progress" = no inventory/entity-content change, no pose change
      during a wait/craft/mine for T game ticks, boiler/furnace fuel running out, ore under a drill reaching 0 (the
      m5-0381 class). It raises an engine event within seconds instead of the 960 s wait timeout; the engine reacts by
      refuelling/re-planning or failing the step early with the reason. Replay it over every saved journal/run in
      ~/.hermes/cache/scratch/fbot/runs to measure false positives/negatives against the known stalls (m5-0381, m5-0753).
      A small learned model (numpy MLP on CPU per tick; torch+ROCm GPU for training is available via
      `nix-shell --impure -p "python3.withPackages(p:[p.torchWithRocm])"`, Vega gfx900, probe in
      ~/.hermes/cache/scratch/rocm-probe) is a LATER step. OWNER DECISION (overrides "advisory"): the neural model is a
      FEATURE-FLAGGED controller (`--neural PATH`, default OFF; off = today's deterministic path, byte-identical, a test
      asserts it and that no torch/ROCm import happens) with FULL AUTHORITY over the action space, including BUILDING
      and DELETING structures (place, rotate, pick up/mine any entity, insert/take, set recipe, walk), not just advice.
      Authority is not restricted; engineering guardrails around it are required and are not authority limits:
        (a) every neural action is logged with tick, features, action, outcome, so any run is replayable;
        (b) TEARING DOWN ITS OWN FACTORY IS A LEGAL, INTENDED MOVE (owner: the point is the model and the metric so the
            optimiser (Adam) finds the most efficient input sequence to win; demolishing and rebuilding is part of the
            optimum). Nothing may penalise deletion per se, and no episode is "discarded because it deleted things".
            Checkpoints (C1) exist only so live trials can be resumed/compared, never to veto the policy;
        (f) THE METRIC IS THE WHOLE PROJECT; design it first, in live/neural/metric.py with tests:
            - terminal objective: game ticks to rocket launch (the one number that matters), measured on the
              calibrated sim; unreached = max horizon + penalty proportional to the goals-DAG distance remaining;
            - dense shaping by a POTENTIAL FUNCTION Phi(state) built from live/goals.py (progress along the
              prerequisite DAG: techs researched, goal predicates met, sustained production rates weighted by what they
              unlock), reward r_t = gamma*Phi(s') - Phi(s) - tick_cost, so shaping cannot change the optimum
              (potential-based, Ng et al.); no reward for entity counts, packs in chests or anything the policy can farm;
            - a resource-discounted term only through real time (ticks), since tick is the true cost of everything:
              walking, crafting, waiting, GUI overhead from the calibration constants;
            - held-out checks against reward hacking: replay the top policies' action sequences through the unmodified
              simulator variants (different seeds/ore layouts, calibrated GUI overhead +-20 %), and live from a checkpoint
              at --fast; record sim-vs-live metric gap per replay in live/CALIBRATION.md (the sim is the metric: any gap is
              a metric bug to fix, e.g. belts/trains not modelled);
        (g) the optimiser: Adam on the parameters of either (i) a policy over MACRO actions (the verified primitives and
            the compiler/LP build actions: "build module M at site S", "demolish entity set X", "walk", "wait", "research T"),
            trained by policy gradient / evolution strategies with a baseline on the sim, or (ii) a learned differentiable
            dynamics surrogate of the sim (trained on millions of sim rollouts on the ROCm GPU), then Adam directly on the
            action sequence through the surrogate, re-checked in the exact sim. Raw per-tick keypresses are NOT the action
            space (credit assignment over ~10^6 ticks is hopeless); the primitives already verify themselves.
        (c) the engine's read-back verification still runs on every action (the neural layer decides WHAT, the
            existing actions decide HOW and verify), and failed placements are fed back as training signal;
        (d) train in the calibrated sim first (live/simworld.py with finite ore and belt flow), imitation from the
            compiler's plans as the starting policy, then RL on sim time-to-milestone; only then a live trial from a
            checkpoint at --fast, flagged non-pristine;
        (e) the reports record `neural: PATH, actions N, builds N, deletes N`; the run never counts a milestone the
            neural policy reached unless the live report lists it.
- [ ] C0 UNBLOCK THE MERGE QUEUE (owner-visible blocker, do this BEFORE any new feature work in the next iteration; nothing has merged
      into main since #30). Facts (2026-12-14 18:00): the tip PRs #33 / #35 / #37 (branch campaign/c4-hand-columns, 50 commits) already
      CONTAIN every commit of the older stacked PRs #23, #26, #27, #31, #32 (their merge-base is main), which is why those show DIRTY; they
      are redundant. The tip fails ONE required thing: SonarCloud Code Analysis gate `new_security_rating` (3, needs 1), caused by
      `pythonsecurity:S8707` (path traversal via argv) in tools/craft_search.py:91 (main() reads Path(argv[1]) and Path(argv[2])). The
      slow `test` job is also pending for hours.
      DO: (1) Fix S8707 for real: argparse with typed paths, resolve(strict=True), require is_file() and the expected suffix
      (.json dump, .cfg/.lang locale), refuse anything else with a clear message, test it (a path with .. segments, a directory, a
      missing file, a wrong suffix); a NOSONAR is NOT acceptable here. (2) Clear the other new findings on the tip, the mechanical ones
      first: python:S9073 (43: split `assert a and b` into separate asserts), python:S5778, S8997, S7504, S8518, S9454; python:S3776
      (9 new, compiler.py 2239 and 1045, beltnet.py:116 complexity 102, beltroute.py:68 complexity 92: split into named helpers
      with the existing tests as the safety net). Query: https://sonarcloud.io/api/issues/search?componentKeys=jvishnefske_factorio-blueprint-generator&pullRequest=37&issueStatuses=OPEN,CONFIRMED&ps=200
      and re-query after the push (the PR analysis reruns); do not claim the gate green without reading
      /api/qualitygates/project_status?projectKey=jvishnefske_factorio-blueprint-generator&pullRequest=37.
      (3) Rebase/merge main into the tip so it is mergeable, make sure the fast CI jobs pass, and look at why the `test` job takes hours
      (the slow suite: the model-map M5 sim test reaches its 4 h limit at 14442 s even before this iteration's changes): mark the
      whole-mission sim tests slow-only in the PR job and run them in a separate non-required job, or split them, WITHOUT
      lowering what is checked in the fast gate. (4) Once the tip merges, close #23 #26 #27 #31 #32 with a comment (their
      commits are in main) and drop their branches' labels. Leave #34 (reactive waits) and #36 (alt-mode) alone: they are
      independent and green apart from the pending test job. #28 (orchestrator) is a separate PR that needs its own conflict fix
      (pyproject.toml) and a failing `test`/Sonar look: do it after the tip.
      Rule fallback (the compiler's mission) takes over if the policy stalls (C8 step 2 detector fires) and the neural
      episode is rolled back. The bot's default path stays numpy-only; torch is for offline training tools only.
- [ ] C12 CHEAP TRANSFERS: SPEND LESS TIME PER INSERT (owner: "the bot should know how to control right click to place half of a
      resource rather than repeated clicking", then "dont micro optimize number of insertions. more important to not spend time").
      THE METRIC IS WALL SECONDS PER INSERT STEP, NOT PRESS COUNT. Insert steps are 25% of step time (171 steps, 53 s mean in
      run-20261214-124344). Exact counts are NOT worth time: do_insert presses Z once per item and re-reads memory after every press
      (_drop/_carried), which is where the seconds go. Where a little more or less is harmless (coal, ore, plates, circuits for the
      next craft, fuel: anything the plan tops up or that has no cap that matters), a half-stack or whole-stack transfer in one or two
      presses beats an exact count in forty. Rules:
      (1) MEASURE FIRST, briefly (on a SAVE COPY, never ~/.factorio/saves): what does ctrl+RIGHT-click do with a stack held, in the world
      view and in an open entity GUI (expected: moves half the stack; round-up rule and where the rest goes unknown; the module
      header of live/actions.py says plain one-item-per-right-click did nothing in the world)? Does shift+right/right-click on a
      stack with an empty cursor pick half? One small probe table in live/HALF.md (S = 1,2,5,11,50,51,100; furnace, assembler,
      chest, boiler); stop as soon as the rule is clear. Also break down WHERE the 53 s of a typical insert step go (walk,
      aim, hold, each press, each read-back, each sleep) from the journal/WaitLog timings, so the work targets the real cost.
      (2) TOLERANCE, NOT EXACTNESS: each insert gets a tolerance from the compiler (default: any amount in [want, want + slack] is
      fine for fuel/ore/plates, slack = min(want, stack size/2); exact only where the plan says so: e.g. a recipe that needs
      exactly N and has no top-up, or a machine whose cap makes extra items block the next step). do_insert picks the cheapest
      sequence that lands inside the tolerance: whole stack (ctrl+left) if it fits, else half (ctrl+right) once or twice, else Z
      presses for a small remainder only if the tolerance demands it. NO exhaustive planner, no minimising press counts: a
      greedy rule of a few lines is enough.
      (3) NO READ-BACK AFTER EVERY PRESS where the tolerance allows: one read after the sequence, and a corrective sequence only
      if the result is outside the tolerance. Keep the per-press read-back for the exact cases.
      (4) FLAG `--cheap-inserts on|off` (default off until the live win); the sim models the measured rule and the tolerance so sim
      and live agree; the run report records seconds per insert step and presses per step.
      (5) LIVE: M3->M5 at x10 from a checkpoint, same mission as run-20261214-124344: verified steps equal, recoveries not up,
      mean insert-step seconds compared to 53 s (report the number even if it is bad). Default to on only after a live win, and say
      plainly if ctrl+right does nothing in this build (then the saving comes from the tolerance and fewer read-backs alone).
      Use the same idea for `take` only if the probe shows it helps; do not generalise further.
- [ ] C10 ROUTE-AWARE STEP ORDER (owner, after seeing the robot do very suboptimal things; PRIORITY: do this next, before
      C9, once the C4 live blocker in hand is resolved or parked). Evidence from run-20261214-124344 (1041 steps;
      analysis script ~/.hermes/cache/scratch/agy-eval/analyze_run.py RUN): 283 walks = ~11,700 tiles straight line;
      144 (51%) go back to a spot visited within the previous 12 walks; the same ~146-tile hop (ore field <-> base)
      repeats (m3-0101, m3-0204, m3-0206, m5-0222, m5-0224); 68 walks < 3 tiles; place->place 136, walk->place 120,
      place->walk 112 (one entity at a time, no ordering by location). Time shares: insert 25% (53 s mean), place 22%,
      walk 17%, craft 14% (73 s mean; hand crafting where assemblers are allowed), hand mining 11%.
      DO: (1) METRIC FIRST: a function in live/ (e.g. live/routemetric.py) that, from a mission (steps with positions),
      reports per-milestone walk distance, walk count, short walks (<3 tiles), revisits (within 4 tiles of one of the
      last 12 stops) and round trips; wire it into the sim run report and the live report so every run records it;
      baseline numbers for the current M1-M5 mission go in PROGRESS.md. (2) ORDERING PASS: after the compiler emits
      the step list and the dependency DAG (inventory items, entity ids, tech; reuse live/simdag.py for layers), reorder
      WITHIN dependency layers and across independent chains so steps that need the same area run together: cluster
      by position, nearest-neighbour then 2-opt (or an exact DP for small layers) over the walk cost with the real
      walk model (calibrated speed, detour factor); drop walks of < 1.5 tiles when the next action is within reach
      (use the reach distance the driver already uses) and merge walks to the same stop; batch craft/insert/take at one
      visit (several items per GUI open) where the steps allow; also batch ore/coal pickups so one trip to the field
      feeds several consumers. (3) PROOFS: the reordered mission must be a valid topological order of the same DAG (a
      property test on random DAGs and on the real M1-M5 mission), must give the SAME final state in the sim (items,
      entities, tech, to tolerance), and must lower total walk distance and sim game-time versus the old order on the
      real map; measure with the metric, report the before/after in the PR body. (4) LIVE: run M3->M5 at x10 (not
      pristine) from a checkpoint and compare the live report's walk distance and wall time to run-20261214-124344;
      stop and fix the first blocker the new order exposes, not later ones. Keep the old order behind a flag
      (`--order legacy|route`) until the live run is verified; default to `route` only after a live win.
      DO NOT claim a time gain from the sim alone: the live GUI cost (insert 53 s, place 30 s) is separate; list as
      a follow-up the GUI batching measurements (items moved per GUI open) if the live run shows it dominates.
- [ ] C11 REACTIVE WAITS (PHASES 1-3 [awaiting.py, the sleep timing seam + boot phase timings, boot readiness] ARE BEING IMPLEMENTED BY AGY on branch agy/reactive; DO NOT start them yourself. When that branch is merged, continue with the live verification and the remaining phases (frame sensor, UI waits, polls). Original note (owner: "look at every sleep in code and plan a reactive refactor"; do after C10's metric exists, or earlier if a live
      run is blocked by boot time). The full survey, taxonomy, design, order and proofs are in
      ~/.hermes/cache/scratch/reactive-plan.md: read it first and copy it into live/REACTIVE.md in the repo (do not paraphrase away the order).
      Start with step 1 there (instrument every sleep site and the boot phases, NO behaviour change), run once live, and let the measured
      ranking pick the sites to convert. Each conversion keeps the old constant as the timeout, logs a warning on timeout and falls back.
- [ ] C9 SIMULATOR UPDATES BY DEPENDENCY ORDER (owner: "add simulator updates to queue"; agy is writing the pure core
      live/simdag.py on branch agy/task-5, review and merge it first). Then integrate into live/simworld.py: build the
      production graph from the traced belt/inserter/drill/furnace/assembler/lab network (live/beltnet.py from C3) and
      update upstream-before-downstream in `_step` instead of list order; edges that read previous-step state are
      `delayed` (the coal->boiler->power->drill->coal loop is an SCC run with a one-step delay). Prove order
      independence with a test that shuffles the entity list (results identical), keep the calibrated M1-M3 tolerances
      (tests/test_calibration.py) green and re-fit if the gate moves, and measure the slow-suite wall time. Second
      step: next-event jumps (earliest_completion) to skip idle substeps where the graph allows it, with an exactness
      test against the fixed-step result on the same mission. Third step: a mission-step dependency DAG (read/write
      sets: inventory items, entity ids, position, tech) so walk/craft/research can overlap in the sim as in the game.
- [ ] C7 Calibration refresh: re-run `python -m live.calibrate` with the new live runs, extend the dataset beyond M3,
      re-check the sim tolerances, and use the calibrated clock for planner decisions.

## Log (newest last)
- 2026-12-13 iter 1, C1 DONE (PR https://github.com/jvishnefske/factorio-blueprint-generator/pull/16, branch
  campaign/c1-checkpoints, commits 9ad28bb 2f685ba 24c45eb 8795884). live/checkpoint.py: each supervised run writes
  fbot/checkpoints/<M>-<run-id>/ (first autosave after the milestone, mission, map, journal cut at save, compile
  config, fast/pristine); `speedrun.py --from-checkpoint DIR [--through Mx] --fast 10` recompiles with today's
  compiler, refuses if a reached milestone's steps changed, skips them. The M1-M3 prefix is deterministic (hash seeds,
  through M3 vs M5). Live, all x10, non-pristine: run-20261213-213438 fresh -> M1 checkpoint; run-20261213-214031 from
  M1 -> M3 211/211, 0 recoveries, wrote M2+M3 checkpoints; run-20261213-215547 from
  checkpoints/M3-run-20261213-214031 --through M5 -> 107 M5 steps verified (tick 730043), stopped at m5-0319-recipe.
  21 new tests, fast suite 1241 passed, cov 95.87%. USE: --from-checkpoint ~/.hermes/cache/scratch/fbot/checkpoints/M3-run-20261213-214031 --fast 10
  (needs FBOT_CHECKPOINTS=~/.hermes/cache/scratch/fbot/checkpoints so new ones land there).
  Bugs found (not fixed): (a) m2-0056-walk flaky: target blocked, nav aims 0.69 off and accepts 0.45 from the aim ->
  1.04 > 1.0 engine tolerance (run-20261213-213438). (b) m5-0319-recipe: assembler recipe GUI open with the red-pack
  search result shown, recipe stays None after every click (frame 9:17 of run-20261213-215547/run.mp4). (b) blocks
  C2's live check and is C4 material; the next iteration should do C2 (sim/compiler) and expect (b) live.
- 2026-12-13 iter 2, C2 DONE (PR https://github.com/jvishnefske/factorio-blueprint-generator/pull/17, stacked on #16;
  branch campaign/c2-finite-ore, commits fed842f 45257c0). Reproduced offline with a new fixture of real per-tile ore
  (tests/data/map-424242-r200-ore.json.gz): M5 on the real map with finite ore stalled at m5-0702-wait (empty pair).
  Causes: M2 pairs on the patch edge (711/842 ore under them vs ~1200 plates each needed before the bus) -> pair sites
  now need Config.pair_min_ore=3000 (richest as fallback); hand mining under the mission's own drills (12/126 M5 steps;
  live that picks the drill up) -> compiler/sim/live all refuse it; compiler never spent hand-mined ore -> it does now and
  picks a tile with the order's ore in reach. Offline finite: M5 2895 steps 11891 s, M6 16825 s, all verified; unbounded
  unchanged. 11 new tests (all fail on old code), fast suite 1254 passed, cov 95.90%. Live x10 non-pristine
  run-20261213-223312 from M1-run-20261213-213438: M2 tick 154137, M3 tick 462557, 0 recoveries, then stopped at
  m5-0333-recipe (bug (b), the recipe GUI). Oracle on a copy of its last autosave (tick 785110): pairs at (57,21)/(60,23)
  hold 3057/2678 ore. M2/M3 steps changed: old M2/M3 checkpoints of run-20261213-214031 no longer resume. USE NOW:
  --from-checkpoint ~/.hermes/cache/scratch/fbot/checkpoints/M3-run-20261213-223312 --through M5 --fast 10.
  Next blocker: m5-0333-recipe (assembler recipe GUI: recipe stays None after every click), C3/C4 material; live
  depletion past M5 unverified until then.
- 2026-12-14 iter 3, C3a DONE (C3 split: too large for one iteration). Branch campaign/c3-logistics-v1, commits
  3fcf52c 42fe517 3ca8ed2 (stacked on #16/#17). live/beltnet.py traces belts/undergrounds (paired by placement order)/
  splitters/inserters/drill outputs; simworld moves `belted` items only downstream along them (15/s per network, 8
  items/belt tile, inserters only with a wired pole). live/beltroute.py: A* belts with underground hops (35 tests).
  Compiler (Config.belt_logistics, default on): M5 red science + a 12-lab row belted, red packs on a routed belt into
  the lab row's chest, which the M5 wait/checkpoint now read. Poles are chained to the plant by _wire_chain. Plates
  into the red lanes and green/blue into the labs still come off the bus through 4 taps (layout gaps; live, they
  are chests nobody fills). Offline: real map + finite ore M5 0 failures, 12239 s (was 11891 s). Model-map M5, M8 and
  LP pass after two fixes the slow suite found (the chain spent the module's poles; tapped packs jammed the red belt,
  m8-7281). M10 m9-13126-take fails on the baseline 0015bec too (pre-existing, not C3). Fast suite 1347 passed,
  cov 95.52%. The M3-run-20261213-223312 checkpoint still resumes (222 steps kept). NO live run: a live M5 stops at
  m5-0333-recipe before any belted module is built. Unverified in the game: the inserter direction convention, the
  facing an underground exit reads back with, taps. Next blocker: m5-0333-recipe (C4's first bug) gates every live
  C3 check, so the next iteration should take C3b offline or C4's recipe GUI.
- 2026-12-14 iter 4, C4 started (C3b left for later: C4's recipe GUI gated every live check). PR
  https://github.com/jvishnefske/factorio-blueprint-generator/pull/22 (branch campaign/c4-recipe-picker off main,
  commits 053a54b 3927e38 42eddfc 9a1d7d9; on `campaign`: dba8d59 3099982 c424109 858924e). set_recipe had three
  pixel bugs, each measured on the game's screen: (1) m5-0333: a recipe-less assembler opens the picker directly;
  FIRST_RECIPE_SLOT (the crafting grid) is the picker's "Intermediate products" tab -> RECIPE_PICKER_SLOT (505,315).
  (2) m5-0444 (change recipe): RECIPE_BUTTON (560,250) was inventory slot 7 of the machine GUI -> gear (938,357),
  clicked only if memory says the machine has a recipe. (3) the dark burner-drill icon fails slot_filled ->
  driver.icon_present (luminance spread on a 5x5 grid; empty 0-36, icons 130+). 9 new tests, each fails on the old code;
  fast suite 1288 passed cov 95.94% (PR branch), ruff clean. Live x10 non-pristine from M3-run-20261213-223312:
  run-20261214-020339 and -022904 verified all 8 red-pack set_recipes first try (443/3678 M5 steps, 0 recoveries
  up to there), stopped at m5-0444 (fixes 2, 3). Fix 2 seen working on screenshots (gear -> picker); fix 3 NOT live-
  verified: run-20261214-025002 died at m5-0223-mine_resource (its first M5 step). Next blocker (m5-0223): the
  M3 checkpoint resumes with the character at a different x each run (37.86 / 36.08 / 39.49 at y 103.89; the save is
  the same, so the character is likely mid-walk in it and keeps walking until the bot takes over); at 39.49 the copper
  tile (25.5,105.5) is 14 tiles off and resource_tiles' `tiles or [center]` aims off-screen (xdotool mousemove -33).
  Fix: settle/re-walk to the mission pose on resume and walk into reach instead of falling back to an unreachable
  tile; then rerun to verify m5-0444. Dev-shell gap: reactivex (main's [rx] extra) is not in the flake; tests ran with
  PYTHONPATH=/tmp/rxlib (uv pip --target).
- 2026-12-14 iter 5, C3b DONE (offline). PR https://github.com/jvishnefske/factorio-blueprint-generator/pull/23
  (branch campaign/c3-logistics-v1 = C3a + C3b, stacked on #16/#17; on `campaign`: 1835715 36237dc faec2ac).
  Red science's plates no longer come through taps: each plate lane gets a belted stone-furnace column sized for red
  alone (smelting-*-red), its plates routed into the lane; electric drill columns (SiteBook.drill_column: drills
  facing east onto one collector, poles beside, chained to the plant) belt ore and coal into its lanes; the column
  sits at the geometric median of port/ore/coal (coal is 60-90 tiles from both ore patches; beside the ore it cost
  250 more belt pieces). Sim: belted burners' inserters load fuel off the belt (before: a belted furnace never
  burned). Found + fixed: hand mining named a tile inside a feeder drill's 5x5 area that the drill had emptied
  (m5-4055 out of reach) -> Compiler.drilled. Offline real map + finite ore: M5 0 failures, 5099 steps, 15807 s
  (12239 s with taps), 735 red packs, all 5 belted furnaces + 4 red assemblers working. 7 new tests (all fail on
  old code). Fast suite 1482 passed (2 test_perf fails: matplotlib missing from the dev shell, CI has it),
  cov 95.48%, ruff clean; slow: both real-map M5, model M5, model M8 (43.5 min), M5 goal window, calibration pass. M3-run-20261213-223312
  still resumes (222 kept; 4878 M5 steps on the live map, was ~3678: ~500 extra belt pieces = live time).
  Also merged fbg/main into #16/#17 (PROGRESS.md doc conflict, both sides kept, fast suite green) - all of
  #16 #17 #23 now MERGEABLE. NO live run. Next blocker: C4 m5-0223 resume pose (see iter 4), then C3c live check.
- 2026-12-14 iter 6, C4 (not done; 5 blockers fixed). PRs https://github.com/jvishnefske/factorio-blueprint-generator/pull/24
  (campaign/c4-resume-pose) and /pull/25 (campaign/c4-m5-power-sight), both off main; on `campaign`: f4de93e c5b08e9
  42b7c5e ad963ef b91838b 025acbc ffd796b. All live runs x10 from M3-run-20261213-223312, NON-PRISTINE.
  (1) m5-0223: the M3 save holds the character at x 24.80 (oracle on a copy), boots read 36-39.5: walkmem's harvest
  wiggle stopped mid-step on wall time (one step ~13 tiles at x10) -> balanced_wiggle evens D/A; Engine.run(resume)
  replays the last skipped walk first; mine_resource walks into reach. run-20261214-041136: boot 24.05, m5-0223 ok,
  m5-0444 (iter 4's gear/dark-icon fixes) verified first try. (2) m5-0454: oracle on its last autosave: boiler
  empty, every machine no_power. M3's 40 coal was never topped up (projection ignores idle drain over x10 game time;
  calibrated x10 sim reproduced it at m5-0540) -> insert fill_to (live+sim read the boiler, put in the difference,
  at most count), Compiler.boiler_topup before cell collects/research waits; WorldView.holds counts fuel once (live
  contents include fuel: a 34-coal boiler read 68). (3) m5-0224 (run-20261214-043846): the tick mirror froze while
  the game ran on; wait() held the walk key 30 s, character 34 tiles off in a forest -> after 30 ms without a tick
  wait() switches to a quorum of counting mirrors. (4) m5-0558 (run-20261214-044820, which verified the old
  m5-0454 wait at tick 1046875): a cell wait 137 tiles from its assembler (live view 24) -> wait_for walks within
  sight. (5) m5-0617 (run-20261214-051756): an inventory cell >= 2**63, OverflowError killed the run -> not a
  pointer = no inventory. Best run: run-20261214-051756 (+ --resume after the crash, same dir) 752/5121 M5 steps,
  top-ups 6/8/22 coal measured, m5-0559 verified; stopped at m5-0753-wait (was 453 at iter start). Offline: real map
  finite M5 0 failures (16073 s; calibrated x10: 133259 s, was m5-0540). 22 new tests (each fails on the old
  code, guards aside), fast suite 1502 passed, cov 95.51%, ruff clean; slow x10-sim test passes here, not on main
  (main's tap plan misses the red rate at m5-3098). M1-M3 steps unchanged: the M3 checkpoint still resumes.
  NEXT BLOCKER m5-0753 (oracle, tick 1685108): after power_module places the wired boilers (m5-0562) the compiler
  sets grid_fed and stops hand-fuelling, but nothing feeds those boilers live (the sim's "connected" pool fuels them
  by magic): all 3 boilers no_fuel, every machine no_power. Fix: grid_fed only once a real coal belt reaches the
  plant, keep topping up every boiler until then, and make the sim refuse unbelted boiler fuel (C3 "no connected
  pool"). Also seen: m5-0397-chop names a tree already gone every run (accepted from the world). Unverified: the
  OverflowError after a tick re-lock in run5, and the CAMPAIGN live checks of C3c.

- 2026-12-14 (hermes, between iterations) PRIORITY before any new item: PR #17 (campaign/c2-finite-ore) FAILS CI's slow job:
  tests/test_speedrun_sim.py::test_the_lp_build_order_launches_a_rocket_sooner_than_the_default fails with ['m9-13126-take']
  (the rocket-sim PR #13 passed it on unbounded-ore model maps; finite ore stops M9 on a plate shortfall, as rocket-sim
  predicted). Iteration 3 called m9-13126-take "pre-existing on baseline 0015bec": that baseline predates #13's fixes, so
  re-check on fbg/main. Fix the CAUSE (M9 plate supply under finite ore: more drills/patch hand-over in the planner), do NOT
  xfail/skip/loosen the test. Also #17/#23 now CONFLICT after #16 was squash-merged: rebase the stack (git rebase --onto
  fbg/main <old-c1-tip> <branch>) and re-push with --force-with-lease only to your own campaign/* branches.
  Do this as C2b before continuing with m5-0753 (boilers unfuelled live after the wired plant is placed).
- 2026-12-14 iter 7, C4 (not done; m5-0753 fixed offline, no live run). PR
  https://github.com/jvishnefske/factorio-blueprint-generator/pull/26 (branch campaign/c4-power-rows = `campaign`
  HEAD, stacked on #17/#23/#24/#25: needs C3's belted_feed/route_into). Commits 2871483 (code+tests), 39948a0
  (PROGRESS). The rebase onto fbg/main dropped C1/#22 commits (squash-merged as #16/#22); PROGRESS.md conflict
  resolved, both sides kept. Cause of m5-0753: power_module placed M5's extension boilers/engines `connected`,
  scattered, no pump/pipe/wire, coal from the sim's pool. It then set grid_fed, so the first boiler was never topped
  up again. Fix: with belt_logistics, Compiler.power_row builds real rows: own offshore pump, pipe column, boilers
  end to end (pipes between), 2 engines each, a coal belt + inserter per boiler, poles chained to the network, and an
  electric coal drill column belted into each row's head. 50 boot coal per boiler goes in AFTER the feed belt
  (before it, the coal burnt out at x10 during ~150 belt placements: calibrated x10 sim stalled at m5-0954). Later
  power extends a row backwards on its pipe column (growth land held, routes kept off it), then takes new shore (the
  model lake ran out at M8). Sim: belted boilers are fed only by inserters; hand-placed engines count only when a pole
  covers them. Router: belts keep off the approach tile of a module's other ports (model-map coal lane walled the ore
  port). 9 new tests (the behavioural ones fail on old code), fast suite 1511 passed (2 test_perf: matplotlib not in the
  dev shell), cov 95.57%, ruff clean; model M10 compiles. Offline real map finite M5 speed 1: 0 failures, 16852 s,
  row boilers working on belt coal. Calibrated x10 sim: stops at m5-4345 (game 115335 s), all boilers dry. Likely
  cause (not confirmed): the row's 2 coal drills (109.5,-22.5)/(109.5,-19.5) stand on ~54k coal (overlapping areas),
  and 0.9/s for 115k game s needs ~115k. M5 steps from m5-0575 on changed (M1-M3 unchanged: the M3 checkpoint
  still resumes). NEXT: (1) size or relocate the row's coal drills for ore over the run (C2-style, e.g. a coal
  column on the richest site or more drills as the patch depletes), re-run the calibrated x10 sim to the end;
  (2) live x10 from checkpoints/M3-run-20261213-223312 --through M5 to check the row's pump/pipe/boiler/
  inserter geometry in the game (the fluid connections follow M3's checked drawing but have never run live).
- 2026-12-14 iter 8, C4 (not done; 4 blockers fixed, 3 live-verified). PR
  https://github.com/jvishnefske/factorio-blueprint-generator/pull/27 (branch campaign/c4-feed-craft = `campaign`,
  stacked on #26/#25/#23/#17); code commits c94a17f ef6c276 af8a1a2 328ee97, PROGRESS dcc5795 1d0bf6e 6e04498 (+1).
  All live runs x10 from checkpoints/M3-run-20261213-223312, NON-PRISTINE. (1) m5-4345 (offline): the calibrated
  x10 sim reproduced it on old code (game 115335 s, the first row's 2 coal drills at 0 left of 37531/16909, on the
  patch edge; the next row's column on top of the first one's area) -> SiteBook.find_column: nearest column holding
  Config.feed_horizon_s (200000 s) of the consumer's rate and sharing no ore with other drills, else richest within
  32 tiles; belted_feed grows a short column (up to 2n+2). The x10 sim now finishes M5 with 0 failures (game 152207 s).
  (2) m5-0556-craft (run-20261214-064456, 555/5515): the search "inserter" lists burner inserter first, bot made
  burner inserters (journal +2 burner-inserter, frame 26:41) -> live/craftsearch.py + live/data/craft-search.json
  (tools/craft_search.py from the raw dump + locale); craft steps carry `slot` when it isn't the first result,
  do_craft clicks 30 px per slot, sim crafts what is at the clicked slot. Live-verified in run-20261214-072119
  (+2 inserter first try). (3) m5-0562 (run-20261214-072119, 561/5882): wood short because m5-0397-chop aimed at the
  tile centre outside the tree's box (tree at (-30.69,-43.0), oracle on a copy at tick 1325234: still standing), and
  its check passed -> SimMap.boxes/aim aim at the tree when the centre misses; sim refuses a click beside a box.
  Live-verified in run-20261214-075355 (wood +4 first try). That run built the FIRST BELT-FED BOILER ROW LIVE
  (m5-0575..0598: pump, pipes, 2 boilers, 4 engines, belt, inserters, all first try), then (4) m5-0609-walk: m5-0607
  stood the character in the 1-tile gap between the engine columns and m5-0608's pole sealed it (stopped by hand
  after 2 recoveries, m5 verified through m5-0608) -> place() passes its footprint as `seal` and a stand spot must
  still lead out once it stands. Live-verified in run-20261214-083517 (328ee97): m5-0604..0616 first try,
  0 recoveries in the whole run, M5 verified through m5-0616 (396 M5 steps, tick 1370775); stopped by hand at the time budget. 9 new tests (each fails on the
  old code), fast suite 1473 passed (2 test_perf: matplotlib not in the dev shell), cov 95.55%, ruff clean. The M3
  checkpoint still resumes (222 kept; checked offline after each fix). NEXT: rerun live from the M3 checkpoint
  past m5-0616 (row coal feed column m5-0682.., boot coal, does the row make power, then m5-0753-type waits);
  C3c live check rides along. Unverified: the row's boilers burning belt coal live; the 200000 s horizon under
  real load; the "search opens the first matching group" assumption for multi-group results (no M5 craft hits it).
  PR #27 shows CONFLICTING: it carries the unmerged #17/#23/#25/#26 stack, which conflicts with squash-merged main;
  merge the stack in order or rebase it (only --force-with-lease on campaign/* branches) before #27 can land.


- 2026-12-14 (hermes, between iterations) CI: PRs #26 (campaign/c4-power-rows) and #27 (campaign/c4-feed-craft) FAIL the slow
  job `Whole-mission simulator runs`: tests/test_goals.py:380 (M5 goal predicate on the real map) -> "speedrun-m5: 4305 verified, 1
  failed, aborted at m5-4306-walk" (#26) / "m5-4311-walk" (#27). The sim walks to a target it cannot reach late in M5 (after the
  boiler rows/belts go down: likely a walled-in or belt-blocked stand spot, same family as m5-0361 / m5-0609). Fix the CAUSE
  (stand spot reachability after the plan's own belts/rows are placed; the reachability check must see belts as obstacles
  and the compiler must keep a path out), do not skip/xfail/loosen the test. #17 and #23 are still in CI; merge order is
  #17 -> #23 -> #26 -> #27 (stack). Rebase with `git rebase --onto fbg/main <old-base> <branch>` and push with
  --force-with-lease to your own campaign/* branches only. Do this before new live work.
- 2026-12-14 iter 9, C4 (not done; 2 blockers fixed, 1 verified live). PR
  https://github.com/jvishnefske/factorio-blueprint-generator/pull/31 (branch campaign/c4-chop-walkover = `campaign`,
  stacked on #27). Commits cee9e8b 353aaf8 (chop), a430cf0 (walk-over), 58e0d4e (PROGRESS), plus a test-model commit.
  First rebased the stack onto fbg/main (#25 had merged) and pushed #17/#23/#26/#27 with --force-with-lease; all four
  are MERGEABLE now. Live x10, NOT pristine, from checkpoints/M3-run-20261213-223312:
  run-20261214-090852 (old code) passed iter 8's m5-0616 with no stop. The coal feed column was built. Then
  m5-0724-chop: 3 x 90 s, wood +0, and the supervisor accepted it. Frame 41:10: the aim (the tree-04 trunk at
  (116.94,-11.31)) lies in the selection box of the tree-04 in front at (116.375,-9.625), since tree boxes are
  [-0.9,-2.2]..[0.9,0.6]. The game selected that tree (red box, exactly its box). The check "no tree-01 there" passed
  because map.json names no tree. Fix: SimMap.selected/occluded; aim moves off covered points (0.15 margin); the mine
  carries the trunk as tx/ty; checks read the trunk by no name and ignore stumps; the sim refuses clicks that select
  another tree. 16/87 M5 mines move, none in M1-M3 (the checkpoint resumes, 222 kept).
  run-20261214-095729 (353aaf8): m5-0724 verified first try (wood +4, tree gone in memory), 840/5893 verified, last
  tick 1794937. The CI slow failure on #26/#27 (model m5-4306/4311-walk) was a spot walled in by belts only. The game's
  collision masks say the character walks over belts, undergrounds, splitters and pipe-to-ground: their mask has no
  `player` layer, and live/livenav already walks across them from the masks in memory. So the hermes note's guess
  "reachability must see belts as obstacles" is the opposite of the game. Fix: simworld.walk_over, compiler
  reachability (can_stand still keeps off belts). Model M5 in the sim now 0 failures (5174 steps); real-map M5 +40
  walks (not run live). 5 new tests (each fails on the old code), fast suite 1478 passed (2 test_perf: matplotlib),
  ruff clean. Slow (local, a430cf0): real-map M5 finite+unbounded and model M5 pass. Model M8/M10 FAIL at
  m8-10034-power "no pipe in the inventory": a power row grows without crafting its pipes (from #26, hidden behind
  m5-4311 until now). test_the_lp_build_order... still fails (CI showed m5-1472-wait).
  NEXT BLOCKERS: (1) the CI slow job: m8-10034 pipe stock when a power row extends, and the LP m5-1472-wait;
  (2) live m5-0848-belt-coal (run-20261214-095729, frame 46:09): placing the west end of the row's coal belt, the
  character ended up on its own west-running belt at (101.98,-19.62). The re-approach east ended 2.53 short 3x (the
  belt holds it), and it then blocked its own target tile. Stand spots and walks must keep off belts that are moving,
  and a stuck walk on a belt must step off sideways. Unverified: the walk-over plan live (+40 walks from m5-0601 on),
  m5-0597's one-off placement retry.
- 2026-12-14 iter 10, C4 (not done; 6 blockers fixed, 3 verified live). PR
  https://github.com/jvishnefske/factorio-blueprint-generator/pull/32 (branch campaign/c4-trunk-belt-goal =
  `campaign`, stacked on #31). Commits: c2e5d87 (m8-10034), bebbc66 (tree boxes), bb431ba (re-approach), c88b165
  (LP), 98b6ce9 (trunk tx/ty), 051eaed (livenav), b4f5bda (boot coal), 6ec7343 (PROGRESS).
  (1) m8-10034, CI slow job, reproduced by a fast test (34 of 64 pipes): the steam-engine cell order's
  second round spent the pipe order's pipes. Fix: supply() hides the rest of its list from each order
  while it is emptied.
  (2) m5-0848: frames 46:07-46:10 of run-20261214-095729 show "Dead grey trunk is in the way". The trunk at
  (100.69, -18.94) has a box reaching into tile (101, -20). Iter 9's "carried by the belt" was only attempt
  3: the re-approach spot was on the belt. Fixes: SimMap.covering (clear_block + sim place), and the
  re-approach skips belts.
  (3) LP slow test m5-1481-wait: the red pack wait was emitted before the copper column. Fix:
  milestone_ready also needs the pack's plates on the bus. The LP mission's M5 now passes in the sim.
  (4) m5-0847-clear, live: the trunk was 0.48 from the aim, tol 0.45. Fix: tx/ty when the trunk is beyond
  tol.
  (5) m5-0890/m5-1034-walk, live: livenav's nearest_free aimed onto the moving coal belt. Fix: belt cells
  are never the fallback goal.
  (6) m5-1037-insert, live: the boiler already held 5 coal from its inserter, and only 45 of 50 went in.
  Fix: boot coal uses fill_to.
  Live, all x10, NOT pristine:
  - run-20261214-113419, from M3-run-20261213-223312: 846 verified.
  - Mid-M5 checkpoints cut from autosaves with checkpoint.write_checkpoint (a new technique):
    M3-run-20261214-113419 (845 kept) and M3-run-20261214-122215 (1033 kept).
  - run-20261214-122215: m5-0847 and m5-0849 (the old 0848 belt) verified first try, 1030 verified, 3
    recoveries.
  - run-20261214-124344: m5-1034 verified first try, 1040/5941 verified, tick 2315337, then stopped at
    m5-1037 (old code).
  Fast suite 1486 passed, cov 95.56%, ruff clean.
  NEXT: (a) live from checkpoints/M3-run-20261214-122215 --through M5 --fast 10 to verify m5-1037 (b4f5bda).
  Note: b4f5bda changes the row's boot-insert steps, so resume keeps only up to the first changed one; check
  with prepare_resume. (b) The sim must cap a burner's fuel slot at one stack. With the cap, model M5 stops at
  m5-0873-insert (stone furnace overfuelled): give every fuel insert into a possibly fuelled burner a fill_to.
  UNVERIFIED: local slow suite (started on c2e5d87, unfinished at hand-off, 1 F seen early, likely the LP test
  fixed later in c88b165); full LP M10 on c88b165 unfinished; m5-1037 fix not run live.
- 2026-12-14 iter 11, C4 (not done; 4 causes fixed, all verified live except the last). PR
  https://github.com/jvishnefske/factorio-blueprint-generator/pull/33 (branch campaign/c4-fuel-slot-drop-count,
  stacked on #31/#32, rebased onto fbg/main). Commits: 81ebe4d (sim fuel slot one stack + compiler fuel_bound/fill_to,
  m5-0873), 29a04cc + 55849b5 + 41fbd27 (drop-key presses counted off inventory+cursor, 1 s settle, doubles logged),
  4f329b9 (PROGRESS). Live, all x10 NOT pristine, from checkpoints/M3-run-20261214-122215:
  run-20261214-142137: m5-1037 verified first try (iter 10's fill_to). Then m5-1105-wait could never pass: m5-1097
  had dropped 21/20 gears blind, so assembler 2 got 19 (3 of 4 drills). 11 of 21 Z inserts in that run went over
  their count. run-20261214-143935 (29a04cc): m5-1105 verified, then my cursor-only count missed the hand refill:
  86/50 copper ore (m5-1128), stopped at m5-1147. run-20261214-150100 (55849b5): 13/12 circuits (a late count
  read as a miss), m5-1105 failed again. run-20261214-151557 (41fbd27): m5-1105 verified first try,
  **1550/5941 verified, 1 recovery, tick 3267692**, stopped by hand at m5-1551-recipe. Sim: model-map M5 with the cap
  5174/5174 (was failed at m5-0873). 5 new tests, each fails on the code before it. Fast suite 1583 passed, cov
  95.41%, ruff clean. M1-M3 compile unchanged (M3-run-20261213-223312 resumes 222/0 dropped). Resuming
  M3-run-20261214-122215 now keeps 971 and replays 62 fuel top-ups.
  NEXT BLOCKER: m5-1551-recipe. set_recipe('inserter') and memory reads 'burner-inserter' (3 attempts x 4 recoveries).
  do_set_recipe always clicks RECIPE_PICKER_SLOT, the first result, and "inserter" lists the burner inserter
  first. Same bug as m5-0556 in crafting. Fix: set_recipe gets a slot from craftsearch.result_slot (the compiler
  emits it as craft does), the picker's column/row pitch measured from a frame with the picker open, and the sim
  models the picker as it does the crafting search. No checkpoint past 1033 exists yet. Cut one from
  run-20261214-151557's newest autosave with checkpoint.write_checkpoint, or replay from M3-run-20261214-122215
  (~45 min to 1551). Then C10 (owner priority).
  ALSO OPEN: (a) real double presses at "speed 1": 7 logged in run-20261214-151557, all while the slow suite loaded
  the host. A double on the last item still over-counts by one, so keep the host quiet during live runs. (b) The
  supervisor accepted m5-1101 (19/20 gears) on "state holds on re-observation" and ignored the item_delta shortfall.
  UNVERIFIED: local slow suite (timed out at 3500 s sharing the host with the game; CI runs it); real-map M5 sim
  not rerun; the m5-1551 picker frame was not captured (frames 49:02-49:04 show only the machine tooltip).
- 2026-12-14 iter 12, C4 (not done; 2 causes fixed, both verified live). PR
  https://github.com/jvishnefske/factorio-blueprint-generator/pull/35 (branch campaign/c4-picker-slot = `campaign`,
  stacked on #31-#33). Commits: 070b6eb (picker slot: the compiler names it per machine via
  craftsearch.picker_unlocked/result_slot, actions click RECIPE_PICKER_SLOT + 30 px per column (measured from
  run-20261214-151557 48:58: x 505/535/565), the sim sets what sits at the clicked slot), b26d806 (craftsearch.query
  types the English name: "long handed inserter" showed "Nothing found", run-20261214-164200 9:31; whole-text match
  model), d57cb80 + wording (PROGRESS). 6 new tests, each fails on the old code. Fast suite 1638 passed, cov 95.40%,
  ruff clean (2 test_perf failures = no matplotlib in the local devshell). Real-map finite M5 sim passes.
  Live, x10 NOT pristine: run-20261214-164200 from new checkpoint M3-run-20261214-151557 (cut from autosave, 1550):
  m5-1551 verified first try, 1652/5941, stopped at m5-1653. run-20261214-165427 from M3-run-20261214-164200 (1652):
  m5-1653 verified first try, **2818/5941 verified, 1 recovery**, stopped by hand at m5-2819-wait. New checkpoint
  M3-run-20261214-165427 (2818 kept).
  NEXT BLOCKER: m5-2819-wait (chest (-30.5,-41.5) iron-plate 0<24 for 1800 s). Compiler.bus_chest places a
  `connected=True` filtered wooden chest (m5-0400). SimWorld._bus_window fills connected containers from the shared
  pool ("Live, each filter is one filtered inserter off the bus"), but nothing is ever placed within 6 tiles of it, so
  live it holds only the 100 hand-inserted coal. ~60 M5 takes read it. Fix in the compiler: real filtered inserters
  fed from the plate belts (beltnet), or take from the smelter output instead. The sim must not fill a connected chest
  nothing feeds. Resume from checkpoints/M3-run-20261214-165427 (note: a compiler change to m5-0400's area changes
  earlier steps, so check prepare_resume; may need M3-run-20261214-122215).
  ALSO: m5-1659's attempt 1 was lost to an autosave freeze (the click opened no GUI; the retry passed).
  test_m5_automates_red_science (model M5) fails its 4 h bound at 14442 s, identical on the parent commit.
  UNVERIFIED: local slow M10 sim (stopped to keep the host quiet; CI runs it); picker picks other than
  inserter/long-handed/small-electric-pole live (model M10 has light-oil-cracking (1,0), sulfur (0,1)).
- 2026-12-14 iter 13, C4 (not done; m5-2819 fixed offline, live only partly). PR
  https://github.com/jvishnefske/factorio-blueprint-generator/pull/37 (branch campaign/c4-hand-columns = `campaign`,
  stacked on #35). Commits 8df01f9 (compiler: hand plate columns), b3705f3 (PROGRESS). Cause: every M5 plate take
  (46 iron/1704 plates, 12 copper/266) read the `connected` monitor chest that only the sim fills. Fix: M5 builds a
  belted smelting column per plate for the hands (hand_feeders, 1 plate/s, own belted ore+coal drills) ending in a
  chest (chest_sink); plate_source sends ensure_item/obtain there; belted smelters no longer mark smelter_built;
  _wire_chain keeps poles off belted port fronts (a coal pole walled the copper ore lane); a map with no room
  (model map at M10) recompiles without them as a layout gap. Real map finite M5 sim: 7794 steps, 21987 game s,
  0 failures (infinite: 7186, 0); no M5 take reads a connected chest (was 58). 3 new tests fail on the old code.
  Fast suite 1555 passed, cov 95%, ruff clean (local-only fails: test_perf no matplotlib, test_events/test_tickstream
  no reactivex). Real finite M10 does not compile, same on the parent (coal column), pre-existing.
  LIVE, x10 NOT pristine: the change moves M5 from m5-0406 (coal/power sized for the columns), so only
  M3-run-20261213-223312 (222 kept) resumes it. run-20261214-181058: 455/8500 verified, 0 recoveries up to
  m5-0455, then m5-0456-insert (5 stone-furnace into the cell assembler) failed "could not put stone-furnace back:
  it is still on the cursor" at 18:29:58, the second _autosave3 was written; every retry of m5-0457 failed the
  same, stopped by hand 18:31. New checkpoint M3-run-20261214-181058 (453 kept, cut from _autosave2 18:29:33).
  NEXT BLOCKER: m5-0456 cursor stuck (look at run.mp4 ~19:00 and the inventory: full pocket or autosave freeze?),
  then carry the run to ~m5-2401 (first hand chest) and m5-2493 (first hand take) to verify the columns live.
  UNVERIFIED: hand columns live (not reached); slow suite locally (CI runs it).
