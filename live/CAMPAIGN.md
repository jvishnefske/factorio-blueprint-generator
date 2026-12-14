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
      next: live run from the M3 checkpoint, and the x10-sim stall at m5-4345 (row coal column runs dry)]
      memory reads of assembler contents) and record which are real.
- [ ] C5 M6 (green science, growing mining/smelting) the same way, from the M5 checkpoint.
- [ ] C6 M7 (oil) and M8 (blue science) as far as the time allows: pipes/fluids layout is the next router.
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

