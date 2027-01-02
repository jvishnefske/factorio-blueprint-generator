# Reactive refactor: replace the bot's sleeps with observed conditions

Survey of campaign HEAD `41fbd27` (`grep -rn sleep live factorio_bot tools`: 287 lines in 45 files;
on `fbg/main` / `agy/reactive` before this refactor: 269 lines). Not all are waits: ~40 are
injected `sleep=` parameters or defs. Counts below are call sites in the hot path.

## What a sleep is standing in for (taxonomy)

A. **FRAME LATENCY**: "the game samples input once per frame" (`DWELL` 0.15, `AFTER_CLICK` 0.2,
   `STEP_SETTLE` 0.1, `DROP_HOLD`/`GAP`, `CRAFT_CLICK_GAP` 0.1, driver click/mouse_down dwell).
   `actions.py` ~25 sites, `driver.py` 2–3, `tickmover.py` 3. Replace with: wait for N render
   frames to elapse.
   *Primitive needed*: a render-frame counter (`live/frames.py`). `ticksensor.py` already finds
   frame counters as a by-product (cells that advance while the menu pauses the sim are frame
   counters; it throws them away). Keep the best one and expose `frames.wait(n)`.
B. **UI TRANSITION**: "screen opened / closed / text typed / filter drawn" (`CRAFT_*SETTLE`
   0.3 + 0.6 + 0.2, `PLACE_SETTLE` 0.3, `actions.py` 0.4–2.0 blocks, `driver.py` 0.6/1.2/1.5/2.5,
   `fastmode.py` `CONSOLE_OPEN_S` 0.4 + `TYPE_SETTLE_S` 0.2 + `COMMAND_SETTLE_S` 1.0, `gui.py`
   0.1–0.25 + 1.0). The GUI type is already readable from memory (`gui.py` `MemoryGui.gui_type`,
   proven by `selftest`). Replace with `wait_until(gui_type == X)` with a timeout, never a fixed
   pause. Search-box text: read the focused text field or filtered-recipe count if findable, else
   `frames(3)`.
C. **WORLD EFFECT**: "wait until the item/entity/ore/tech shows up" (`POLL` 0.2 read-back loops,
   `engine._wait_for` poll, craft waits, mining waits). Already reactive but polled on a timer;
   fine, but poll on the tick mirror (game time) not wall time, and wake on a change (tick delta)
   instead of 0.2 s granularity. Smallest gain, biggest correctness (no wall/game skew at x10).
D. **BOOT/LOAD**:
   - `driver.start`: 1.5 s Xvfb wait + 1.0 s window poll
   - `driver.wait_loaded`: 1.0 s log poll + 8.0 s margin after `Loading script.dat`
   - `rig.boot`: 8.0 s post-boot chunk-generation settle + 2.0 s mirror settle
   - `rig.restart_from_autosave`: 3.0 s teardown cooldown
   - `speedrun.cmd_live`: 8.0 s post-boot settle (legacy `live` subcommand)
   - `mapvision`: 2.0 s; `memscan`: `settle*`
   *(Correction vs original plan: `rig.boot` has one 8 s settle and one 2.0 s mirror settle, not
   `8 s + 8 s + 2 s`; the other 8 s sleeps are `driver.wait_loaded` and legacy `speedrun.cmd_live`.)*
   Replace with readiness predicates: X server accepts a UNIX socket connection
   (`/tmp/.X11-unix/X<n>`); window mapped; `Loading script.dat` then post-load log marker in
   `game.log`; character entity readable; tick advances at `>= 0.8x` nominal UPS (48 UPS) for
   0.5 s wall time ("chunk generation bursty" is a measurable UPS condition, not a guess).
E. **MEASUREMENT WINDOWS**: legitimately time-based (`tick_rate` sample 0.5 s, `fastmode`
   `MEASURE_S` 2.0 s, `SCAN_WINDOW_S` 1.0 s, `hwwatch` 0.0005 s spin, `balanced_wiggle` 0.35 s,
   walk shortfall waits). Keep, optionally express in game ticks (`GameClock`) so x10 is correct,
   and shorten with early exit once the estimate converges.
F. **TEST/TOOLS/RECORDERS**: `tools/netcap_session`, `tools/netbot_spike`, `record_demo`,
   `bench_*`, `vncview`, `video`/`stream` (frame pacing), `memscan_selftest`,
   `countscan_selftest`, `mission_first_plates` (legacy M1 script; 40 s furnace wait), `oracle`
   (0.5 s). Out of scope except future cleanup of `mission_first_plates` furnace wait and `oracle`
   prompt wait.

## Empirical findings & corrections vs original plan

1. **GUI `game.log` marker (`driver.wait_loaded`)**:
   The original plan expected `"to(InGame)"` in the GUI game's `game.log`. Auditing all **47 real
   GUI `game.log` files** (140 `game/*.log` files total) under
   `~/.hermes/cache/scratch/fbot/runs/run-*/game/`:
   - `to(InGame)`: **0 / 47** GUI `game.log` files (**0 / 140** `game/*.log` files). It is only
     emitted by Factorio's headless multiplayer server (`ServerMultiplayerManager`), where it
     appears in **48 / 48** `oracle/*.log` files.
   - `Loading script.dat`: **46 / 47** GUI `game.log` files (the 47th, `run-20261212-193710`,
     aborted during sprite loading).
   - `Checksum for script`: **46 / 46** of those loaded GUI `game.log` files (**46 / 47** total),
     emitted 1–7 ms after `Loading script.dat` (`Checksum for script __level__/control.lua: ...`).
     After that line the GUI client logs **nothing** until the first autosave (`Saving to
     _autosave*`) or shutdown (`Received SIGTERM`).
   - Accordingly, `driver.wait_loaded` polls for `LOADED_MARKERS = (b"to(InGame)", b"Checksum for script")`
     with `extra` (8.0 s) as timeout and `fallback_s` upper bound. On the live path,
     `ensure_ingame()` immediately follows and pixel-verifies HUD rendering and intro dismissal.
2. **`rig.boot` post-boot settle (`rig.boot.settle`): NOT converted (tried, failed live).**
   The old `time.sleep(8)` runs *before* `State.attach` and `acquire_tick`, when no tick sensor
   exists yet. A first version moved it after `acquire_tick()` as `wait_tick_steady`. In a live
   probe (3 boots of the old code against 3 of the new, same checkpoint) 1 of 3 new boots failed:
   the tick scan ran inside the chunk-generation burst and locked a wrong counter (tick 86,
   6 UPS), then `FastModeError: game speed 10 not reached`. The settle is a fixed 8 s sleep before
   the scan again. A reactive version needs a readiness signal that exists before the tick is found.
3. **`live/awaiting.py` API**:
   Implemented as a pure, I/O-free module with injectable `clock` and `sleep`:
   - `WaitTimeout(RuntimeError)` carrying `.what`, `.waited`, `.last_value`
   - `wait_until(pred, timeout, *, what, clock=..., sleep=..., poll=0.05, fallback_s=None, record=None, log=None)`
   - `wait_stable(read, *, still_for, timeout, what=..., clock=..., sleep=..., poll=0.05, fallback_s=None, record=None, log=None)`
   - `WaitLog` (thread-safe, JSON-serialisable `summary()` with per-site `count`, `total`, `max`,
     `mean`, `outcomes`) and process-wide `WAIT_LOG`
   - `timed_sleep(site, seconds, sleep=time.sleep, log=WAIT_LOG, clock=None)`
   `wait_frames(n)` and `wait_ticks(n)` remain for Phase 3 once `live/frames.py` exists.

## Design

1. `live/awaiting.py`: pure waiting primitives, `WaitTimeout`, `WaitLog`, and `timed_sleep`.
2. `live/frames.py` *(planned, Phase 3)*: render-frame sensor (promote what `ticksensor` discards)
   with wall-time fallback.
3. `Ui` facade over `MemoryGui` *(planned, Phase 4)*: `open_character()`, `close_all()`,
   `wait_gui(type)`, `type_text()+wait_frames`, removing raw sleeps from `live/actions.py`.
4. Boot sequence timing: `[boot] <phase>: <dt>s` log lines in `live/rig.py` (`xvfb`, `window`,
   `loaded`, `ingame`, `state attach`, `tick acquire`, `settle`, `mirror settle`, `apply_speed`,
   `gui self-test`, `total`) and `"waits": WAIT_LOG.summary()` in run reports (`live/speedrun.py`).
5. Fallback invariant: every converted wait keeps the old constant as `fallback_s` (upper bound).
   Never returns earlier than the observed condition, never later than the old constant.

## Order

1. **Primitives & instrumentation** *(done on `agy/reactive`)*: `live/awaiting.py`, `timed_sleep`
   seam across `rig.py`, `driver.py`, `fastmode.py`, `gui.py`, `speedrun.py`, report `waits` hook,
   and `[boot]` phase logs.
2. **Boot readiness (D)** *(done on `agy/reactive`, pending live run)*: Xvfb socket readiness,
   `wait_loaded` marker wait, `rig.boot` steady-tick wait.
3. **Frame sensor + A** *(out of scope for this branch)*: `DWELL`/`AFTER_CLICK`/`STEP_SETTLE`/
   `DROP` in `actions.py`, `driver.py`, `tickmover.py`.
4. **UI transitions (B)** *(out of scope for this branch)*: crafting search and GUI blocks in
   `actions.py`, `driver.py`, `fastmode.py`, `gui.py`.
5. **Polls (C) & measurement windows (E)** *(out of scope for this branch)*.
6. **Tools/legacy (F)** *(out of scope for this branch)*.

## Status table

| Category | File / Site | Status | Site name(s) / Reason |
|---|---|---|---|
| **D (Boot)** | `live/driver.py` `start()` Xvfb 1.5 s | **converted** | `driver.start.xvfb`: polls UNIX socket `/tmp/.X11-unix/X<n>` (rejecting pre-existing stale sockets), dead-process check immediate, 1.5 s `fallback_s`. |
| **D (Boot)** | `live/driver.py` `wait_loaded()` 8.0 s margin | **converted** | `driver.wait_loaded.margin`: polls `game.log` for `Checksum for script` (46/46 loaded GUI runs, logged 1-7 ms after the load line) or `to(InGame)` (oracle only), dead-process check immediate, 8.0 s `fallback_s`; a 4 s floor (`LOADED_MARGIN_FLOOR_S`) stays because the marker is no readiness signal. |
| **D (Boot)** | `live/rig.py` `boot()` 8.0 s settle | **instrumented-only** | `rig.boot.settle`: a reactive version after the tick scan locked a wrong counter in 1 of 3 live boots; it is a fixed 8 s sleep before the scan again, recorded. |
| **D (Boot)** | `live/rig.py` `boot()` 2.0 s mirror settle | **instrumented-only** | `rig.boot.mirror_settle`: gives short-lived heap tick mirrors time to die before `promote_mirror()`; mirror lifetime cannot be observed or verified without a live run. |
| **D (Boot)** | `live/rig.py` `restart_from_autosave()` 3.0 s | **instrumented-only** | `rig.restart.cooldown`: post-`close()` OS teardown grace; left fixed pending live verification. |
| **D (Boot)** | `live/speedrun.py` `cmd_live()` 8.0 s settle | **instrumented-only** | `speedrun.live.settle`: legacy `live` subcommand runs single-shot `TickSensor.find` with no retry and no `State.attach` beforehand; unsafe to reorder without a live run. |
| **D (Boot)** | `live/driver.py` `start()` 1.0 s window poll / `wait_loaded()` 1.0 s log poll | **instrumented-only** | `driver.start.window_poll`, `driver.wait_loaded.poll`: already reactive polling loops; instrumented to measure poll overhead. |
| **D (Boot)** | `live/mapvision.py` 2.0 s, `live/memscan.py` `settle*` | **untouched** | Out of scope for Phase 1–3; legacy/auxiliary scanners not on the default `LiveRig` boot path. |
| **A (Frame)** | `live/driver.py` `click()` / `mouse_down()` dwell, `hold()` | **instrumented-only** | `driver.click.dwell`, `driver.mouse_down.dwell`, `driver.hold`: awaits `live/frames.py` render-frame counter (Phase 3). |
| **A (Frame)** | `live/actions.py` `DWELL`, `AFTER_CLICK`, `STEP_SETTLE`, `DROP_*`, `CRAFT_CLICK_GAP` | **untouched** | Out of scope (uses `self.sleep` / `GameClock.sleep`; needs `live/frames.py` in Phase 3). |
| **A (Frame)** | `live/tickmover.py` 3 sites | **untouched** | Out of scope (Phase 3). |
| **B (UI)** | `live/driver.py` `wait_gui`, `close_guis`, `ensure_ingame` | **instrumented-only** | `driver.wait_gui.poll`, `driver.close_guis.settle`, `driver.ensure_ingame.poll`: awaits `Ui` facade / live verification (Phase 4). |
| **B (UI)** | `live/fastmode.py` `console_command()` (0.4 / 0.2 / settle) | **instrumented-only** | `fastmode.console.open`, `fastmode.console.type`, `fastmode.console.settle`, `fastmode.console.poll`: the console has no memory sensor; it is read from the screen (`GameSession.console_open`) before typing and after Return. |
| **B (UI)** | `live/gui.py` `MemoryGui` polls & `selftest` 1.0 s | **instrumented-only** | `gui.wait.poll`, `gui.stall.poll`, `gui.escape.settle`, `gui.selftest.close`: already reactive memory polls; instrumented only. |
| **B (UI)** | `live/actions.py` crafting/GUI settle blocks | **untouched** | Out of scope (Phase 4 `Ui` facade). |
| **C (World)** | `live/actions.py` `POLL`, `live/engine.py` `_wait_for`, `live/checkpoint.py` | **untouched** | Out of scope (Phase 5). |
| **E (Window)** | `live/fastmode.py` `measure_ups()`, `measure_pace()` | **reactive** | `fastmode.measure_ups` (benches): fixed window. `fastmode.pace`: 0.1 s looks at the tick, ended by the first verdict (`fast` in 0.1-0.2 s at 600 UPS, `normal` after 1 s), with 5 s (3 s inside a run) as the bound. |
| **E (Window)** | `live/sensors.py`, `live/ticksensor.py`, `live/hwwatch.py`, `live/walkmem.py` | **untouched** | Legitimate measurement windows / hardware watch spin; out of scope (Phase 5). |
| **F (Tools)** | `live/mission_first_plates.py`, `live/oracle.py`, `live/video.py`, `live/vncview.py`, `live/record_demo.py`, `live/bench_*`, `tools/*` | **untouched** | Out of scope. |

## Proof obligations

- **Unit & property tests (done)**: `tests/test_awaiting.py` (100% line and branch coverage of
  `live/awaiting.py`, seeded random property tests for `wait_until` and `wait_stable` bounds),
  `tests/test_wait_instrumentation.py` (site names, report `waits` shape, `[boot]` phase logs),
  `tests/test_boot_readiness.py` (early return, exact worst-case fallback, dead-process raise,
  stale-socket rejection for all three converted boot sites).
- **Sim**: `SimWorld` sleep seam (`sleep=world.advance`) is unchanged; fast suite stays green.
- **Live (pending owner run)**: cannot run Factorio in this workspace. Owner should run the same
  mission from the same checkpoint before/after and check:
  1. `[boot]` timings in `run.log` and `"waits"` in `report.json` (confirm `driver.start.xvfb`,
     `driver.wait_loaded.margin` exit early rather than falling back).
  2. Done once (boot probe, 3 boots of the final code): all reached a readable pose and a running tick.
  3. Confirm `ensure_ingame()` cleanly handles entering immediately after `Checksum for script`
     with no extra recoveries.

## Risks

- A frame counter may not exist or may stop under some conditions (minimised window on Xvfb): keep
  the wall fallback when Phase 3 lands.
- Over-eager early exit makes input race the game (`DWELL` exists because the pointer is sampled
  once per frame).
- Moving `rig.boot.settle` after `acquire_tick` failed live (see item 2 above); do not retry it
  without a readiness signal that exists before the tick is found.
- Exiting `wait_loaded` on `Checksum for script` relies on `ensure_ingame()` (which immediately
  follows on every production caller) to wait for the first rendered HUD frame; legacy
  `live/memscan_selftest.py` calls `session.key("Tab")` right after `wait_loaded()` without
  `ensure_ingame()`.
