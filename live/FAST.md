# Fast mode: the live run at game.speed = N

`python live/speedrun.py --through M3 --fast N` plays the same supervised run as the default
command, with the game sped up through its console. It is **off by default**, and the default
run types no console command (`tests/test_fastmode.py`:
`test_the_default_run_sends_no_console_command_at_all`,
`test_the_default_rig_runs_at_speed_one_and_apply_speed_sends_nothing`,
`test_slowed_in_the_default_run_sends_nothing`, `test_the_default_rig_precise_context_sends_nothing`).

What fast mode does and does not change:

- It types `/c game.speed=N` into the console with XTEST, twice: the first `/c` of a game only
  prints "Using Lua console commands will disable achievements. Please repeat the command to
  proceed." **That disables achievements for this game.** The save is a fresh one in the run
  directory, and `~/.factorio` is not touched. The report says `fast: N`, `pristine: false` and
  `fast_mode` (commands sent, UPS before and after, slow-downs).
- The speed is verified on game ticks per wall second, never assumed (`fastmode.measure_pace`),
  and against what a speed-1 game can do, not against 60·N: more ticks than speed 1 can make is
  "fast", two half seconds in a row at 60 is "normal", and anything else is the host
  ("unclear"), which is never read as "the command did not run". See [Pace](#pace-telling-a-starved-fast-game-from-speed-1).
- The console is *seen* open before the command is typed and *seen* closed after the Return
  (`GameSession.console_open`: the white icon at the end of the input line, read from Xvfb's
  screen file; memory shows the world view either way). The console key toggles, so a line a lost
  Return left open is closed with Escape first: without that the key closed it and the command
  went to the world as key presses (live A/B on run-20270101-103430's autosave: the old code
  needed two commands and the character walked 0.74 tiles; the new one sends one and it stays
  put). A lost Return is pressed again; a line that never opens or never takes Return gets no
  text or an Escape and the command counts as not sent; a line that cannot be closed raises
  `ConsoleError`.
- Return waits until the tick is seen running after the text was typed (`fastmode.game_runs`).
  While an autosave blocks the game the line still takes text and Return, but the key presses are
  kept for the next update, and if the line is closed by then that update reads them as controls:
  "game.speed" opened the map (M) and the ghost-cursor picker (E), the walk keys panned the map and
  run-20270101-190121 stood still from m5-0779 on (run.mp4 at 1:48:35). Forced live (text and
  Return inside an autosave, 8 tries each): main opened the map 8 of 8 times, this code 0 of 8.
- The map ("Remote view") is not the world view: memory shows no GUI and the tick runs on, so
  `MemoryGui.state()` asks the screen (`GameSession.remote_view`, the full-screen frame) and says
  `remote`; `close_all` Escapes out of it (two Escapes with the picker up, measured).
- Input stays XTEST only. Memory reads stay read-only. Xvfb stays private.
- The log audit (`assert_pristine`) **cannot see console commands typed into a GUI game.**
  run-20261212-202530 typed 80 of them and the audit was clean, because a GUI game logs no `/c`.
  That blind spot was already there; it also limits what the audit proves for the default run.
  A fast run is reported as not pristine whatever the audit says (`speedrun.audit_verdict`).

## Everything is timed on game ticks now (both modes)

`live/gameclock.py` has two clocks on the tick counter. The rig owns one for its whole life, so
the clock survives a restart.

| clock | unit | used for |
|---|---|---|
| `GameClock.game()` | game seconds (ticks / 60) | engine waits, their polls and timeouts (the 960 s wait), crafting/mining stall and deadline, research confirmation, launch |
| `GameClock.realtime()` | speed-adjusted seconds (game seconds / N, accumulated) | input pauses, GUI settles, hand pick-up polls, the GUI reader |

- At speed 1 and 60 UPS both clocks run at wall speed.
- Below target UPS both clocks stretch with the game.
- When the tick freezes (menu, tech screen, autosave), wall time counts after 0.5 s, so no wait
  can hang.
- A reloaded save (tick going backwards), a torn read or a dead mirror also count as wall time.

What scales with N:

- the sensor rate bands and the tick scan band;
- the mover's settle (2 frames), burst-lag (3 frames) and replan-shortfall thresholds. Keys are
  sampled once per rendered frame, and at speed N one frame is up to N ticks.
- the autosave-research rate limit (20 s / N). Autosaves come every 2 *game* minutes, which is
  every ~15 s of wall time at N=8, and an oracle dump takes 2.6 s.

What stays on wall time, on purpose:

- UPS measurements;
- the boot (it runs at speed 1);
- the mover's 30 s pulse budget and its post-tap coast (one frame of release latency);
- `driver.py`'s click dwell, a pointer warp that is rendered per frame.

The video's status line burns in wall time, the tick with the game time it stands for, and `xN`.
`run.srt` stays on the wall clock. At video second 600 of run-20261212-202530 the line reads
`wall 0:10:00  tick 265680 (game 1:13:48)  x10  M3 ...`.

**The default run on the tick clocks.** run-20261212-204425 was the default command
`--through M3`, at commit 4897c47, on a fresh map, sharing the host with the fast runs. It reached
M1 at tick 9505, M2 at 46356 and M3 at 165851, with 0 recoveries, 2768 s wall and
`pristine: true`. The speed-1 baseline before this change, run-20261212-102914, had 9474 / 46129 /
165931 and 2755 s. The game-tick timing changed nothing measurable at speed 1.

## UPS headroom and tick accuracy (benchmark)

`live/bench_fast.py`, 2026-12-12 19:21-19:32. The real game ran on a fresh seed-424242 map on a
private Xvfb (1280x720, llvmpipe), on a 20-core host with no other game running. Each row comes
from one pass at that speed:

- **hold err**: a direction held for 10, 30 and 60 ticks through the tick mover, in both
  directions. The error is ticks walked (from the memory displacement) minus ticks commanded.
- **goto**: 8 open-ground targets 8-13 tiles away, through the live navigator at tol 0.5.
  **nav misses** counts navigator attempts that ended outside the tolerance.
- **sensor spread**: the spread of `ticks walked - ticks elapsed` over (tick, pose) read pairs
  taken during one hold. 1 means the two memory reads always agree to within a tick.
- **GUI open**: E pressed, then the memory GUI reader shows the character screen, and again for
  closing. 10 transitions per row.
- **wait overshoot**: `GameClock.sleep_game` of 0.5, 2 and 5 game seconds against the tick
  counter.

| N | rec | UPS (target) | max tick jump /1 ms | hold err ticks p50/max | goto err tiles p50/max | goto wall s p50 | nav misses | sensor spread ticks | GUI open ms p50 (ticks) | GUI misses | wait overshoot ticks max |
|---|---|---|---|---|---|---|---|---|---|---|---|
| 1 | off | 60 (60) | 1 | 0/0 | 0.05/0.06 | 2.0 | 0 | 1.0 | 76 (5) | 0 | 0 |
| 2 | off | 120 (120) | 2 | 0/1 | 0.17/0.24 | 1.1 | 0 | 1.0 | 79 (9) | 0 | 1 |
| 4 | off | 239 (240) | 3 | 1/2 | 0.29/0.39 | 0.6 | 0 | 1.0 | 75 (18) | 0 | 2 |
| 6 | off | 339 (360) | 4 | 1/4 | 0.42/0.50 | 0.5 | 0 | 1.0 | 79 (29) | 0 | 2 |
| 8 | off | 478 (480) | 5 | 3/7 | 0.36/0.49 | 0.5 | 0 | 1.0 | 22 (11) | 0 | 1 |
| 10 | off | 562 (600) | 5 | 2/7 | 0.30/0.46 | 0.6 | 0 | 1.0 | 18 (12) | 0 | 2 |
| 1 | on | 60 (60) | 1 | 0/1 | 0.06/0.07 | 2.0 | 0 | 1.0 | 77 (5) | 0 | 1 |
| 2 | on | 120 (120) | 2 | 0/1 | 0.11/0.25 | 1.1 | 0 | 1.0 | 76 (8) | 0 | 0 |
| 4 | on | 240 (240) | 3 | 1/3 | 0.31/0.49 | 0.6 | 0 | 1.0 | 77 (15) | 0 | 1 |
| 6 | on | 338 (360) | 3 | 2/4 | 0.17/0.41 | 0.5 | 0 | 1.0 | 76 (27) | 0 | 2 |
| 8 | on | 481 (480) | 6 | 3/4 | 0.44/0.50 | 0.5 | 0 | 1.0 | 76 (36) | 0 | 4 |
| 10 | on | 594 (600) | 6 | 3/5 | 0.39/0.48 | 0.5 | 0 | 1.0 | 77 (34) | 0 | 1 |

Raw numbers: `~/.hermes/cache/scratch/fbot/fast/bench1/bench-fast.json`; the "rec on" video is
in `bench1/videos/bench/`.

Reading the table:

- **UPS** reaches the target up to N=8. At N=10 it reached 562-594 of 600 on this map. An
  earlier probe at N=16 got 827 of 960, so the host caps out between 10 and 16. Recording costs
  nothing measurable.
- **Ticks arrive smoothly.** Read every millisecond, the counter never jumps more than ~N/2 at
  once: the game spreads updates out rather than bursting.
- **The mover loses tick-exactness gracefully.** An input edge lands up to ~N/2 ticks off
  (0 at N=1, max 7 at N=8-10, which is 0.15 tiles a tick). The tap correction still brings every
  goto inside 0.5 tiles, with no navigator miss and no replan. Before the speed-aware thresholds
  there were 1-6 false "shortfall" replans per walk at N>=4.
- **Memory reads stay consistent** (spread 1 tick at every N). GUI reads never missed.
  Game-time sleeps overshoot by at most 4 ticks.
- The GUI latency in wall ms is flat (~76 ms, the xdotool key plus a frame) while its tick count
  grows with N, as expected. The two 18-22 ms rows (N=8 and N=10, recording off) are real
  readings that I can't explain; they did not repeat with recording on.

## The drop key: why exact-count inserts run at speed 1

The drop key (Z) hands one item to the entity under the cursor and auto-repeats while held.
Items handed over per press, measured on the live game into a wooden chest, 4 presses per cell
(the hold is in ticks, through the persistent XTEST connection):

| N | hold 1 tick | 2 | 4 | 6 | 9 | xdotool 0.09 s |
|---|---|---|---|---|---|---|
| 1 | 1,1,1,1 | 1,0,1,1 | 1,1,1,1 | 1,1,1,1 | 1,1,1,1 | 1,1 |
| 4 | 1,1,1,1 | 0,2,1,1 | 0,1,0,1 | 1,0,1,1 | 2,2,2,2 | 3,3 |
| 8 | 0,2,0,0 | 0,2,0,0 | 0,0,0,0 | 2,0,2,1 | 2,1,1,0 | 6,6 |
| 10 | 0,0,0,0 | 2,0,0,0 | 0,0,0,2 | 0,0,2,2 | 0,2,0,2 | 7,8 |

At N>=4 a press hands over 0 or 2 items, never reliably 1. The game samples the key once per
frame and repeats it per tick. The first N=10 run (run-20261212-193756) fuelled its drill with
all six coal, and the furnace two steps later got none. So the drop presses run inside
`fastmode.slowed()`: `game.speed=1`, the presses, then `game.speed=N` again, each change checked
on the tick rate. In a lab game at N=10 that gave exact counts (3/3, 1/1, 2/2, 5/5, 3/3) at
about 7.5 s per insert. Whole-stack inserts (ctrl+click) need no slow-down.

## Races that only show at speed: a furnace finishes before the bot looks

At N=10, 8 ore are smelted in ~2.6 wall seconds, which is less than the time between an insert
and its read-back. Two checks read a transient state and failed:

- `m1-0021-checkpoint`: the furnace recipe reads None once its ore is used up
  (run-20261212-200208). `entity_recipe` now takes `product`, so a furnace with no recipe that
  holds the plate has adopted it.
- `m3-0104-insert`: "the furnace holds copper-ore >= 1" reads 0 once the ore is plates
  (run-20261212-201444). Every retry fed four more ore until none was left. Ore inserts now pass
  `product`, so ore plus plates count.

The default run is unchanged by either: without `product` the checks are as strict as before.
The M5 furnace *seed* steps also pass `product`, but they were not run at speed (M5 is past this
task). Their furnaces have output inserters, which may carry the plate away before the check.

## M1-M3 live at N=10

Every run used a fresh seed-424242 map, the default command plus `--through M3 --fast 10`, and
the code at the commit listed. The baseline is run-20261212-102914 at speed 1: M1 9474,
M2 46129, M3 165931 ticks, 2755 s wall, 0 recoveries.

`wall s` is the report's `wall_seconds`, which counts from the start of supervision (after
boot, oracle and compile). The milestone wall times count from the run's first log line, boot
included.

| run | commit | result | recoveries | M1 / M2 / M3 tick | M1 / M2 / M3 wall from start | wall s |
|---|---|---|---|---|---|---|
| run-20261212-102914 (baseline, speed 1) | (session 3) | M3 | 0 | 9474 / 46129 / 165931 | 3:25 / 13:38 / 47:19 | 2755 |
| run-20261212-193756 | uncommitted, pre-8e1e851 | stopped at m1-0019-insert (the drop key gave the drill all 6 coal) | 4 | - | - | 45 |
| run-20261212-200208 | 8e1e851 | stopped at m1-0021-checkpoint (recipe race) | 4 | - | - | 57 |
| run-20261212-201444 | 70b19f2 | M2, stopped at m3-0104-insert (ore race) | 4 | 38494 / 118079 / - | - | 421 |
| **run-20261212-202530** | **875f954** | **M3, 211/211 steps** | **0** | **46016 / 125806 / 462812** | **2:49 / 5:28 / 16:51** | **925** |
| run-20261212-204422 | 4897c47 | M2, stopped at m3-0068-insert (out of coal: a speed restore raised under host load, and the m2-0052 retry fed its coal twice) | 4 | 32526 / 112133 / - | - | 336 |
| **run-20261212-205503** | **bf027e2** (final) | **M3, 211/211 steps** | **0** | **33224 / 110576 / 441026** | **2:30 / 5:12 / 17:46** | **976** |

The last two runs shared the host with a default-speed M3 run (run-20261212-204425) and with
another user's `mksquashfs` that took ~14 of the 20 cores (load average 25-40). The game then
measured 121-162 UPS right after a `game.speed=10` command. `fastmode.at_speed` then asked only
which side of 1.5x the game is on (since replaced by the pace check below). Restoring N after the drop
presses logs and goes on rather than raising. Under that load run-20261212-205503 averaged
529 UPS (`achieved_ups`) and still made M3 with 0 recoveries.

**Highest N that keeps M1-M3 at 0 recoveries: 10** (twice: 875f954 and the final bf027e2), the
highest speed benchmarked. Nothing
above 10 was tried; UPS headroom on this host runs out between 10 and 16.

Wall time 925 s (976 s on the final code, under load) against 2755 s is **2.8-3.0x faster**. The game ran 2.8x *more* ticks to M3
(462812 against 165931), because every bot action (clicks, GUI settles, walks paced by frames)
costs the same wall time and so N times the game time. The speed-up is bounded by that
overhead, not by N. Where the time went in run-20261212-202530:

- 80 console commands, of which 39 were exact-count slow-downs, each a pair of speed changes
  at ~2.5 s;
- 95 s of frozen game (autosaves, the tech screen);
- 2 in-step retries of a `take` (attempt 1 read `delta +0`, attempt 2 passed). These are engine
  retries, not supervisor recoveries; the report counts 0 recoveries. run-20261212-205503 had one
  such take, m3-0116, which passed on attempt 3 after the re-approach.

## Pace: telling a starved fast game from speed 1

A fixed UPS bar cannot do it. run-20270101-190121 read 59 and 82 UPS right after
`game.speed=10`, and a boot on a loaded host raised "game speed 10 not reached" on a save that
was at speed 10. Measured on 2027-01-01 (host load 150-250 on 20 threads from other jobs; one GUI
game on a copy of that run's speed-10 autosave, starved further by pinning it to 1-4 CPUs shared
with busy loops; tick read every 2 ms for 10-20 s per row; `tools/pace_probe.py record`, then
`replay` for the windows and verdicts):

| game.speed | CPUs for the game, busy loops per CPU | UPS over the row | 0.5 s windows | 1 s windows | 2 s windows |
|---|---|---|---|---|---|
| 10 | 20, 0 (host load only) | 147-302 | 82-497 | 98-457 | 116-428 |
| 10 | 1-4, 0-3 | 163-234 | 52-541 | 68-405 | 89-294 |
| 10 | 1, 8 | 108-109 | 68-163 | 100-132 | 100-123 |
| 10 | 1, 16 | 55 | 0-101 | 37-81 | 45-75 |
| 10 | 1, 32-64 (and 2, 40) | 18-33 | 0-101 | 0-50 | 0-50 |
| 1 | 20, 0 (host load only) | 60 | 50-72 | 56-65 | 59-62 |
| 1 | 1-4, 0-8 | 59-60 | 32-102 | 47-77 | 52-66 |
| 1 | 1, 16-64 (and 2, 40) | 57-62 | 0-165 | 4-104 | 35-75 |

What that says:

- **A speed-1 game holds 60 on average whatever the load** (57-62 over 20 s in every row): when
  the host holds it up, it catches up. Over a short window it therefore reads far above 60 (165
  over 0.5 s, 104 over 1 s): the old bar of 90 UPS over 0.5-1 s took it for a fast game in up to
  39% of looks, and a slow-down was then "not confirmed".
- The catch-up is bounded: from any moment on, the count was never more than **60 ticks** ahead
  of 63·t (`ticks_ahead_of_speed_1` in the replay; 9-25 ticks in the rows with 8 busy loops or fewer).
- **A starved speed-10 game has no floor.** Down to one CPU shared with 8 busy loops it still
  made over 100 UPS; beyond that it fell *below* a speed-1 game beside it (18-55 UPS).
- So below about 63 UPS the rate does not say which speed the game has, and no window fixes
  that. What can be known is one-sided.

`fastmode.measure_pace` reads the tick every 0.1 s and answers as soon as it can
(`fastmode.judge_pace`):

| verdict | when | means |
|---|---|---|
| `fast` | more than 63·t + 90 ticks after t seconds | above speed 1, proven. 0.1-0.2 s at 600 UPS, 0.7 s at 200, 2 s at 108, 4.7 s at 82 |
| `normal` | two 0.5 s spans in a row within 10% of 60 UPS, at least 1 s seen | a speed-1 game on a host that keeps up |
| `unclear` | neither after 5 s (3 s inside a run), at 10 UPS or more | the host is the limit; the rate says nothing about the speed |
| `stalled` | under 10 UPS to the end | autosave, dialog, or a wrong tick counter (one the boot scan locked read 1-6 UPS) |

What the callers do with it:

- **Boot** (`set_game_speed`): `fast` before any command means the save already has the speed.
  Otherwise the command is sent up to three times; `fast` ends it. If the last look is
  `unclear` and the console was seen taking at least two commands (the first `/c` of a game only
  asks for confirmation), the boot goes on and the report's `boots[].pace` says `unclear`.
  `normal` or `stalled` after three commands, or a console that never took them, is still
  `FastModeError`.
- **Speeding up again inside a run** (`switch_speed` to N): `fast`, or `unclear` once the console
  took the command (sending it again proves nothing).
- **Slowing down** (`switch_speed` to 1): `normal`, or, once the console took the command,
  anything that moves no faster than 63·t after 1 s; a count inside the burst allowance is
  watched for the full 3 s, because a starved fast game is in there too.

Replayed over the recorded traces (a look started every 0.1 s, 2336 looks): every speed-10 row
of 108 UPS or more is `fast` in 100% of looks and no speed-1 row is ever `fast`; after a
slow-down no speed-10 row of 108 UPS or more passes as slowed (the old check passed up to 21%).
In the rows starved below 60 UPS speed 10 is `unclear` (7% of the looks at the 55 UPS row are
`normal`: that one is wrong, and costs one more command) and speed 1 is `normal` or `unclear`.

Live A/B on the same autosave (`tools/pace_probe.py probe`, one boot per tree, game pinned to
one CPU shared with 16 or 32 busy loops; the host load was 54 for the "before" boot and 194 for
the other, so the rows are not like for like: the new code had the harder host):

| scenario | before (`cb2c7b3`) | this change |
|---|---|---|
| boot of the speed-10 save, 16 busy loops | `FastModeError` (70 -> 63 UPS) | `fast` after 1 command, 82 UPS |
| boot of the speed-10 save, 32 busy loops | `FastModeError` (25 -> 53 UPS) | goes on `unclear` at 50 UPS after 3 commands |
| speed 1 to 10 on the starved game | passed at 94 UPS after 2 commands; `FastModeError` (53 -> 75 UPS) in a boot that shared its CPU with a second game | `fast` after 1 command, 85 UPS |
| the same game with the load taken off | 570-577 UPS: the speed was 10 throughout | 553-577 UPS |
| a speed-1 game, not starved / starved | not reached (59-60 / 56-65 UPS) | `normal` in 1.0 s / `normal` or `unclear`, never `fast` |

Not covered: a fast game starved below 63 UPS is accepted as slowed after 1 s (as before), so a
drop press there can still hand over 2 items; and the tick scan locking a wrong counter at
boot is only caught here when that counter runs under 10 UPS.

## Parked, untouched

- Belts, routers and layout gaps: not touched.
- The ore-depletion compiler fix (the M5 `m5-0381-wait` blocker in `live/PROGRESS.md`): not
  touched.
- Fast mode beyond M3: not run. The M5 seed steps above are the first suspect.
