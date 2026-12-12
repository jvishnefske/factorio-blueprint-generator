# Progress: the live run towards a rocket, one milestone per session

Hand-over file. Each session moves the furthest milestone reached **live** forward by one
(or removes the blocker in front of it), records the run, and updates this file. A
milestone counts only when a real run's `report.json` lists it in `milestones_reached`
and the checks behind it read game state. Companion docs: `live/ROADMAP.md` (what each
milestone needs), `live/SPEEDRUN.md` (the engine), `live/DESIGN.md` (lessons).

Last updated: 2026-12-12 (session 1 of this file).

## The default command

```sh
cd ~/src/factorio-bot
export PATH=/run/current-system/sw/bin:$HOME/.nix-profile/bin:$PATH
# before: no game of ours may be running, and >10 GB free
ps -eo pid,etime,comm | grep -E 'factorio|Xvfb'; df -h /home
FBOT_RUNS=$HOME/.hermes/cache/scratch/fbot/runs \
  nix-shell -p "python3.withPackages(p:[p.numpy p.scipy p.xlib p.pytest])" \
  --run 'python live/speedrun.py'
```

No arguments: fresh seed-424242 map, private Xvfb, supervised run towards the launch,
recorded. OpenCV is **not** in that environment on purpose - the default path must not
need it. Outputs: the run directory `$FBOT_RUNS/run-<stamp>/` (`run.log`, `report.json`,
`journal.jsonl`, autosaves) and `~/Videos/factorio-speedrun/run-<stamp>/` (`run.mp4`,
`run.srt`, `timelapse.mp4`, `report.json`). `--no-video` turns the recording off;
`--vision-check` (or `FBOT_VISION_CHECK=1`) adds the OpenCV cross-check and needs
`p.opencv4` in the shell **and** `env -u LD_LIBRARY_PATH` (see "Environment traps").

A run takes hours; start it with `nohup setsid ... &` and poll `run.log`. Run it from a
copy of the tree (`rsync` to a scratch dir) if you intend to edit the code meanwhile.
When it ends, confirm nothing of ours is left: `ps -eo pid,etime,comm | grep -E 'factorio|Xvfb'`.

## Milestones

Compiled order is M1, M2, M3, M5, M6, M7, M8, M4, M9, M10 (`live/ROADMAP.md` section 6).
"Steps" are from the mission compiled against the real seed-424242 map (10051 in all).

| M | requires (exit test) | steps | reached live? | run id | game tick | video |
|---|---|---|---|---|---|---|
| M0 | read-only state API (inventory, entities, pose, tick; now also GUI type and cursor stack) | - | yes (sensor, not a mission stage) | - | - | - |
| M1 | every action primitive verified once: walk, chop, craft, place, insert, take, mine, rotate, smelt 8 plates | 24 | **yes** | run-20261212-010025 | 10449 | `~/Videos/factorio-speedrun/run-20261212-010025/run.mp4` |
| M2 | first plates unattended: 2 burner drills on iron feeding furnaces, 2x50 plates taken | 39 | **yes** (0 recoveries) | run-20261212-010025 | 50163 | same file as M1 |
| M3 | steam power, a lab, hand-fed red science, `automation` researched | 147 | no | | | |
| M5 | red science automated at the planned rate | 2118 | no | | | |
| M6 | green science, growing mining and smelting | 1035 | no | | | |
| M7 | oil: crude, refinery, plastic, sulfur | 163 | no | | | |
| M8 | blue science and the mid-game bus, mall, roboport | 6276 | no | | | |
| M4 | blueprint pipeline (needs construction robotics, so after M8) | 7 | no | | | |
| M9 | purple/yellow science, `rocket-silo` researched | 228 | no | | | |
| M10 | silo built, rocket launched | 14 | no | | | |

Earlier M1 runs for comparison: run-20261211-154901 reached M1 at tick 23732 (it spent
15 s per placement, insert and take on a pointer stall, fixed below).

## Sensing: what comes from memory, and what does not (yet)

Owner's rule: memory first; OpenCV is optional ground truth.

| fact | source today | evidence |
|---|---|---|
| tick, pose, inventory (with slots), entities, recipes, entity contents, burner fuel | memory (`live/state.py`, `live/sensors.py`) | `live/STATE.md`, R1/R2 |
| **which GUI is open** (none / character screen / a machine / production ...) | **memory, new**: `*(CharacterController+0x48)` = the game's `gui_type`; `*(Targeter+0x58)` = the GUI object, whose class names it | `live/runs/m2/gui-memory.json`; self-tested at every boot (`live/gui.selftest`) |
| **game menu or technology screen up** | memory says "no opened GUI" and the **tick is frozen**; which of the two it is comes from the pixel classifier (`live/driver.classify_gui`, no OpenCV) | same file: both read gui_type 0 at 0.0 UPS |
| **the stack on the cursor** ("in hand") | **memory, new**: `Character+0x4D8`, one ItemStack | same file, three items |
| a recipe/technology search shows a result | pixels (`GameSession.slot_filled`, ImageMagick probe; no OpenCV). Not in memory as far as we know; the *outcome* (inventory delta, recipe field) is verified from memory | `live/actions.py` do_craft / do_set_recipe |
| research state, production statistics, launch count | the oracle on a copy of the newest autosave (about 2 min latency) | `live/actions.AutosaveResearch` |
| entity status (working / no fuel / ...) | **not available**: computed by the game, not stored (R2) | `live/ROADMAP.md` |
| blueprint ghosts | **not available** from memory (R4); only the oracle sees them | `live/ROADMAP.md` |

Nothing on the default path imports `cv2`. The pixel sensing that remains is plain
ImageMagick probes; if one of those facts ever needs real vision, that step - and only
that step - should require OpenCV and fail with a clear message without it.

## Environment traps (cost time once, written down so they do not again)

- The ambient `LD_LIBRARY_PATH` (an old alsa-lib) breaks the full nix ffmpeg **and**
  `import cv2` ("GLIBC_2.43 not found"). `live/video.py` strips it for ffmpeg; run anything
  that needs OpenCV with `env -u LD_LIBRARY_PATH`.
- `ruff format .` also walks `.claude/worktrees/`; use `ruff format --exclude .claude .`.
- `ps ... | grep '[X]vfb'` over full command lines matches agent sessions whose prompt
  contains the word; match on `comm` instead (see the default command).
- `xdotool mousemove --sync` to the pointer's current position blocks for 15 s.

## This session (2026-12-12)

Starting point: furthest milestone M1; run-20261211-154901 stopped at `m2-0055-smelter`,
"GUI never reached state 'window' (now 'world')".

1. **Recording** (`live/video.py`, commit `290de5f`): on by default, separate niced
   capture process reading Xvfb's screen file, H.264 at 10 fps capped near 1 Mbit/s,
   status line burned in (run id, tick, milestone, step) plus `run.srt`, a time-lapse of
   about a minute per milestone, `report.json` copied beside them, 15 GB retention that
   never deletes the best run of a milestone.
2. **Reproduced** with the default command: run-20261212-003245 died at `m1-0006-insert`
   with the same error (video: `~/Videos/factorio-speedrun/run-20261212-003245/run.mp4`).
3. **Cause** (measured, `live/runs/m2/gui-probes-tooltip.json`): `clear_hand()` parked the
   pointer on the research panel; the panel's tooltip covers (760, 177), one of the two
   pixels `classify_gui()` read for an open window. The open character screen read as
   "world", and each retry pressed E again - closing the screen, then reopening it.
4. **Fix** (commit `c5030a1`): GUI state and the cursor stack now come from memory (table
   above). `hold()` is proven by the cursor stack, `clear_hand()` presses Q only when
   something is held and rests the pointer on the minimap, a GUI that does not open is
   answered by returning to the world view (read back) rather than by another E, and
   `recover()` ends in a state memory confirms. The pixel classifier (boot only now)
   takes 2 of 3 title probes. Tests: `tests/test_gui.py`, `tests/test_gui_state.py`
   (`test_a_tooltip_over_one_probe_does_not_change_the_state` fails on the old
   classifier), `tests/test_actions.py`, `tests/test_state.py`.
5. **Second blocker, same failure family**: "no stone-furnace in the inventory" on a game
   saved with the stack in hand. The cursor stack is not in the inventory array; `hold()`
   now uses a stack that is already in hand.
6. **Speed**: `xdotool mousemove --sync` to the spot the pointer is already on waits 15 s.
   Every placement, insert and take did that. Measured in the lab: placement 19 s -> 4 s,
   insert 20 s -> 4 s. M1 went from tick 23732 to tick 10449.

## Current blocker

See the end of "This session" - updated when the run in progress ends.

## Next

To be written when the run in progress ends.
