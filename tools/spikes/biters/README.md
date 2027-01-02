# Biter spikes (card t_0490c7d9)

The measurements behind `live/DEFENSE.md`. Every script boots the oracle's headless server
on a **copy** of a save and drives it with console commands: tainted by design, never a run
directory, never `~/.factorio/saves`. Run from the repository root with the repository on
`PYTHONPATH` (needs an oracle with a free port per server, `live/oracle.server_port`).

| script | question | arguments |
|---|---|---|
| `threat_spike.py` | what have biters done to a run so far? | `OUT.json LABEL=SAVE ...` |
| `pollution_spike.py` | when do attacks start once the plan's polluters run, and how many turrets hold them? | `SAVE MISSION.json OUT.json MAX_WALL_S SCALE TURRETS STOP_AT_LOST` |
| `stake_spike.py` | do cheap buildings keep expansion away? | `SAVE OUT.json ARM N_CHESTS TICKS` |
| `show.py` | print `results/` (`show.py all` for every sample) | |

Saves used (2027-01-01):

- `~/.hermes/factorio-checkpoints/c4-fresh/M3-run-20261231-142220/save.zip` (M3 checkpoint)
- `~/.cache/factorio-bot/runs/run-20270101-103430/game/saves/_autosave{1,2,3}.zip`
- `live/runs/run-20270101-190121/saves-part1/_autosave3.zip` of the `live-run-14` worktree
  (threat row "b_p1"; pollution arms t0, t1, t2), with that run's `mission.json`
- `live/runs/run-20270101-190121/game/saves/_autosave1.zip` as it was at about 22:00 and
  22:10 that day (threat row "b_end"; stake arms; pollution arms "full" and "third"). That
  run was resumed while the spikes ran and has overwritten the file since, so those arms
  cannot be repeated on the same state.

Known flaws, kept visible rather than fixed after the fact:

- One run per arm.
- `stake_spike.py` executes its setup on both sends of the command, so an arm asked for 1
  or 8 chests per stake got about 2 or about 14 (`chests_left` in the results).
- Arms "full" and "third" ran on an earlier version of `pollution_spike.py` that stopped at
  20 lost buildings and did not record turrets, ammunition or kills (same emission code).
- The scripts were re-wrapped for the line-length rule after the runs; each was then run
  once more for a few thousand ticks to see that it still works.
