# RACE: N bots on N separate spawns, relative outcome (win / loss / draw)

Goal: self-play where the signal is *who won* instead of an absolute time, on the real headless
server (the owner distrusts SimWorld). Built after the AZ-REAL R0/R1 results
(`docs/AZ-REAL.md`: pristine real runs are near-deterministic, 6 s std; a server is 0.4 GB, so N
servers or N bots on one server are cheap).

## What the vanilla scenarios offer (Factorio 2.0.77, `data/base/{scenarios,script}`)

| | `team-production` | `pvp` |
|---|---|---|
| spawns | N teams on 6x6 pads of a tile grid, one per force (`get_team_pad_position`) | one base per team, random positions, per-team starting area |
| rules | research disabled, items from chests, produce/shopping-list task, rounds with intermissions, points | combat, silos/rocket, team chooser GUI, many GUIs, balance.lua |
| fit | **no**: the bot's missions (mine, smelt, research) are impossible: no resources, no research | **no**: 4170 lines of combat/GUI the bot cannot drive, needs a mod-free but GUI-heavy lobby |

Both are mod-free and would pass the pristine audit, but neither is a race of the same game the
bot plays. What they do give is the pattern we reuse: one `force` per player, `force.set_spawn_position`,
a result computed in Lua at a tick. So the race scenario is **our own scenario**
(`live/scenarios/race/control.lua`), not a mod, not a console command.

## Design (implemented)

* **N separate spawns, mirrored.** Slot *i* spawns at `((i-1)*1024, 0)`. On init the scenario
  generates the chunks around every spawn and `clone_area`s the 320x320 square (tiles, entities,
  decoratives: ore, trees, water, cliffs, enemies) of spawn 1 onto the others, then compares the
  resource totals per spawn and logs `RACE_MIRROR {"ok":true,...}` (checked: 4 resource kinds,
  equal on 2 and 3 spawns). Fairness holds inside the square only; the bot's map reads
  (`MAP_RADIUS`) must stay within 160 tiles.
* **One force per player** (`team-i`): own research, own production, no shared state. Players are
  assigned to slots in join order; the kit is the freeplay kit (8 iron plate, wood, pistol,
  10 magazines, burner drill, stone furnace), identical to the solo run. Reconnecting with the same
  name returns the same character (no new `on_player_created`).
* **Relative outcome.** First force to finish research `GOAL` (default `automation`, the M3
  research) wins; at `LIMIT` ticks forces are ranked by progress on `GOAL`; equal finish tick or
  equal progress is a draw. One line `RACE_RESULT {json}` goes to the server stdout via `log()`
  (no console needed) with the ranking, finish ticks and `winner` (absent on a draw).
  `live.race.outcome(result, slot)` gives +1 / -1 / 0 for the value target.
* **Per-player state readers.** `ServerState` picked "the Character nearest the last position",
  and with two Characters on the heap and no last position the pick was arbitrary. It now takes
  `hint=` (the slot's spawn, `race.spawn_pos(slot)`), so each bot's reader locks onto its own
  Character (verified: bot 1 at (-1,-1), bot 2 at (1024, 0), 1 server, 2 readers). The spawns are
  1024 tiles apart, so "nearest to the last position" never swaps characters.
* **Pristine audit.** The server is started with `--start-server-load-scenario race` and stdin
  closed, no RCON, `mod-list.json` unchanged: `assert_pristine` passes on the race run dir
  (checked in `tests/test_race_game.py`). A scenario Lua is not covered by the audit's binary
  signals (`control.lua` is "static metadata" in `docs/pristine-audit.md`), so a custom scenario
  is a *declared* difference: the run's report should say `scenario: race` and results are only
  comparable with race results (same note as for fast mode), not with solo pristine times.
  `PristineServer(scenario="race")` is the only server change.

## Not done / open

* The bot side: `az/real/rig.py` and `live/lan.py` still start one `NetSession("netbot")` +
  one `ServerState`; a race rig needs N sessions (`username=botN`), `ServerState.attach(hint=
  race.spawn_pos(n))`, and one executor per bot. N bots on one server also share the server's
  oracle/autosave readers (`netresearch` reads the autosave of the `player` force: it must be
  pointed at `team-i`). Not started; this is the next card.
* Two bots on one server run in lockstep with each other's latency (one bot's path planning stalls
  the other's heartbeat: the x8 failure mode in R1). Use x1 or x2 only, or one server per bot with
  results merged afterwards (then a race is not a shared game: use `LIMIT` and compare finish ticks
  from two servers; mirrored terrain still holds because spawn 1's square is cloned from the same seed).
* No combat, no interaction between players (deliberate: this is a race, not pvp). Biters in the
  cloned square are cloned too.
* `GOAL`/`LIMIT` beyond `automation`: other goals are a one-line change, untested.

## Tests

`tests/test_race.py` (offline: rendering, result parsing, outcome sign, hint pick),
`tests/test_race_game.py` (`-m game`: two real bots on two spawns with their own state; the time
limit ends a race as a draw).
