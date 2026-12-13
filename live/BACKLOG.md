# Backlog

Items not yet scheduled. Each has a goal, why, the options considered, and an exit test.
Move an item to `live/PROGRESS.md` when a run starts on it.

## B1. Observable callbacks from Factorio to the bot (push, not poll)

**Goal.** The game tells the bot when something changes, as a stream of tick-stamped
events the bot subscribes to (ReactiveX `Observable`, see the tick scheduler in
`live/tickstream.py`), instead of the bot sampling memory on a wall-clock timer.

**Why.** Today `Engine._wait_for` sleeps and re-reads (`live/engine.py`), settle times are wall
seconds, and a stalled step (m5-0381, an exhausted ore patch) idled 16 minutes x 4 because
nothing signalled "this drill ran out". Events let the planner react the tick it happens
(fuel low, ore gone, research finished, inventory changed, entity built or destroyed,
character damaged) and make waits and verification tick-exact at any game speed.

**Event candidates** (name -> source today):
- tick advanced: `TickSensor` (memory, ~1 us).
- inventory / cursor stack changed: memory diff (`live/state.py`).
- entity added/removed/contents changed: entity buckets (memory) diffed per tick.
- fuel / ore under a drill running low: per-entity contents; ore per tile is in `map.json`.
- research finished, production stats, rocket launched: oracle on an autosave (~2 min late);
  want it as an event with a tick, not a poll.
- GUI opened/closed, game paused, death dialog: memory gui_type (`live/gui.py`).

**Options for the push channel** (decide with a spike, `live/DESIGN.md` rules apply:
vanilla game, achievement-safe default, memory read-only):
1. *Diff observer (no game cooperation).* One thread reads memory each tick and emits
   change events. Zero risk to the game, polling inside our own process, cheap. The default.
2. *One-shot hardware breakpoints on game functions* (already used for inventory and
   Surface reads): real callbacks for a few functions (e.g. entity destroyed, research
   completed). Costs ~36 us thread stop per hit; measure the UPS dip before using it per tick.
3. *Game log / stdout tailing or inotify* on the game's own files: free, but only what the
   game already prints.
4. *A Lua mod emitting events* (`script_output`, rcon, or `game.write_file`): cleanest
   semantics, but mods disable achievements, so only in the flagged `--fast`-style mode and
   never the default.

**Design constraints.**
- One observer; everything else subscribes. Events carry the game tick, never wall time.
- Backpressure: the stream drops intermediate states by design (latest wins) and counts drops.
- The same event interface is fed by `live/simworld.py` so the simulator and the live bot run
  identical wait/verify logic (virtual-time scheduler in tests).
- No `import cv2` on the default path; memory first, vision only as optional ground truth.

**Exit test.**
1. A spike measures, per option, event latency (ticks from change to callback) and UPS cost
   on the real game; table in `live/EVENTS.md`.
2. At least five event kinds above are delivered as tick-stamped Observables from the live
   game, each checked against the oracle on an autosave copy (0 missed, 0 spurious over a
   full M3 run).
3. `Engine._wait_for` and the supervisor's "retry" recovery are re-expressed on the event
   stream; the m5-0381 failure (drill ore exhausted) is detected the tick it happens and
   raises a planner event, in a test on the sim and in a live run.
4. The default path still sends no console command.

**Depends on:** `live/tickstream.py` (tick scheduler, in progress on branch `agy-tickstream`).
