# Headless backend: the real game, headless, as an Engine backend

`live/headless_backend.py` is the third backend behind the unmodified
`live.engine.Engine` (after `actions.LiveBackend` and `simworld.SimWorld`). It runs
the real Factorio 2.0.77 engine as a headless server (`--start-server`) and drives
it with one-line Lua console commands over stdin (`live/headless_server.py`), so a
compiled mission is checked against the game's own rules: crafting, placement
collision and reach, transfers, furnaces, boilers, labs and the research queue.

## Confinement (achievements)

Console use switches achievements off for the save it runs on. So:

- everything lives under the backend's own root (`$FBOT_HEADLESS_ROOT`, default
  `~/.hermes/cache/scratch/fbot-headless-backend`); `assert_confined` refuses any
  path under `~/.factorio`, the live runs (`$FBOT_RUNS`) or the speed-track library;
- the template `base/bench-<seed>.zip` is made with `--create` and only ever copied;
- every run directory carries a `TAINTED.txt`.

## Time

The server runs paused (`game.tick_paused`); `HeadlessServer.run_ticks(n)` sets
`game.ticks_to_run` and polls until it reaches 0. The Engine's clock and sleep are
game time (`HeadlessBackend.engine()`), as with SimWorld. A tick handler
(`TICK_HANDLER_LUA`, installed from the console) steers walks and ends a tick run
early when a walk ends or the crafting queue drains. Handlers registered from the
console are **not** in a save; a server booted on a save made by this backend must
install it again (live/orch does).

## Differences from a GUI player, counted

- **Walks into reach** before an action on a far target (`approaches`).
- **Craft-item trigger technologies**: this character has no player, so its
  hand-crafts do not count towards `craft-item` research triggers (machine crafting
  does). `do_craft` keeps a per-item tally in the save and grants a trigger
  technology whose prerequisites are done when the tally reaches its count
  (`triggers`, and the step's detail says so).
- **Start tick**: a fresh game is run on to tick 600 before setup, so every fresh
  game starts from the same tick (the boot runs a timing-dependent 13-17 ticks
  unpaused before the first command pauses it).

## Running it

```
python live/speedrun.py compile --through M3 --oracle map.json --out m3.json
python live/headless_run.py --mission m3.json --backend headless --out h.json
python tools/compare_backends.py --sim s.json --headless h.json
```

The oracle map must be dumped with a large enough water cap for the compiler to
find a shore for the steam plant (radius 300, `water_cap=20000` works for seed
424242; the default 2000 does not).

## Measured (2026-12-14, this host, 20 cores)

- M1..M3 compiled against the seed-424242 map: all 211 steps verified, 122412
  game ticks in 154 s wall (~790 ticks/s including every console round trip), as an
  orchestrator job (live/orch). Before the hand-craft trigger grant (above) the run
  stopped at `m3-0144-wait`: automation-science-pack is a `craft-item lab` trigger
  technology and the game counts only a *player's* crafting.
- Empty map stepping: ~1700 ticks/s per game; 16 in parallel ~12.8k ticks/s total.
- `-m game` tests: `tests/test_headless_game.py` (10 tests, ~15 s).
