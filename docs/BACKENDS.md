# One interface, every game: `GameBackend`

`live/backend.py` defines `GameBackend`, a `typing.Protocol` that the real headless game,
the real GUI client, the LAN protocol bot and the offline model all satisfy. The ANN
self-play environment (`az/real/env.py`) and the mission runner (`live/headless_run.py`)
ask only this interface, so either runs on any of them.

| kind       | what plays                                   | pristine | sensing        | clock    |
|------------|----------------------------------------------|----------|----------------|----------|
| `headless` | the real game, Lua console, tick-stepped     | never    | Lua (exact)    | stepped  |
| `gui`      | the real GUI client on a private Xvfb        | yes, unless a speed is set | process memory | realtime |
| `lan`      | a pristine server + the protocol client      | yes, unless a speed is set | server memory  | realtime |
| `sim`      | `SimWorld` (no game; tests only)             | n/a      | model          | stepped  |

## The surface

```python
from live.backend import BackendConfig, open_backend

game = open_backend("headless", BackendConfig(workdir=run_dir))   # or "gui", "lan", "sim"
try:
    game.info                      # kind, real, pristine, sensing, clock, speed
    view = game.observe()          # WorldView: the engine's read
    game.tick(), game.position(), game.inventory()
    game.entities_near(x, y, 1.5)  # name, x, y, contents, fuel
    game.research()                # (researched, current) or None = "cannot say"
    game.advance(5.0)              # let 5 game seconds pass
    engine = game.engine(journal=run_dir / "journal.jsonl")   # on the backend's own clock
    engine.run_step(step)          # walk, craft, place, ... verified by read-back
    game.save("ck-1")              # a checkpoint zip, or None
    game.audit()                   # did a console command reach the game?
finally:
    game.close()
```

Loading a checkpoint is opening on it: `BackendConfig(workdir=..., save=path)` (for the
headless game also `state=`, the JSON `save()` writes beside the zip, which makes the
resume tick-exact).

Observers follow the design of `live/lan.py` and `live/events.py`:
`game.subscribe(observer)` takes any object with some of `on_step_start`, `on_step_end`,
`on_observe`, `on_tick`, `on_session_event`; it returns the unsubscribe callable, and what
an observer raises is logged and never reaches the run. `live.backend.world_stream(game,
scheduler)` is the same backend as a ReactiveX stream of `(tick, WorldView)`.

The four owners (`HeadlessBackend`, `LiveRig`/`LiveBackend`, `GameRig`/`NetBackend`,
`SimWorld`) are unchanged: the adapters `HeadlessGame`, `GuiGame`, `LanGame` and `SimGame`
wrap them, and the engine still drives the wrapped backend directly.

## Choosing the game

```sh
# ANN self-play, one episode (az/real/episode.py); lan stays the default
python -m az.real.episode --workdir W --backend headless --net net.npz --sims 64 --noise
python -m az.real.episode --workdir W --backend gui --reference
python -m az.real.episode --workdir W --root LAN --port P --oracle-port O --reference

# the learning loop: every episode of the run on one backend
python -m az.real.loop --root ROOT --lan-root LAN --backend headless

# the live bot's mission engine (live/headless_run.py)
python live/headless_run.py --mission m3.json --backend headless --out headless.json
python live/headless_run.py --mission m3.json --backend gui --workdir W --out gui.json
```

In code: `RealEnv(cfg, plan, rig_factory=rig_factory_for("gui"))`.

## What the interface does not make equal

The interface makes the *code* the same; it does not make the games the same, and every
record says which one it was (`backend`, `pristine`, `audit` in `result.json`; `backend`
in the ledger's job meta).

- **Console taint.** The headless game is driven by console commands. Its episodes are
  never pristine: the ledger marks them so, and the loop's pristine-only surrogate fit
  skips them unless `--fit-fast` is given. A promotion decided on headless episodes is a
  promotion on a tainted game, not on the pristine one.
- **Start state.** The headless character is created by Lua and handed
  `freeplay.get_created_items` (8 iron plates more than a player who joins a server or
  loads the map in the client). For self-play the opener sets its hands to the common start
  kit (`az.world.START`), so all backends start an episode with the same inventory.
- **Time per action.** The same three reference moves (mine 20 coal, build the iron pair,
  fuel it) took 63.8 game seconds on the headless game and 127.0 on the GUI client on the
  same seed: the GUI pays for pointer travel, drop presses and settles that the console
  does not. Returns measured on one backend are not returns on another.
- **Sensing.** Lua reads are exact at the tick. The GUI client's research comes from an
  autosave and lags it; `research()` returning `None` means the backend cannot say yet.
  The GUI rig attaches its state reader with two one-shot hardware breakpoints
  (`live/rig.py`), as every live run does.
- **Checkpoints.** `save()` on the headless game is the game at that exact tick. On the GUI
  client and the LAN server it is a copy of the game's newest autosave (no command may
  reach them), so it is up to one autosave interval old, and `None` before the first one.

## Tests

`tests/conftest.py` has the shared fixtures: `fake_backend` (the model), `game_backend`
(parametrized `headless` and `gui`, both `-m game`) and `any_backend` (all three).
`tests/test_backend_conformance.py` runs one contract on `any_backend`;
`tests/test_backend_game.py` plays a short self-play episode on each real game;
`tests/test_az_real_env.py` runs the env's tests on both a LAN-shaped rig and a
`GameBackend`. The real games skip only when the machine cannot run them (no Factorio
binary; for the GUI no X server or python-xlib).

```sh
pytest -m game tests/test_backend_conformance.py tests/test_backend_game.py
```
