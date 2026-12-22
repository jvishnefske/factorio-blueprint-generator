# LAN bot: playing Factorio over the network, no window, no input injection

The bot is a protocol-only client (`live/netclient.py`) of a pristine headless server
that this host runs (`live/netserver.py`). It never simulates the game; it reads the world
back from the server's memory (`live/netstate.py`, read-only `/proc/<pid>/mem`) and drives
the character with native input actions (`live/netverbs.py`). The mission compiler, the
engine and the supervisor are the GUI bot's, unchanged; only the backend differs
(`live/netexec.py` instead of `live/actions.py`).

Honest scope: the **client** speaks only the game's UDP protocol and can run anywhere that
reaches the server. The **observation** is the server process's memory, which needs the
bot on the same host as the server (and the server as the bot's child: `ptrace_scope=1`).
"Over the LAN" here means the server listens on the LAN address and the bot joins it by
that address, like any other LAN player. A bot on another machine would have to simulate
the map itself, which this one deliberately does not.

Exposure: the server runs with `require_user_verification: false` (the bot has no
factorio.com token), and by default enables Factorio's native username whitelist
(`--use-server-whitelist --server-whitelist server-whitelist.json` containing `["netbot"]`),
which rejects any other username with `ConnectionRequestStatus 15` (`NotWhitelisted`) while
keeping the run pristine. Add extra players (e.g. a spectator) with `--allow-player NAME` or
disable it with `--no-whitelist`. Runs are short; stop the run to close the port.

## Remote observation design note & RCON experiment (2026-12-20)

Can an in-protocol or server-side channel replace `/proc/<pid>/mem` (`live/netstate.py`) so the
bot can run on a different host from the headless server? Measured on a real Factorio 2.0.77
headless server (seed 424242, radius 120 tiles, 3417 entities):

| channel | pristine / achievements | world state available? | latency (median, 10 reads) |
|---|---|---|---|
| `/proc/<pid>/mem` (`ServerState`, same host) | **yes** (`assert_pristine` passes) | full (pose, inventory, entities, recipes, fuel) | **53.3 ms** (zero sim pause) |
| RCON non-Lua (`/version`, `/time`, `/players`, `/evolution`, `/seed`) | **yes** (`assert_pristine` passes) | **no** (metadata only; no pose/inventory/entities) | < 5 ms |
| RCON Lua (`/sc` / `/c rcon.print(...)`) | **no** (first `/sc` prints achievements warning, taints log, fails `assert_pristine`) | full (89 KB JSON) | **161.2 ms** (~3x slower; blocks main tick thread) |
| Read-only Lua mod | **no** (any non-DLC mod disables Steam achievements and fails `assert_pristine`) | full | in-tick |

**Takeaway**: Neither RCON nor a Lua mod can replace `/proc/<pid>/mem` without giving up
pristine / achievement-clean runs (and RCON `/sc` is also ~3x slower and stalls server ticks).
If remote bot execution is needed later while staying pristine, run a thin read-only memory-reader
sidecar on the server host serving `ServerState` snapshots over authenticated TLS/SSH (Factorio
stays untouched and pristine), or run an unmodified lockstep peer on the bot host.

## Commands

All from the repo root, on NixOS:

```sh
export PATH=/run/current-system/sw/bin:$HOME/.nix-profile/bin:$PATH

# 0. before anything: nothing of ours running, and plenty of disk
ps -eo pid,etime,comm | grep -E 'factorio' ; df -h /home ; ss -ltnu | grep 34297

# 1. a long-lived lab server on the LAN address (a lab session; stop it with SIGTERM)
nix develop -c python -m live.netserver --bind lan --port 34297 --root ~/.hermes/cache/scratch/fbot-lan

# 2. walk and mine over the wire, verified in the server's memory (needs the game)
nix develop -c python tools/netbot_spike.py --stay 20 --walk 1.0

# 3b. continue a run that stopped (a fix, a crash): its newest autosave, journal rolled back to it
#    nix develop -c python -m live.lan run --through M5 --resume-from <runs>/<run> --workdir <runs>/<new>
#    or start at a milestone checkpoint: --from-checkpoint <checkpoints>/M3-r15
# 3. play the mission (server, client, memory reader, engine, supervisor in one process)
nix develop -c python -m live.lan run --through M3 --bind lan --port 34297
#    outputs: <root>/runs/run-<stamp>/{run.log,report.json,journal.jsonl,mission.json,game/}

# several runs at once: each needs its own --port AND --oracle-port (the research oracle's
# headless run binds a fixed UDP port; shared, every research read after the first fails)
#    nix develop -c python -m live.lan run --through M3 --bind 127.0.0.1 --port 36001 --oracle-port 36101

# the fast gate (no game needed)
nix develop -c python -m pytest -m "not game and not slow" --cov --cov-fail-under=93 -q
nix develop -c ruff check . && nix develop -c ruff format --check .
# the live tests (need the game)
nix develop -c python -m pytest -m game tests/test_netclient.py tests/test_netstate_game.py
```

Ports and files belong to this bot only: its own port (34297), a private write directory
per run, saves never under `~/.factorio`. The owner's own GUI game and its port (34197)
are never touched.

## What was seen on a real 2.0.77 server

Every row was checked by reading the server process's memory after the action. "Wire"
columns are in `live/netverbs.py`.

| step kind | wire | seen live |
|---|---|---|
| walk | `StartWalking(vx, vy)`, `StopWalking`, scheduled on chosen closure ticks | n ticks of walking move the character exactly n x 38/256 tiles (n = 1, 5, 10, 30, 60) |
| mine (tree, ore tile, a placed building) | `SelectedEntityChanged(x, y)`, `BeginMining`, `StopMining` | wood 1 -> 5; iron-ore +2 in 5 s; a placed drill came back as an item. Reach 2.7 tiles (a tree at 3.28 was not mined); a selection box of a tree can win over a building next to it |
| craft | `Craft(recipe id, crafts)` | wooden chest from 2 wood in 0.75 s |
| hold an item | `CursorTransfer(item, quality 1, 0, kind 0, (inventory 1, slot), source 1)`; `ClearCursor` | stack on the cursor (`Character+0x4D8`); source 0 does nothing |
| place | `Build(x, y, direction, 0, 0, flags 0)`, 16-step directions | furnace, chest and drill landed on the asked tile; a drill built with direction 8 reads back 8 |
| insert whole stack | `SelectedEntityChanged`, `FastEntityTransfer(1)` | 8 wood into a chest |
| insert exactly n | `DropItem(x, y)` n times, cursor holding the stack | one item per action |
| take | `SelectedEntityChanged`, `FastEntityTransfer(0)`, empty hand | 8 wood back |
| rotate | `SelectedEntityChanged`, `RotateEntity(0)` | drill direction 0 -> 4 -> 8 |
| research | `StartResearch(id)` | started and confirmed from the autosave |
| set recipe | `SelectedEntityChanged`, `OpenGui`, `SetupAssemblingMachine(id, 1)`, `CloseGui` | assembler recipe reads back `iron-gear-wheel` in server memory (`tests/test_netverbs_game.py`) |
| stamp blueprint | `ImportBlueprintString(bp, 1, 0, 0)`, `Build(x, y, dir, ...)` | blueprint on cursor (`('blueprint', 1)`); `entity-ghost`s read back in memory and save (`tests/test_netverbs_game.py`) |
| launch rocket | `SelectedEntityChanged`, `OpenGui`, `LaunchRocket(5, 0, 0)`, `CloseGui` | ready silo enters `launching_rocket` (`products_finished` 0 -> 1, payload consumed; `tests/test_netverbs_game.py`) |

Pointing (live/selbox.py): the game selects the entity whose *selection box* is under the pointer
(`SelectedEntityChanged`). A tree's box is 1.8 x 2.8 and reaches 2.2 tiles up, so it often covers a
building beside it (the centre of a furnace two tiles south of a tree selected the tree); a furnace's
own box is 1.6 wide. The executor points at a spot inside the wanted box that no other box covers.

Deviations from the plan, counted in `report.json` under `deviations` or visible in `run.log`: a dry
boiler is fuelled from the coal in hand (`power_topups`), trees and rocks overlapping a build site are
mined first, a build may try other directions for an offshore pump.

Connection behaviour worth knowing:

- A server heartbeat bigger than one datagram arrives in fragments (72 actions in one tick: 508 + 250
  bytes). They are reassembled (`netproto.Reassembler`); dropped, the session stalls and the server
  drops the peer (PROTOCOL.md 9.1). A session whose server tick stands still for 10 s is ended and
  joined again. `crc.bin` in each run directory holds the server's per-tick state hash.
- A stalled client (seconds without heartbeats) is skipped by the server and answers each
  skip (PROTOCOL.md 4.4). Repeated stalls can end in a **skip storm**: the server skips
  every tick, the client confirms and never sends a closure, until the server drops it.
  The client now detects a storm and the session joins again; the character and its
  inventory are still there (same character, a new peer id). Keep long computations out
  of the bot process, or run them in a subprocess: the heartbeat thread shares the GIL.
- The memory scan of `live/servermem.py` (vtable search) also finds freed copies of
  entities; use the chunk-grid reader of `live/netstate.py` for state.
- The freeplay character ignores input for the first seconds after the first join.

## Observer hook

External tools (such as the trace recorder) can observe a run without monkey-patching `Engine` or
`NetSession` by passing an `observer` implementing `live.lan.Observer` to `live.lan.run(args, observer=...)`
or `live.lan.main(argv, observer=...)`:

- `on_step_start(step)` / `on_step_end(step, result)` — called by `Engine.run_step` around every step.
- `on_tick(tick, crc)` — called alongside `crc.bin` for every server tick CRC.
- `on_session_event(event, payload)` — called for session and run lifecycle events: `server_started`,
  `connected`, `rejoining`, `rejoined`, `rejoin_failed`, `ready` (carries `session`, `state`, `backend`,
  `mission`, `workdir`, `seed`), `finished`, and `closed`.

All four methods are optional at runtime, and any exception raised inside an observer callback is
caught and logged so observation never alters bot behaviour. When `observer=None` (the default),
`crc.bin` is passed straight to `NetSession` with no wrapper.

## Verification discipline

A step counts when the engine's read-back says so (`report.json`); the supervisor's
recoveries are counted in the report. Each run ends with `oracle.assert_pristine` over the
server's logs (no console command ever reached the server: stdin is `/dev/null`).
