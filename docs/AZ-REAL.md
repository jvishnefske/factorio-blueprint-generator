# AZ-REAL: AlphaZero-style learning against the REAL headless Factorio server

The owner's instruction: *"i don't trust the simulation; if you want alpha zero to be efficient
run self play against headless."* In this harness the truth is the real game: every number
that decides anything below (time to a milestone, research, promotion) was measured on a real
headless Factorio 2.0.77 server driven by the LAN protocol bot (`live/lan.py`,
`live/netexec.py`, `live/netverbs.py`). The macro-world of `docs/AZ.md` is used only as a
**search surrogate** that every real transition corrects; it is never the evaluator and never
a promotion gate.

Machine state while measuring: other jobs of the owner were running (a LAN M5 run, the
capacity test's instances, QEMU/nix builds). Load average at the start was 69/41/18 (1/5/15 min)
and fell to ~2 within 30 minutes; during the 4 + 4 + 2 concurrent episodes below the host had
50-57 GB `MemAvailable` and one of our servers took 5-6 % of a core. The numbers include that
background.

PLACEHOLDER-RESULTS

## 3. The real environment (G2): `az/real/env.py`

`RealEnv.reset()` boots a fresh seed-424242 headless server (pristine unless a speed is
asked for), joins the LAN bot and returns the 172 features; `step(action)` plays one of the
108 macro actions through the compiler's own primitives (`az/executor.py`, with
`az/real/world.RealWorld` standing in for SimWorld) on the real server and returns the real
next state, the real elapsed game seconds, `ok`/`failure` and the engine's recovery count.

**State mapping** (`az/real/obs.py`). After every real action the surrogate's predicted
state is *corrected*: these fields are overwritten with what the server's memory shows, the
rest keep the surrogate's propagated value.

| feature(s) | source on the real server | note |
|---|---|---|
| 0 time | game tick of the bot's session / 60 | exact |
| 1-8 location | nearest planned anchor to the character within 9 tiles | the surrogate's "where I last was" is a site, the server only has coordinates |
| 9-24 inventory | `ServerState.read_inventory()` (character memory) | exact |
| 25-27 steam / electronics / pack unlocks | the surrogate's trigger rules (50 iron plates made, 10 copper, lab crafted), OR-ed with autosave readings | the game grants them instantly; the autosave reader sees them up to one reading late |
| 28-31 automation / e-drill researched, queued | autosave reader (`live/netresearch.py`), exact via RCON in the flagged fast mode | **lag**: pristine readings are 20 s of wall time apart at best |
| 32-35 labs, power, boiler fuel, packs in labs | entities found at the executor's own placement positions (fuel slot, pack slot) | boiler/drill/furnace fuel is whole items; the item being burnt is not readable |
| 37-50 pairs / smelters (count, fuel, ore, plates) | entity contents at the executor's recorded positions | fuel seconds reconciled into the band `[n, n+1) * s_per_item` |
| 36, 55 research progress | **not readable** between autosaves: the surrogate's integration is kept | |
| 52, 53 plates made | not readable (production statistics live in the force): surrogate count corrected by plates seen | |
| 51 moves | counted by the env | |
| 64-171 legality mask | the surrogate's mask on the corrected state, minus actions the real server refused since the inventory/research last changed | see below |

**Legality.** There is no server-side "is this action legal" oracle. The mask is the
surrogate's preconditions evaluated on the *real* inventory and machine contents (so "hold 10
coal", "a furnace with 6 plates to take" are the server's facts); research unlocks are the
only lagging input. The fallback is try-observe-mask-learn: a step whose primitive does not
verify ends the episode with a failure reason, and the refused action stays masked until the
inventory or the researched set changes (`RealEnv.refused`).


## How to run each stage

```sh
export PATH=/run/current-system/sw/bin:$HOME/.nix-profile/bin:$PATH
# reactivex is not in the dev shell: uv pip install --target <dir> reactivex ; PYTHONPATH=<dir>
LAN=~/.hermes/cache/scratch/fbot-az-real/lan      # base/ (template save), map/, state-offsets.json

# the fast suite (no game)
nix develop -c python -m pytest -m "not game and not slow"

# R0: the compiler's mission, N times (one run per command; distinct ports each)
FBOT_LAN_ROOT=$LAN nix develop -c python -m live.lan run --through M3 --bind 127.0.0.1 \
  --port 36001 --oracle-port 36101 --workdir ROOT/run1 --fresh --checkpoints ROOT/ckpt
nix develop -c python -m az.real.measure r0 ROOT --out OUT

# R1: branching costs from a milestone save
nix develop -c python -m az.real.probe $LAN --save M3.zip --work W --out r1.csv

# one real episode (the pool's unit of work), pristine
nix develop -c python -m az.real.episode --workdir W --root $LAN --port 36001 \
  --oracle-port 36101 --reference
#   non-pristine fast mode adds:  --speed 8 --rcon-port 36201

# the whole learning loop (torch on the Vega through ROCm, workers numpy-only)
ROCM='python3.withPackages(p:[p.torchWithRocm p.numpy])'
nix-shell --impure -p "$ROCM" --run "PYTHONPATH=$PWD:<reactivex dir> \
  python -m az.real.loop --root ROOT --lan-root $LAN --iterations 6 --workers 4"
touch ROOT/STOP      # finish what is running, start nothing new
```
