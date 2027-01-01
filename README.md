# factorio-bot

Parametric generator of optimized Factorio (Space Age 2.0) production blueprints:
belts, factories, inserters, power, and logistics, sized from the real game data.

Give it a target item, a rate, the items you will supply externally, and a tech
state; it solves the production chain (machine tiers, counts, module effects,
belt throughput) and lays out an importable blueprint string — machine rows fed
from a side bus with splitter taps, pipe runs for fluid ingredients, or a
robot-logistics variant with requester/provider chests.

## Usage

```sh
factorio-bot generate --output electronic-circuit --rate 3 \
    --inputs iron-plate,copper-plate --tech packs:red,green
factorio-bot generate --output processing-unit --rate 1 --tech all --modules prod
factorio-bot generate --output science-pack-3 --rate 1 --mode bots --tech all
factorio-bot generate --output iron-gear-wheel --rate 2 --tech start --plan-only
factorio-bot decode < blueprint.txt
```

### Interactive planner (TUI)

```sh
factorio-bot tui            # state in ./fbot-plan.json, book in ./fbot-book.txt
```

Build a list of outputs in whole or half **belts** (a belt = the full throughput
of the best belt tier your tech state can build) and generate one blueprint
book for the lot. Rows above 1 belt become "build xN" copies of a one-belt
blueprint plus an optional half-belt remainder.

Keys: `a` add (live search over items producible at the current tech), `+`/`-`
adjust by half a belt, `d` delete, `p` cycle game phase, `m` modules, `b`
belts/bots mode, `i` edit external inputs, `t` edit the tech spec, `g`
generate the book, `q` quit (saves).

Phases are presets you can override per-field:

| phase | tech | belt | modules | default inputs |
|---|---|---|---|---|
| early | `packs:red` | yellow (15/s) | none | iron/copper plate |
| mid | `packs:red,green,military,blue` | red (30/s) | none | + steel, plastic |
| late | `all` | turbo (60/s) | prod-3 | + steel, plastic |

### LP optimizer (speedruns, oil, machine budgets)

Needs scipy: `pip install -e ".[lp]"`.

```sh
# min machines for target rates — handles multi-output recipes (oil + cracking)
factorio-bot optimize rates --targets petroleum-gas:45 --inputs crude-oil,water --tech all
# speedrun plan; default goal = rocket-silo (launch one rocket)
factorio-bot optimize research --labs 20
factorio-bot optimize research --goal chemical-science-pack --time 1800
```

`rates` treats every unlocked recipe as an LP column and minimizes total
machines (`--objective machines|power|raw`) subject to steady-state balance:
items may run a surplus, fluids must balance exactly (so heavy/light oil get
cracked, not voided). This covers what the blueprint solver can't — e.g. the
optimal advanced-oil + double-cracking mix.

`research` plans a run: prerequisite closure of the goal techs (trigger techs
at zero lab cost, infinite techs excluded), science-pack totals, lab count ↔
makespan (give `--time` or `--labs`), a cheapest-first/earliest-tier research
order with finish times, and an LP-sized pack factory with machine counts and
raw ore rates.

Parameters:

- `--tech`: `all`, `start`, `packs:red,green,...` (everything researchable with
  those science packs), or a comma-separated list of technology names (closed
  over prerequisites). Belt/inserter/machine/module tiers and available recipes
  all follow from it.
- `--inputs`: items/fluids delivered from outside the blueprint. Anything not
  craftable under the tech state (ores, fluids) is external automatically.
- `--modules none|prod|speed`, `--mode belts|bots`, `--max-row N`.

The blueprint prints to stdout; the plan (machine counts, external input rates,
warnings) prints to stderr. `--json` emits everything structured.

## Data

`factorio_bot/data/game-data.json` is distilled from the game's own
`data-raw-dump.json` (2.0.77). Regenerate after a game update:

```sh
factorio --dump-data   # then:
python tools/extract.py <write-dir>/script-output/data-raw-dump.json \
    factorio_bot/data/game-data.json
```

## Playing the game (`live/`)

The planner's output is only half the job: `live/` drives a real,
achievements-enabled Factorio through synthetic input and reads the world back
out of the process's own memory. On top of that, the speedrun engine compiles a
plan into a mission of individually verified actions and executes it — against
the real game, or against an offline model first:

### The run: one command, no arguments

```sh
./speedrun
```

(`python live/speedrun.py` is the same thing; the wrapper only enters a
nix-shell when the python on PATH lacks numpy, scipy or python-xlib.)

With no arguments it creates a fresh deterministic map, reads it through the
oracle (on a copy of the save), boots the real game as a child process on a
free private X display, attaches the sensors, compiles the whole mission
through the rocket launch (M10) from the inventory it actually reads, and
plays it under supervision: every step is verified by read-back, a failed step
is re-observed, repaired and retried within a budget, frozen sensors are
re-locked, and a dead game is restarted from its newest autosave with the
journal rolled back to it. It never touches `~/.factorio`.

Everything a run produces is in its run directory
(`~/.cache/factorio-bot/runs/run-<stamp>/`, or under `$FBOT_RUNS`):

| file | what |
|---|---|
| `run.log` | the progress log (`[progress]` lines: milestone, steps verified, recoveries, game tick) |
| `report.json` | the run report, rewritten as the run goes: milestones reached, steps verified/failed, every recovery, game ticks, where and why it stopped |
| `journal.jsonl` | one line per executed step with its checks and observed delta |
| `mission.json` | the compiled mission |

Every run is also **recorded** (`--no-video` turns it off) to
`~/Videos/factorio-speedrun/run-<stamp>/`: `run.mp4` (real time, H.264, 10 fps,
under ~500 MB per hour, with the run id, game tick, milestone and current step
burned in), `run.srt` (the same status lines) and a copy of `report.json`. `run.mp4` is
the only video: one real-time encode, no second pass. The recorder is a separate
process that can neither slow nor stop the run (`live/video.py`); retention is
by disk pressure: every run is kept until the disk holding the videos is over 90% used,
then the oldest go until it is at 85% (never the newest or the run in progress;
`python -m live.video prune --dry-run` shows what it would delete).

### Watching a run live, from a phone

The same frames also feed a second real-time output: a low-bitrate **HLS** stream
(480p, 10 fps, ~500 kbit/s, 2 s segments, a window of the last 6) that a phone's
browser plays in a plain `<video>` tag. It is "watch now", view-only and not an
archive (`run.mp4` is the archive); the playlist and segments are scratch files in
`<run dir>/stream/` and are deleted when the run ends. `live/stream.py` has the
ffmpeg command and a small static file server (its own niced process, one address,
three kinds of path: the page, `stream.m3u8`, `seg-N.ts`) that serves them on
`http://127.0.0.1:8097/` by default (or the LAN address set via `$FBOT_STREAM_BIND`
/ `--stream-bind`) while the run is going.

To watch from outside the LAN, open `https://fbot.<site host>` (the homelab-flux
`fbot-stream` app) on the phone, log in once with the Keycloak passkey, and the
page plays the stream: no app and no VNC client. Both `live/stream.py` (live
HLS) and `live/videoserve.py` (recorded MP4 archive) are unauthenticated plain
HTTP by design, so both default to loopback `127.0.0.1` and only accept IPv4
loopback or RFC 1918 private LAN addresses (refusing `0.0.0.0` and public IPs).
For LAN iPhone playback, configure the host's LAN IP explicitly via
`$FBOT_STREAM_BIND` / `--stream-bind` (live runs) and
`~/.config/factorio-bot/videoserve.env` (`FBOT_VIDEOSERVE_BIND=<lan-ip>`) or
`--bind <lan-ip>` with `deploy/videoserve.service` (recorded archive); never
port-forward `:8097` or `:10250` to the public internet. For interactive
control or takeover on the LAN use `live/vncview.py` instead.

| flag | effect |
|---|---|
| `--no-video` | no recording **and** no live view (the stream taps the recorder's capture) |
| `--no-stream` | record, but serve no live view |
| `--stream-bind ADDR` / `$FBOT_STREAM_BIND` | listen IPv4 loopback or RFC 1918 LAN address (default `127.0.0.1`) |
| `--stream-port N` | port (default `8097`; the cluster's EndpointSlice points here) |
| `--stream-allow CIDR` | repeatable; only serve clients in these networks (default: any that can reach the bind address - the cluster nodes' addresses are what the ingress connects from) |

A dead stream encoder, a port that is already taken or an address this host does not
have costs the run nothing: it is a `[stream]` line in the run log and the recording
carries on. The page loads `hls.js` (for Android/desktop browsers; iOS Safari plays
HLS natively) from jsDelivr, version-pinned with a Subresource Integrity hash: the
library is ~620 kB minified, which is not worth vendoring into this repo.

The run decides and verifies from **memory** - tick, pose, inventory, entities,
the open GUI and the stack on the cursor - and needs no OpenCV.
`--vision-check` (or `FBOT_VISION_CHECK=1`, with OpenCV installed) adds an
independent witness: `live/visioncheck.py` compares what memory says with what
the screen shows and counts agreements and disagreements in the report.

The exit status is 0 only if a rocket was launched, and "launched" is only
ever read from the game: `force.rockets_launched` in an autosave, dumped
through the oracle on a copy. Pressing the launch button is not evidence.
`./speedrun --workdir <run dir>` resumes a run from its newest autosave.

**How far it gets today** is recorded, run by run, in `live/PROGRESS.md`: a
table of the milestones with the run, game tick and video each was reached in,
the current blocker with its evidence, and what the next session should do.
In short: the default command plays the early game for real (first plates,
M2, on 2026-12-12); it does not reach a rocket launch yet.

### Other commands

```sh
python live/speedrun.py describe --through M3            # what it would do
python live/speedrun.py sim --through M10                # execute offline
python live/speedrun.py live --through M1 --workdir /tmp/run --mover
```

Design and status: `live/SPEEDRUN.md` (the engine), `live/DESIGN.md` (how the
bot touches the game), `live/ROADMAP.md` (what is measured, what is not),
`live/STATE.md` (the memory decode). The live parts need the X/numpy
environment:

```sh
nix-shell -p "python3.withPackages(p:[p.numpy p.scipy p.xlib p.pytest])" \
  --run 'python -m pytest -m game -q'
```

## Verification

`verify/` runs a generated blueprint inside real headless Factorio: it imports
the string, revives the ghosts, powers the grid, feeds the inputs from infinity
chests, runs thousands of ticks, and measures the output rate on the output
lane. `pytest -m game` runs it (needs the Factorio install path).

## Limitations (v1)

- Fluids are always external inputs *to a laid-out blueprint* (piped in at the
  edge); recipes that *produce* fluids are not placed — their outputs become
  external inputs with a warning (e.g. sulfuric acid for processing units).
  The LP optimizer does handle them, so the speedrun engine builds those
  stages as machine grids with their recipes set and records the missing pipe
  routing (`mission.meta["layout_gaps"]`).
- One fluid ingredient per recipe; up to 3 item ingredient types per recipe
  (2 with a fluid). Rarely-built recipes exceeding that are reported, not placed.
- No beacons yet; modules only inside machines.

## Development

```sh
python -m venv .venv && .venv/bin/pip install -e ".[lp]" pytest pytest-cov
.venv/bin/pytest -m "not game and not slow"   # unit tests
.venv/bin/pytest -m slow                      # whole missions in the model
ruff check . && ruff format --check . # lint/format (CI enforces)
```

On NixOS, pip's numpy/scipy wheels need `libstdc++.so.6` preloaded; drop a
`sitecustomize.py` into the venv's site-packages that `ctypes.CDLL`s it from a
`/nix/store/*-gcc-*-lib/lib/` path (or add a flake dev shell with
`python3.withPackages` instead).
