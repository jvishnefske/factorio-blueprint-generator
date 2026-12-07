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

## Verification

`verify/` runs a generated blueprint inside real headless Factorio: it imports
the string, revives the ghosts, powers the grid, feeds the inputs from infinity
chests, runs thousands of ticks, and measures the output rate on the output
lane. `pytest -m game` runs it (needs the Factorio install path).

## Limitations (v1)

- Fluids are always external inputs (piped in at the blueprint edge); recipes
  that *produce* fluids are not placed — their outputs become external inputs
  with a warning (e.g. sulfuric acid for processing units).
- One fluid ingredient per recipe; up to 3 item ingredient types per recipe
  (2 with a fluid). Rarely-built recipes exceeding that are reported, not placed.
- No beacons yet; modules only inside machines.

## Development

```sh
python -m venv .venv && .venv/bin/pip install -e . pytest pytest-cov
.venv/bin/pytest -m "not game"        # unit tests
ruff check . && ruff format --check . # lint/format (CI enforces)
```
