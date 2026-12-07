# factorio-bot design

Parametric generator of Factorio (Space Age 2.0.77) production blueprints.
Pipeline: `gamedata` → `techstate` (what's unlocked) → `solver` (Plan) → `layout` (entities) → `blueprint` (string).

Coordinates: tiles, +x east, +y south. Blueprint entity positions are entity centers
(a 3x3 at top-left tile (tx,ty) → center (tx+1.5, ty+1.5)). Directions: 0=N 4=E 8=S 12=W.
An entity "faces" the direction it was placed with; inserters DROP on their facing side and
pick up on the opposite side (reach 1, long-handed reach 2 on both sides).

## Tech state (techstate.py)

`TechState.from_spec(gd, spec)`:
- `"all"`: every tech researched. `"start"`: nothing researched.
- `"packs:automation-science-pack,logistic-science-pack"`: all techs whose research unit
  uses only the listed packs (transitively consistent with prerequisites). Accept friendly
  aliases red/green/military/blue/purple/yellow/white/space for the vanilla packs.
- otherwise: comma-separated tech names, auto-closed over prerequisites.

Derived:
- `unlocked_recipes`: recipes enabled at start + unlocked by researched techs (minus hidden).
- An entity is *buildable* if some unlocked recipe produces an item whose `place_result` is it.
- `kit()` → `plan.Kit`: best buildable belt tier (+ matching underground/splitter by speed),
  fastest buildable electric inserter (prefer bulk over fast over basic; stack counts too),
  `long-handed-inserter` if buildable else None, pole preference medium > small > substation > big,
  pipe + pipe-to-ground, requester/passive-provider chests if buildable else None.

## Solver (solver.py)

`solve(gd, tech, target, rate, inputs=frozenset(), modules="none"|"prod"|"speed", machine_overrides={}) -> Plan`

Demand propagation from `target @ rate`:
- An item is **external** (becomes `Plan.external_inputs`) if: listed in `inputs`; or a fluid
  (v1: fluids are never produced in-blueprint); or no unlocked recipe produces it; or its only
  recipes are **unplaceable** (then also append a warning naming the recipe and why).
- Recipe choice for an item: among unlocked, non-hidden, non-recycling producers, prefer
  placeable ones, then recipes whose primary result is the item, then fewest ingredients.
- **Placeable** means: an unlocked buildable machine crafts its category; ≤1 fluid ingredient;
  no fluid results; item ingredient types ≤3 without fluid, ≤2 with fluid (+1 extra slot used
  by fuel if the chosen machine is a burner); if a fluid ingredient exists, the machine must
  have a north-facing (`dir==0`) input fluid port on its top edge.
- Machine choice per category: buildable machines crafting the category; prefer electric over
  burner, then highest crafting_speed, then more module slots. `machine_overrides`
  maps recipe→machine name to force a choice.
- Modules: fill `module_slots` with the best unlocked module of the requested kind.
  Productivity only if `recipe.allow_productivity` and machine allows the effect (else fall
  back to speed if allowed, else none). Effects: speed_mult = 1+Σspeed (floor 0.2),
  prod_mult = 1+Σproductivity. crafts/sec/machine = machine.speed*speed_mult/recipe.energy.
  Outputs get ×prod_mult except `ignored_by_productivity` amounts.
- Burner machines: fuel = coal (external input); fuel_rate = energy_usage_W/ fuel_value_J
  × machines (approx; energy_usage is in game-data).
- Merge all demand for the same recipe into one Stage. Multi-output recipes credit
  by-products against other demand; leftovers go to `Plan.byproducts`.
- Cycles: break by treating the re-entered item as external + warning.
- Stage order in `Plan.stages`: topological, producers before their consumers.
- Warn when per-machine item flow exceeds a rough inserter throughput estimate
  (cycles/sec ≈ 60/(2*ceil(0.5/rotation_speed)) × hand size, hand size 1 (3 for bulk)).

## Layout (layout.py) — belts mode

Machines of each stage sit in horizontal rows, stages stacked north→south in Plan order
(producers above consumers). Machine region is x ≥ 0; the **bus** (vertical belt/pipe runs,
one item per run) lives at x < 0. Between consecutive stage blocks: 2 blank margin rows.

Per stage, machines of width w, height h, placed with **pitch w+1** (one gap column between
machines, used for poles). Machine i occupies columns [i*(w+1), i*(w+1)+w).
All machines face north. Row budget per stage block (y0 = block top):

Non-fluid stage (ingredient item types ≤3, one item per belt — never mix items on a belt):
```
y0+0: belt B  (item 3; needs long-handed inserter)        [only if ≥3 item types]
y0+1: belt A  (item 1)                                     [if ≥1]
y0+2: north inserter row: per machine, normal inserter facing S over a machine column
      (picks A, drops machine top row), long inserter facing S on another machine column
      (picks B). Poles on gap columns.
y0+3 .. y0+2+h: machines
y0+3+h: south row: normal inserter facing N (picks belt C at y0+4+h, drops machine bottom
      row) on one machine column [only if item 2 exists]; output inserter facing S on
      another machine column — normal (picks machine bottom row, drops y0+4+h) when no
      belt C, else LONG (picks machine row y0+1+h, drops output belt y0+5+h). Poles on gaps.
y0+4+h: belt C (item 2)  [if ≥2 item types; else this row is the output belt]
y0+5+h: output belt (flows west)
```
Choose belt assignment by rate: item1 (A) = highest rate. Fuel for burner machines is just
another belted item. If only 1 item type: use A only, output inserter normal, output belt at
y0+4+h.

Fluid stage (exactly 1 fluid, ≤2 item types, requires long-handed inserter):
```
y0+0: belt A (item 1) [if any]
y0+1: pipe run — plain pipes across the full machine span, fed from the fluid's bus pipe
      column via underground pipe
y0+2: stub row: plain pipe on each machine's fluid-port column (connects run above to the
      machine port below); LONG inserter facing S on a different machine column (picks A at
      y0+0, drops machine row y0+4). Poles on gap columns.
y0+3 .. y0+2+h: machines (north-facing; input port must be top-edge north-facing)
y0+3+h: south row as above (belt C for item 2, output inserter normal/long accordingly)
y0+4+h: belt C [if item 2]
y0+5+h: output belt
```

Belt capacity: a belt carries one item at ≤ kit.belt_items_per_sec. If a stage's input or
output flow exceeds capacity, or machines exceed `max_row` (default 12), split the stage into
several rows (stacked blocks, same recipe), dividing machines and flows.

### Bus

Each transported item (externals + every inter-stage intermediate) gets a vertical lane west
of x=0: belts flow SOUTH; fluids get pipe columns. Columns at x = -2, -4, -6, … (odd columns
are working space for splitters/crossings). Lane span: from its source (top edge for
externals; producing stage's output row for intermediates) to its last consumer (bottom edge
for the target item).

- Consumer tap at input-belt row y, bus column xc, with more consumers further south:
  splitter facing S at centers (xc+0.5?, …) occupying (xc, y-1) and (xc+1, y-1); below its
  right half, belt EAST at (xc+1, y); then underground-belt hops east (entrance facing E,
  exit facing E, surfacing where needed to respect max gap, using odd columns) to x=-1, then
  belt(s) east into the stage's input belt row starting at x=0 … actually the input belt row
  IS row y: its westmost tile is the arrival point; machines' inserters sit further east.
  Last consumer: no splitter — curve the lane itself: belt at (xc, y) facing EAST, then the
  same eastward route.
- Producer merge: stage output belt flows west along its row to x=-1, underground hops west
  across intervening columns, then a south-facing belt at (xo, y) starts (or side-loads into)
  the item's bus column xo.
- Fluid tap: T off the pipe column with a plain pipe, then pipe-to-ground pair(s) east
  (entrance surface-connects west, exit surface-connects east) over to x=0 to meet the
  stage's pipe run row. Chain over odd columns when the span exceeds max underground length.
- External input lanes start at the blueprint's top edge; the target item's lane runs to the
  bottom edge.

### Power

Poles (kit.pole) on gap columns in the north and south inserter rows of every block, spaced
within supply radius so every inserter and machine tile is covered; also one pole per stage
block in the top margin row aligned with a gap column so consecutive stages' networks connect
(wire reach ≥ vertical gap). Maintain a global occupancy grid; placing anything on an
occupied tile raises LayoutError (this is the collision safety net).

## Layout — bots mode (logistics)

Per stage: requester chests north (one per machine on a machine column), inserter S below
each chest; machines; inserter N → passive provider chest south. Requester chest requests
~30s of each item ingredient at stage rate (per machine). Fluids still use the pipe-run
pattern (machines keep facing north; requester row shifts up by the 2 pipe rows). No belts,
no bus except fluid pipe columns. Poles as in belts mode. Optional roboports down the left
margin (flag), else none.

## Output

`generate(...) -> (bp_string, Plan, report)` assembles entities, bus, poles; blueprint label
`"<target> x<rate>/s"`, icon = target item. `blueprint.decode` must round-trip. Entities must
pass the occupancy check and all belts/pipes referenced must be buildable under the tech
state.

## Verification (verify/)

Headless factorio (nix store binary, isolated write-dir) runs a scenario whose control.lua:
imports a blueprint string, builds it as ghosts, revives them, powers the grid with an
electric-energy-interface + substation, feeds each external input lane head from infinity
chests (via loaders or fast inserters), inserts coal into burners, runs N ticks, counts
output items arriving at the target lane's end into a steel chest, writes JSON results via
helpers.write_file. The runner (verify/run.py) assembles the scenario, launches
`factorio --start-server-load-scenario`, polls for the result file, kills the server, and
reports measured items/sec vs expected.
