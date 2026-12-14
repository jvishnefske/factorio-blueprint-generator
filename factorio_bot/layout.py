"""Layout engine: turn a plan.Plan into placed blueprint entities.

Implements the DESIGN.md "Layout" sections (belts mode and bots mode).

Choices where DESIGN.md is ambiguous (simplest geometry that satisfies the
occupancy validator):

* Row offsets are literal from DESIGN.md: in a non-fluid block belt A is
  always at y0+1, so blocks with fewer than 3 belted items leave row y0+0
  empty rather than compacting upward.
* Furnaces carry no ``recipe`` field (Factorio rejects recipes on furnaces);
  the smelting recipe is implied by the belted ingredient.
* A stage's output belt carries exactly one item: the plan target if the
  stage produces it, else the single output consumed by a later stage.
  Stages with several consumed outputs raise LayoutError; byproducts are
  not belted.
* Horizontal tap / merge / fluid routes prefer plain belts or pipes over
  free tiles and fall back to underground hops over occupied tiles and over
  bus columns whose lane span covers the row (intermediate surfacing lands
  on whichever free tile the search finds - odd columns in practice).
* External lanes start at y = -2, two rows above the first block top (y=0).
* The target lane runs to bottom edge + 2.
* Lane columns follow DESIGN.md's x = -2, -4, ... but one extra column is
  skipped after every G lanes (G from the underground gap limits, see
  _lane_group_size): routes crossing many active lanes can only resurface
  where two adjacent tiles are free, so wide buses need these corridors.
* Bots mode, fluid stage: DESIGN.md's "requester row shifts up by the 2 pipe
  rows" cannot work with reach-1 inserters (they would drop onto the pipe
  run), so the requester chest sits three rows above the machines and a
  long-handed inserter in the stub row lifts over the pipe run, mirroring
  the belts-mode fluid pattern.  Bots mode splits rows on max_row only.
* Pole connectivity is verified with a union-find over wire reach; a repair
  pole is inserted at the midpoint of the closest disconnected pair when
  needed.  Roboports (bots mode flag) are placed down the left margin and
  are not themselves required to be pole-covered.
"""

from __future__ import annotations

import math
from collections import Counter
from dataclasses import dataclass, field
from typing import Any

from . import blueprint
from .blueprint import E, Entity, N, S, W
from .gamedata import GameData
from .plan import Kit, Plan, Stage


class LayoutError(Exception):
    """Raised when entities cannot be placed consistently."""


def _opp(direction: int) -> int:
    return (direction + 8) % 16


def inserter(kit: Kit, x: int, y: int, pick_from: str = "north", long: bool = False) -> Entity:
    """Inserter on tile (x, y) picking from the given side.

    Convention: in Factorio 2.0 blueprints an inserter's ``direction`` points
    at its PICKUP side - an inserter with direction 8 (south) picks from the
    south tile and drops to the north tile.  If in-game verification proves
    the convention flipped, change it HERE only.
    """
    if pick_from not in ("north", "south"):
        raise LayoutError(f"bad pick_from {pick_from!r}")
    name = kit.long_inserter if long else kit.inserter
    if name is None:
        raise LayoutError("layout requires a long-handed inserter but the kit has none")
    direction = N if pick_from == "north" else S
    return Entity(name, x + 0.5, y + 0.5, direction)


class _Placer:
    """Occupancy grid + entity list; every placement asserts tiles are free."""

    def __init__(self) -> None:
        self.grid: dict[tuple[int, int], Entity] = {}
        self.entities: list[Entity] = []

    def put(self, ent: Entity, tiles: list[tuple[int, int]], what: str = "") -> Entity:
        for t in tiles:
            if t in self.grid:
                raise LayoutError(
                    f"tile {t} occupied by {self.grid[t].name} while placing {ent.name} ({what})"
                )
        for t in tiles:
            self.grid[t] = ent
        self.entities.append(ent)
        return ent

    def tile(
        self,
        name: str,
        x: int,
        y: int,
        direction: int = 0,
        recipe: str | None = None,
        extra: dict[str, Any] | None = None,
        what: str = "",
    ) -> Entity:
        ent = Entity(name, x + 0.5, y + 0.5, direction, recipe, extra or {})
        return self.put(ent, [(x, y)], what)

    def add1(self, ent: Entity, what: str = "") -> Entity:
        """Place a prebuilt 1x1 entity (e.g. from inserter())."""
        return self.put(ent, [(int(ent.x - 0.5), int(ent.y - 0.5))], what)


@dataclass
class _Block:
    stage: Stage
    nmach: int
    frac: float
    y0: int
    w: int
    h: int
    items: list[tuple[str, float]]  # belted (item, rate for this block), rate-descending
    fluids: list[str]
    rows: dict[str, int]  # absolute row y per role
    gap_cols: list[int]
    out_item: str | None
    bottom: int
    chest_tiles: dict[str, list[tuple[int, int]]] = field(default_factory=dict)
    provider_tiles: list[tuple[int, int]] = field(default_factory=list)
    request_counts: dict[str, int] = field(default_factory=dict)


@dataclass
class _Lane:
    item: str
    x: int
    kind: str  # "belt" | "pipe"
    head: int = 0
    tail: int = 0
    taps: list[int] = field(default_factory=list)
    merges: list[int] = field(default_factory=list)
    own: set[tuple[int, int]] = field(default_factory=set)


_ROW_KEYS = ("A", "C", "B")  # input row per rate-sorted item index


def _block_rows_belts(y0: int, h: int, n_items: int, fluid: bool) -> dict[str, int]:
    rows: dict[str, int] = {}
    if fluid:
        if n_items >= 1:
            rows["A"] = y0 + 0
        rows["run"] = y0 + 1
        rows["north"] = y0 + 2  # stub row doubles as the north inserter/pole row
    else:
        if n_items >= 3:
            rows["B"] = y0 + 0
        if n_items >= 1:
            rows["A"] = y0 + 1
        rows["north"] = y0 + 2
    rows["mach"] = y0 + 3
    rows["south"] = y0 + 3 + h
    if n_items >= 2:
        rows["C"] = y0 + 4 + h
        rows["out"] = y0 + 5 + h
    else:
        rows["out"] = y0 + 4 + h
    return rows


def _block_rows_bots(y0: int, h: int, fluid: bool) -> dict[str, int]:
    rows: dict[str, int] = {"chest": y0}
    if fluid:
        rows["run"] = y0 + 1
        rows["north"] = y0 + 2
        rows["mach"] = y0 + 3
    else:
        rows["north"] = y0 + 1
        rows["mach"] = y0 + 2
    rows["south"] = rows["mach"] + h
    rows["provider"] = rows["south"] + 1
    return rows


def _stage_out_item(plan: Plan, st: Stage) -> str:
    if plan.target in st.outputs:
        return plan.target
    others: set[str] = set()
    for other in plan.stages:
        if other is not st:
            others |= set(other.inputs)
    cands = [o for o in st.outputs if o in others]
    if len(cands) == 1:
        return cands[0]
    if not cands:
        raise LayoutError(f"stage {st.recipe}: no output is the target or consumed downstream")
    raise LayoutError(f"stage {st.recipe}: multiple consumed outputs {sorted(cands)} unsupported")


def _chunk_sizes(st: Stage, flows: list[float], cap: float, max_row: int, belts: bool) -> list[int]:
    n = 1
    while n < st.machines:
        biggest = math.ceil(st.machines / n)
        ok = biggest <= max_row
        if ok and belts:
            frac = biggest / st.machines
            ok = all(f * frac <= cap + 1e-9 for f in flows)
        if ok:
            break
        n += 1
    return [st.machines // n + (1 if i < st.machines % n else 0) for i in range(n)]


def _make_blocks(gd: GameData, plan: Plan, max_row: int, mode: str) -> list[_Block]:
    kit = plan.kit
    blocks: list[_Block] = []
    y = 0
    for st in plan.stages:
        if st.machines <= 0:
            continue
        m = gd.machines.get(st.machine)
        if m is None:
            raise LayoutError(f"unknown machine {st.machine!r}")
        items = [(i, r) for i, r in st.inputs.items() if not gd.is_fluid(i)]
        if st.fuel:
            items.append((st.fuel, st.fuel_rate))
        items.sort(key=lambda p: (-p[1], p[0]))
        fluids = sorted(i for i in st.inputs if gd.is_fluid(i))
        if len(fluids) > 1:
            raise LayoutError(f"stage {st.recipe}: more than one fluid ingredient")
        if mode == "belts":
            if len(items) > 3:
                raise LayoutError(f"stage {st.recipe}: more than 3 belted item ingredients")
            if fluids and len(items) > 2:
                raise LayoutError(f"stage {st.recipe}: fluid stage allows at most 2 belted items")
            out_item = _stage_out_item(plan, st)
            out_rate = st.outputs.get(out_item, 0.0)
        else:
            out_item, out_rate = None, 0.0
        sizes = _chunk_sizes(
            st,
            [r for _, r in items] + [out_rate],
            kit.belt_items_per_sec,
            max_row,
            belts=(mode == "belts"),
        )
        for sz in sizes:
            frac = sz / st.machines
            if mode == "belts":
                rows = _block_rows_belts(y, m.height, len(items), bool(fluids))
                bottom = rows["out"]
            else:
                rows = _block_rows_bots(y, m.height, bool(fluids))
                bottom = rows["provider"]
            blocks.append(
                _Block(
                    stage=st,
                    nmach=sz,
                    frac=frac,
                    y0=y,
                    w=m.width,
                    h=m.height,
                    items=[(i, r * frac) for i, r in items],
                    fluids=fluids,
                    rows=rows,
                    gap_cols=[i * (m.width + 1) + m.width for i in range(sz)],
                    out_item=out_item,
                    bottom=bottom,
                )
            )
            y = bottom + 3  # 2 blank margin rows between blocks
    if not blocks:
        raise LayoutError("plan has no stages with machines")
    return blocks


def _machine_entity(gd: GameData, st: Stage, cx: float, cy: float) -> Entity:
    m = gd.machines[st.machine]
    recipe = None if m.kind == "furnace" else st.recipe
    extra = blueprint.module_request(st.modules) if st.modules else {}
    return Entity(st.machine, cx, cy, 0, recipe, extra)


def _input_port_cols(gd: GameData, st: Stage, base: int, w: int) -> list[int]:
    m = gd.machines[st.machine]
    ports = [p for p in m.fluid_ports if p.flow in ("input", "input-output") and p.dir == 0]
    if not ports:
        raise LayoutError(f"{st.machine} has no north-facing input fluid port")
    cols = []
    for p in ports:
        col = base + (w - 1) / 2 + p.x
        if col != int(col):
            raise LayoutError(f"{st.machine}: fluid port column {col} is not a tile column")
        cols.append(int(col))
    return cols


def _pole_tiles(gd: GameData, kit: Kit, x: int, y: int) -> tuple[Entity, list[tuple[int, int]]]:
    pd = gd.poles[kit.pole]
    w, h = pd["width"], pd["height"]
    ent = Entity(kit.pole, x + w / 2, y + h / 2)
    return ent, [(x + dx, y + dy) for dx in range(w) for dy in range(h)]


def _place_pole(placer: _Placer, gd: GameData, kit: Kit, x: int, y: int, what: str) -> None:
    ent, tiles = _pole_tiles(gd, kit, x, y)
    placer.put(ent, tiles, what)


def _cover_block(
    gd: GameData,
    placer: _Placer,
    kit: Kit,
    powered: list[tuple[int, int]],
    pole_rows: tuple[int, int],
) -> None:
    """Add poles on free inserter-row tiles until every powered tile is covered.

    The gap-column poles alone cannot reach the FIRST machine's westmost
    column(s) when the pole's supply radius is smaller than the machine pitch
    (there is no gap column west of machine 0), e.g. small poles with 3-wide
    machines or medium poles with 4-wide electromagnetic plants.  Extra poles
    go on free tiles (x >= 0) in the north/south inserter rows.
    """
    supply = gd.poles[kit.pole]["supply_area"]

    def covered(cx: float, cy: float) -> bool:
        return any(
            abs(e.x - cx) <= supply and abs(e.y - cy) <= supply
            for e in placer.entities
            if e.name == kit.pole
        )

    for tx, ty in sorted(set(powered)):
        cx, cy = tx + 0.5, ty + 0.5
        if covered(cx, cy):
            continue
        placed = False
        reach = math.ceil(supply)
        for gy in sorted(pole_rows, key=lambda r: abs(r - ty)):
            for dx in sorted(range(-reach, reach + 1), key=abs):
                gx = tx + dx
                if gx < 0:
                    continue  # x < 0 is bus territory (splitters, routes)
                ent, tiles = _pole_tiles(gd, kit, gx, gy)
                if any(t in placer.grid for t in tiles):
                    continue
                if abs(ent.x - cx) <= supply and abs(ent.y - cy) <= supply:
                    placer.put(ent, tiles, "coverage pole")
                    placed = True
                    break
            if placed:
                break
        if not placed:
            raise LayoutError(f"cannot cover tile ({tx},{ty}) with a {kit.pole}")


def _place_block_belts(
    gd: GameData, placer: _Placer, kit: Kit, blk: _Block
) -> list[tuple[int, int]]:
    st, w, h, rows, n = blk.stage, blk.w, blk.h, blk.rows, len(blk.items)
    powered: list[tuple[int, int]] = []
    a_cols: list[int] = []
    b_cols: list[int] = []
    c_cols: list[int] = []
    out_cols: list[int] = []
    for i in range(blk.nmach):
        base = i * (w + 1)
        ent = _machine_entity(gd, st, base + w / 2, rows["mach"] + h / 2)
        tiles = [(base + dx, rows["mach"] + dy) for dx in range(w) for dy in range(h)]
        placer.put(ent, tiles, f"machine {st.recipe}")
        powered += tiles

        if blk.fluids:
            pcols = _input_port_cols(gd, st, base, w)
            for col in pcols:
                placer.tile(kit.pipe, col, rows["north"], what=f"port stub {st.recipe}")
            if n >= 1:
                col = next((c for c in range(base, base + w) if c not in pcols), None)
                if col is None:
                    raise LayoutError(f"{st.machine}: no free column for the fluid-stage feeder")
                placer.add1(inserter(kit, col, rows["north"], "north", long=True), "feeder A")
                powered.append((col, rows["north"]))
                a_cols.append(col)
        else:
            if n >= 1:
                placer.add1(inserter(kit, base, rows["north"], "north"), "feeder A")
                powered.append((base, rows["north"]))
                a_cols.append(base)
            if n >= 3:
                col = base + w - 1
                if col == base:
                    raise LayoutError(f"{st.machine}: too narrow for 3 belted items")
                placer.add1(inserter(kit, col, rows["north"], "north", long=True), "feeder B")
                powered.append((col, rows["north"]))
                b_cols.append(col)

        if n >= 2:
            placer.add1(inserter(kit, base, rows["south"], "south"), "feeder C")
            powered.append((base, rows["south"]))
            c_cols.append(base)
        ocol = base + w - 1
        if n >= 2 and ocol == base:
            raise LayoutError(f"{st.machine}: too narrow for belt C plus the output inserter")
        placer.add1(inserter(kit, ocol, rows["south"], "north", long=(n >= 2)), "output ins")
        powered.append((ocol, rows["south"]))
        out_cols.append(ocol)

    span_end = (blk.nmach - 1) * (w + 1) + w  # exclusive machine-span end
    if a_cols:
        for x in range(0, max(a_cols) + 1):
            placer.tile(kit.belt, x, rows["A"], E, what="belt A")
    if b_cols:
        for x in range(0, max(b_cols) + 1):
            placer.tile(kit.belt, x, rows["B"], E, what="belt B")
    if c_cols:
        for x in range(0, max(c_cols) + 1):
            placer.tile(kit.belt, x, rows["C"], E, what="belt C")
    if blk.fluids:
        for x in range(0, span_end):
            placer.tile(kit.pipe, x, rows["run"], what="pipe run")
    for x in range(0, max(out_cols) + 1):
        placer.tile(kit.belt, x, rows["out"], W, what="output belt")

    for gx in blk.gap_cols:
        for gy in (rows["north"], rows["south"]):
            _place_pole(placer, gd, kit, gx, gy, "block pole")
    _place_pole(placer, gd, kit, blk.gap_cols[0], blk.y0 - 1, "margin pole")
    _cover_block(gd, placer, kit, powered, (rows["north"], rows["south"]))
    return powered


def _request_extra(counts: dict[str, int]) -> dict[str, Any]:
    return {
        "request_filters": {
            "sections": [
                {
                    "index": 1,
                    "filters": [
                        {
                            "index": i + 1,
                            "name": name,
                            "count": count,
                            "comparator": "=",
                            "quality": "normal",
                        }
                        for i, (name, count) in enumerate(sorted(counts.items()))
                    ],
                }
            ]
        }
    }


def _place_block_bots(
    gd: GameData, placer: _Placer, kit: Kit, blk: _Block
) -> list[tuple[int, int]]:
    if kit.requester_chest is None or kit.provider_chest is None:
        raise LayoutError("bots mode requires requester and provider chests in the kit")
    st, w, h, rows = blk.stage, blk.w, blk.h, blk.rows
    powered: list[tuple[int, int]] = []
    blk.request_counts = {
        item: max(1, math.ceil(30.0 * rate / blk.nmach)) for item, rate in blk.items
    }
    extra = _request_extra(blk.request_counts)
    for i in range(blk.nmach):
        base = i * (w + 1)
        ent = _machine_entity(gd, st, base + w / 2, rows["mach"] + h / 2)
        tiles = [(base + dx, rows["mach"] + dy) for dx in range(w) for dy in range(h)]
        placer.put(ent, tiles, f"machine {st.recipe}")
        powered += tiles

        if blk.fluids:
            pcols = _input_port_cols(gd, st, base, w)
            for col in pcols:
                placer.tile(kit.pipe, col, rows["north"], what=f"port stub {st.recipe}")
            ccol = next((c for c in range(base, base + w) if c not in pcols), None)
            if ccol is None:
                raise LayoutError(f"{st.machine}: no free column for the requester chest")
            if h < 2:
                raise LayoutError(f"{st.machine}: too short for the fluid bots pattern")
        else:
            ccol = base
        if blk.items:
            placer.tile(kit.requester_chest, ccol, rows["chest"], extra=dict(extra), what="req")
            for item, _ in blk.items:
                blk.chest_tiles.setdefault(item, []).append((ccol, rows["chest"]))
            placer.add1(
                inserter(kit, ccol, rows["north"], "north", long=bool(blk.fluids)), "chest feeder"
            )
            powered.append((ccol, rows["north"]))

        ocol = base + w - 1
        if blk.items and ocol == ccol and not blk.fluids:
            raise LayoutError(f"{st.machine}: too narrow for requester and provider columns")
        placer.add1(inserter(kit, ocol, rows["south"], "north"), "output ins")
        powered.append((ocol, rows["south"]))
        placer.tile(kit.provider_chest, ocol, rows["provider"], what="provider")
        blk.provider_tiles.append((ocol, rows["provider"]))

    if blk.fluids:
        for x in range(0, (blk.nmach - 1) * (w + 1) + w):
            placer.tile(kit.pipe, x, rows["run"], what="pipe run")

    for gx in blk.gap_cols:
        for gy in (rows["north"], rows["south"]):
            _place_pole(placer, gd, kit, gx, gy, "block pole")
    _place_pole(placer, gd, kit, blk.gap_cols[0], blk.y0 - 1, "margin pole")
    _cover_block(gd, placer, kit, powered, (rows["north"], rows["south"]))
    return powered


def _lane_group_size(kit: Kit) -> int:
    """Lanes per bus group before a break column is inserted.

    A route crossing the bus can only resurface where TWO adjacent tiles are
    free (underground exit + next entrance).  With lanes every 2 columns only
    isolated odd columns are free, so any crossing wider than one hop is
    geometrically impossible regardless of belt tier.  Skipping one extra
    column after every G lanes leaves a 3-wide free corridor to chain through;
    the worst hop between corridors spans 2G tiles, which must fit both the
    belt and pipe underground limits.
    """
    return max(1, min(kit.underground_max_gap, kit.pipe_to_ground_max_gap) // 2)


def _lane_x(kit: Kit, index: int) -> int:
    return -2 * (index + 1) - 2 * (index // _lane_group_size(kit))


def _make_lanes_belts(gd: GameData, plan: Plan, blocks: list[_Block], bottom: int) -> list[_Lane]:
    order = sorted(plan.external_inputs)
    for blk in blocks:
        if blk.out_item and blk.out_item not in order:
            order.append(blk.out_item)
    if plan.target not in order:
        raise LayoutError(f"no stage produces the target {plan.target!r}")
    lanes = {
        item: _Lane(item=item, x=_lane_x(plan.kit, i), kind="pipe" if gd.is_fluid(item) else "belt")
        for i, item in enumerate(order)
    }
    for blk in blocks:
        for idx, (item, _rate) in enumerate(blk.items):
            if item not in lanes:
                raise LayoutError(f"stage {blk.stage.recipe}: input {item!r} has no bus lane")
            lanes[item].taps.append(blk.rows[_ROW_KEYS[idx]])
        for fl in blk.fluids:
            if fl not in lanes:
                raise LayoutError(f"stage {blk.stage.recipe}: fluid {fl!r} has no bus lane")
            lanes[fl].taps.append(blk.rows["run"])
        if blk.out_item:
            lanes[blk.out_item].merges.append(blk.rows["out"])
    for ln in lanes.values():
        ln.head = min(ln.merges) if ln.merges else -2
        if ln.item == plan.target:
            ln.tail = bottom + 2
        else:
            ln.tail = max(ln.taps) if ln.taps else ln.head
    return [lanes[item] for item in order]


def _make_lanes_bots(gd: GameData, plan: Plan, blocks: list[_Block]) -> list[_Lane]:
    fluids = sorted(i for i in plan.external_inputs if gd.is_fluid(i))
    lanes = {f: _Lane(item=f, x=_lane_x(plan.kit, k), kind="pipe") for k, f in enumerate(fluids)}
    for blk in blocks:
        for fl in blk.fluids:
            if fl not in lanes:
                raise LayoutError(f"stage {blk.stage.recipe}: fluid {fl!r} has no bus lane")
            lanes[fl].taps.append(blk.rows["run"])
    for ln in lanes.values():
        ln.head = -2
        ln.tail = max(ln.taps) if ln.taps else ln.head
    return [lanes[f] for f in fluids]


def _plan_route(blocked, x_from: int, x_to: int, step: int, max_gap: int):
    """Surface/underground piece chain from x_from to x_to along one row.

    Returns [(x, kind)] with kind in {"surf", "in", "out"}, or None.  A
    surface piece must sit on every unblocked travelled tile; "in"/"out"
    pairs jump over blocked tiles with at most max_gap tiles between ends.
    """
    fail: set[int] = set()

    def solve(pos: int):
        if (x_to - pos) * step < 0 or blocked(pos) or pos in fail:
            return None
        if pos == x_to:
            return [(pos, "surf")]
        rest = solve(pos + step)
        if rest is not None:
            return [(pos, "surf")] + rest
        for k in range(max_gap + 1, 1, -1):
            exit_x = pos + k * step
            if (x_to - exit_x) * step < 0 or blocked(exit_x):
                continue
            if exit_x == x_to:
                return [(pos, "in"), (exit_x, "out")]
            rest = solve(exit_x + step)
            if rest is not None:
                return [(pos, "in"), (exit_x, "out")] + rest
        fail.add(pos)
        return None

    return solve(x_from)


def _lay_route(
    placer: _Placer,
    kit: Kit,
    lanes: list[_Lane],
    y: int,
    x_from: int,
    x_to: int,
    kind: str,
    east: bool,
    what: str,
) -> None:
    step = 1 if east else -1
    if (x_to - x_from) * step < 0:
        raise LayoutError(f"route direction mismatch at row {y}")
    flow = E if east else W
    max_gap = kit.underground_max_gap if kind == "belt" else kit.pipe_to_ground_max_gap
    spans = {ln.x: (ln.head, ln.tail) for ln in lanes}
    pipe_spans = {ln.x: (ln.head, ln.tail) for ln in lanes if ln.kind == "pipe"}

    def blocked(x: int) -> bool:
        if (x, y) in placer.grid:
            return True
        sp = spans.get(x)
        if sp is not None and sp[0] <= y <= sp[1]:
            return True
        if kind == "pipe":
            # never lay a surface pipe vertically adjacent to a foreign pipe lane
            sp = pipe_spans.get(x)
            if sp is not None and sp[0] - 1 <= y <= sp[1] + 1:
                return True
        return False

    pieces = _plan_route(blocked, x_from, x_to, step, max_gap)
    if pieces is None:
        raise LayoutError(f"cannot route {kind} ({what}) at row {y} from x={x_from} to x={x_to}")
    for x, p in pieces:
        if kind == "belt":
            if p == "surf":
                placer.tile(kit.belt, x, y, flow, what=what)
            else:
                placer.tile(
                    kit.underground,
                    x,
                    y,
                    flow,
                    extra={"type": "input" if p == "in" else "output"},
                    what=what,
                )
        elif p == "surf":
            placer.tile(kit.pipe, x, y, what=what)
        else:
            # pipe-to-ground faces the side with its surface connection:
            # the entrance of an eastward run surface-connects west (W=12),
            # its partner surface-connects east (E=4).
            placer.tile(kit.pipe_to_ground, x, y, _opp(flow) if p == "in" else flow, what=what)


def _place_bus(gd: GameData, placer: _Placer, kit: Kit, lanes: list[_Lane]) -> None:
    # Phase 1: splitters and curve belts (fixed positions, before any routing).
    for ln in lanes:
        if ln.kind != "belt":
            continue
        rows = sorted(ln.taps)
        for i, y in enumerate(rows):
            if i < len(rows) - 1:
                ent = Entity(kit.splitter, ln.x + 1.0, (y - 1) + 0.5, S)
                placer.put(ent, [(ln.x, y - 1), (ln.x + 1, y - 1)], f"tap splitter {ln.item}")
                ln.own.add((ln.x, y - 1))
            else:
                placer.tile(kit.belt, ln.x, y, E, what=f"tap curve {ln.item}")
                ln.own.add((ln.x, y))
    # Phase 2: horizontal routes (east taps, west merges).
    for ln in lanes:
        for y in sorted(ln.taps):
            _lay_route(placer, kit, lanes, y, ln.x + 1, -1, ln.kind, True, f"tap {ln.item}")
        for y in sorted(ln.merges):
            _lay_route(placer, kit, lanes, y, -1, ln.x + 1, ln.kind, False, f"merge {ln.item}")
    # Phase 3: fill the vertical lanes.
    for ln in lanes:
        for y in range(ln.head, ln.tail + 1):
            t = (ln.x, y)
            if t in placer.grid:
                if t in ln.own:
                    continue
                raise LayoutError(f"lane {ln.item} blocked at {t} by {placer.grid[t].name}")
            if ln.kind == "belt":
                placer.tile(kit.belt, ln.x, y, S, what=f"lane {ln.item}")
            else:
                placer.tile(kit.pipe, ln.x, y, what=f"lane {ln.item}")


def _components(centers: list[tuple[float, float]], reach: float) -> list[set[int]]:
    parent = list(range(len(centers)))

    def find(a: int) -> int:
        while parent[a] != a:
            parent[a] = parent[parent[a]]
            a = parent[a]
        return a

    for i in range(len(centers)):
        for j in range(i + 1, len(centers)):
            dx = centers[i][0] - centers[j][0]
            dy = centers[i][1] - centers[j][1]
            if math.hypot(dx, dy) <= reach + 1e-9:
                parent[find(i)] = find(j)
    comps: dict[int, set[int]] = {}
    for i in range(len(centers)):
        comps.setdefault(find(i), set()).add(i)
    return list(comps.values())


def _check_power(gd: GameData, placer: _Placer, kit: Kit, powered: list[tuple[int, int]]) -> None:
    pd = gd.poles[kit.pole]
    supply, reach = pd["supply_area"], pd["wire_reach"]

    def centers() -> list[tuple[float, float]]:
        return [(e.x, e.y) for e in placer.entities if e.name == kit.pole]

    poles = centers()
    if not poles:
        if powered:
            raise LayoutError("no poles placed but powered tiles exist")
        return
    for tx, ty in set(powered):
        cx, cy = tx + 0.5, ty + 0.5
        if not any(abs(px - cx) <= supply and abs(py - cy) <= supply for px, py in poles):
            raise LayoutError(f"tile ({tx},{ty}) is outside every {kit.pole} supply area")
    for _ in range(32):
        comps = _components(poles, reach)
        if len(comps) == 1:
            return
        first = comps[0]
        best: tuple[float, int, int] | None = None
        for i in first:
            for j in range(len(poles)):
                if j in first:
                    continue
                d = math.hypot(poles[i][0] - poles[j][0], poles[i][1] - poles[j][1])
                if best is None or d < best[0]:
                    best = (d, i, j)
        if best is None:
            break
        _, i, j = best
        mx = int((poles[i][0] + poles[j][0]) / 2)
        my = int((poles[i][1] + poles[j][1]) / 2)
        placed = False
        for dy in range(-2, 3):
            for dx in range(-2, 3):
                ent, tiles = _pole_tiles(gd, kit, mx + dx, my + dy)
                if all(t not in placer.grid for t in tiles):
                    placer.put(ent, tiles, "link pole")
                    placed = True
                    break
            if placed:
                break
        if not placed:
            raise LayoutError("pole networks disconnected and no free tile for a link pole")
        poles = centers()
    raise LayoutError("could not connect pole networks within wire reach")


def _place_roboports(gd: GameData, placer: _Placer, blocks: list[_Block]) -> None:
    if "roboport" not in gd.item_for_entity:
        raise LayoutError("roboport is not a placeable entity in the game data")
    min_x = min((t[0] for t in placer.grid), default=0)
    rx = min_x - 6  # 4 wide with a 2-tile gap to everything else
    top, bottom = 0, max(blk.bottom for blk in blocks)
    for y in range(top, bottom + 1, 40):
        ent = Entity("roboport", rx + 2.0, y + 2.0)
        tiles = [(rx + dx, y + dy) for dx in range(4) for dy in range(4)]
        placer.put(ent, tiles, "roboport")


# --- validation -------------------------------------------------------------

_EXTRA_FOOTPRINTS = {"roboport": (4, 4)}


def _footprint(gd: GameData, ent: Entity) -> tuple[int, int]:
    if ent.name in gd.machines:
        m = gd.machines[ent.name]
        return m.width, m.height
    if ent.name in gd.splitters:
        return (2, 1) if ent.direction % 8 == 0 else (1, 2)
    if ent.name in gd.poles:
        pd = gd.poles[ent.name]
        return pd["width"], pd["height"]
    if ent.name in _EXTRA_FOOTPRINTS:
        return _EXTRA_FOOTPRINTS[ent.name]
    return (1, 1)


def _tiles(gd: GameData, ent: Entity) -> list[tuple[int, int]]:
    w, h = _footprint(gd, ent)
    x0, y0 = ent.x - w / 2, ent.y - h / 2
    if abs(x0 - round(x0)) > 1e-9 or abs(y0 - round(y0)) > 1e-9:
        raise LayoutError(
            f"{ent.name} at ({ent.x},{ent.y}) is misaligned for its {w}x{h} footprint"
        )
    xi, yi = round(x0), round(y0)
    return [(xi + dx, yi + dy) for dx in range(w) for dy in range(h)]


def validate(entities: list[Entity], gd: GameData) -> None:
    """Recheck footprints, overlaps, entity names, and machine recipes."""
    pipe_names = set(gd.pipes.get("pipe", {})) | set(gd.pipes.get("pipe_to_ground", {}))
    known = (
        set(gd.belts)
        | set(gd.undergrounds)
        | set(gd.splitters)
        | set(gd.inserters)
        | set(gd.poles)
        | set(gd.chests)
        | pipe_names
    )
    grid: dict[tuple[int, int], str] = {}
    for ent in entities:
        if (
            ent.name not in gd.machines
            and ent.name not in known
            and (ent.name not in gd.item_for_entity)
        ):
            raise LayoutError(f"entity {ent.name!r} is not a known buildable entity")
        for t in _tiles(gd, ent):
            if t in grid:
                raise LayoutError(f"tile overlap at {t}: {grid[t]} vs {ent.name}")
            grid[t] = ent.name
        if ent.name in gd.machines:
            m = gd.machines[ent.name]
            if ent.recipe is not None:
                rec = gd.recipes.get(ent.recipe)
                if rec is None or rec.category not in m.categories:
                    raise LayoutError(f"{ent.name} cannot craft {ent.recipe!r}")
            elif m.kind != "furnace":
                raise LayoutError(f"{ent.name} has no recipe")


# --- public layout entry points ---------------------------------------------


def _layout_belts(gd: GameData, plan: Plan, max_row: int):
    kit = plan.kit
    placer = _Placer()
    blocks = _make_blocks(gd, plan, max_row, "belts")
    powered: list[tuple[int, int]] = []
    for blk in blocks:
        powered += _place_block_belts(gd, placer, kit, blk)
    bottom = max(blk.bottom for blk in blocks)
    lanes = _make_lanes_belts(gd, plan, blocks, bottom)
    _place_bus(gd, placer, kit, lanes)
    _check_power(gd, placer, kit, powered)
    validate(placer.entities, gd)

    io: dict[str, Any] = {"inputs": {}, "output": None}
    by_item = {ln.item: ln for ln in lanes}
    for item in sorted(plan.external_inputs):
        ln = by_item[item]
        io["inputs"][item] = {"kind": ln.kind, "tile": [ln.x, ln.head]}
    tln = by_item[plan.target]
    io["output"] = {"item": plan.target, "kind": tln.kind, "tile": [tln.x, tln.tail]}
    return placer.entities, io


def _layout_bots(gd: GameData, plan: Plan, max_row: int, roboports: bool):
    kit = plan.kit
    placer = _Placer()
    blocks = _make_blocks(gd, plan, max_row, "bots")
    powered: list[tuple[int, int]] = []
    for blk in blocks:
        powered += _place_block_bots(gd, placer, kit, blk)
    lanes = _make_lanes_bots(gd, plan, blocks)
    _place_bus(gd, placer, kit, lanes)
    _check_power(gd, placer, kit, powered)
    if roboports:
        _place_roboports(gd, placer, blocks)
    validate(placer.entities, gd)

    io: dict[str, Any] = {"inputs": {}, "output": None}
    pipe_lanes = {ln.item: ln for ln in lanes}
    for item in sorted(plan.external_inputs):
        if item in pipe_lanes:
            ln = pipe_lanes[item]
            io["inputs"][item] = {"kind": "pipe", "tile": [ln.x, ln.head]}
            continue
        chests: list[list[int]] = []
        count = 0
        for blk in blocks:
            for t in blk.chest_tiles.get(item, ()):
                chests.append([t[0], t[1]])
            count = max(count, blk.request_counts.get(item, 0))
        io["inputs"][item] = {"kind": "requester", "chests": chests, "count_per_chest": count}
    out_chests = [
        [t[0], t[1]]
        for blk in blocks
        if plan.target in blk.stage.outputs
        for t in blk.provider_tiles
    ]
    if not out_chests:
        raise LayoutError(f"no stage produces the target {plan.target!r}")
    io["output"] = {"item": plan.target, "kind": "provider", "chests": out_chests}
    return placer.entities, io


def layout_belts(gd: GameData, plan: Plan, max_row: int = 12) -> list[Entity]:
    """Belts-mode layout per DESIGN.md; returns validated entities."""
    entities, _ = _layout_belts(gd, plan, max_row)
    return entities


def layout_belts_io(gd: GameData, plan: Plan, max_row: int = 12):
    """Like :func:`layout_belts`, plus the lanes' ports: ``{"inputs": {item:
    {"kind", "tile"}}, "output": {"item", "kind", "tile"}}`` (lanes run south;
    an input lane's head is its top tile, the output lane's tail its bottom)."""
    return _layout_belts(gd, plan, max_row)


def layout_bots(
    gd: GameData, plan: Plan, roboports: bool = False, max_row: int = 12
) -> list[Entity]:
    """Bots-mode layout per DESIGN.md; returns validated entities."""
    entities, _ = _layout_bots(gd, plan, max_row, roboports)
    return entities


def build_blueprint(gd: GameData, plan: Plan, mode: str = "belts", **kw):
    """Lay out the plan and encode it; returns (blueprint string, report dict)."""
    max_row = kw.pop("max_row", 12)
    if mode == "belts":
        entities, io = _layout_belts(gd, plan, max_row)
    elif mode == "bots":
        entities, io = _layout_bots(gd, plan, max_row, kw.pop("roboports", False))
    else:
        raise LayoutError(f"unknown layout mode {mode!r}")
    if kw:
        raise LayoutError(f"unknown build_blueprint arguments {sorted(kw)}")
    label = f"{plan.target} x{plan.rate:g}/s"
    icons = [plan.target] if plan.target in gd.items else []
    encoded = blueprint.encode(blueprint.assemble(entities, label, icons))
    tiles = [t for ent in entities for t in _tiles(gd, ent)]
    xs = [t[0] for t in tiles]
    ys = [t[1] for t in tiles]
    report = {
        "footprint": [max(xs) - min(xs) + 1, max(ys) - min(ys) + 1],
        "counts": dict(Counter(ent.name for ent in entities)),
        "io": io,
        "label": label,
    }
    return encoded, report
