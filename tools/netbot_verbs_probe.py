"""Send the verbs of live/LAN_VERBS.md with live/netclient.py and check the server did them.

``tools/netcap_verbs.py`` captured what the real GUI client sends. This is the other
half: a protocol-only NetClient sends the same actions with ``NetClient.act`` (the
snippets in LAN_VERBS.md) to a pristine server on a private port, and every effect is
read back from the SERVER process's memory (inventory counts, entities, direction).
The three layouts netproto.py lacks (CursorTransfer, CursorSplit, Build) are added to
``ACTION_LAYOUTS`` here exactly as LAN_VERBS.md proposes.

    PYTHONPATH=. python tools/netbot_verbs_probe.py --port 34314
"""

from __future__ import annotations

import argparse
import json
import math
import struct
import sys
import time
from pathlib import Path

from factorio_bot.safepath import SCRATCH_ROOT, confined
from live import netproto as P
from live.netclient import NetClient
from live.netserver import PristineServer
from live.servermem import (
    CHARACTER_MAIN_INV_OFF,
    INV_SLOTS_OFF,
    ITEM_STACK_BYTES,
    SYM_ITEM_INDEX,
    SYM_RECIPE_INDEX,
    ServerMemory,
    _proto_name,
    prototype_ids,
    vtable_ptr,
)

ROOT = Path.home() / ".hermes" / "cache" / "scratch" / "fbot-lan" / "capverbs"

# -- what LAN_VERBS.md proposes for netproto.ACTION_LAYOUTS ---------------------------------
# item_loc = (item, quality, u64, kind, (inventory, slot), source): netproto's existing kind.
P.ACTION_LAYOUTS[P.ACTION["CursorTransfer"]] = ("item_loc",)
P.ACTION_LAYOUTS[P.ACTION["CursorSplit"]] = ("item_loc",)
#: Build: x, y (tiles * 256), direction, flag (0), extra (0), options (0x10 as the GUI sends it).
P.ACTION_LAYOUTS[P.ACTION["Build"]] = ("i32", "i32", "u8", "u8", "u8", "u8")

PLAYER_INV = 1  # RelativeItemStackLocation source: the player's own inventories
OPENED = 4  # ... the entity whose GUI is open
NORMAL = 1  # quality id of "normal"


def loc(item: int, slot: int, source: int = PLAYER_INV, inventory: int = 1) -> tuple:
    """A ClientItemStackLocation as netproto's ``item_loc`` field takes it."""
    quality = NORMAL if item else None
    return (item, quality, 0, 0, (inventory, slot), source)


def fx(v: float) -> int:
    return round(v * 256)


class Probe:
    def __init__(self, port: int):
        self.server = PristineServer(
            root=ROOT, name=time.strftime("probe-%Y%m%d-%H%M%S"), port=port, bind="127.0.0.1"
        )
        self.report: list[dict] = []
        self.mem: ServerMemory
        self.client: NetClient
        self.char = 0
        self.items: dict[str, int] = {}
        self.recipes: dict[str, int] = {}

    # -- eyes --------------------------------------------------------------------------------
    def slots(self) -> list[tuple[str, int]]:
        names = {v: k for k, v in self.items.items()}
        inv = self.char + CHARACTER_MAIN_INV_OFF
        (arr,) = struct.unpack("<Q", self.mem.read(inv + INV_SLOTS_OFF, 8))
        (n,) = struct.unpack("<Q", self.mem.read(arr - 8, 8))
        raw = self.mem.read(arr, n * ITEM_STACK_BYTES)
        out = []
        for off in range(0, len(raw), ITEM_STACK_BYTES):
            count, item = struct.unpack_from("<IH", raw, off)
            out.append((names.get(item, str(item)), count) if item and count else ("", 0))
        return out

    def count(self, item: str) -> int:
        return sum(c for n, c in self.slots() if n == item)

    def slot(self, item: str) -> int:
        return [n for n, _c in self.slots()].index(item)

    def pos(self) -> tuple[float, float]:
        p = self.mem.position(self.char)
        assert p is not None
        return p

    def entities(self, vtable: str, name: str) -> list[tuple[int, float, float]]:
        out = []
        for a, x, y in self.mem.entities(vtable_ptr(self.mem.pid, vtable)):
            (proto,) = struct.unpack("<Q", self.mem.read(a + 0x48, 8))
            if _proto_name(self.mem, proto) == name:
                out.append((a, x, y))
        return out

    def direction(self, addr: int) -> int:
        return self.mem.read(addr + 0x118, 1)[0]

    # -- hands -------------------------------------------------------------------------------
    def act(self, name: str, *data, wait: float = 0.5) -> None:
        self.client.act(P.ACTION[name], tuple(data))
        time.sleep(wait)

    def check(self, what: str, ok: bool, **kw) -> bool:
        self.report.append({"what": what, "ok": bool(ok), **kw})
        print(("PASS " if ok else "FAIL ") + what, kw if kw else "", flush=True)
        return bool(ok)

    def walk_to(self, tx: float, ty: float, stop: float = 1.5, timeout: float = 60.0) -> None:
        """Steer on the memory pose; give up when blocked (trees) for 1.5 s."""
        t0 = time.monotonic()
        last = None
        still_since, last_pos = time.monotonic(), self.pos()
        while time.monotonic() - t0 < timeout:
            x, y = self.pos()
            dx, dy = tx - x, ty - y
            d = math.hypot(dx, dy)
            if d < stop:
                break
            if math.hypot(x - last_pos[0], y - last_pos[1]) > 0.05:
                still_since, last_pos = time.monotonic(), (x, y)
            elif last is not None and time.monotonic() - still_since > 1.5:
                break
            vec = (round(dx / d * 0.9999, 4), round(dy / d * 0.9999, 4))
            if last is None or abs(vec[0] - last[0]) + abs(vec[1] - last[1]) > 0.1:
                self.client.act(P.ACTION["StartWalking"], vec)
                last = vec
            time.sleep(0.05)
        self.client.act(P.ACTION["StopWalking"])
        time.sleep(0.5)

    def move_to_open_ground(self, radius: float = 4.5) -> None:
        trees = [(x, y) for _a, x, y in self.mem.entities(vtable_ptr(self.mem.pid, "_ZTV4Tree"))]
        px, py = self.pos()
        best = None
        for gx in range(-24, 25, 2):
            for gy in range(-24, 25, 2):
                cx, cy = px + gx, py + gy
                near = min(math.hypot(cx - tx, cy - ty) for tx, ty in trees)
                score = min(near, radius + 1) - 0.01 * math.hypot(gx, gy)
                if best is None or score > best[0]:
                    best = (score, cx, cy)
        assert best is not None
        self.walk_to(best[1], best[2], stop=1.0, timeout=30)
        print(f"open ground at ({best[1]:.1f}, {best[2]:.1f}), nearest tree {best[0]:.1f} tiles")

    def mine(self, x: float, y: float, secs: float = 3.0) -> None:
        """Select (x, y), BeginMining, stop after `secs` seconds."""
        px, py = self.pos()
        print(f"mine ({x}, {y}) from ({px:.2f}, {py:.2f}): {math.hypot(x - px, y - py):.2f} tiles")
        self.act("SelectedEntityChanged", fx(x), fx(y))
        self.act("BeginMining", wait=secs)
        self.act("StopMining")

    def pick(self, item: str) -> None:
        """CursorTransfer of the slot holding `item`: the stack ends up on the cursor."""
        self.act("CursorTransfer", loc(self.items[item], self.slot(item)))

    # -- the run -----------------------------------------------------------------------------
    def run(self) -> None:
        self.server.start()
        self.mem = ServerMemory(self.server.pid)
        self.items = prototype_ids(self.mem, SYM_ITEM_INDEX)
        self.recipes = prototype_ids(self.mem, SYM_RECIPE_INDEX)
        self.client = NetClient(("127.0.0.1", self.server.port), "verbprobe")
        try:
            self.client.join()
            self.client.start_background()
            time.sleep(15)  # the freeplay intro holds the character
            chars = self.mem.characters()
            assert len(chars) == 1, chars
            self.char = chars[0][0]
            self.verbs()
        finally:
            self.client.stop_background()
            if self.client.disconnected_reason is None:
                self.client.leave()
            time.sleep(1)
            self.mem.close()
            self.server.stop()

    def verbs(self) -> None:
        chk = self.check
        # wood: two trees (known to work: PROTOCOL.md section 0.5); a blocked one is skipped
        skip: set[tuple[float, float]] = set()
        for _ in range(8):
            if self.count("wood") >= 9:
                break
            trees = [
                (x, y)
                for _a, x, y in self.mem.entities(vtable_ptr(self.mem.pid, "_ZTV4Tree"))
                if (x, y) not in skip
            ]
            px, py = self.pos()
            tx, ty = min(trees, key=lambda t: (t[0] - px) ** 2 + (t[1] - py) ** 2)
            self.walk_to(tx, ty + 1.2, stop=1.3)
            before = self.count("wood")
            self.mine(tx, ty)
            if self.count("wood") == before:
                skip.add((tx, ty))
        chk("wood from trees", self.count("wood") == 9, wood=self.count("wood"))

        # Selecting "the entity at a position" can pick a TREE instead (their selection boxes
        # are tall and overlap the next tiles), so build where no tree is near.
        self.move_to_open_ground()

        # Craft
        self.act("Craft", self.recipes["wooden-chest"], 1, wait=1.5)
        chk("Craft(wooden-chest, 1)", self.count("wooden-chest") == 1 and self.count("wood") == 7)

        # CursorTransfer + Build (no StopDragBuild, no SelectedEntityChanged before)
        x, y = self.pos()
        fxp, fyp = round(x) + 3, round(y) + 1  # 2x2: centre on a tile corner
        self.pick("stone-furnace")
        chk("CursorTransfer: furnace left the inventory", self.count("stone-furnace") == 0)
        self.act("Build", fx(fxp), fx(fyp), 0, 0, 0, 0x10, wait=1.0)
        furn = self.entities("_ZTV7Furnace", "stone-furnace")
        chk("Build furnace", len(furn) == 1 and furn[0][1:] == (fxp, fyp), furnaces=furn)
        self.pick("wooden-chest")
        cxp, cyp = math.floor(x) + 0.5, math.floor(y) + 3.5  # 1x1: centre on a tile centre
        self.act("Build", fx(cxp), fx(cyp), 0, 0, 0, 0x10, wait=1.0)
        chests = self.entities("_ZTV15ContainerEntity", "wooden-chest")
        chk("Build chest", len(chests) == 1 and chests[0][1:] == (cxp, cyp), chests=chests)

        # OpenGui on the chest; StackTransfer in and out (source 1 = ours, 4 = the opened one)
        wood = self.items["wood"]
        self.act("SelectedEntityChanged", fx(cxp), fx(cyp))
        self.act("OpenGui")
        self.act("StackTransfer", loc(wood, self.slot("wood")), 0)
        chk("StackTransfer into the chest", self.count("wood") == 0, wood=self.count("wood"))
        self.act("StackTransfer", loc(wood, 0, source=OPENED), 0)
        chk("StackTransfer out of the chest", self.count("wood") == 7, wood=self.count("wood"))
        self.act("InventoryTransfer", loc(wood, self.slot("wood")), 0)
        chk("InventoryTransfer into the chest", self.count("wood") == 0)
        self.act("CursorTransfer", loc(wood, 0, source=OPENED))  # pick the whole stack
        chk("CursorTransfer from the chest slot", self.count("wood") == 0)
        self.act("CursorTransfer", loc(0, 0, source=OPENED))  # put it back: the slot is empty now
        self.act("CursorSplit", loc(wood, 0, source=OPENED))  # half of it onto the cursor
        self.act("CursorTransfer", loc(0, self.slot("")))  # ... into an empty inventory slot
        chk("CursorSplit", 0 < self.count("wood") < 7, wood=self.count("wood"))
        self.act("StackTransfer", loc(wood, 0, source=OPENED), 0)
        chk("rest of the stack back", self.count("wood") == 7, wood=self.count("wood"))
        self.act("StackTransfer", loc(wood, self.slot("wood")), 0)
        self.act("StackSplit", loc(wood, 0, source=OPENED), 0)
        chk("StackSplit: half of the chest stack", 0 < self.count("wood") < 7)
        self.act("InventorySplit", loc(wood, self.slot("wood")), 0)
        self.act("StackTransfer", loc(wood, 0, source=OPENED), 0)
        chk("everything back", self.count("wood") == 7, wood=self.count("wood"))
        self.act("CloseGui", 0)

        # FastEntityTransfer insert (wood in hand, furnace selected), take (empty hand)
        self.pick("wood")
        self.act("SelectedEntityChanged", fx(fxp), fx(fyp))
        self.act("FastEntityTransfer", 1)
        chk("FastEntityTransfer(1): wood into the furnace", self.count("wood") == 0)
        self.act("FastEntityTransfer", 0)  # nothing to take; must be accepted
        # the furnace screen gives the wood back (fuel inventory 1, slot 0, source 4)
        self.act("OpenGui")
        self.act("StackTransfer", loc(wood, 0, source=OPENED), 0)
        self.act("CloseGui", 0)
        chk("wood back from the furnace", self.count("wood") == 7, wood=self.count("wood"))
        self.pick("wood")
        self.act("DropItem", fx(fxp), fx(fyp))
        self.act("ClearCursor")
        chk("DropItem + ClearCursor", self.count("wood") < 7, wood=self.count("wood"))
        self.act("OpenCharacterGui")
        self.act("CloseGui", 0)
        self.act("RotateEntity", 0)  # the furnace does not rotate; accepted, nothing happens

        # FastEntityTransfer(1) with only HALF the stack in hand: it takes the rest of that
        # item from the inventory too (the furnace holds it all afterwards)
        held = self.count("wood")
        self.act("CursorSplit", loc(wood, self.slot("wood")))
        in_hand = held - self.count("wood")
        self.act("SelectedEntityChanged", fx(fxp), fx(fyp))
        self.act("FastEntityTransfer", 1)
        chk(
            "FastEntityTransfer(1) moves the hand stack AND the inventory's wood",
            self.count("wood") == 0,
            in_hand=in_hand,
            wood_left=self.count("wood"),
        )

        # BeginMining on the buildings: they come back
        self.mine(cxp, cyp, 2.5)
        self.mine(fxp, fyp, 2.5)
        chk(
            "BeginMining a chest and a furnace",
            self.count("wooden-chest") == 1 and self.count("stone-furnace") == 1,
            wood=self.count("wood"),
        )
        # (the fuel is not in the inventory afterwards; where it went was not investigated)
        self.report.append({"what": "wood after mining the furnace", "wood": self.count("wood")})

        # drill: Build with a direction on ore, RotateEntity
        iron = [
            (a, x, y)
            for a, x, y in self.mem.entities(vtable_ptr(self.mem.pid, "_ZTV14ResourceEntity"))
            if _proto_name(self.mem, struct.unpack("<Q", self.mem.read(a + 0x48, 8))[0])
            == "iron-ore"
        ]
        tiles = {(math.floor(x), math.floor(y)) for _a, x, y in iron}
        px, py = self.pos()
        spots = [
            (tx + 1, ty + 1)
            for tx, ty in tiles
            if all((tx + i, ty + j) in tiles for i in (0, 1) for j in (0, 1))
        ]
        sx, sy = min(spots, key=lambda s: math.hypot(s[0] - px, s[1] - py))
        self.walk_to(sx - 3.5, sy - 3.0, stop=1.5, timeout=90)
        self.pick("burner-mining-drill")
        self.act("Build", fx(sx), fx(sy), 4, 0, 0, 0x10, wait=1.0)
        drills = self.entities("_ZTV11MiningDrill", "burner-mining-drill")
        chk(
            "Build drill facing east (direction 4)",
            len(drills) == 1 and self.direction(drills[0][0]) == 4,
            drills=[(x, y, self.direction(a)) for a, x, y in drills],
        )
        if drills:
            a = drills[0][0]
            self.act("SelectedEntityChanged", fx(sx), fx(sy))
            self.act("RotateEntity", 0)
            chk("RotateEntity(0): 4 -> 8", self.direction(a) == 8, direction=self.direction(a))
            self.act("RotateEntity", 1)
            chk("RotateEntity(1): 8 -> 4", self.direction(a) == 4, direction=self.direction(a))
            self.act("CursorTransfer", loc(0, 0))  # empty-slot click: must be tolerated
            self.mine(sx, sy, 2.5)
            chk("mined the drill back", self.count("burner-mining-drill") == 1)

        # StartResearch: nothing is startable on a fresh game; the server must not kick us
        self.act("StartResearch", 1, wait=3.0)
        chk(
            "StartResearch(1) tolerated (still connected)",
            self.client.disconnected_reason is None,
            reason=self.client.disconnected_reason,
        )
        echoed = {n for _t, _p, n, _d in self.client.stats.echoed_actions}
        self.report.append({"what": "echoed action names", "names": sorted(echoed)})


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--port", type=int, default=34314)
    ap.add_argument("--out", type=Path, default=ROOT / "probe-report.json")
    args = ap.parse_args(argv)
    args.out = confined(args.out, SCRATCH_ROOT)
    pr = Probe(args.port)
    try:
        pr.run()
    finally:
        args.out.write_text(json.dumps(pr.report, indent=1, default=str))
        log = pr.server.log_text()
        bad = [
            ln.strip()
            for ln in log.splitlines()
            if any(k in ln for k in ("Bad", "bad", "disconnect", "Warning", "Error", "rejected"))
        ]
        print("server log lines of interest:", json.dumps(bad[:20], indent=1))
    failed = [r for r in pr.report if r.get("ok") is False]
    print(f"{len(pr.report) - len(failed)} ok, {len(failed)} failed")
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main())
