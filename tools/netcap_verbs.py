"""Capture the INPUT ACTIONS a bot needs from the real GUI client (ground truth).

Boots a pristine headless server (live/netserver.py), a logging UDP proxy in front
of it (live/udpproxy.py) and the real GUI game (``--mp-connect``) on a private
Xvfb, then drives the GUI with xdotool through the verbs a bot needs and notes
every step in ``events.json``: pick an item from the inventory, place a building,
rotate it, insert / take / drop items, mine a tree and the building back, hand
craft, start a research, open / close a GUI, clear the cursor.

Where things are is read from the SERVER process's memory (live/servermem.py; the
server is our child, so ptrace_scope=1 lets us read it): the character position,
tree positions, inventory counts. Screen position = window centre + (world -
character) * pixels-per-tile.

Output directory (default under ~/.hermes/cache/scratch/fbot-lan/capverbs/):
session.fcap, events.json, shots/*.png, client/ (client write-dir + game.log).

``--interactive`` boots everything and then executes ``<out>/cmd.py`` files you
drop there (stdout goes to ``cmd.out``), for finding pixel coordinates by hand.

    PYTHONPATH=. python tools/netcap_verbs.py --display :71 --server-port 34310 --proxy-port 34311
"""

from __future__ import annotations

import argparse
import contextlib
import io
import json
import math
import os
import shutil
import struct
import subprocess
import sys
import threading
import time
import traceback
from datetime import datetime
from pathlib import Path

from factorio_bot.safepath import SCRATCH_ROOT, confined
from live import netproto as P
from live import oracle
from live.netserver import PristineServer
from live.netverbs_decode import decode_heartbeat
from live.servermem import (
    CHARACTER_MAIN_INV_OFF,
    INV_SLOTS_OFF,
    ITEM_STACK_BYTES,
    SYM_ITEM_INDEX,
    SYM_RECIPE_INDEX,
    TREE_VTABLE,
    ServerMemory,
    _proto_name,
    character_inventory,
    prototype_ids,
    vtable_ptr,
)
from live.udpproxy import C2S, read_capture, write_capture

USERNAME = "protobot"
WIN_W, WIN_H = 1280, 720
CENTRE = (WIN_W // 2, WIN_H // 2)
DEFAULT_ROOT = Path.home() / ".hermes" / "cache" / "scratch" / "fbot-lan" / "capverbs"
# Pixels per tile at the default zoom of a 1280x720 client (verified live: a tile
# position mapped with this value hovered the tree it was computed for).
PX_PER_TILE = 48.13
#: Prototype ids written to events.json, to pin the ids seen on the wire to names.
ID_ITEMS = frozenset(
    {"wood", "wooden-chest", "stone-furnace", "burner-mining-drill", "iron-plate", "coal"}
)
ID_RECIPES = frozenset({"wooden-chest", "iron-gear-wheel", "stone-furnace"})
INV_SLOT0 = (341, 241)  # first main-inventory slot, character screen open
INV_PITCH = 31
INV_COLUMNS = 10


def client_config(workdir: Path) -> Path:
    workdir.mkdir(parents=True, exist_ok=True)
    cfg = workdir / "config.ini"
    cfg.write_text(
        "[path]\n"
        f"read-data={oracle.FACTORIO_DATA}\n"
        f"write-data={workdir}\n"
        f"[graphics]\nfull-screen=false\nwindow-width={WIN_W}\nwindow-height={WIN_H}\n"
        "graphics-quality=very-low\nvideo-memory-usage=low\n"
        "[sound]\nmaster-volume=0.0\n"
        "[interface]\nshow-tips-and-tricks-notifications=false\n"
    )
    (workdir / "player-data.json").write_text(
        json.dumps({"service-username": USERNAME, "latest-multiplayer-connections": []})
    )
    return cfg


def wait_log(path: Path, needle: str, timeout: float, proc: subprocess.Popen | None = None) -> bool:
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        if path.exists() and needle in path.read_text(errors="replace"):
            return True
        if proc is not None and proc.poll() is not None:
            return False
        time.sleep(0.5)
    return False


class Rig:
    """Server + proxy + Xvfb + GUI client, the xdotool hands and the memory eyes."""

    def __init__(self, out: Path, display: str, server_port: int, proxy_port: int, root: Path):
        self.out = out
        self.display = display
        self.server_port = server_port
        self.proxy_port = proxy_port
        self.root = root
        self.events: list[dict] = []
        self.xvfb: subprocess.Popen | None = None
        self.proxy: subprocess.Popen | None = None
        self.game: subprocess.Popen | None = None
        self.server = PristineServer(
            root=root, name=out.name + "-server", port=server_port, bind="127.0.0.1"
        )
        self.mem: ServerMemory | None = None
        self.char: int | None = None
        self.tree_vptr: int | None = None
        self.items: dict[str, int] = {}
        self.recipes: dict[str, int] = {}
        self.win_origin = (0, 0)
        self.shot_n = 0
        #: ``(unix time, x, y)`` of the character every 0.1 s: lines SelectedEntityChanged* up
        #: with where the character (and so the pointer's world position) was.
        self.poslog: list[tuple[float, float, float]] = []
        self._poslog_stop = threading.Event()
        self._poslog_thread: threading.Thread | None = None

    # -- bookkeeping ----------------------------------------------------------
    def mark(self, event: str, /, **kw) -> None:
        ev = {"t": time.time(), "event": event, **kw}
        self.events.append(ev)
        print(f"[{datetime.now():%H:%M:%S}] {event} {kw if kw else ''}", flush=True)
        (self.out / "events.json").write_text(json.dumps(self.events, indent=1))

    def env(self) -> dict:
        env = dict(os.environ)
        env["DISPLAY"] = self.display
        return env

    # -- hands ------------------------------------------------------------------
    def xdo(self, *args: str) -> str:
        res = subprocess.run(
            [shutil.which("xdotool") or "xdotool", *args],
            env=self.env(),
            capture_output=True,
            text=True,
            check=False,
        )
        return res.stdout

    def move(self, x: float, y: float, settle: float = 0.25) -> None:
        self.xdo("mousemove", str(int(round(x))), str(int(round(y))))
        self.events.append({"t": time.time(), "event": "pointer", "screen": [round(x), round(y)]})
        time.sleep(settle)

    def key(self, k: str, settle: float = 0.4) -> None:
        self.xdo("key", k)
        time.sleep(settle)

    def click(self, x: float, y: float, button: int = 1, settle: float = 0.4, pre: float = 0.3):
        self.move(x, y, pre)
        self.xdo("click", str(button))
        time.sleep(settle)

    def hold(self, x: float, y: float, button: int, secs: float, pre: float = 0.3) -> None:
        self.move(x, y, pre)
        self.xdo("mousedown", str(button))
        time.sleep(secs)
        self.xdo("mouseup", str(button))

    def ctrl_click(self, x: float, y: float, button: int = 1, settle: float = 0.4) -> None:
        self.move(x, y, 0.3)
        self.xdo("keydown", "ctrl")
        time.sleep(0.1)
        self.xdo("click", str(button))
        time.sleep(0.1)
        self.xdo("keyup", "ctrl")
        time.sleep(settle)

    def tap(self, k: str, hold: float = 0.12, settle: float = 0.6) -> None:
        """A key held for longer than one frame: the game samples keys once per frame, and a
        plain ``xdotool key`` (12 ms) is sometimes missed (Z, R, Q)."""
        self.xdo("keydown", k)
        time.sleep(hold)
        self.xdo("keyup", k)
        time.sleep(settle)

    def mod_click(self, mod: str, x: float, y: float, button: int = 1, settle: float = 0.6):
        """Click with a modifier held (shift / control / ...)."""
        self.move(x, y, 0.4)
        self.xdo("keydown", mod)
        time.sleep(0.15)
        self.xdo("click", str(button))
        time.sleep(0.15)
        self.xdo("keyup", mod)
        time.sleep(settle)

    def walk_to(self, tx: float, ty: float, stop: float = 2.0, timeout: float = 60.0):
        """Hold WASD until the character (read from server memory) is within `stop` tiles."""
        held: set[str] = set()

        def hold_keys(want: set[str]) -> None:
            for k in held - want:
                self.xdo("keyup", k)
            for k in want - held:
                self.xdo("keydown", k)
            held.clear()
            held.update(want)

        t0 = time.time()
        try:
            while time.time() - t0 < timeout:
                x, y = self.pos()
                dx, dy = tx - x, ty - y
                if math.hypot(dx, dy) < stop:
                    break
                want = set()
                if dx > 0.5:
                    want.add("d")
                if dx < -0.5:
                    want.add("a")
                if dy > 0.5:
                    want.add("s")
                if dy < -0.5:
                    want.add("w")
                if not want:
                    break
                hold_keys(want)
                time.sleep(0.05)
        finally:
            hold_keys(set())
        time.sleep(0.4)
        return self.pos()

    def shot(self, name: str) -> Path:
        self.shot_n += 1
        d = self.out / "shots"
        d.mkdir(exist_ok=True)
        p = d / f"{self.shot_n:03d}-{name}.png"
        subprocess.run(
            [shutil.which("import") or "import", "-window", "root", str(p)],
            env=self.env(),
            capture_output=True,
            check=False,
        )
        return p

    # -- eyes ---------------------------------------------------------------------
    def load_ids(self) -> None:
        assert self.mem is not None
        self.items = prototype_ids(self.mem, SYM_ITEM_INDEX)
        self.recipes = prototype_ids(self.mem, SYM_RECIPE_INDEX)
        self.tree_vptr = vtable_ptr(self.mem.pid, TREE_VTABLE)

    def find_char(self) -> int:
        assert self.mem is not None
        chars = self.mem.characters()
        if len(chars) != 1:
            raise RuntimeError(f"expected one character, found {chars}")
        self.char = chars[0][0]
        return self.char

    def pos(self) -> tuple[float, float]:
        assert self.mem is not None and self.char is not None
        p = self.mem.position(self.char)
        if p is None:
            raise RuntimeError("character vanished")
        return p

    def inv(self) -> dict[str, int]:
        assert self.mem is not None and self.char is not None
        names = {v: k for k, v in self.items.items()}
        raw = character_inventory(self.mem, self.char)
        return {names.get(i, str(i)): n for i, n in raw.items()}

    def slots(self) -> list[tuple[str, int]]:
        """The main inventory slot by slot: ``(item name, count)``, empty slots as ``("", 0)``."""
        assert self.mem is not None and self.char is not None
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

    def slot_of(self, item: str) -> int:
        for i, (name, _n) in enumerate(self.slots()):
            if name == item:
                return i
        raise KeyError(item)

    def slot_px(self, index: int) -> tuple[int, int]:
        """Pixel of main-inventory slot `index` with the character screen open."""
        row, col = divmod(index, INV_COLUMNS)
        return (INV_SLOT0[0] + col * INV_PITCH, INV_SLOT0[1] + row * INV_PITCH)

    def trees(self) -> list[tuple[float, float]]:
        assert self.mem is not None and self.tree_vptr is not None
        return [(x, y) for _a, x, y in self.mem.entities(self.tree_vptr)]

    def nearest_trees(self, n: int = 5, near=None) -> list[tuple[float, float, float]]:
        px, py = near or self.pos()
        ts = sorted(self.trees(), key=lambda t: (t[0] - px) ** 2 + (t[1] - py) ** 2)
        return [(x, y, math.hypot(x - px, y - py)) for x, y in ts[:n]]

    def entities_named(self, vtable_symbol: str, names: set[str] | None = None):
        """``(x, y)`` of every entity of a C++ class (and optionally prototype name)."""
        assert self.mem is not None
        out = []
        for addr, x, y in self.mem.entities(vtable_ptr(self.mem.pid, vtable_symbol)):
            if names is not None:
                (proto,) = struct.unpack("<Q", self.mem.read(addr + 0x48, 8))
                if _proto_name(self.mem, proto) not in names:
                    continue
            out.append((x, y))
        return out

    def direction_of(self, vtable_symbol: str) -> list[int]:
        """Entity+0x118 of every entity of a class: the Direction byte (measured on the
        burner mining drill: 4 after one R from north, then 8, 12)."""
        assert self.mem is not None
        return [
            self.mem.read(a + 0x118, 1)[0]
            for a, _x, _y in self.mem.entities(vtable_ptr(self.mem.pid, vtable_symbol))
        ]

    def to_screen(self, wx: float, wy: float) -> tuple[int, int]:
        px, py = self.pos()
        return (
            round(CENTRE[0] + (wx - px) * PX_PER_TILE),
            round(CENTRE[1] + (wy - py) * PX_PER_TILE),
        )

    # -- life cycle ---------------------------------------------------------------
    def start(self) -> None:
        self.mark("server-start", port=self.server.port)
        self.server.start()
        self.mark("server-ingame", pid=self.server.pid, dir=str(self.server.dir))
        self.mem = ServerMemory(self.server.pid)
        self.load_ids()
        self.proxy = subprocess.Popen(
            [
                sys.executable,
                "-m",
                "live.udpproxy",
                "--listen",
                str(self.proxy_port),
                "--server",
                f"127.0.0.1:{self.server.port}",
                "--out",
                str(self.out / "session.fcap"),
            ],
            cwd=Path(__file__).resolve().parent.parent,
        )
        self.mark("proxy-start", pid=self.proxy.pid, port=self.proxy_port)
        self.xvfb = subprocess.Popen(
            [shutil.which("Xvfb") or "Xvfb", self.display, "-screen", "0", f"{WIN_W}x{WIN_H}x24"],
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
        )
        time.sleep(1.5)
        if self.xvfb.poll() is not None:
            raise RuntimeError(f"Xvfb could not bind {self.display}")
        cdir = self.out / "client"
        cfg = client_config(cdir)
        log = (cdir / "game.log").open("wb")
        self.game = subprocess.Popen(
            [
                str(oracle.FACTORIO_BIN),
                "-c",
                str(cfg),
                "--disable-migration-window",
                "--mp-connect",
                f"127.0.0.1:{self.proxy_port}",
            ],
            stdout=log,
            stderr=subprocess.STDOUT,
            env=self.env(),
        )
        self.mark("client-start", pid=self.game.pid)
        if not wait_log(cdir / "game.log", "to(InGame)", 240, self.game):
            self.mark("client-never-ingame")
            raise RuntimeError("client never reached InGame")
        self.mark("client-ingame")
        time.sleep(3)
        win = self.xdo("search", "--name", "Factorio").split()
        if win:
            self.xdo("windowfocus", "--sync", win[0])
        self.find_char()
        self._poslog_thread = threading.Thread(target=self._poll_pos, daemon=True)
        self._poslog_thread.start()
        self.mark("character", addr=self.char, pos=self.pos(), inv=self.inv())
        self.mark(
            "prototype-ids",
            items={k: v for k, v in self.items.items() if k in ID_ITEMS},
            recipes={k: v for k, v in self.recipes.items() if k in ID_RECIPES},
        )

    def _poll_pos(self) -> None:
        while not self._poslog_stop.is_set():
            try:
                x, y = self.pos()
                self.poslog.append((time.time(), x, y))
            except (RuntimeError, OSError):
                pass  # no position this frame: the log keeps the last one
            time.sleep(0.1)

    def stop(self) -> None:
        self._poslog_stop.set()
        if self._poslog_thread is not None:
            self._poslog_thread.join(timeout=2)
        (self.out / "poslog.json").write_text(json.dumps(self.poslog))
        for p in (self.game, self.xvfb):
            if p is not None and p.poll() is None:
                p.terminate()
                try:
                    p.wait(timeout=20)
                except subprocess.TimeoutExpired:
                    p.kill()
        if self.proxy is not None and self.proxy.poll() is None:
            self.proxy.terminate()
            self.proxy.wait(timeout=10)
        if self.mem is not None:
            self.mem.close()
        self.server.stop()
        if self.server.stdout_log.exists():
            shutil.copy(self.server.stdout_log, self.out / "server-stdout.log")
        try:
            self.server.check_pristine()
            self.mark("server-pristine-ok")
        except RuntimeError as e:
            self.mark("server-pristine-FAIL", err=str(e))


# -- the verb script ------------------------------------------------------------------

RECIPE_WOODEN_CHEST = (668, 270)  # first recipe of the character screen's crafting panel
CHEST_SLOT0 = (668, 357)  # first slot of a wooden chest's own inventory, its screen open
FURNACE_FUEL_SLOT = (668, 402)  # stone furnace screen: the fuel slot
TECH_SEARCH = (425, 378)
TECH_RESULT_2 = (126, 425)  # second tile of the filtered list: "Automation"
RESEARCH_START = (390, 348)
INTRO_WAIT = 15.0  # the freeplay intro holds the character for ~10-12 s after InGame


def verb(rig: Rig, name: str, **kw) -> None:
    """Timestamp the start of one verb: its actions are in the capture right after `t`."""
    rig.mark("verb:" + name, **kw)


def hand_pick(rig: Rig, item: str, button: int = 1) -> int:
    """Open the character screen and click the slot holding `item`: it ends up on the cursor
    (the whole stack with the left button, half of it with the right one)."""
    slot = rig.slot_of(item)
    verb(rig, "open-character-gui")
    rig.tap("e")
    verb(rig, "cursor-pick" if button == 1 else "cursor-split", item=item, slot=slot)
    px, py = rig.slot_px(slot)
    rig.click(px, py, button, 0.6)
    verb(rig, "close-gui")
    rig.tap("e", settle=0.8)
    return slot


def place_at(rig: Rig, dx: float, dy: float, what: str) -> tuple[int, int]:
    """Click the ground `dx`, `dy` tiles from the character with a building in hand."""
    x, y = rig.pos()
    sx, sy = rig.to_screen(x + dx, y + dy)
    rig.move(sx, sy, 0.6)
    verb(rig, "build", what=what, screen=[sx, sy], char=[x, y])
    rig.xdo("click", "1")
    time.sleep(1.0)
    return sx, sy


def chop_trees(rig: Rig, count: int) -> None:
    """Walk to the nearest tree and hold the right button on it, `count` times."""
    done = 0
    skip: set[tuple[float, float]] = set()
    while done < count:
        cands = [t for t in rig.nearest_trees(8) if (t[0], t[1]) not in skip]
        tx, ty, _d = cands[0]
        rig.walk_to(tx, ty + 1.2, stop=1.3)
        wood0 = rig.inv().get("wood", 0)
        sx, sy = rig.to_screen(tx, ty)
        verb(rig, "mine-tree", tree=[tx, ty], screen=[sx, sy])
        rig.hold(sx, sy, 3, 3.0)
        time.sleep(0.6)
        if rig.inv().get("wood", 0) > wood0:
            done += 1
        else:
            skip.add((tx, ty))
        rig.mark("wood", have=rig.inv().get("wood", 0))


def nearest_ore_spot(rig: Rig) -> tuple[int, int] | None:
    """Centre of the nearest 2x2 block of iron-ore tiles (where a burner drill can stand)."""
    ore = rig.entities_named("_ZTV14ResourceEntity", {"iron-ore"})
    px, py = rig.pos()
    tiles = {(math.floor(x), math.floor(y)) for x, y in ore}
    best = None
    for tx, ty in tiles:
        if all((tx + i, ty + j) in tiles for i in (0, 1) for j in (0, 1)):
            d = math.hypot(tx + 1 - px, ty + 1 - py)
            if best is None or d < best[0]:
                best = (d, tx + 1, ty + 1)
    return None if best is None else (best[1], best[2])


def run_verbs(rig: Rig) -> list[str]:
    """Every verb the bot needs, driven through the GUI. Checks are recorded, never fatal."""
    problems: list[str] = []

    def check(ok: bool, what: str) -> None:
        rig.mark("check", ok=bool(ok), what=what)
        if not ok:
            problems.append(what)

    rig.mark("intro-wait", secs=INTRO_WAIT)
    time.sleep(INTRO_WAIT)

    # (2) the inventory: item -> cursor (CursorTransfer), close (CloseGui), Q (ClearCursor)
    hand_pick(rig, "stone-furnace")
    check(rig.inv().get("stone-furnace", 0) == 0, "furnace is on the cursor")
    verb(rig, "clear-cursor")
    rig.tap("q")
    check(rig.inv().get("stone-furnace", 0) == 1, "Q put the furnace back")

    # (7a) mining a tree; three trees for the wood the later verbs need
    chop_trees(rig, 3)

    # (8) hand craft a wooden chest through the recipe panel
    verb(rig, "open-character-gui")
    rig.tap("e", settle=0.8)
    verb(rig, "craft", recipe="wooden-chest", count=1)
    rig.click(*RECIPE_WOODEN_CHEST, 1, 1.5)
    check(rig.inv().get("wooden-chest", 0) == 1, "crafted a wooden chest")
    verb(rig, "close-gui")
    rig.tap("e", settle=0.8)

    # (3) build the furnace on open ground
    hand_pick(rig, "stone-furnace")
    place_at(rig, 2.9, 1.45, "stone-furnace")
    furnaces = rig.entities_named("_ZTV7Furnace")
    check(len(furnaces) == 1, f"furnace placed: {furnaces}")
    fx, fy = rig.to_screen(*furnaces[0]) if furnaces else (768, 428)

    # chest: build, OpenGui (empty-hand click), the GUI transfers, CloseGui
    hand_pick(rig, "wooden-chest")
    place_at(rig, 1.04, 1.87, "wooden-chest")
    chests = rig.entities_named("_ZTV15ContainerEntity", {"wooden-chest"})
    check(len(chests) == 1, f"chest placed: {chests}")
    cx, cy = rig.to_screen(*chests[0]) if chests else (690, 450)
    verb(rig, "open-gui", what="wooden-chest")
    rig.click(cx, cy, 1, 1.0)

    def wood_px() -> tuple[int, int]:
        return rig.slot_px(rig.slot_of("wood"))

    def free_px() -> tuple[int, int]:
        return rig.slot_px(rig.slot_of(""))

    verb(rig, "stack-transfer-to-chest")
    rig.mod_click("shift", *wood_px())
    verb(rig, "stack-transfer-from-chest")
    rig.mod_click("shift", *CHEST_SLOT0)
    verb(rig, "inventory-transfer-to-chest")
    rig.mod_click("control", *wood_px())
    verb(rig, "cursor-pick-from-chest")
    rig.click(*CHEST_SLOT0, 1, 0.6)
    verb(rig, "cursor-put-into-chest")
    rig.click(*CHEST_SLOT0, 1, 0.6)
    verb(rig, "cursor-split-chest")
    rig.click(*CHEST_SLOT0, 3, 0.6)
    verb(rig, "cursor-put-into-inventory")
    rig.click(*free_px(), 1, 0.6)
    verb(rig, "stack-split-from-chest")
    rig.mod_click("shift", *CHEST_SLOT0, button=3)
    verb(rig, "inventory-split-to-chest")
    rig.mod_click("control", *wood_px(), button=3)
    rig.mod_click("shift", *CHEST_SLOT0)
    rig.shot("chest-gui")
    verb(rig, "close-gui")
    rig.tap("e", settle=0.8)

    # furnace screen: OpenGui on a crafting machine, then shift+click wood into it
    verb(rig, "open-gui", what="stone-furnace")
    rig.click(fx, fy, 1, 1.0)
    verb(rig, "stack-transfer-to-furnace")
    rig.mod_click("shift", *rig.slot_px(rig.slot_of("wood")))
    rig.shot("furnace-gui")
    verb(rig, "stack-transfer-from-furnace")
    rig.mod_click("shift", *FURNACE_FUEL_SLOT)
    check(rig.inv().get("wood", 0) > 0, "shift+click on the fuel slot gave the wood back")
    verb(rig, "close-gui")
    rig.tap("e", settle=0.8)

    # (4) Z over the furnace with half the wood in hand (DropItem), Q for the rest, then the
    # whole stack in hand: ctrl+click the furnace (FastEntityTransfer insert)
    hand_pick(rig, "wood", button=3)
    rig.move(fx, fy, 0.5)
    verb(rig, "drop-item")
    rig.tap("z", settle=1.0)
    verb(rig, "clear-cursor", why="rest of the wood after Z")
    rig.tap("q")
    hand_pick(rig, "wood")
    verb(rig, "fast-transfer-insert")
    rig.ctrl_click(fx, fy, 1, 1.0)
    check(rig.inv().get("wood", 0) == 0, "ctrl+click moved all the wood into the furnace")

    # (5) empty hand: ctrl+click the furnace (FastEntityTransfer take)
    verb(rig, "fast-transfer-take")
    rig.ctrl_click(fx, fy, 1, 1.0)

    # (6) R over a placed entity (RotateEntity), shift+R (reverse)
    rig.move(fx, fy, 0.5)
    verb(rig, "rotate-entity")
    rig.tap("r", settle=0.8)
    verb(rig, "rotate-entity-reverse")
    rig.xdo("keydown", "shift")
    time.sleep(0.1)
    rig.tap("r", settle=0.1)
    rig.xdo("keyup", "shift")
    time.sleep(0.6)

    # Q over an entity with an empty hand: pipette
    verb(rig, "pipette")
    rig.tap("q", settle=0.8)
    px, py = rig.pos()
    rig.move(*rig.to_screen(px + 5, py + 4), 0.5)

    # (7b) mine the placed chest and furnace back (right-button hold on a building)
    for name, (ex, ey) in (("wooden-chest", (cx, cy)), ("stone-furnace", (fx, fy))):
        verb(rig, "mine-entity", what=name, screen=[ex, ey])
        rig.hold(ex, ey, 3, 2.5)
        time.sleep(0.6)
    check(rig.inv().get("stone-furnace", 0) == 1, "furnace mined back")
    check(rig.inv().get("wooden-chest", 0) == 1, "chest mined back")

    # (9) technology screen: nothing is startable on a fresh game (every available
    # technology is a trigger technology; Automation needs two of them first)
    verb(rig, "open-technology-screen")
    rig.tap("t", settle=1.2)
    rig.click(*TECH_SEARCH, 1, 0.8)
    rig.xdo("type", "--delay", "80", "automation")
    time.sleep(1.5)
    rig.click(*TECH_RESULT_2, 1, 1.0)
    verb(rig, "start-research", tech="automation")
    rig.click(*RESEARCH_START, 1, 1.0)
    rig.shot("technology-screen")
    rig.tap("t", settle=0.8)

    # drill: on iron ore, R in hand (client side), Build with a direction, RotateEntity
    ore = nearest_ore_spot(rig)
    check(ore is not None, "found an iron ore 2x2 spot")
    if ore is not None:
        rig.walk_to(ore[0] - 3.5, ore[1] - 3.0, stop=1.5, timeout=90)
        hand_pick(rig, "burner-mining-drill")
        x, y = rig.pos()
        sx, sy = rig.to_screen(ore[0], ore[1])
        rig.move(sx, sy, 0.6)
        verb(rig, "rotate-in-hand")
        rig.tap("r", settle=0.6)
        verb(rig, "build", what="burner-mining-drill", screen=[sx, sy], char=[x, y])
        rig.xdo("click", "1")
        time.sleep(1.0)
        drills = rig.direction_of("_ZTV11MiningDrill")
        check(drills == [4], f"drill placed facing east (direction byte {drills})")
        hand_pick(rig, "wood")
        verb(rig, "fast-transfer-insert", what="drill fuel")
        rig.ctrl_click(sx, sy, 1, 1.0)
        rig.move(sx, sy, 0.5)
        verb(rig, "rotate-entity", what="drill")
        rig.tap("r", settle=0.8)
        check(rig.direction_of("_ZTV11MiningDrill") == [8], "drill rotated to south")
        verb(rig, "mine-entity", what="burner-mining-drill", screen=[sx, sy])
        rig.hold(sx, sy, 3, 2.5)
        time.sleep(0.6)
    rig.mark("done", problems=problems)
    return problems


def interactive(rig: Rig) -> None:
    """Execute <out>/cmd.py files as they appear (a hand-driven lab for pixel hunting)."""
    cmd = rig.out / "cmd.py"
    done = rig.out / "cmd.out"
    rig.mark("interactive-ready", cmd=str(cmd))
    ns: dict = {"rig": rig, "time": time, "math": math}
    while not (rig.out / "STOP").exists():
        if cmd.exists():
            code = cmd.read_text()
            cmd.unlink()
            buf = io.StringIO()
            with contextlib.redirect_stdout(buf):
                try:
                    exec(code, ns)
                except Exception:
                    traceback.print_exc(file=buf)
            done.write_text(buf.getvalue() + "\nDONE\n")
        time.sleep(0.2)


# -- the committed fixture ------------------------------------------------------------------

MAX_FIXTURE_BYTES = 1 << 20
THROWAWAY = b"protobot"
_HANDSHAKE = (
    P.CONNECTION_REQUEST,
    P.CONNECTION_REQUEST_REPLY,
    P.CONNECTION_REQUEST_REPLY_CONFIRM,
    P.CONNECTION_ACCEPT_OR_DENY,
)


def cut_fixture(capture: Path, events: Path, dst: Path, events_dst: Path) -> None:
    """Cut tests/fixtures/netcap-verbs.fcap out of a full session capture.

    Keeps the handshake and every client heartbeat that carries an input action, a
    synchronizer action or a resend request. Drops the map transfer, the server's
    heartbeats and the thousand of empty client heartbeats (one per tick), which is
    all the verb tests do not need. Checks that no secret is in the handshake.
    Writes the events file with absolute paths and process ids stripped."""
    capture, events = confined(capture, SCRATCH_ROOT), confined(events, SCRATCH_ROOT)
    dst, events_dst = confined(dst, SCRATCH_ROOT), confined(events_dst, SCRATCH_ROOT)
    kept = []
    for d in read_capture(capture):
        t = d.data[0] & 0x1F
        if t in _HANDSHAKE:
            g = P.decode(d.data)
            if isinstance(g.body, P.ConnectionRequestReplyConfirm):
                b = g.body
                assert b.password_hash == b.server_key == b.server_key_timestamp == b""
                assert b.username == THROWAWAY, b.username
            kept.append(d)
        elif d.direction == C2S and t == P.C2S_HEARTBEAT:
            _h, pos = P.parse_header(d.data)
            flags = d.data[pos]
            _seq, _nxt, acts = decode_heartbeat(d.data)
            if acts or flags & (P.F_SYNC_ACTIONS | P.F_REQUESTS):
                kept.append(d)
    write_capture(dst, kept)
    size = Path(dst).stat().st_size
    assert size < MAX_FIXTURE_BYTES, size
    evs = json.loads(Path(events).read_text())
    clean = [{k: v for k, v in e.items() if k not in ("pid", "dir", "cmd", "addr")} for e in evs]
    Path(events_dst).write_text(json.dumps(clean, indent=1))
    print(f"kept {len(kept)} datagrams, {size} bytes -> {dst}")


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--display", default=":71")
    ap.add_argument("--server-port", type=int, default=34310)
    ap.add_argument("--proxy-port", type=int, default=34311)
    ap.add_argument("--out", type=Path, default=None)
    ap.add_argument("--root", type=Path, default=DEFAULT_ROOT)
    ap.add_argument("--interactive", action="store_true")
    ap.add_argument(
        "--cut",
        nargs=4,
        metavar=("CAPTURE", "EVENTS", "FIXTURE", "FIXTURE_EVENTS"),
        type=Path,
        help="cut the committed fixture from a finished run instead of running one",
    )
    args = ap.parse_args(argv)
    if args.cut:
        cut_fixture(*args.cut)
        return 0
    from factorio_bot.safepath import x_display

    display = x_display(args.display)
    root = confined(args.root, DEFAULT_ROOT.parent)
    out = args.out or root / "captures" / datetime.now().strftime("verbs-%Y%m%d-%H%M%S")
    out = confined(out, root)
    out.mkdir(parents=True, exist_ok=False)
    rig = Rig(out, display, args.server_port, args.proxy_port, root)
    try:
        rig.start()
        if args.interactive:
            interactive(rig)
        else:
            run_verbs(rig)
        return 0
    finally:
        rig.stop()


if __name__ == "__main__":
    raise SystemExit(main())
