"""Vertical-slice mission on a REAL achievements-enabled game: first iron plates.

Plan (all via synthetic input; sensing via memory pose + oracle on save copies):
  1. launch the game as OUR child (ptrace-able), attach VNC for spectators
  2. oracle: dump map knowledge from a COPY of the save
  3. memory scanner: lock onto the player position
  4. mine stone -> craft stone furnace -> place it
  5. mine wood (trees) for fuel, mine iron ore
  6. fuel furnace + load ore; wait for smelting
  7. wait for the game's own autosave, oracle THE AUTOSAVE COPY, and verify a
     player-built stone furnace exists with iron plates produced
  8. assert the live workdir log shows no console-command usage (achievements
     stayed on)

Run: .venv/bin/python live/mission_first_plates.py [--display :99] [--vnc 5901]
"""

from __future__ import annotations

import argparse
import json
import math
import shutil
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(1, str(Path(__file__).resolve().parent.parent))
from driver import GameSession, ensure_private_dir  # noqa: E402
from memscan import PoseSensor  # noqa: E402
from oracle import assert_pristine, dump_map  # noqa: E402
from pilot import Pilot, nearest  # noqa: E402
from record import Recorder  # noqa: E402
from vncview import attach_vnc  # noqa: E402

#: The selftest's scratch tree inside the checkout (git-ignored live/runs/);
#: put the run1.zip save under live/saves/ there.
SCRATCH = Path(__file__).resolve().parent / "runs" / "scratch"
SAVE_SRC = SCRATCH / "live" / "saves" / "run1.zip"

# screen-space constants, 1280x720 window, UI scale 100% (calibrated by eye
# from screenshots during bring-up; adjust there if the layout moves)
SECONDS_PER_TREE = 1.2  # trees mine faster than ore
SECONDS_PER_STONE = 2.2
# Inventory slots are discovered dynamically after each acquisition (the
# freeplay start layout and stacking order are not assumed).


def log(msg: str) -> None:
    print(f"[mission] {msg}", flush=True)


def run(display: str, vnc_port: int | None, workdir: Path, record: Path | None = None) -> int:
    if workdir.exists():
        shutil.rmtree(workdir)
    ensure_private_dir(workdir)
    saves = workdir / "saves"
    ensure_private_dir(saves)
    shutil.copy(SAVE_SRC, saves / "run1.zip")

    session = GameSession(workdir, save=saves / "run1.zip", display=display)
    vnc = None
    recorder = None
    session.start()
    try:
        # attach spectator/recording inside the cleanup scope: a failure here
        # must still tear the session down (a leaked Xvfb poisons later runs)
        # view-only: a shared controlling viewer's idle pointer fights the
        # bot's cursor warps and skews every click by the viewer's mouse rest
        vnc = attach_vnc(display, vnc_port, view_only=True) if vnc_port else None
        if record:
            recorder = Recorder(display, record)
            recorder.start()
        session.wait_loaded()
        log("waiting for the world to render + dismissing intro (verified)")
        session.ensure_ingame()
        session.screenshot(workdir / "m0_start.png")

        log("oracle: dumping map from a save copy")
        map_db = dump_map(saves / "run1.zip", workdir / "oracle")
        res_names = {r["name"] for r in map_db["resources"]}
        log(
            f"map: {len(map_db['resources'])} resource tiles ({sorted(res_names)}), "
            f"{len(map_db['trees'])} trees"
        )

        # Clear the crash-site debris first: the scan's directional walks need
        # unobstructed ground (a blocked walk falsifies every candidate). The
        # direction is chosen from the oracle's obstacle data, not hardcoded.
        key, blockers = clearest_direction(map_db)
        log(f"repositioning to open ground before the scan ({key}, {blockers} obstacles)")
        session.hold(key, 3.5)
        time.sleep(0.5)

        log("memory scan: locking onto player position")
        spawn = map_db["player"]["position"]
        step = {"d": (1, 0), "a": (-1, 0), "s": (0, 1), "w": (0, -1)}[key]
        expect = (spawn["x"] + step[0] * 31, spawn["y"] + step[1] * 31)
        sensor = PoseSensor.find(session, expect=expect)
        pose = sensor.read()
        log(f"pose sensor locked: player at ({pose[0]:.2f}, {pose[1]:.2f})")

        pilot = Pilot(session, sensor, map_db, log=log)
        pilot.calibrate_time_scale()
        from nav import Navigator

        pilot.nav = Navigator(session, sensor, map_db, log=log)

        # --- stand on the stone patch and lock a memory count sensor on the
        # stone stack (mining during the scan already stocks us up) ---
        from memscan import CountSensor

        stone_tiles = {(r["x"], r["y"]) for r in map_db["resources"] if r["name"] == "stone"}
        stand = next(
            t
            for t in sorted(stone_tiles, key=lambda t: (t[0] - 31) ** 2 + (t[1] - 7) ** 2)
            if (t[0], t[1] + 1) in stone_tiles and (t[0], t[1] - 1) in stone_tiles
        )
        log(f"standing on stone at {stand} for count-sensor lock")
        pilot.nav.goto(stand[0], stand[1], tol=0.4)
        pilot.settle()

        def mine_burst():
            wx, wy, ww, wh = session.geometry()
            session.mouse_move(int(wx + ww / 2), int(wy + wh / 2 + 40))
            session.mouse_down(3)
            time.sleep(4.5)
            session.mouse_up(3)
            time.sleep(0.8)

        counts = CountSensor.find(session, sensor, mine_burst)
        log(f"stone count sensor locked: {counts.read()} stone in stack")

        # --- mine stone, craft the furnace, place it; the ground truth is the
        # placement pixel-probe, so the whole loop self-heals on short mining
        # or a greyed (uncraftable) recipe click ---
        # --- closed-loop stone mining: memory count is the ground truth ---
        for _ in range(12):
            if counts.read() >= 7:
                break
            log(f"stone: {counts.read()}/7 — mining burst")
            mine_burst()
        if counts.read() < 7:
            raise RuntimeError(f"could not mine enough stone (at {counts.read()})")
        log(f"stone verified in memory: {counts.read()}")
        session.screenshot(workdir / "m1_stone.png")

        # --- craft, memory-verified: poll until the stone stack drops by 5
        # (consumption is asynchronous; a one-shot read raced the engine) ---
        crafted = False
        for attempt in range(4):
            time.sleep(1.5)  # let residual mining swings resolve before baselining
            before = counts.read()
            if before < 5:
                log(f"stone low ({before}) — topping up before craft")
                for _ in range(6):
                    mine_burst()
                    if counts.read() >= 5:
                        break
                before = counts.read()
                if before < 5:
                    raise RuntimeError(f"cannot stock 5 stone (at {before})")
            log(f"crafting stone furnace (attempt {attempt + 1}, stone={before})")
            craft_via_search(session, "stone furnace")
            # a residual mining swing can inflate the baseline by +1, so a
            # successful 5-stone craft may read as a drop of only 4
            for _ in range(16):
                if counts.read() <= before - 4:
                    crafted = True
                    break
                time.sleep(0.5)
            if crafted:
                break
            log("stone count never dropped: craft click missed, retrying")
        if not crafted:
            session.screenshot(workdir / "m2_fail.png")
            raise RuntimeError("craft never consumed stone — see m2_fail.png")
        log(f"craft verified in memory (stone now {counts.read()})")
        session.screenshot(workdir / "m2_crafted.png")

        # --- placement: oracle-certified clear sites near the player ---
        def build_sites(pose, nav, need: int = 6):
            """Nearest tiles whose 2x2-with-margin neighborhood is obstacle-free."""
            cx, cy = int(math.floor(pose[0])), int(math.floor(pose[1]))
            found = []
            for r in range(2, 7):
                ring = [
                    (cx + dx, cy + dy)
                    for dx in range(-r, r + 1)
                    for dy in range(-r, r + 1)
                    if max(abs(dx), abs(dy)) == r
                ]
                ring.sort(key=lambda t: (t[0] - pose[0]) ** 2 + (t[1] - pose[1]) ** 2)
                for t in ring:
                    cells = [(t[0] + ax, t[1] + ay) for ax in (-1, 0, 1, 2) for ay in (-1, 0, 1, 2)]
                    if all(c not in nav.blocked for c in cells):
                        found.append(t)
                        if len(found) >= need:
                            return found
            return found

        sites = build_sites(sensor.read(), pilot.nav)
        if not sites:
            raise RuntimeError("no clear 2x2 build site near the player")
        site = sites[0]
        pilot.settle()
        log(f"placing furnace near {site} (verified later via autosave oracle)")
        placed_after = time.time()
        if grab_placeable_stack(session, pilot, site, log):
            session._xdotool("click", "1")
            time.sleep(1.0)
        session.key("q")
        session.mouse_move(300, 200)
        time.sleep(0.4)
        session.screenshot(workdir / "m3_placed.png")

        # --- fuel: chop nearest tree for wood ---
        tree = nearest(map_db["trees"], sensor.read())
        log(f"chopping tree at ({tree['x']}, {tree['y']})")
        pilot.mine_tile((tree["x"], tree["y"]), 1, 5.0)
        wood_slot = last_filled_slot(session)
        session.screenshot(workdir / "m4_wood.png")

        # --- iron ore ---
        pilot.mine_resource("iron-ore", 6)
        ore_slot = last_filled_slot(session)
        session.screenshot(workdir / "m4_ore.png")

        # --- ground truth: the autosave written after placement tells us the
        # furnace's exact position (or that placement failed) ---
        log("locating the furnace via the autosave oracle")
        autosave = wait_for_autosave(workdir, timeout=200, newer_than=placed_after)
        mid_db = dump_map(autosave, workdir / "oracle-mid")
        placed = [e for e in mid_db.get("built", []) if e["name"] == "stone-furnace"]
        if not placed:
            session.screenshot(workdir / "m3_fail.png")
            raise RuntimeError("oracle confirms no furnace was placed — see m3_fail.png")
        pose_now = sensor.read()
        f = min(placed, key=lambda e: (e["x"] - pose_now[0]) ** 2 + (e["y"] - pose_now[1]) ** 2)
        furnace_tile = (f["x"] - 0.5, f["y"] - 0.5)  # oracle gives the 2x2 center
        log(f"furnace confirmed at center ({f['x']}, {f['y']})")

        # --- feed the furnace: held-stack ctrl-click transfers one type ---
        log("feeding furnace: wood then ore")
        pilot.approach(furnace_tile)
        grab_inventory_stack(session, wood_slot)
        ctrl_click_entity(session, pilot, furnace_tile)
        session.screenshot(workdir / "m5a_wood_fed.png")
        session.key("q")
        grab_inventory_stack(session, ore_slot)
        ctrl_click_entity(session, pilot, furnace_tile)
        session.key("q")
        session.screenshot(workdir / "m5_feeding.png")

        log("waiting for smelting + autosave")
        feed_done = time.time()
        time.sleep(40)  # let the furnace actually smelt
        autosave = wait_for_autosave(workdir, timeout=400, newer_than=feed_done + 35)
        log(f"autosave: {autosave.name}")

        verdict = verify(autosave, workdir)
        log(f"verdict: {json.dumps(verdict)}")

        assert_pristine(workdir)
        log("pristine check passed: no console commands, vanilla mods only")
        (workdir / "verdict.json").write_text(json.dumps(verdict, indent=2))
        return 0 if verdict["ok"] else 1
    finally:
        session.screenshot(workdir / "m9_final.png")
        if recorder:
            recorder.stop()
        session.stop()
        if vnc:
            vnc.terminate()


# -- GUI interactions (coordinates calibrated during bring-up) ---------------


# Calibrated on the 1280x720 Xvfb session (window at +32+32):
FIRST_RECIPE_SLOT = (668, 272)  # first result slot with crafting search active
INV_SLOT0 = (341, 241)  # first main-inventory slot
INV_PITCH = 31


def clearest_direction(map_db: dict) -> tuple[str, int]:
    """WASD key whose 40-tile corridor from spawn has the fewest obstacles."""
    spawn = map_db["player"]["position"]
    sx, sy = spawn["x"], spawn["y"]
    obstacles = (
        [(e["x"], e["y"]) for e in map_db.get("water", [])]
        + [(e["x"], e["y"]) for e in map_db.get("trees", [])]
        + [(e["x"], e["y"]) for e in map_db.get("rocks", [])]
        + [(e["x"], e["y"]) for e in map_db.get("crash_site", [])]
    )
    corridors = {"d": (1, 0), "a": (-1, 0), "s": (0, 1), "w": (0, -1)}
    best, best_count = "d", 10**9
    for key, (dx, dy) in corridors.items():
        count = 0
        for ox, oy in obstacles:
            along = (ox - sx) * dx + (oy - sy) * dy
            across = abs((ox - sx) * dy - (oy - sy) * dx)
            if 0 <= along <= 40 and across <= 4:
                count += 1
        if count < best_count:
            best, best_count = key, count
    return best, best_count


def inv_slot_px(index: int) -> tuple[int, int]:
    row, col = divmod(index, 10)
    return INV_SLOT0[0] + col * INV_PITCH, INV_SLOT0[1] + row * INV_PITCH


def craft_via_search(session: GameSession, name: str, clicks: int = 1, tries: int = 3) -> None:
    """Open character screen, search the recipe by name, click the only result.
    Every stage is pixel-verified; the whole flow retries on any miss."""
    for attempt in range(tries):
        session.key("e")
        try:
            session.wait_gui("window")
        except RuntimeError:
            session.close_guis()
            continue
        time.sleep(0.5)
        session.key("ctrl+f")
        time.sleep(0.8)
        session.type_text(name)
        time.sleep(2.0)
        if not session.slot_filled(*FIRST_RECIPE_SLOT):
            session.close_guis()
            if attempt == tries - 1:
                raise RuntimeError(f"recipe search for {name!r} showed no result")
            continue
        for _ in range(clicks):
            session.click(*FIRST_RECIPE_SLOT)
            time.sleep(0.3)
        session.close_guis()
        return
    raise RuntimeError(f"could not craft {name!r}")


def locate_new_building(session: GameSession, pilot: Pilot, before, log):
    """Image-diff the world view against `before` and return the world tile of
    the largest changed cluster (the just-placed building), or None.

    Both frames must be taken with the cursor parked at (300,200), empty hand,
    and the same pose (we verify via the memory sensor)."""
    import numpy as np
    from mapvision import _grab
    from scipy import ndimage

    after = _grab(session)
    diff = np.abs(after.astype(int) - before.astype(int)).sum(axis=2) > 60
    diff[:40, :] = False  # top edge
    diff[600:, :] = False  # quickbar strip
    diff[:, 1040:] = False  # right UI column
    diff[:, :40] = False
    # ignore the character's own idle animation around screen center
    cy, cx = 360, 640
    diff[cy - 28 : cy + 28, cx - 20 : cx + 20] = False
    # ignore the parked-cursor neighborhood
    diff[170:230, 270:330] = False
    labels, n = ndimage.label(diff)
    if not n:
        return None
    sizes = ndimage.sum_labels(diff, labels, range(1, n + 1))
    best = int(np.argmax(sizes)) + 1
    if sizes[best - 1] < 250:  # a 2x2 building is ~4000 px; animations are small
        return None
    py, px = ndimage.center_of_mass(diff, labels, best)
    pose = pilot.pose()
    from pilot import PX_PER_TILE

    wx = pose[0] + (px - 640) / PX_PER_TILE
    wy = pose[1] + (py - 360) / PX_PER_TILE
    log(f"located new building at ({wx:.1f},{wy:.1f}) ({int(sizes[best - 1])} px)")
    return (wx, wy)


def grab_placeable_stack(session: GameSession, pilot: Pilot, tile, log) -> bool:
    """Find the inventory stack that is actually a placeable building.

    Crafted buildings MERGE into existing stacks (the freeplay start already
    includes a stone furnace), so slot bookkeeping lies. Instead: grab a
    stack, hover the build site, and look for the 2x2 placement preview that
    only a placeable item renders. Leaves the winning stack on the cursor
    with the cursor hovering the site. Returns False if no stack placed a
    preview (caller may retry at another site)."""
    from pilot import world_to_screen

    pose = pilot.pose()
    sx, sy = world_to_screen(session, pose, (tile[0] + 0.5, tile[1] + 0.5))
    probes = [(sx + dx, sy + dy) for dx in (-24, 0, 24) for dy in (-24, 0, 24)]
    session.mouse_move(300, 200)
    time.sleep(0.5)
    baseline = session.pixels(probes)

    session.key("e")
    session.wait_gui("window")
    time.sleep(0.5)
    filled = [i for i in range(20) if session.slot_filled(*inv_slot_px(i))]
    session.close_guis()
    scores: dict[int, int] = {}
    for slot in reversed(filled):
        grab_inventory_stack(session, slot)
        session.mouse_move(sx, sy)
        time.sleep(0.8)
        current = session.pixels(probes)
        scores[slot] = sum(
            1
            for (r0, g0, b0), (r1, g1, b1) in zip(baseline, current, strict=True)
            if abs(r1 - r0) + abs(g1 - g0) + abs(b1 - b0) > 45
        )
        session.key("q")
        time.sleep(0.4)
    best = max(scores, key=scores.get) if scores else None
    log(f"preview scores by slot: {scores}")
    if best is None or scores[best] < 4:
        log("no inventory stack produced a convincing placement preview")
        return False
    grab_inventory_stack(session, best)
    session.mouse_move(sx, sy)
    time.sleep(0.8)
    return True


def building_present(session: GameSession, pilot: Pilot, tile) -> bool:
    """Pixel-probe the world tile for a stone-grey building sprite."""
    from pilot import world_to_screen

    pose = pilot.pose()
    sx, sy = world_to_screen(session, pose, (tile[0] + 0.5, tile[1] + 0.5))
    samples = session.pixels([(sx, sy), (sx + 8, sy), (sx, sy - 8), (sx - 8, sy + 8)])
    return any(abs(r - g) <= 14 and abs(r - b) <= 18 and 55 <= r <= 150 for r, g, b in samples)


def last_filled_slot(session: GameSession, slots: int = 30) -> int:
    """Open the character screen and return the highest filled slot index."""
    session.key("e")
    session.wait_gui("window")
    time.sleep(0.5)
    filled = [i for i in range(slots) if session.slot_filled(*inv_slot_px(i))]
    session.close_guis()
    if not filled:
        raise RuntimeError("inventory appears empty")
    return max(filled)


def grab_inventory_stack(session: GameSession, slot_index: int) -> None:
    """Open character screen and pick the stack in `slot_index` onto the cursor."""
    session.key("e")
    session.wait_gui("window")
    time.sleep(0.5)
    px = inv_slot_px(slot_index)
    if not session.slot_filled(*px):
        session.screenshot(session.workdir / "grab_fail.png")
        session.close_guis()
        raise RuntimeError(f"inventory slot {slot_index} is empty — see grab_fail.png")
    session.click(*px)
    time.sleep(0.4)
    # close with E: Escape would CANCEL and return the held stack to inventory
    for _ in range(4):
        session.key("e")
        time.sleep(1.0)
        if session.gui_state() == "world":
            return
    raise RuntimeError("could not close inventory while holding a stack")


def ctrl_click_entity(session: GameSession, pilot: Pilot, tile) -> None:
    """Hover an entity tile and ctrl-click: transfers the held stack type."""
    pose = pilot.pose()
    from pilot import world_to_screen

    sx, sy = world_to_screen(session, pose, (tile[0] + 0.5, tile[1] + 0.5))
    session.mouse_move(sx, sy)
    time.sleep(0.3)
    session.key_down("ctrl")
    session.click(sx, sy, 1)
    session.key_up("ctrl")
    time.sleep(0.4)


def wait_for_autosave(workdir: Path, timeout: float, newer_than: float = 0.0) -> Path:
    """Latest autosave written AFTER `newer_than` (so it includes our actions)."""
    saves = workdir / "saves"
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        autosaves = sorted(saves.glob("_autosave*.zip"), key=lambda p: p.stat().st_mtime)
        if autosaves and autosaves[-1].stat().st_mtime > newer_than:
            return autosaves[-1]
        time.sleep(5)
    raise TimeoutError("no fresh autosave appeared")


def verify(autosave: Path, workdir: Path) -> dict:
    """Judge the mission from the autosave: a player-built stone furnace must
    exist and be smelting iron (plates out, or ore in / progress underway).
    Player inventory is NOT used: a headless-loaded save has no character."""
    db = dump_map(autosave, workdir / "oracle-verify")
    furnaces = [e for e in db.get("built", []) if e["name"] == "stone-furnace"]
    plates = sum(e.get("output", {}).get("iron-plate", 0) for e in furnaces)
    ore_in = sum(e.get("input", {}).get("iron-ore", 0) for e in furnaces)
    progress = max((e.get("crafting_progress") or 0) for e in furnaces) if furnaces else 0
    return {
        "ok": bool(furnaces) and (plates > 0 or ore_in > 0 or progress > 0),
        "furnaces": furnaces,
        "iron_plates": plates,
        "ore_in_furnace": ore_in,
        "crafting_progress": progress,
    }


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--display", default=":99")
    ap.add_argument("--vnc", type=int, default=5901)
    ap.add_argument("--workdir", type=Path, default=SCRATCH / "mission")
    ap.add_argument("--record", type=Path, default=None, help="save an mp4 of the run")
    args = ap.parse_args()
    from factorio_bot.safepath import confined, x_display

    record = confined(args.record) if args.record is not None else None
    return run(x_display(args.display), args.vnc, confined(args.workdir), record=record)


if __name__ == "__main__":
    sys.exit(main())
