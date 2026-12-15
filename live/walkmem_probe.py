"""Live investigation: read the engine's own walkability model from memory.

Boots a private GUI game (lab pattern, seed 424242), harvests the live
Surface* with a one-shot hardware EXECUTE breakpoint while the character
walks, attaches live/walkmem.WalkMap, and then measures everything the
WALKMEM.md report needs:

- tile ids read from live memory vs ground-truth tile NAMES from a headless
  oracle dump of the SAME master save (live/oracle.dump_tiles) — id<->name
  consistency and agreement % over the full +-96-tile spawn rectangle
  (includes lake chunks);
- blocked answers (live Tile::collisionMasks & character mask) vs the
  data-driven walkmodel profile answers;
- the CollisionMask bit -> layer-name mapping read from the live
  PrototypeList<CollisionLayerPrototype>, cross-checked against the dump;
- per-query / per-window latencies for pread vs preadv-into-preallocated vs
  process_vm_readv;
- UPS impact of the breakpoint harvest.

Usage (about 5 minutes, ~2 of which are the GUI boot):
    nix-shell -p "python3.withPackages(p:[p.opencv4 p.numpy p.scipy p.xlib p.pytest])" \
        --run 'python live/walkmem_probe.py OUT_DIR [TILES_JSON_CACHE]'
"""

from __future__ import annotations

import json
import os
import shutil
import statistics
import sys
import tempfile
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from live import oracle, walkmem  # noqa: E402
from live.driver import GameSession  # noqa: E402
from live.fastinput import XInput  # noqa: E402
from live.lab import create_save  # noqa: E402
from live.ticksensor import TickSensor  # noqa: E402
from live.walkmodel import WalkModel  # noqa: E402

DISPLAY = ":98"
REGION = (-96, -96, 192, 192)  # covers the spawn lake (nearest water ~44 tiles out)


def bench(fn, n: int, warmup: int = 20) -> dict:
    for _ in range(warmup):
        fn()
    samples = []
    for _ in range(n):
        t0 = time.perf_counter_ns()
        fn()
        samples.append((time.perf_counter_ns() - t0) / 1000.0)
    return {
        "n": n,
        "p50_us": round(statistics.median(samples), 2),
        "p95_us": round(sorted(samples)[int(0.95 * n)], 2),
        "mean_us": round(statistics.fmean(samples), 2),
    }


def main() -> None:
    from factorio_bot.safepath import confined

    # Both paths resolved and kept to the checkout or the cwd.
    out_dir = confined(sys.argv[1] if len(sys.argv) > 1 else ROOT / "live" / "runs" / "walkmem")
    out_dir.mkdir(parents=True, exist_ok=True)
    results: dict = {}
    rundir = Path(tempfile.mkdtemp(prefix="walkmem-probe-"))
    save = create_save(rundir)

    # ---- ground truth first (headless, no GUI yet): tile names per position
    tiles_cache = confined(sys.argv[2]) if len(sys.argv) > 2 else out_dir / "tiles-truth.json"
    if tiles_cache.exists():
        truth = json.loads(tiles_cache.read_text())
        print(f"[probe] tile truth from cache {tiles_cache}")
    else:
        print("[probe] dumping ground-truth tile names (headless, save copy) ...", flush=True)
        truth = oracle.dump_tiles(save, rundir / "oracle-work", *REGION)
        tiles_cache.write_text(json.dumps(truth))
    names = truth["names"]
    grid = np.array(truth["grid"], dtype=np.int32)  # 1-based indices into names
    print(f"[probe] truth: {grid.shape} tiles, {len(names)} distinct names: {names}")

    ents_cache = out_dir / "entities-truth.json"
    if ents_cache.exists():
        etruth = json.loads(ents_cache.read_text())
        print(f"[probe] entity truth from cache {ents_cache}")
    else:
        print("[probe] dumping ground-truth entities (headless, save copy) ...", flush=True)
        etruth = oracle.dump_map(
            save, rundir / "oracle-ents", radius=96, trees_cap=5000, rocks_cap=1000, water_cap=0
        )
        ents_cache.write_text(json.dumps(etruth))
    print(f"[probe] entity truth: {len(etruth['trees'])} trees, {len(etruth['rocks'])} rocks")

    live_save = rundir / "game-save.zip"
    shutil.copyfile(save, live_save)
    session = GameSession(
        workdir=rundir / "game", save=live_save, display=DISPLAY, fbdir=rundir / "fb"
    )
    sensors: list = []
    wm = None
    try:
        print("[probe] starting Factorio GUI ...", flush=True)
        session.start()
        session.wait_loaded()
        session.ensure_ingame()
        xi = XInput(session.display)
        tick = None
        for attempt in range(3):  # the rate-window scan is sensitive to UPS dips
            try:
                tick = TickSensor.find(session)
                break
            except RuntimeError as e:
                print(f"[probe] tick scan attempt {attempt + 1} failed: {e}", flush=True)
                time.sleep(3.0)
        if tick is None:
            tick = TickSensor.find(session)
        sensors.append(tick)
        results["ups_baseline"] = round(tick.measure_ups(1.0), 2)

        # ---- harvest Surface* while the character walks
        print("[probe] harvesting Surface* via hw exec breakpoint ...", flush=True)
        held, _ = xi.set_keys({"d"}, set())
        t0, k0 = time.monotonic(), tick.read()
        try:
            surface, info = walkmem.harvest_surface_ptr(session.pid, log=print)
        finally:
            xi.set_keys(set(), held)
        t1, k1 = time.monotonic(), tick.read()
        results["harvest"] = {
            **{k: v for k, v in info.items() if k not in ("rdi", "masks")},
            "rdi": [hex(p) for p in info["rdi"]],
            "masks": [hex(m) for m in info["masks"]],
            "ups_during_harvest": round((k1 - k0) / (t1 - t0), 2),
        }
        results["ups_after_harvest"] = round(tick.measure_ups(1.0), 2)
        print(f"[probe] surface=0x{surface:x} harvest={results['harvest']}")
        assert all(p == surface for p in info["rdi"]), "inconsistent this pointers"

        # ---- attach and validate against ground truth; offsets persist per build
        offs_cache = out_dir / "walkmem-offsets.json"
        offs_cache.unlink(missing_ok=True)
        t0 = time.perf_counter()
        wm = walkmem.WalkMap.attach(session.pid, surface, offsets_cache=offs_cache)
        cold_ms = (time.perf_counter() - t0) * 1000
        t0 = time.perf_counter()
        walkmem.WalkMap.attach(session.pid, surface, offsets_cache=offs_cache).close()
        warm_ms = (time.perf_counter() - t0) * 1000
        results["attach_ms"] = {
            "cold_symtab_parse": round(cold_ms, 1),
            "cached_offsets": round(warm_ms, 1),
        }
        print(f"[probe] attach: cold {cold_ms:.0f} ms, cached {warm_ms:.1f} ms")
        x0, y0, w, h = REGION
        ids = wm.window(x0, y0, w, h)
        gen = ids != 0xFFFF
        results["window_generated_tiles"] = int(gen.sum())
        results["window_total_tiles"] = int(ids.size)

        table = walkmem.IdNameTable()
        ys, xs = np.nonzero(gen)
        for yy, xx in zip(ys.tolist(), xs.tolist(), strict=True):
            table.add(int(ids[yy, xx]), names[grid[yy, xx] - 1])
        good, total = table.agreement()
        id2name = table.table()
        results["id_name"] = {
            "observations": total,
            "agree_with_majority": good,
            "agreement_pct": round(100.0 * good / total, 4),
            "distinct_ids": len(id2name),
            "distinct_names": len(set(id2name.values())),
            "conflicts": {str(k): v for k, v in table.conflicts().items()},
            "table": {str(k): v for k, v in sorted(id2name.items())},
        }
        water_names = {"water", "deepwater"}
        water_truth = np.isin(grid, [i + 1 for i, n in enumerate(names) if n in water_names])
        results["water_tiles_in_region"] = int((water_truth & gen).sum())
        print(
            f"[probe] id<->name agreement {results['id_name']['agreement_pct']}% "
            f"over {total} tiles, {len(id2name)} ids, "
            f"{results['water_tiles_in_region']} water tiles"
        )

        # ---- collision layer bit -> name mapping from live memory
        model = WalkModel.load(build="2.0.77")
        profile = model.default_profile()
        tile_truth = {
            nm: (tid, set(model.tiles[nm]["layers"]))
            for tid, nm in id2name.items()
            if nm in model.tiles
        }
        bits, shift = wm.bit_names(tile_truth)
        results["layer_bits"] = {str(k): v for k, v in sorted(bits.items())}
        results["layer_bit_shift"] = shift
        prof_mask = wm.profile_mask(bits, profile)
        harvested = [m & walkmem.MASK_LAYER_BITS for m in info["masks"]]
        results["profile_mask_from_layers"] = hex(prof_mask)
        results["profile_mask_in_harvested"] = prof_mask in harvested

        # ---- blocked answers: live table vs data-driven walkmodel profile.
        # The harvested mask can belong to any colliding entity that tick
        # (biters walk too); the layer-derived profile mask is the character's.
        name_blocked = np.array(
            [model.blocked_by_tile(names[i - 1], profile) for i in range(1, len(names) + 1)]
        )
        blocked_model = name_blocked[grid - 1]
        results["blocked_agreement"] = {}
        for label, mask in [("profile_mask", prof_mask)] + [
            (f"harvested_{i}", m) for i, m in enumerate(dict.fromkeys(harvested))
        ]:
            blocked_live = wm.blocked_window(mask, x0, y0, w, h)
            agree = (blocked_live == blocked_model) & gen
            results["blocked_agreement"][label] = {
                "mask": hex(mask),
                "agree": int(agree.sum()),
                "tiles": int(gen.sum()),
                "agreement_pct": round(100.0 * agree.sum() / gen.sum(), 4),
                "blocked_live_count": int((blocked_live & gen).sum()),
                "blocked_model_count": int((blocked_model & gen).sum()),
            }
        print(f"[probe] blocked agreement {json.dumps(results['blocked_agreement'], indent=1)}")
        char_mask = prof_mask if prof_mask else (harvested[0] if harvested else 0)
        # masks of known tiles, decoded to layer names, vs the data dump
        decode_ok = {}
        for nm in names:
            tid = next((i for i, n in id2name.items() if n == nm), None)
            if tid is None:
                continue
            live_layers = {bits.get(b, f"bit{b}") for b in range(56) if int(wm.masks[tid]) >> b & 1}
            dump_layers = set(model.tiles[nm]["layers"]) if nm in model.tiles else None
            decode_ok[nm] = {
                "live": sorted(live_layers),
                "dump": sorted(dump_layers) if dump_layers is not None else None,
                "match": dump_layers == live_layers,
            }
        results["tile_mask_decode"] = decode_ok
        n_match = sum(1 for v in decode_ok.values() if v["match"])
        print(f"[probe] layer-name decode: {n_match}/{len(decode_ok)} tiles match the dump")

        # ---- latency benchmarks
        rng = np.random.default_rng(42)
        pts = rng.integers(-80, 80, size=(4096, 2))
        it = iter(range(10**9))

        def one_tile():
            i = next(it) % 4096
            wm.tile_id(int(pts[i, 0]), int(pts[i, 1]))

        out32 = np.empty((32, 32), dtype=np.uint16)
        out128 = np.empty((128, 128), dtype=np.uint16)
        chunk_ptr = wm.chunk_ptr(0, 0)
        buf = bytearray(walkmem.CHUNK_TILES_BYTES)
        view = memoryview(buf)
        vm = walkmem._ProcessVmReader(session.pid)

        results["latency"] = {
            "tile_id_us": bench(one_tile, 5000),
            "window_32x32_us": bench(lambda: wm.window(0, 0, 32, 32, out=out32), 2000),
            "window_128x128_us": bench(lambda: wm.window(-64, -64, 128, 128, out=out128), 500),
            "blocked_128x128_us": bench(
                lambda: wm.blocked_window(char_mask, -64, -64, 128, 128, ids_out=out128), 500
            ),
            "pread_3072_bytes_us": bench(
                lambda: os.pread(wm.mem_fd, walkmem.CHUNK_TILES_BYTES, chunk_ptr), 5000
            ),
            "preadv_3072_prealloc_us": bench(lambda: os.preadv(wm.mem_fd, [view], chunk_ptr), 5000),
            "process_vm_readv_3072_us": bench(
                lambda: vm.read_into([(chunk_ptr, walkmem.CHUNK_TILES_BYTES)], buf), 5000
            ),
            "process_vm_readv_32cols_us": bench(
                lambda: vm.read_into([(chunk_ptr + 96 * i, 96) for i in range(32)], buf),
                5000,
            ),
        }
        print(f"[probe] latency: {json.dumps(results['latency'], indent=1)}")

        # ---- entities: live chunk bucket grid (Chunk+0xc50) vs oracle positions
        try:
            results["entities"] = ent_res = {}
            t0 = time.perf_counter_ns()
            cells: dict[tuple[int, int], list[int]] = {}
            nchunks = 0
            for ccx in range(-2, 2):
                for ccy in range(-2, 2):
                    lists = wm.entity_lists(ccx, ccy)
                    if lists is not None:
                        nchunks += 1
                        cells.update(lists)
            sweep_us = (time.perf_counter_ns() - t0) / 1000.0
            uniq = {e for v in cells.values() for e in v}
            ent_res["sweep"] = {
                "chunks_swept": 16,
                "chunks_generated": nchunks,
                "cells_with_entities": len(cells),
                "entity_refs": sum(len(v) for v in cells.values()),
                "unique_entities": len(uniq),
                "sweep_us": round(sweep_us, 1),
            }
            orc = [
                e
                for e in etruth["trees"] + etruth["rocks"]
                if -64 <= e["x"] < 64 and -64 <= e["y"] < 64
            ]
            found = sum(1 for e in orc if cells.get(walkmem.entity_cell(e["x"], e["y"])))
            ent_res["oracle_recall"] = {
                "oracle_trees_rocks": len(orc),
                "position_cell_occupied_live": found,
                "recall_pct": round(100.0 * found / max(1, len(orc)), 2),
            }
            from collections import Counter

            mask_sets: Counter = Counter()
            for ent in uniq:
                try:
                    m = wm.entity_mask(ent)
                except OSError:
                    continue
                mask_sets[frozenset(bits.get(b, f"bit{b}") for b in range(56) if m >> b & 1)] += 1
            ent_res["mask_sets"] = [
                {"layers": sorted(k), "count": c} for k, c in mask_sets.most_common(8)
            ]
            ent_res["tree_default_layers"] = sorted(model.type_layers.get("tree", []))
            print(f"[probe] entities: {json.dumps(ent_res, indent=1)}")
        except Exception as e:  # noqa: BLE001 - investigation stage, report and keep going
            results["entities"] = {"error": repr(e)}
            print(f"[probe] entity investigation failed: {e!r}")

        results["ups_end"] = round(tick.measure_ups(1.0), 2)
    finally:
        for s in sensors:
            s.close()
        if wm is not None:
            wm.close()
        session.stop()
        shutil.rmtree(rundir, ignore_errors=True)

    out = out_dir / "probe-results.json"
    out.write_text(json.dumps(results, indent=2))
    print(f"[probe] wrote {out}")


if __name__ == "__main__":
    main()
