# Tick-accurate mover — running log and results

Goal: move the character with near frame (1 tick) and block (1 tile) accuracy,
time-efficiently (wall time ≈ distance / running speed, no settle padding).

Status: **in progress** — this file is the running log; numbers land here as
they are measured. Final results replace this notice.

## Dependencies

The repo venv has numpy+scipy only. cv2 and python-xlib come from nix:

```sh
nix-shell -p "python3.withPackages(p:[p.opencv4 p.numpy p.scipy p.xlib p.pytest])" \
  --run 'python -m pytest tests/ -q'
```

Do not pip-install opencv wheels on NixOS (dynamic linking breaks).

## Plan of record

1. `fastinput.py` — persistent XTEST connection (python-xlib) + mmap framebuffer
   grab (Xvfb -fbdir, XWD format): no subprocess per event.
2. `elfsym.py` — pure-Python ELF .symtab reader (191k symbols, PIE → relocate by
   load base from /proc/pid/maps).
3. `ticksensor.py` — locate the game tick counter (uint32, +1/tick, frozen on
   pause) by differential scan; persist offsets for ms re-lock.
4. `tracer.py` + `traceana.py` — ≥5 kHz change-only poller of (tick, x, y);
   analysis: per-tick displacement, latency in ticks, jitter.
5. `hwwatch.py` — ptrace debug-register watchpoint experiment (read-only).
6. `flowvision.py` — cv2.phaseCorrelate ground truth of world scroll.
7. `octile.py` + `tickmover.py` — octile leg planning in integer ticks,
   execution synced to the tick counter.
8. `bench_mover.py` — characterisation + ≥100-move benchmark vs old walk_to.

## Measured constants

(to be filled by measurement — nothing here is trusted from theory)

| constant | value | how measured |
|---|---|---|
| per-event input cost (xdotool) | TBD | |
| per-event input cost (XTEST persistent) | TBD | |
| frame grab cost (import subprocess) | TBD | |
| frame grab cost (fbdir mmap) | TBD | |
| cardinal step tiles/tick | TBD | |
| diagonal step tiles/tick (per axis) | TBD | |
| key→motion latency (ticks) | TBD | |
| px/tile at default zoom | TBD | |

## Benchmark results

TBD

## How to rerun

TBD
