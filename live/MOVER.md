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

All measured live on Factorio 2.0.77, fresh `--create` map (seed 424242),
Xvfb 1280x720 llvmpipe, 60.0 UPS, vanilla + DLC, achievements enabled.

| constant | value | how measured |
|---|---|---|
| per-event input cost (xdotool) | 16.84 ms | 60 keydown/keyup subprocess calls |
| per-event input cost (XTEST persistent) | 0.015 ms | 600 fake_input+flush on one Display |
| frame grab (import subprocess) | 255 ms | one `import -window root` |
| frame grab (fbdir mmap) | ~2 ms | mmap re-read of Xvfb's XWD file, green channel |
| cardinal step | exactly 38/256 tiles/tick (0.1484) | tick-exact int32 pose deltas over 24..40-tick holds, 16 trials |
| diagonal step | exactly 27/256 tiles/tick per axis (ratio 0.7105) | same |
| key→motion press latency | 1 tick, constant (16/16 trials) | tracer: X-event timestamp vs first moving tick |
| key→motion release latency | 1 tick, constant (16/16 trials) | tracer: X-event timestamp vs last moving tick |
| N-tick hold accuracy | achieved == commanded, 16/16 | ticks between press/release vs moving ticks |
| px/tile (this window config) | 47.12 (NOT the nominal 32) | least squares scroll-vs-pose over 37 frames |
| tick counter | int32, +1/tick, 139 mirrors; frozen on ESC pause | differential scan + pause discriminator, 11 s |
| tick cross-check | autosave tick 43240 vs sensor 50418, Δ=7178 ≈ 2 min | oracle dump of autosave vs live read |
| pose | int32 fixed-point pair (tiles*256), 6 tick-exact mirrors | tick-exact scan (live/poselock.py), 9.5 s |
| vision vs memory pose | 0.066 tiles RMS per frame step | phaseCorrelate scroll vs pose delta, 37 frames |

A float32 "pose" that passed all 14 passes of the legacy differential scan
turned out to be a non-simulation follower variable (froze mid-hold, jumped to
junk). Tick-exactness — delta == ticks x step within ±2/256 over a
tick-counter-measured interval — is the only filter that reliably pins the
authoritative MapPosition; live/poselock.py implements it (9.5 s lock).

## Benchmark results

TBD

## How to rerun

Everything runs on a private Xvfb; nothing touches `~/.factorio`.

```sh
NIXPY='nix-shell -p "python3.withPackages(p:[p.opencv4 p.numpy p.scipy p.xlib p.pytest])" --run'

# quick acceptance (boots a fresh seed-424242 map, ~4 min): tick+pose lock,
# three moves, asserts err <= 0.25 and efficiency >= 0.6
$NIXPY 'python live/tickmover_selftest.py'

# interactive lab for measurements / full benchmark
$NIXPY 'python live/lab.py live/runs/lab1' &     # boots game, serves socket
$NIXPY 'python live/labctl.py live/runs/lab1/lab.sock "print(session.pid)"'
# benchmark stages are plain snippets over labctl: see the calls recorded in
# this file's history; results land in live/runs/lab1/bench_*.json
echo __shutdown__ | $NIXPY 'python live/labctl.py live/runs/lab1/lab.sock'

# unit tests + lint
$NIXPY 'python -m pytest -q -m "not game"'
ruff check live/ tests/
```
