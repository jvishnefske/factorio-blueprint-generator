# Tick-accurate mover — running log and results

Goal: move the character with near frame (1 tick) and block (1 tile) accuracy,
time-efficiently (wall time ≈ distance / running speed, no settle padding).

Status: **complete** — acceptance benchmark measured 2026-12-09; results below.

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

## Benchmark results (measured 2026-12-09)

Lab sessions on a fresh seed-424242 map (llvmpipe Xvfb 1280x720, 59.96 UPS
measured, vanilla + DLC, achievements on); tick counter and pose locked by
scan. Obstacle grid from an oracle dump of the session's own autosave — the
freeplay crash site only exists after a player joins, so a `--create` master
save can never show it. Raw per-move rows: `live/runs/lab1/bench_*.json`
(gitignored). The moves/holds/baseline all ran in one consistent pass after
the grid fixes; the UPS-degraded set ran in a second session (same code;
rebooted after a labctl-timeout crash of the lab, since fixed).

### Point-to-point moves — 110 random open-ground targets, 6–59 tiles, chained

| metric | TickMover | walk_to (tol 0.4) | walk_to tol 0.25 (n=30) |
|---|---|---|---|
| error p50 (tiles) | **0.050** | 0.214 | 0.163 |
| error p95 | **0.074** | 0.371 | 0.232 |
| error max | **0.099** | 0.395 | 0.245 |
| within 0.25 tiles | **110/110** | 67/110 (61%) | 30/30 (by construction) |
| efficiency p50 | **0.946** | 0.892 | 0.849 |
| efficiency p5 | 0.766 | 0.732 | 0.646 |
| eff ≥20-tile moves p50 / p5 | **0.965 / 0.839** | 0.940 / 0.862 | — |
| total wall vs ideal | 376.5 s / 351.6 s = **0.934** | 386.7 s / 350.6 s = 0.907 | — |
| control-loop CPU | p50 5.9% of a core (p95 16%) | 0.6% + xdotool children (1.2–1.8% incl. children) | — |

walk_to stops inside its 0.4 tolerance (walks ~0.2–0.3 tiles less per move);
forced to the mover's accuracy class (tol 0.25) its efficiency drops to
p50 0.849 / p5 0.646. Mover CPU is almost entirely the `tick.wait` spin.

### Obstacle set — 40 targets with blocked line of sight

39/40 reached within 0.25 tiles (p50 error of successes 0.056); efficiency
p50 0.904, p5 0.583; 9 replans across 7 moves. The one failure gave up 12.2
tiles short in a dense-forest pocket where the cell-quantized grid has no
connected path although sliver gaps are physically walkable — a grid
granularity limitation, not a timing error.

### 60 N-tick holds, 5–80 ticks, all 8 directions

- displacement ÷ exact per-tick step == commanded ticks: 55/60 exact,
  5/60 off by one → **60/60 within 1 tick** (mean |err| 0.083 ticks).
- X-event interval cross-check agrees (press→release ticks = commanded ± 1).
- press/release latency: 1 tick constant in the dedicated tracer run (16/16,
  constants table). Under benchmark vision load the tracer thread is
  GIL-starved and its moving-tick/latency numbers get noisy — displacement is
  the authoritative metric (the simulation is exact fixed point).

### OpenCV ground truth

phaseCorrelate scroll (4 sub-windows, character + GUI excluded) sampled every
~0.12 s in a background thread through every hold. px/tile by least squares
over the 60 holds: **47.97** (47.12 in the earlier session). Memory pose vs
vision displacement: **RMS 0.010 tiles**, p95 0.017, max 0.021, 60/60 holds
with valid vision. The pose sensor and the screen agree to ~1/100 tile.

### Behaviour when UPS < 60

- Fair CPU contention cannot slow this sim: with 20 and then 60 busy-loop
  hogs on 20 cores, UPS stayed at 59.96 — an early-game tick is sub-ms, so
  the scheduler share it needs is tiny.
- cpulimit-style SIGSTOP duty-cycling the game does force low UPS but yields
  catch-up **bursts** (several sim ticks per resume; 2–4+ per 1 ms observed),
  not slow regular ticking. Input edges then cannot land on a chosen tick
  (leg issue lags of 8–13 ticks measured):
  - pure tick scheduling at ~32 UPS: move error p50 1.83 tiles, 0/15 within
    0.25; holds 8/15 within 1 tick (max 28) — the open-loop guarantee is gone;
  - with the closed-loop fallback now in `TickMover.goto` (detect bursts via
    issue lag, finish walk_to-style on pose readback): p50 0.30 / max 0.88 at
    ~30 UPS; p50 0.212, 9/15 within 0.25, max 0.49 at 42.5 UPS;
  - legacy walk_to under the same throttle: p50 0.19, max 0.37, 10/15 within
    0.25. A burst of B ticks moves B × 0.148 tiles per axis — the burst
    quantum is the accuracy floor for *any* input-driven control.
- Verdict: tick-exact control holds exactly at full UPS (60/60 above, under
  llvmpipe's 50–100 ms frame times — render jitter does not matter). Under
  synthetic multi-tick stalls no method beats the burst quantum; the mover
  now degrades to baseline-equivalent closed-loop accuracy instead of failing
  open-loop. Genuinely slow-but-regular sub-60 UPS (a big factory) was not
  reproducible on an empty map.

### Incidents (each cost a partial rerun; all fixed in-run)

- Grid holes: crash site absent from `--create` masters (dump from a live
  autosave now) and big-rock collision boxes spanning cells beyond their
  center (trees/rocks/crash-site now dump real bounding boxes).
- Character killed by a small biter while parked near a nest through the
  throttle experiments (defeat dialog pauses the sim). Respawned, re-locked
  pose; no benchmark rows affected.
- A labctl client timeout made the lab's reply raise BrokenPipeError and tear
  down the whole session mid-benchmark; the lab now survives client
  disconnects.

### Acceptance vs the brief

| requirement | result |
|---|---|
| ≥100 open-ground moves, error ≤ 0.25 | ✅ 110/110, p50 0.050, max 0.099 |
| obstacle routing | ⚠ 39/40 (dense-forest grid-connectivity failure) |
| 60 holds within 1 tick | ✅ 60/60 (55 exact) |
| vision cross-check | ✅ RMS 0.010 tiles @ 47.97 px/tile |
| efficiency on long moves | ✅ p50 0.965, p5 0.839 |
| old-vs-new baseline | ✅ 4× accuracy at equal-or-better efficiency |
| error flat at UPS < 60 | ⚠ exact at 60 UPS; stall-bursts floor at the burst quantum (best 9/15 ≤ 0.25 at 42.5 UPS, fallback = baseline accuracy) |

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
