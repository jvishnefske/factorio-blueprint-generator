# How many Factorio instances fit on one machine

Measured on the owner's workstation (i5-13600K, 20 threads, 62 GB RAM, no swap, Linux 6.18,
Factorio 2.0.77 Space Age) with `live/scale/`. Raw numbers: `docs/scale/<run>/` (`steps.csv`
one row per ramp step, `per-instance.csv`, `baseline.json`, `events.jsonl`, `summary.json`).

**These numbers were taken while other jobs of the owner were running** (an AlphaZero
training job and its four headless Factorio servers, a LAN-bot M5 run, a QEMU image build).
Each run's own baseline is in its `baseline.json` (MemAvailable, load, KSM, THP, cgroup).
The machine rebooted once mid-test (see "What the reboot cost"); after it the load was
lower at first and rose again when the owner's jobs restarted.

## Result

| mode | max stable N | what ended the ramp | RSS / PSS per instance | marginal system cost | UPS at the end |
|---|---|---|---|---|---|
| headless: server + protocol bot per instance (busy machine, 29 GB free) | 36 | memory floor (stop adding below 14 GiB MemAvailable) | 477 / 427 MB | 420 MB | min 59.75 |
| headless, same (idle start, 59 GB free, 30 GB scope budget) | 58 | the scope's memory budget (guard, see below), **not** CPU and not the machine | 481 / 432 MB | 469 MB (noisy: other jobs moved MemAvailable) | min 59.61 |
| X11: GUI game on Xvfb 960x540, XTEST bot | 8 | the scope's memory budget | 2750 / 2620 MB | 2535 MB | min 59.4 (autosave-derived) |
| one shared headless server, N protocol clients | **160, not a limit** (ramp stopped at its last step) | nothing: 60 UPS, 3.2 cores, 5.4 GB | client 47 / 37 MB, server 358 MB once | 34 MB per client | min 59.98 |

Notes:

* **"Max stable" means every instance kept >= 55 UPS at the last step**, held for 60 s after
  the last start. In every mode UPS stayed at 59.4-60 up to the step where the ramp ended.
  Nothing hit a CPU or UPS limit, so the true ceilings below are extrapolated, not measured.
* The 30 GB scope budget and the 14/10 GiB floors are *my* safety limits. The X11 and
  headless counts are therefore lower bounds. Extrapolation from the fits: RAM alone would
  allow about 130 headless or about 22 X11 instances on 62 GB; CPU is nearer:
  headless costs 0.32 core per instance (18.4 cores at 58 instances, with the owner's load on
  top) so ~60 per 20 threads; X11 costs ~1.9 cores per instance (software rendering under
  Xvfb, no GPU), so ~10. Those two are the likely real limits on this machine. Not measured.
* Per-instance headless figure is server (~364 MB PSS) plus the Python bot (~116 MB PSS) from
  a single-instance reading; the per-instance fit over 58 instances gives 431 MB total.
* X11 times to start: 28 s for the first, 35 s mean at 8. Headless: 2.5 s first, 5.7 s at 58.

## Is the limit 30? What it was

**30 did not reproduce as a RAM, CPU, port, fd, thread or Xvfb limit.** Headless ran to 58
with 60 UPS and X11 to 8 (RAM-capped). System limits are nowhere near: `ulimit -u` 255437,
`-n` 524288, threads-max 510874, pid_max 4194304, cgroup pids.max `max`, inotify 524288,
ports 35000-35999 free. `dmesg` is not readable without root, so the kernel log was not
checked.

**What did reproduce is a hard cap that depends on the player name length**, in the
protocol client (`live/netclient.py`) used by the one-server-many-clients variant:

| player name | example | client that joined last (old client) |
|---|---|---|
| 4 characters | `s053` | 53 (the 54th never joined) |
| 8 | `bot-0034` | 34 |
| 11 | `fbot-lan-26` | 26 |
| 16 | `factorio-bot-019` | 19 |

Cause: the server's `ConnectionAcceptOrDeny` carries one entry per connected peer. Once
the list exceeds one 508-byte datagram the server fragments it; `netproto.decode` left
fragments as raw bytes and nothing joined them, so the handshake timed out ("no
ConnectionAcceptOrDeny") even though the server had accepted the peer (log: `adding peer(54)`,
then a storm of resent confirms). With names of 9-10 characters the cap is about 30, which
is a plausible source of the owner's "30" (I cannot know the names he used). Fixed by
`netproto.Reassembler` + `netclient`; with the fix 70 clients joined in the probe and 160 in
the ramp. This only affects many players on one server, not the one-server-per-instance
variants. Evidence: `docs/scale/shared-repro/`, `docs/scale/shared-before-fix/`.

## The sharing theory (common processor memory blocks): not supported

"Sharing factor" = sum(RSS) / real system delta:

| mode | sum RSS / system delta at max N | PSS vs RSS | PSS fit: fixed + per instance |
|---|---|---|---|
| headless (busy) | 1.14 | 427 vs 477 MB (-10%) | 21 MB + 426 MB x N (r2 1.0) |
| headless (idle) | 1.02 | 432 vs 481 MB (-10%) | -1 MB + 431 MB x N |
| X11 | 1.08 | 2620 vs 2750 MB (-5%) | 28 MB + 2605 MB x N |
| shared server | 1.39 | 37 vs 47 MB | server 358 MB once + ~34 MB per client |

* 99% of a headless server's memory is private anonymous (431 of 432 MB private); only
  ~40 MB of its RSS is the file-backed binary, which the kernel does share (that is the 10%
  between RSS and PSS). The map, prototypes and heap are per-process.
* The "fixed" part of the fits is ~0 (system-level fits are negative from MemAvailable
  drift while other jobs ran). There is no big shared block to amortise. Closing one instance
  returns its PSS almost exactly (probe closes: 439 of 437 MB, 2760 of 2768 MB), so
  marginal cost = PSS; sharing cannot raise the count beyond RAM / PSS.
* So RSS-counting is only ~10% pessimistic. The honest count is RAM / ~0.43 GB headless,
  RAM / ~2.6 GB X11.

### KSM (kernel same-page merging)

* `live/scale/ksmwrap.py` calls `prctl(PR_SET_MEMORY_MERGE, 1)` before exec; on this 6.18
  kernel it returns `ok` and the setting is inherited. `--ksm` makes the bots launch the game
  through it.
* KSM was **0 (off) when I started and for the first headless runs**; the owner switched
  it on by hand during the session (`run=1`, seen in `docs/scale/x11/baseline.json` onward). The one-line command, for a fresh boot:
  `echo 1 | sudo tee /sys/kernel/mm/ksm/run`. I did not touch it.
* Run (`docs/scale/headless-ksm/`, ksmd on, 8 headless instances through the wrapper):
  PSS 421 MB per instance versus 431 without KSM: **-2%**. `pages_sharing` rose from the
  owner's pre-existing ~7000 pages to ~16000 (about 36 MB over 8 instances); `pages_volatile`
  stayed at 300-600 thousand pages, i.e. the heap keeps changing. KSM is not a lever here.
* THP: `madvise` (not changed; Factorio does not madvise).

## The orchestrator (`live/scale/`)

* `policy.py`: pure `decide(now, memory, instances, target, config, state, stop)` ->
  actions. Stop adding at MemAvailable < 14 GiB (priced as if the new instance costs the mean
  PSS of the running ones), close one instance per 5 s below 10 GiB (newest first, or highest
  PSS), memory that closing instances will return counts as available, swap growth also trips,
  per-instance PSS cap, hysteresis (no restart until 2 GiB above the add floor, a tripped
  ramp stays stopped), escalation to SIGKILL after 10 s, stop file closes everything.
* `orchestrator.py`: starts instances through an injectable `Launcher`; every process of an
  instance (the bot and what it spawns) is recorded as pid + `/proc/<pid>/stat` start time and
  a signal is sent only if the start time still matches, so a recycled pid is never hit.
  SIGTERM to the bot makes it leave and stop its game; SIGKILL of the recorded processes after
  the grace period. JSON-lines event log, stop file, `probe_close` times one lone close.
  A second guard maps the scope's cgroup headroom onto the same floors.
* `ramp.py` runs a mode and writes the CSVs; `run_scoped.sh` wraps it in
  `systemd-run --user --scope -p MemoryMax=<GB> -p MemorySwapMax=0 -p TasksMax=8000` (works
  here); the runner refuses to start without a cgroup memory limit.
* Instances: `bot.py` (headless server + protocol client walking and mining, or client only),
  `xbot.py` (GUI game on Xvfb, XTEST walking/mining), `modes.py` (commands, ports 35000+,
  displays :200+). Reuse of the `orchestrator` branch (PR #28): its design (a process handle
  with signal/exit, adopt-by-identity) informed the Handle/Launcher split; no code was merged or
  copied, its job scheduler and DB are out of scope here.

### The guard at work (`docs/scale/guard-demo/events.jsonl`)

A real run with virtual floors set just under the machine's free memory (add 53 GiB, close
51 GiB) and a memory hog in the runner eating 128 MB per tick after step 4:

```
step n=4 ok -> guard-trip avail 50.9 GiB live=6 -> close h005 (guard-ram, newest, SIGTERM)
-> closed after 3.56 s, exit 0, not killed, returned 439 MB -> avail above the floor,
post-guard step recorded (n=5), no instance started again -> stop: remaining 5 closed
```

It never came near the real 10 GiB floor on the 62 GB machine, so the real-floor trip was
exercised only through the cgroup budget path and this scaled demo, plus unit tests.

Cost of closing one instance (probe, lone close): headless 0.5 s (small N), 3.6 s (N=8), 5-7 s
(N=36-58, busy machine); X11 2.8 s; no SIGKILL needed, returns its PSS.

## What the reboot cost

The machine rebooted at 15:03, killing the shared-server run that was in progress (it had
already failed at 53 clients). Redone afterwards: the idle-baseline headless ramp, X11, shared (three times: the
failing 53-client repro, then with the fix), KSM and the guard demo. Not redone: the
pre-reboot busy-baseline headless run (36, complete) is still valid. `shared-before-fix`
has a wrong baseline (taken after its server started; fixed in `ramp.py` since).

## Not verified

* True CPU/UPS ceilings (never reached; extrapolated above). The ceiling from the machine's
  threads or from sharing the machine with the owner's load was not measured.
* The X11 UPS comes from autosave log gaps (a game's autosave is every 3600 ticks), so it is
  coarse; software rendering is inferred from CPU cost, `glxinfo` was not run.
* Whether the owner's "30" was this name-length cap.
* `dmesg` (root only).
* The real-game test `test_spike_against_real_server` fails here (mining times out at 10 s),
  also with the unmodified original `tools/netbot_spike.py`; unrelated to this change.
