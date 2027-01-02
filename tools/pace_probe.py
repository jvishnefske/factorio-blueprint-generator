"""Live measurements behind fast mode's pace check (live/FAST.md, "Pace").

Three steps, each on a real GUI game of its own (a COPY of the save, a private
Xvfb, its own work directory; only the session and the tick scan are attached:
no breakpoint, nothing written to the game's memory):

    python tools/pace_probe.py record SAVE WORK   # tick traces at speed 10 and 1, starved
    python tools/pace_probe.py replay TRACES...   # what measure_pace says on those traces
    python tools/pace_probe.py probe SAVE WORK    # boot / slow-down scenarios, starved

The game is starved by pinning its threads to a few CPUs shared with busy
loops; the rest of the host is left alone. SAVE must be a game that already
took a console command (an autosave of a ``--fast`` run): the probe types
``/c game.speed=N`` into it.
"""

from __future__ import annotations

import argparse
import bisect
import collections
import json
import multiprocessing as mp
import os
import shutil
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from live import fastmode  # noqa: E402

ALL_CPUS = sorted(os.sched_getaffinity(0))
#: (CPUs the game may use, or None for all; busy loops on each of them)
RECORD_CONFIGS = [
    (None, 0),
    (4, 0),
    (4, 3),
    (2, 0),
    (2, 3),
    (1, 0),
    (1, 3),
    (1, 8),
    (1, 16),
    (1, 32),
    (1, 64),
    (2, 40),
]


def log(*words) -> None:
    print(time.strftime("%H:%M:%S"), *words, flush=True)


def _hog(cpu: int) -> None:
    os.sched_setaffinity(0, {cpu})
    while True:
        pass


class Starved:
    """The game on `cpus` CPUs (None: all), each shared with `hogs` busy loops."""

    def __init__(self, pid: int, cpus: int | None, hogs: int):
        self.pid, self.hogs, self.procs = pid, hogs, []
        self.cpus = set(ALL_CPUS) if cpus is None else set(ALL_CPUS[-cpus:])

    def _pin(self, cpus: set[int]) -> None:
        for tid in os.listdir(f"/proc/{self.pid}/task"):
            try:
                os.sched_setaffinity(int(tid), cpus)
            except OSError:
                continue  # a thread that ended meanwhile

    def __enter__(self):
        self._pin(self.cpus)
        for cpu in self.cpus if self.hogs else ():
            for _ in range(self.hogs):
                proc = mp.Process(target=_hog, args=(cpu,), daemon=True)
                proc.start()
                self.procs.append(proc)
        time.sleep(2.0)
        return self

    def __exit__(self, *exc):
        for proc in self.procs:
            proc.kill()
        self._pin(set(ALL_CPUS))
        time.sleep(1.0)


def true_ups(tick, seconds: float = 6.0) -> float:
    t0, k0 = time.monotonic(), tick.read()
    time.sleep(seconds)
    return (tick.read() - k0) / (time.monotonic() - t0)


def boot(save: Path, work: Path):
    """(session, tick) of a game on a copy of `save`, its tick seen running."""
    from live.driver import GameSession
    from live.rig import free_display
    from live.sensors import acquire_tick

    work.mkdir(parents=True, exist_ok=True)
    copy = work / "probe-start.zip"
    shutil.copy(save, copy)
    session = GameSession(
        workdir=work / "game",
        save=copy,
        display=free_display(),
        fbdir=work / "fb",
        autosave_minutes=600,  # an autosave stalls the game: not what is measured here
    )
    session.start()
    try:
        session.wait_loaded()
        session.ensure_ingame()
        time.sleep(8)
        session.close_guis()
        for _ in range(4):
            tick = acquire_tick(session, prepare=session.close_guis, log=log, speed=10)
            time.sleep(2)
            if true_ups(tick, 3.0) > 30:
                return session, tick
            log("the scan locked a counter that is not the game tick; scanning again")
        raise SystemExit("no game tick found")
    except BaseException:
        session.stop()
        raise


def set_speed(session, tick, speed: int) -> None:
    for _ in range(2):
        taken = fastmode.console_command(session, fastmode.speed_command(speed), log=log, tick=tick)
        log(f"speed {speed} command taken: {taken}")
    time.sleep(1.0)


# -- record ----------------------------------------------------------------------


def record(save: Path, work: Path, seconds: float) -> None:
    session, tick = boot(save, work)
    runs = []
    try:
        for speed in (10, 1):
            set_speed(session, tick, speed)
            for cpus, hogs in RECORD_CONFIGS:
                with Starved(session.pid, cpus, hogs):
                    ticks = []
                    end = time.monotonic() + seconds
                    while time.monotonic() < end:
                        ticks.append((time.monotonic(), tick.read()))
                        time.sleep(0.002)
                ups = (ticks[-1][1] - ticks[0][1]) / (ticks[-1][0] - ticks[0][0])
                log(f"speed {speed}, cpus {cpus}, busy loops {hogs}: {ups:.1f} UPS")
                runs.append({"speed": speed, "cpus": cpus, "hogs": hogs, "ticks": ticks})
                (work / "traces.json").write_text(json.dumps({"runs": runs}))
    finally:
        session.stop()
    log("traces in", work / "traces.json")


# -- replay ----------------------------------------------------------------------


class Trace:
    """A recorded tick as a tick sensor with its own clock."""

    def __init__(self, ticks, start: float):
        self.t = [row[0] for row in ticks]
        self.k = [row[1] for row in ticks]
        self.now = start

    def wall(self) -> float:
        return self.now

    def sleep(self, seconds: float) -> None:
        self.now += seconds

    def read(self) -> int:
        return self.k[max(0, bisect.bisect_right(self.t, self.now) - 1)]


def windows(ticks, width: float) -> tuple[float, float]:
    """(lowest, highest) UPS over every window of `width` seconds, half-overlapping."""
    rates, trace = [], Trace(ticks, ticks[0][0])
    while trace.now + width <= ticks[-1][0]:
        k0 = trace.read()
        trace.sleep(width)
        rates.append((trace.read() - k0) / width)
        trace.sleep(-width / 2)
    return min(rates), max(rates)


def replay_run(run: dict) -> dict:
    ticks = run["ticks"]
    first, last = ticks[0][0], ticks[-1][0]
    verdicts = {False: collections.Counter(), True: collections.Counter()}
    ahead = looks = 0
    start = first
    while start + fastmode.PACE_MAX_S + 0.2 < last:
        for want_slow in (False, True):
            trace = Trace(ticks, start)
            pace = fastmode.measure_pace(
                trace,
                want_slow=want_slow,
                max_s=fastmode.SWITCH_PACE_MAX_S if want_slow else fastmode.PACE_MAX_S,
                wall=trace.wall,
                sleep=trace.sleep,
            )
            verdicts[want_slow][pace.verdict] += 1
        looks += 1
        start += 0.1
    k0 = ticks[0][1]
    for t, k in ticks:  # how far the count ran ahead of what speed 1 averages
        ahead = max(ahead, k - k0 - fastmode.SPEED1_MAX_UPS * (t - first))
        if k - k0 < fastmode.SPEED1_MAX_UPS * (t - first):
            k0, first = k, t
    return {
        "speed": run["speed"],
        "cpus": run["cpus"],
        "hogs": run["hogs"],
        "ups": (ticks[-1][1] - ticks[0][1]) / (last - ticks[0][0]),
        "windows": {str(w): windows(ticks, w) for w in (0.5, 1.0, 2.0)},
        "looks": looks,
        "verdicts": {("after slowing" if k else "pace"): dict(v) for k, v in verdicts.items()},
        "ticks_ahead_of_speed_1": round(ahead),
    }


def replay(paths: list[Path]) -> None:
    for path in paths:
        for run in json.loads(path.read_text())["runs"]:
            print(json.dumps(replay_run(run)))


# -- probe -----------------------------------------------------------------------


def probe(save: Path, work: Path) -> None:
    session, tick = boot(save, work)
    results = []

    def scenario(name, fn):
        t0 = time.monotonic()
        try:
            res = {"name": name, "ok": True, "result": fn()}
        except fastmode.FastModeError as exc:
            res = {"name": name, "ok": False, "error": str(exc)}
        res["seconds"] = round(time.monotonic() - t0, 1)
        results.append(res)
        log("RESULT", json.dumps(res))
        (work / "probe.json").write_text(json.dumps(results, indent=1))

    def boot_apply():
        fast = fastmode.FastMode(10)
        ups = fastmode.apply(fast, session, tick, log=log)
        return {"ups": round(ups or 0), "commands": fast.commands, "boots": fast.history}

    def slow_and_back():
        fast, seen = fastmode.FastMode(10), []
        with fastmode.slowed(
            fast, session, tick, lambda speed, ups: seen.append((speed, round(ups))), log=log
        ):
            inside = round(true_ups(tick, 3.0))
        return {"commands": fast.commands, "seen": seen, "ups_inside_block": inside}

    def judged():
        pace = fastmode.measure_pace(tick)
        return {"verdict": pace.verdict, "ups": round(pace.ups), "seconds": round(pace.seconds, 1)}

    try:
        log("pid", session.pid, "load", os.getloadavg()[0])
        for hogs in (0, 16, 32):  # a save that already runs at speed 10, on a starved host
            with Starved(session.pid, 1 if hogs else None, hogs):
                scenario(f"boot of a speed-10 save, {hogs} busy loops", boot_apply)
        log("the load taken off:", round(true_ups(tick)), "UPS")
        for hogs in (16, 0):  # slowing down for a drop press, and back
            with Starved(session.pid, 1 if hogs else None, hogs):
                scenario(f"slowed() and back, {hogs} busy loops", slow_and_back)
            log("the load taken off:", round(true_ups(tick)), "UPS")
        set_speed(session, tick, 1)
        with Starved(session.pid, 1, 16):
            scenario("speed 1 to 10 on the starved game", boot_apply)
        log("the load taken off:", round(true_ups(tick)), "UPS")
        set_speed(session, tick, 1)  # a game that is at speed 1 must never read "fast"
        for hogs in (0, 16):
            with Starved(session.pid, 1 if hogs else None, hogs):
                for look in (1, 2, 3):
                    scenario(f"a speed-1 game judged, {hogs} busy loops, look {look}", judged)
    finally:
        session.stop()
    log("results in", work / "probe.json")


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description="Live measurements behind the pace check.")
    sub = parser.add_subparsers(dest="step", required=True)
    rec = sub.add_parser("record")
    rec.add_argument("save", type=Path)
    rec.add_argument("work", type=Path)
    rec.add_argument("--seconds", type=float, default=15.0, help="per configuration")
    rep = sub.add_parser("replay")
    rep.add_argument("traces", type=Path, nargs="+")
    pro = sub.add_parser("probe")
    pro.add_argument("save", type=Path)
    pro.add_argument("work", type=Path)
    args = parser.parse_args(argv)
    if args.step == "record":
        record(args.save, args.work, args.seconds)
    elif args.step == "replay":
        replay(args.traces)
    else:
        probe(args.save, args.work)


if __name__ == "__main__":
    main()
