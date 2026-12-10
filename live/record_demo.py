"""Record the tick-accurate mover on a real Factorio GUI to an h264 mp4 (+ VP9 webm).

ffmpeg's x11grab device is not in the nix builds on this host, so frames come
from the bot's own framebuffer grab (Xvfb -fbdir XWD mmap, ~2 ms/frame), get a
status overlay (tick, pose, current move, last error) burned in with OpenCV, and
are piped as raw video into ffmpeg's libx264. The game keeps running at 60 UPS;
the demo measures UPS during the capture to prove the recorder did not disturb
the tick scheduling.

    nix-shell -p "python3.withPackages(p:[p.opencv4 p.numpy p.scipy p.xlib p.pytest])" \
        --run 'python live/record_demo.py OUT_DIR'
"""

from __future__ import annotations

import contextlib
import shutil
import subprocess
import sys
import tempfile
import threading
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

import cv2  # noqa: E402

from live import poselock  # noqa: E402
from live.driver import GameSession  # noqa: E402
from live.fastinput import FrameBuffer, XInput  # noqa: E402
from live.lab import create_save  # noqa: E402
from live.octile import ticks_lower_bound  # noqa: E402
from live.tickmover import TickMover  # noqa: E402
from live.ticksensor import TickSensor  # noqa: E402

DISPLAY = ":95"
FFMPEG_FULL = "/nix/store/7mcq0b6nyd2wdbn4w76h0fapy5b6l5fb-ffmpeg-8.1.3-bin/bin/ffmpeg"


def ffmpeg_path() -> str:
    if Path(FFMPEG_FULL).exists():
        return FFMPEG_FULL
    found = shutil.which("ffmpeg")
    if found:
        return found
    raise RuntimeError("no ffmpeg: nix-shell -p ffmpeg")


class FrameRecorder:
    """Grab frames from the Xvfb framebuffer at `fps`, overlay text, encode h264."""

    def __init__(self, fb: FrameBuffer, out: Path, fps: int, hud):
        self.fb, self.out, self.fps, self.hud = fb, out, fps, hud
        self.frames = 0
        self._stop = threading.Event()
        self._thread: threading.Thread | None = None
        self.proc: subprocess.Popen | None = None

    def start(self) -> None:
        h, w = self.fb.fmt.height, self.fb.fmt.width
        self.proc = subprocess.Popen(
            [
                ffmpeg_path(),
                "-loglevel",
                "error",
                "-y",
                "-f",
                "rawvideo",
                "-pix_fmt",
                "bgr24",
                "-s",
                f"{w}x{h}",
                "-framerate",
                str(self.fps),
                "-i",
                "-",
                "-c:v",
                "libx264",
                "-preset",
                "veryfast",
                "-crf",
                "20",
                "-pix_fmt",
                "yuv420p",
                "-movflags",
                "+faststart",
                str(self.out),
            ],
            stdin=subprocess.PIPE,
            stderr=(self.out.with_suffix(".ffmpeg.log")).open("wb"),
        )
        self._thread = threading.Thread(target=self._run, daemon=True)
        self._thread.start()

    def _run(self) -> None:
        period = 1.0 / self.fps
        t0 = time.monotonic()
        while not self._stop.is_set():
            # constant-frame-rate output: write one frame per period, never fall behind
            due = t0 + self.frames * period
            now = time.monotonic()
            if now < due:
                time.sleep(due - now)
            img = cv2.cvtColor(self.fb.frame_bgrx(), cv2.COLOR_BGRA2BGR)
            y = 28
            for line in self.hud():
                cv2.putText(img, line, (14, y), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 0, 0), 4)
                cv2.putText(img, line, (14, y), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 1)
                y += 28
            try:
                self.proc.stdin.write(img.tobytes())
            except (BrokenPipeError, ValueError):
                break
            self.frames += 1

    def stop(self) -> None:
        self._stop.set()
        if self._thread:
            self._thread.join(timeout=10)
        if self.proc:
            with contextlib.suppress(OSError):
                self.proc.stdin.close()
            self.proc.wait(timeout=60)


def main() -> None:
    out_dir = Path(sys.argv[1] if len(sys.argv) > 1 else "live/runs/video").resolve()
    out_dir.mkdir(parents=True, exist_ok=True)
    rundir = Path(tempfile.mkdtemp(prefix="record-demo-"))
    save = create_save(rundir)
    live_save = rundir / "game-save.zip"
    shutil.copyfile(save, live_save)
    session = GameSession(
        workdir=rundir / "game", save=live_save, display=DISPLAY, fbdir=rundir / "fb"
    )
    sensors: list = []
    rec = fb = None
    try:
        print("[demo] starting Factorio ...", flush=True)
        session.start()
        session.wait_loaded()
        session.ensure_ingame()
        xi = XInput(session.display)
        tick = TickSensor.find(session)
        sensors.append(tick)
        pose = poselock.find(session, xi, tick)
        sensors.append(pose)
        mover = TickMover(xi, tick, pose)

        state = {"move": "locked, idle", "last": "", "n": 0}

        def hud() -> list[str]:
            x, y = pose.read()
            return [
                f"tick {tick.read()}   pose ({x:8.3f}, {y:8.3f})",
                f"move {state['n']:2d}: {state['move']}",
                state["last"],
            ]

        fb_files = list((rundir / "fb").glob("Xvfb_screen0"))
        fb = FrameBuffer(fb_files[0])
        mp4 = out_dir / "tickmover-demo.mp4"
        rec = FrameRecorder(fb, mp4, fps=30, hud=hud)
        time.sleep(1.0)
        t_start, tick_start = time.monotonic(), tick.read()
        rec.start()
        time.sleep(1.0)

        p = pose.read()
        offsets = [
            (18, 0),
            (0, -14),
            (-12, -12),
            (-6, 9),
            (16, 13),
            (10, -17),
            (-20, 4),
            (5, 15),
            (-9, -6),
            (22, 0),
            (0, 11),
            (-18, -11),
        ]
        pos = p
        worst = 0.0
        for i, (dx, dy) in enumerate(offsets, 1):
            tx, ty = p[0] + dx, p[1] + dy
            dist = abs(tx - pos[0]) + abs(ty - pos[1])
            state["n"], state["move"] = i, f"goto ({tx:.1f}, {ty:.1f})   dist {dist:.0f} tiles"
            try:
                rep = mover.goto(tx, ty)
            except Exception as exc:  # keep the video going; report honestly
                state["last"] = f"move {i} failed: {exc}"[:90]
                print(f"[demo] move {i} failed: {exc}", flush=True)
                continue
            pos = pose.read()
            ideal = ticks_lower_bound(tx - rep.start[0], ty - rep.start[1], mover.model) / 60.0
            worst = max(worst, rep.error)
            state["last"] = f"last: err {rep.error:.3f} tiles, efficiency {ideal / rep.wall_s:.2f}"
            print(f"[demo] move {i}: err={rep.error:.3f} eff={ideal / rep.wall_s:.2f}", flush=True)
            time.sleep(0.6)  # let the viewer see the stop
        state["move"] = f"done, worst error {worst:.3f} tiles"
        time.sleep(1.5)
        wall, ticks = time.monotonic() - t_start, tick.read() - tick_start
        rec.stop()
        print(
            f"[demo] frames={rec.frames} wall={wall:.1f}s ticks={ticks} UPS during capture="
            f"{ticks / wall:.1f} worst_err={worst:.3f}",
            flush=True,
        )
        webm = out_dir / "tickmover-demo.webm"
        subprocess.run(
            [
                ffmpeg_path(),
                "-loglevel",
                "error",
                "-y",
                "-i",
                str(mp4),
                "-c:v",
                "libvpx-vp9",
                "-crf",
                "34",
                "-b:v",
                "0",
                "-row-mt",
                "1",
                str(webm),
            ],
            check=False,
        )
        print(f"[demo] wrote {mp4} and {webm}", flush=True)
    finally:
        if rec and rec.proc and rec.proc.poll() is None:
            rec.stop()
        for s in sensors:
            s.close()
        if fb:
            fb.close()
        session.stop()
        shutil.rmtree(rundir, ignore_errors=True)


if __name__ == "__main__":
    main()
