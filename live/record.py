"""Record the bot's X display to a video file with ffmpeg (x11grab)."""

from __future__ import annotations

import os
import signal
import subprocess
from pathlib import Path

from driver import _TOOL_FALLBACKS, tool

_TOOL_FALLBACKS["ffmpeg"] = (
    "/nix/store/zlng7lcj26rmmia86qdnr6c96ywg2k2k-ffmpeg-headless-8.1.3-bin/bin/ffmpeg"
)


class Recorder:
    """Capture `display` to `path` (mp4) until stop(). ~10 fps, ultrafast x264."""

    def __init__(
        self,
        display: str,
        path: Path | str,
        size: tuple[int, int] = (1280, 720),
        framerate: int = 10,
    ):
        self.display = display
        self.path = Path(path)
        self.size = size
        self.framerate = framerate
        self.proc: subprocess.Popen | None = None

    def start(self) -> None:
        self.path.parent.mkdir(parents=True, exist_ok=True)
        env = dict(os.environ)
        self.proc = subprocess.Popen(
            [
                tool("ffmpeg"),
                "-loglevel",
                "error",
                "-y",
                "-f",
                "x11grab",
                "-framerate",
                str(self.framerate),
                "-video_size",
                f"{self.size[0]}x{self.size[1]}",
                "-i",
                self.display,
                "-codec:v",
                "libx264",
                "-preset",
                "ultrafast",
                "-pix_fmt",
                "yuv420p",
                str(self.path),
            ],
            env=env,
            stdout=subprocess.DEVNULL,
            stderr=(self.path.parent / (self.path.stem + ".ffmpeg.log")).open("wb"),
        )

    def stop(self) -> None:
        if self.proc and self.proc.poll() is None:
            self.proc.send_signal(signal.SIGINT)  # clean mp4 finalize
            try:
                self.proc.wait(timeout=15)
            except subprocess.TimeoutExpired:
                self.proc.kill()

    def __enter__(self):
        self.start()
        return self

    def __exit__(self, *exc):
        self.stop()
