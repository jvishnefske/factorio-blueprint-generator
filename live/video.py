"""Run video: every live run recorded to H.264, without OpenCV and without x11grab.

The nix ffmpeg builds on this host have no x11grab device, so the frames come
from the file Xvfb backs its screen with (``-fbdir``, an XWD image we mmap):
a *separate process* copies that image to ffmpeg's stdin a few times a second.
Nothing here may slow or break the run it records:

- the capture loop is its own process, niced, and never blocks the bot;
- a frame it has no time for is dropped (ffmpeg stamps frames with the wall
  clock and fills the gap, so the video stays real-time);
- every entry point of :class:`RunRecorder` swallows its own failures and
  logs them - a dead recorder is a line in the run log, not a dead run.

What is known before the run starts is not swallowed: paths the capture would
refuse (a ``--video-dir`` outside its roots) make `RunRecorder.refusal` say so
and the speedrun entry point refuse to start, and a capture that dies under a
running game is reported in the run log the moment it exits.

What a run leaves under ``~/Videos/factorio-speedrun/<run-id>/``:

- ``run.mp4``  - real-time capture, H.264/yuv420p, 10 fps, capped near 1 Mbit/s
  (an hour stays under ~500 MB), with one burned-in status line: run id, wall
  time since the recording began, game tick and the game time it stands for,
  the game speed in fast mode, milestone, current step. The video and its
  subtitles are stamped with the wall clock; the game's own time is the tick
  (in fast mode it runs N times faster than the picture);
- ``run.srt``  - the same status lines as subtitles (seekable, greppable);
- ``report.json`` - a copy of the run report.

That is the only *recorded* video format: one real-time encode, no second pass
after the run. Every run is kept until the disk holding the video root is
nearly full (``VIDEO_PRUNE_ABOVE``); then the oldest go until it is back under
``VIDEO_PRUNE_TARGET`` (never the run in progress, a ``keep`` run or the newest).

Alongside it the same frames feed a live, view-only HLS stream (live/stream.py)
for a phone: a second real-time tap, scratch files in the run's own directory
(never the archive), gone when the run ends.

    python -m live.video capture --fb FB_FILE --out run.mp4 --overlay overlay.txt
"""

from __future__ import annotations

import argparse
import contextlib
import json
import mmap
import os
import shutil
import signal
import subprocess
import sys
import threading
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from factorio_bot.safepath import UnsafePathError, confined  # noqa: E402
from live import stream  # noqa: E402

FFMPEG_FULL = "/nix/store/7mcq0b6nyd2wdbn4w76h0fapy5b6l5fb-ffmpeg-8.1.3-bin/bin/ffmpeg"
FONT = (
    "/nix/store/fa2vzgw2pds7gjb9671n9fbphfw65sk3-dejavu-fonts-2.37"
    "/share/fonts/truetype/DejaVuSansMono.ttf"
)
FPS = 10
MAXRATE_KBPS = 1000  # 1 Mbit/s * 3600 s = 450 MB: an hour stays under ~500 MB
#: Disk-pressure retention: nothing is deleted until the filesystem holding the video
#: root is more than this fraction used; then the oldest runs go until it is at or
#: below VIDEO_PRUNE_TARGET. Overridable: FBOT_VIDEO_PRUNE_ABOVE / FBOT_VIDEO_PRUNE_TARGET
#: or `python -m live.video prune --above X --target Y`.
VIDEO_PRUNE_ABOVE = 0.90
VIDEO_PRUNE_TARGET = 0.85
MILESTONES = ("M1", "M2", "M3", "M5", "M6", "M7", "M8", "M4", "M9", "M10")
#: The project's cache tree (run directories live under it by default).
CACHE_ROOT = Path.home() / ".cache" / "factorio-bot"


def video_root() -> Path:
    """Where run videos live (``FBOT_VIDEOS`` overrides, for tests and odd hosts)."""
    return Path(os.environ.get("FBOT_VIDEOS") or Path.home() / "Videos" / "factorio-speedrun")


def capture_roots() -> tuple[Path, Path]:
    """Where the capture process may read and write, besides the checkout and its cwd.

    One definition for both sides: the capture confines its arguments to these
    (`main`), and the run checks its own paths against them before it starts
    one (`RunRecorder.refusal`), so a capture is never spawned only to die.
    """
    return (video_root(), CACHE_ROOT)


def ffmpeg_path() -> str | None:
    """The ffmpeg with libx264 and drawtext, or whatever is on PATH, or None."""
    if Path(FFMPEG_FULL).exists():
        return FFMPEG_FULL
    return shutil.which("ffmpeg")


def ffprobe_path() -> str | None:
    ffmpeg = ffmpeg_path()
    if ffmpeg is None:
        return None
    probe = Path(ffmpeg).with_name("ffprobe")
    return str(probe) if probe.exists() else shutil.which("ffprobe")


def clean_env() -> dict[str, str]:
    """The environment for ffmpeg: without the caller's LD_LIBRARY_PATH.

    Measured on this host: an inherited LD_LIBRARY_PATH (an older alsa-lib)
    makes the nix ffmpeg die at load with "GLIBC_2.43 not found".
    """
    env = dict(os.environ)
    env.pop("LD_LIBRARY_PATH", None)
    return env


def capture_env() -> dict[str, str]:
    """The capture process's environment: ours, with the checkout first on PYTHONPATH."""
    env = dict(os.environ)
    env["PYTHONPATH"] = os.pathsep.join(p for p in (str(ROOT), env.get("PYTHONPATH")) if p)
    return env


def pixel_format(byte_order: int) -> str:
    """ffmpeg's name for Xvfb's 32-bit pixels (LSBFirst is B, G, R, pad)."""
    return "0rgb" if byte_order == 1 else "bgr0"


def overlay_filter(overlay: Path | str | None, font: str | None = FONT) -> str | None:
    """The drawtext filter that burns the status file into the picture (None: no font/file)."""
    if overlay is None or not font or not Path(font).exists():
        return None
    return (
        f"drawtext=fontfile={font}:textfile={overlay}:reload=1:expansion=none:"
        "fontsize=15:fontcolor=white:box=1:boxcolor=black@0.6:boxborderw=4:x=8:y=7"
    )


def encoder_cmd(
    ffmpeg: str,
    size: tuple[int, int],
    pix_fmt: str,
    out: Path | str,
    fps: int = FPS,
    overlay: Path | str | None = None,
    font: str | None = FONT,
    maxrate_kbps: int = MAXRATE_KBPS,
) -> list[str]:
    """The ffmpeg command that turns raw frames on stdin into the run video.

    Frames are stamped with the wall clock as they arrive and the output is
    forced to a constant `fps`, so a dropped or late frame becomes a repeated
    one and a minute of video is a minute of the run.
    """
    filters = []
    status = overlay_filter(overlay, font)
    if status:
        filters.append(status)
    cmd = [
        ffmpeg,
        "-loglevel",
        "error",
        "-y",
        "-use_wallclock_as_timestamps",
        "1",
        "-f",
        "rawvideo",
        "-pix_fmt",
        pix_fmt,
        "-s",
        f"{size[0]}x{size[1]}",
        "-i",
        "-",
    ]
    if filters:
        cmd += ["-vf", ",".join(filters)]
    cmd += [
        "-fps_mode",
        "cfr",
        "-r",
        str(fps),
        "-c:v",
        "libx264",
        "-preset",
        "veryfast",
        "-crf",
        "27",
        "-maxrate",
        f"{maxrate_kbps}k",
        "-bufsize",
        f"{4 * maxrate_kbps}k",
        "-g",
        str(fps * 5),
        "-pix_fmt",
        "yuv420p",
        # Fragmented: the file plays up to the last fragment even if the
        # recorder is killed, which is exactly when a video matters most.
        "-movflags",
        "+frag_keyframe+empty_moov+default_base_moof",
        str(out),
    ]
    return cmd


def remux_cmd(ffmpeg: str, src: Path | str, out: Path | str) -> list[str]:
    """Stream-copy a fragmented capture into a plain MP4 with the index first."""
    return [
        ffmpeg,
        "-loglevel",
        "error",
        "-y",
        "-i",
        str(src),
        "-c",
        "copy",
        "-movflags",
        "+faststart",
        str(out),
    ]


def clock_text(seconds: float) -> str:
    """H:MM:SS for a duration in seconds (negative counts as zero)."""
    total = max(0, int(seconds))
    return f"{total // 3600}:{total // 60 % 60:02d}:{total % 60:02d}"


def srt_time(seconds: float) -> str:
    ms = max(0, int(round(seconds * 1000)))
    h, rest = divmod(ms, 3_600_000)
    m, rest = divmod(rest, 60_000)
    s, ms = divmod(rest, 1000)
    return f"{h:02d}:{m:02d}:{s:02d},{ms:03d}"


def srt_text(events: list[tuple[float, str]], end: float) -> str:
    """Subtitles from (seconds since the recording began, text) status changes."""
    out = []
    for i, (start, text) in enumerate(events):
        stop = events[i + 1][0] if i + 1 < len(events) else max(end, start + 1.0)
        if stop <= start:
            stop = start + 0.001
        out.append(f"{i + 1}\n{srt_time(start)} --> {srt_time(stop)}\n{text}\n")
    return "\n".join(out)


def probe(path: Path | str) -> dict:
    """Duration, codec, size and frame count of a video, from ffprobe.

    Returns ``{"ok": False, "error": ...}`` rather than raising: this is used
    to *report* on a recording, and the report must get written either way.
    """
    ffprobe = ffprobe_path()
    if ffprobe is None:
        return {"ok": False, "error": "no ffprobe"}
    try:
        res = subprocess.run(
            [
                ffprobe,
                "-v",
                "error",
                "-select_streams",
                "v:0",
                "-count_packets",
                "-show_entries",
                "stream=codec_name,pix_fmt,width,height,nb_read_packets,avg_frame_rate:"
                "format=duration,size",
                "-of",
                "json",
                str(path),
            ],
            capture_output=True,
            text=True,
            timeout=600,
            env=clean_env(),
        )
        data = json.loads(res.stdout or "{}")
        stream = (data.get("streams") or [{}])[0]
        fmt = data.get("format") or {}
        frames = int(stream.get("nb_read_packets") or 0)
        return {
            "ok": res.returncode == 0 and frames > 0,
            "path": str(path),
            "codec": stream.get("codec_name"),
            "pix_fmt": stream.get("pix_fmt"),
            "width": stream.get("width"),
            "height": stream.get("height"),
            "frames": frames,
            "duration_s": round(float(fmt.get("duration") or 0.0), 2),
            "bytes": int(fmt.get("size") or 0),
            "error": res.stderr.strip()[-300:] or None,
        }
    except (OSError, ValueError, subprocess.SubprocessError) as exc:
        return {"ok": False, "path": str(path), "error": repr(exc)}


# -- retention -----------------------------------------------------------------


def prune_thresholds(
    above: float | None = None, target: float | None = None, env: dict | None = None
) -> tuple[float, float]:
    """The (above, target) used-fraction pair: argument, else environment, else default.

    Raises ValueError unless ``0 < target <= above <= 1`` (``above=1`` never prunes).
    """
    env = os.environ if env is None else env
    try:
        a = float(above if above is not None else env.get("FBOT_VIDEO_PRUNE_ABOVE", ""))
    except ValueError:
        a = VIDEO_PRUNE_ABOVE if above is None else float("nan")
    try:
        t = float(target if target is not None else env.get("FBOT_VIDEO_PRUNE_TARGET", ""))
    except ValueError:
        t = VIDEO_PRUNE_TARGET if target is None else float("nan")
    if not 0.0 < t <= a <= 1.0:
        raise ValueError(f"need 0 < target <= above <= 1, got target={t} above={a}")
    return a, t


def used_fraction(used: int, free: int) -> float:
    """df's definition: used / (used + free-to-unprivileged); 0 for an empty filesystem."""
    return used / (used + free) if used + free > 0 else 0.0


def prune_plan(
    runs: list[dict],
    used: int,
    free: int,
    above: float = VIDEO_PRUNE_ABOVE,
    target: float = VIDEO_PRUNE_TARGET,
    keep: set[str] = frozenset(),
) -> list[str]:
    """Which run directories to delete, oldest first, to bring the disk back under `target`.

    Pure. `runs` are dicts with ``name``, ``mtime`` and ``bytes``; `used`/`free` are the
    filesystem's byte counts. At or below `above` (used fraction) nothing is deleted.
    Above it, runs go oldest first (mtime, the name breaking a tie) until the fraction,
    less what is already planned, is at or below `target`. Never deleted: the newest
    run and every name in `keep` (the run being written, best/milestone runs) - so if
    those alone cannot get the disk under `target`, the plan stops short of it.
    """
    if used_fraction(used, free) <= above or not runs:
        return []
    ordered = sorted(runs, key=lambda r: (r["mtime"], r["name"]))
    newest = ordered[-1]["name"]
    doomed: list[str] = []
    for r in ordered:
        if used_fraction(used, free) <= target:
            break
        if r["name"] == newest or r["name"] in keep:
            continue
        doomed.append(r["name"])
        used -= r["bytes"]
        free += r["bytes"]
    return doomed


def dir_bytes(path: Path) -> int:
    """Disk space a directory tree occupies (allocated blocks, so sparse files count right)."""
    total = 0
    for dirpath, _dirs, files in os.walk(path):
        for f in files:
            try:
                total += os.lstat(os.path.join(dirpath, f)).st_blocks * 512
            except OSError:
                continue  # vanished while we walked: it frees nothing
    return total


def prune(
    root: Path,
    above: float | None = None,
    target: float | None = None,
    keep: set[str] = frozenset(),
    log=print,
    dry_run: bool = False,
    usage=None,
) -> list[str]:
    """Disk-pressure retention: delete the oldest run directories while the disk is near full.

    `usage` (default ``shutil.disk_usage``) is called on `root`. With `dry_run` nothing is
    deleted, the log says what would be. Returns the run ids deleted (or that would be);
    never raises (a failure is a line in the log).
    """
    try:
        above, target = prune_thresholds(above, target)
        du = (usage or shutil.disk_usage)(root)
        used, free = du.used, du.free
        dirs = [p for p in root.iterdir() if p.is_dir()]
        runs = [{"name": p.name, "mtime": p.stat().st_mtime, "bytes": dir_bytes(p)} for p in dirs]
        frac = used_fraction(used, free)
        doomed = prune_plan(runs, used, free, above, target, keep)
        verb = "would delete" if dry_run else "deleted"
        for name in doomed:
            if not dry_run:
                shutil.rmtree(root / name)
            log(f"[video] disk {frac:.0%} used (above {above:.0%}): {verb} the recording of {name}")
        if not doomed and frac > above:
            log(f"[video] disk {frac:.0%} used but nothing is deletable (newest/kept runs only)")
        return doomed
    except (OSError, ValueError) as exc:
        log(f"[video] could not prune {root}: {exc!r}")
        return []


# -- the capture process ---------------------------------------------------------


class Pacer:
    """Frame times for a fixed rate that *skip* what was missed.

    `wait()` returns how many frame slots went by unserved since the last
    call (0 when the loop keeps up). The loop never tries to catch up: a
    recorder that is behind drops frames, it does not queue them.
    """

    def __init__(self, fps: float, clock=time.monotonic, sleep=time.sleep):
        self.period = 1.0 / fps
        self.clock = clock
        self.sleep = sleep
        self.due = clock()

    def wait(self) -> int:
        now = self.clock()
        dropped = 0
        if now > self.due + self.period:
            dropped = int((now - self.due) / self.period)
            self.due += dropped * self.period
        if now < self.due:
            self.sleep(self.due - now)
        self.due += self.period
        return dropped


class FrameSource:
    """Xvfb's ``-fbdir`` screen file, re-opened when the server is restarted."""

    def __init__(self, path: Path):
        self.path = Path(path)
        self._file = None
        self._mm = None
        self._ino = None
        self.size: tuple[int, int] | None = None
        self.pix_fmt: str | None = None
        self._offset = 0
        self._stride = 0

    def _stat_ino(self) -> int | None:
        try:
            return self.path.stat().st_ino
        except OSError:
            return None

    def stale(self) -> bool:
        """True when the file on disk is not the one mapped (a new X server)."""
        return self._mm is None or self._stat_ino() != self._ino

    def open(self) -> bool:
        from live.fastinput import parse_xwd_header

        self.close()
        try:
            self._file = self.path.open("rb")
            self._mm = mmap.mmap(self._file.fileno(), 0, prot=mmap.PROT_READ)
            fmt = parse_xwd_header(self._mm[:100])
        except (OSError, ValueError):
            self.close()
            return False
        if fmt.bits_per_pixel != 32:
            self.close()
            return False
        self._ino = os.fstat(self._file.fileno()).st_ino
        self.size = (fmt.width, fmt.height)
        self.pix_fmt = pixel_format(fmt.byte_order)
        self._offset = fmt.data_offset
        self._stride = fmt.bytes_per_line
        return True

    def frame(self) -> bytes:
        """The current screen as tightly packed 32-bit pixels."""
        width, height = self.size
        if self._stride == width * 4:
            return self._mm[self._offset : self._offset + self._stride * height]
        rows = (
            self._mm[self._offset + y * self._stride : self._offset + y * self._stride + width * 4]
            for y in range(height)
        )
        return b"".join(rows)

    def close(self) -> None:
        for res in (self._mm, self._file):
            if res is not None:
                with contextlib.suppress(OSError, ValueError):
                    res.close()
        self._mm = self._file = self._ino = None


def capture(
    fb: Path,
    out: Path,
    overlay: Path | None,
    fps: int = FPS,
    stats: Path | None = None,
    stop: threading.Event | None = None,
    hls_dir: Path | None = None,
) -> int:
    """The capture loop: screen file -> ffmpeg, until `stop` is set.

    With `hls_dir` the same frames also feed the live stream (live/stream.py),
    through a tap that can drop frames or die without touching this loop.

    As a process (``python -m live.video capture``) it stops on SIGTERM or
    SIGINT. Returns 0 with a finalised video; the frame and drop counts go
    to `stats`.
    """
    if stop is None:
        stop = threading.Event()
        for sig in (signal.SIGTERM, signal.SIGINT):
            signal.signal(sig, lambda *_: stop.set())
        with contextlib.suppress(OSError):
            os.nice(10)
    ffmpeg = ffmpeg_path()
    if ffmpeg is None:
        print("[video] no ffmpeg on this host", file=sys.stderr, flush=True)
        return 2
    parent = os.getppid()
    source = FrameSource(fb)
    while not stop.is_set() and not source.open():
        if os.getppid() != parent:
            return 3  # the run died before its display came up
        time.sleep(0.5)
    if stop.is_set():
        return 0
    size, pix_fmt = source.size, source.pix_fmt
    proc = subprocess.Popen(
        encoder_cmd(ffmpeg, size, pix_fmt, out, fps=fps, overlay=overlay),
        stdin=subprocess.PIPE,
        stderr=out.with_suffix(".ffmpeg.log").open("wb"),
        env=clean_env(),
    )
    tap = start_tap(ffmpeg, size, pix_fmt, hls_dir, fps, overlay, out)
    frames = dropped = 0
    pacer = Pacer(fps)
    last_check = time.monotonic()
    code = 0
    try:
        while not stop.is_set():
            dropped += pacer.wait()
            now = time.monotonic()
            if now - last_check > 1.0:
                last_check = now
                if os.getppid() != parent:
                    break  # orphaned: finalise what we have
                # The X server was restarted (a game restart from an
                # autosave): follow the new screen once it exists.
                if source.stale() and not (
                    source.open() and (source.size, source.pix_fmt) == (size, pix_fmt)
                ):
                    continue
            if source.stale():
                continue
            try:
                frame = source.frame()
                proc.stdin.write(frame)
            except (BrokenPipeError, ValueError, OSError):
                code = 1
                break
            frames += 1
            if tap is not None:
                tap.offer(frame)
    finally:
        with contextlib.suppress(OSError):
            proc.stdin.close()
        try:
            proc.wait(timeout=60)
        except subprocess.TimeoutExpired:
            proc.kill()
            code = code or 1
        source.close()
        stream_exit = tap.close() if tap is not None else None
        if stats is not None:
            info = {"frames": frames, "dropped": dropped, "exit": code}
            if tap is not None:
                info["stream"] = {"frames": tap.frames, "exit": stream_exit, "error": tap.dead}
            stats.write_text(json.dumps(info))
    return code


def start_tap(ffmpeg, size, pix_fmt, hls_dir, fps, overlay, out):
    """The live stream's frame tap, or None (not asked for, or it could not start).

    A stream that cannot start is a line in the capture log and nothing else:
    the run video is recorded either way.
    """
    if hls_dir is None:
        return None
    try:
        hls_dir = Path(hls_dir)
        hls_dir.mkdir(parents=True, exist_ok=True)
        cmd = stream.hls_cmd(
            ffmpeg, size, pix_fmt, hls_dir, fps, overlay_filter=overlay_filter(overlay)
        )
        tap = stream.StreamTap(cmd, out.with_suffix(".stream.log"), clean_env())
    except Exception as exc:
        print(f"[video] no live stream: {exc!r}", file=sys.stderr, flush=True)
        return None
    if tap.dead:
        print(f"[video] no live stream: {tap.dead}", file=sys.stderr, flush=True)
        return None
    return tap


# -- the run's side --------------------------------------------------------------


class RunRecorder:
    """Records one run. Every method is safe to call whatever state it is in."""

    def __init__(
        self,
        fb: Path,
        run_id: str,
        root: Path | None = None,
        fps: int = FPS,
        log=print,
        clock=time.time,
        popen=subprocess.Popen,
        stream_dir: Path | None = None,
        stream_bind: str | None = None,
        stream_port: int = stream.STREAM_PORT,
        stream_allow: list[str] | None = None,
    ):
        self.fb = Path(fb)
        self.run_id = run_id
        self.dir = (root or video_root()) / run_id
        self.fps = fps
        self.log = log
        self.clock = clock
        self._popen = popen
        self.stream_dir = Path(stream_dir) if stream_dir else None  # None: no live stream
        self.stream_bind = stream_bind or stream.stream_bind()
        self.stream_port = stream_port
        self.stream_allow = list(stream_allow or [])
        self.stream_proc = None
        self.proc = None
        self.failed: str | None = None
        self.started = 0.0
        self.stopped = 0.0
        self.video: Path | None = None
        self.events: list[tuple[float, str]] = []
        self._fields: dict[str, object] = {
            "tick": None,
            "step": "booting",
            "milestone": "-",
            "speed": None,
        }
        self._lock = threading.Lock()
        self._ticker: threading.Thread | None = None
        self._ticker_stop = threading.Event()
        self._stopping = threading.Event()  # set by stop(): an exit after it is ours

    # each part of a resumed run gets its own file (a resumed run is the one case of >1 .mp4)
    def _next_part(self) -> Path:
        first = self.dir / "run.mp4"
        if not first.exists():
            return first
        n = 2
        while (self.dir / f"run-part{n}.mp4").exists():
            n += 1
        return self.dir / f"run-part{n}.mp4"

    def parts(self) -> list[Path]:
        extra = sorted(
            self.dir.glob("run-part*.mp4"), key=lambda p: int(p.stem.removeprefix("run-part"))
        )
        first = self.dir / "run.mp4"
        return ([first] if first.exists() else []) + extra

    @property
    def overlay(self) -> Path:
        return self.dir / "overlay.txt"

    def refusal(self) -> str | None:
        """Why the capture process would refuse this run's paths, or None.

        The capture confines every path it is given (`main`); a video or run
        directory outside those roots used to kill only the capture, a few
        seconds in, while the run went on unrecorded. Asked here first, with
        the same roots and the same working directory, nothing is created and
        nothing is spawned for a recording that cannot happen.
        """
        paths = [self.fb, self.dir / "run.mp4", self.overlay]
        if self.stream_dir is not None:
            paths.append(self.stream_dir)
        try:
            for path in paths:
                confined(path, *capture_roots())
        except UnsafePathError as exc:
            return (
                f"the capture process would refuse its paths: {exc} "
                "(move --video-dir / the run directory inside one of these, "
                "or point FBOT_VIDEOS at the video directory)"
            )
        return None

    def _watch(self, proc) -> None:
        """Say so, at once and in the run log, when the capture dies under a live run."""

        def loop():
            try:
                code = proc.wait()
            except Exception:
                return
            if code in (0, None) or self._stopping.is_set():
                return
            self.failed = self.failed or f"the capture process died ({code})"
            tail = ""
            with contextlib.suppress(OSError):
                log = (self.video or self.dir / "run.mp4").with_suffix(".capture.log")
                tail = log.read_text(errors="replace").strip()[-400:]
            self.log(
                f"[video] RECORDING STOPPED: {self.failed}; the rest of this run is NOT "
                f"recorded{': ' + tail if tail else ''}"
            )

        threading.Thread(target=loop, daemon=True, name="video-watch").start()

    def start(self) -> bool:
        problem = self.refusal()
        if problem is not None:
            self.failed = f"not started: {problem}"
            self.log(f"[video] NO RECORDING: {self.failed}")
            return False
        try:
            self.dir.mkdir(parents=True, exist_ok=True)
            self.video = self._next_part()
            self._write_overlay()
            self.proc = self._popen(
                [
                    sys.executable,
                    "-P",  # the checkout comes from PYTHONPATH, never from the cwd
                    "-m",
                    "live.video",
                    "capture",
                    "--fb",
                    str(self.fb),
                    "--out",
                    str(self.video),
                    "--overlay",
                    str(self.overlay),
                    "--fps",
                    str(self.fps),
                    "--stats",
                    str(self.video.with_suffix(".stats.json")),
                    *(["--hls-dir", str(self.stream_dir)] if self.stream_dir else []),
                ],
                # Our own working directory: the capture accepts paths inside
                # it (live/video.main), as the run that made them did.
                cwd=os.getcwd(),
                env=capture_env(),
                stdin=subprocess.DEVNULL,
                stdout=subprocess.DEVNULL,
                stderr=(self.video.with_suffix(".capture.log")).open("wb"),
            )
            self.started = self.clock()
            self.events.append((0.0, self._line()))
            self.log(f"[video] recording to {self.video} ({self.fps} fps)")
            self._watch(self.proc)
            self._start_stream()
            return True
        except Exception as exc:  # a recorder must never stop the run
            self.failed = f"could not start: {exc!r}"
            self.log(f"[video] {self.failed}; the run goes on without a video")
            return False

    def _clear_stream_dir(self) -> None:
        """Remove the live stream's scratch files - only those, nothing else in the directory."""
        if self.stream_dir is None or not self.stream_dir.is_dir():
            return
        for path in self.stream_dir.iterdir():
            if path.suffix in (".ts", ".m3u8", ".tmp"):
                path.unlink(missing_ok=True)
        with contextlib.suppress(OSError):
            self.stream_dir.rmdir()

    def _start_stream(self) -> None:
        """The live stream's file server. Whatever goes wrong is a line in the log."""
        if self.stream_dir is None:
            return
        try:
            self._clear_stream_dir()  # a resumed run starts a fresh playlist
            self.stream_dir.mkdir(parents=True, exist_ok=True)
            self.stream_proc = self._popen(
                [
                    sys.executable,
                    "-m",
                    "live.stream",
                    "serve",
                    "--dir",
                    str(self.stream_dir),
                    "--bind",
                    self.stream_bind,
                    "--port",
                    str(self.stream_port),
                    *[a for net in self.stream_allow for a in ("--allow", net)],
                ],
                cwd=str(ROOT),
                stdin=subprocess.DEVNULL,
                stdout=subprocess.DEVNULL,
                stderr=(self.dir / "stream-server.log").open("ab"),
            )
            self.log(
                f"[stream] live view at http://{self.stream_bind}:{self.stream_port}/ "
                f"(files in {self.stream_dir})"
            )
        except Exception as exc:  # no live view is better than no run
            self.stream_proc = None
            self.log(f"[stream] no live view: {exc!r}; the run goes on without it")

    def _stop_stream(self) -> None:
        proc, self.stream_proc = self.stream_proc, None
        if proc is None:
            return
        if proc.poll() is not None:
            self.log(
                f"[stream] the file server had exited ({proc.returncode}); see stream-server.log"
            )
        else:
            proc.send_signal(signal.SIGTERM)
            try:
                proc.wait(timeout=10)
            except subprocess.TimeoutExpired:
                proc.kill()
        self._clear_stream_dir()

    def _line(self) -> str:
        f = self._fields
        wall = clock_text(self.clock() - self.started) if self.proc is not None else "0:00:00"
        tick = "-" if f["tick"] is None else f"{f['tick']} (game {clock_text(f['tick'] / 60)})"
        speed = f"  x{f['speed']}" if f["speed"] else ""
        return f"{self.run_id}  wall {wall}  tick {tick}{speed}  {f['milestone']}  {f['step']}"

    def _write_overlay(self) -> None:
        tmp = self.overlay.with_suffix(".tmp")
        tmp.write_text(self._line() + "\n")
        os.replace(tmp, self.overlay)  # atomic: ffmpeg re-reads this every frame

    def status(self, **fields) -> None:
        """Update the status line (tick=, step=, milestone=, speed=); never raises."""
        try:
            with self._lock:
                before = self._line()
                step_before = (self._fields["step"], self._fields["milestone"])
                self._fields.update({k: v for k, v in fields.items() if k in self._fields})
                line = self._line()
                if line == before or self.proc is None:
                    return
                self._write_overlay()
                # Subtitles change with the step, not with every tick.
                if (self._fields["step"], self._fields["milestone"]) != step_before:
                    self.events.append((self.clock() - self.started, line))
        except Exception as exc:
            if self.failed is None:
                self.failed = f"status update failed: {exc!r}"
                self.log(f"[video] {self.failed}")

    def follow_tick(self, read_tick, every: float = 1.0) -> None:
        """Keep the tick in the status line fresh from `read_tick()` (a thread)."""

        def loop():
            while not self._ticker_stop.wait(every):
                try:
                    tick = read_tick()
                except Exception:  # a sensor mid-restart: keep the last tick shown
                    continue
                if tick is not None:
                    self.status(tick=int(tick))

        if self._ticker is None and self.proc is not None:
            self._ticker = threading.Thread(target=loop, daemon=True, name="video-tick")
            self._ticker.start()

    def alive(self) -> bool:
        return self.proc is not None and self.proc.poll() is None

    def stop(self) -> None:
        """Finalise the video and write the subtitles; never raises."""
        try:
            self._ticker_stop.set()
            if self.proc is None:
                return
            if self.proc.poll() is None:
                self._stopping.set()
                self.proc.send_signal(signal.SIGTERM)
                try:
                    self.proc.wait(timeout=90)
                except subprocess.TimeoutExpired:
                    self.proc.kill()
                    self.failed = self.failed or "the capture process had to be killed"
            elif self.proc.returncode not in (0, None):
                self.failed = self.failed or f"the capture process died ({self.proc.returncode})"
            self.stopped = self.clock()
            self._stop_stream()  # after the capture: ffmpeg has closed the playlist by now
            self._remux()
            srt = self.video.with_suffix(".srt")
            srt.write_text(srt_text(self.events, self.stopped - self.started))
            self.overlay.unlink(missing_ok=True)
            if self.failed:
                self.log(f"[video] recorder problem: {self.failed}")
        except Exception as exc:
            self.failed = self.failed or f"stop failed: {exc!r}"
            self.log(f"[video] {self.failed}")

    def _remux(self) -> None:
        """Rewrite the fragmented capture as a plain faststart MP4 (stream copy).

        The capture is fragmented so that a killed recorder still leaves a
        playable file; a plain MP4 with its index up front is what browsers
        and Telegram seek in. If this fails the fragmented file stays.
        """
        ffmpeg = ffmpeg_path()
        if ffmpeg is None or self.video is None or not self.video.exists():
            return
        tmp = self.video.with_suffix(".remux.mp4")
        res = subprocess.run(
            remux_cmd(ffmpeg, self.video, tmp),
            capture_output=True,
            text=True,
            timeout=1800,
            env=clean_env(),
        )
        if res.returncode == 0 and tmp.exists() and tmp.stat().st_size > 0:
            os.replace(tmp, self.video)
        else:
            tmp.unlink(missing_ok=True)
            self.log(f"[video] remux failed, keeping the fragmented file: {res.stderr[-200:]}")

    def finish(self, report_path: Path | None) -> dict:
        """After the run: report copy, verification, rolling retention.

        Returns what was produced (also merged into the copied report under
        ``"video"``). Never raises. The real-time capture is the only video.
        """
        info: dict = {"dir": str(self.dir), "error": self.failed}
        try:
            parts = [p for p in self.parts() if p.stat().st_size > 0]
            info["parts"] = [probe(p) for p in parts]
            stats = self.video.with_suffix(".stats.json") if self.video else None
            if stats is not None and stats.exists():
                info["capture"] = json.loads(stats.read_text())
            if report_path is not None and Path(report_path).exists():
                report = json.loads(Path(report_path).read_text())
                report["video"] = info
                Path(report_path).write_text(json.dumps(report, indent=1))
                shutil.copyfile(report_path, self.dir / "report.json")
            prune(self.dir.parent, keep={self.run_id}, log=self.log)
            stream_stats = (info.get("capture") or {}).get("stream")
            if stream_stats and stream_stats.get("error"):
                self.log(f"[stream] the live stream had a problem: {stream_stats['error']}")
            for part in info.get("parts", []):
                self.log(
                    f"[video] {part.get('path')}: {part.get('codec')} "
                    f"{part.get('width')}x{part.get('height')}, {part.get('frames')} frames, "
                    f"{part.get('duration_s')} s, {part.get('bytes', 0) / 1e6:.1f} MB"
                )
        except Exception as exc:
            info["error"] = info.get("error") or f"finish failed: {exc!r}"
            self.log(f"[video] {info['error']}")
        return info


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    sub = ap.add_subparsers(dest="command", required=True)
    cap = sub.add_parser("capture", help="record Xvfb's screen file (run by the recorder)")
    cap.add_argument("--fb", required=True, help="Xvfb's -fbdir screen file (Xvfb_screen0)")
    cap.add_argument("--out", required=True)
    cap.add_argument("--overlay", help="text file burned into the picture, re-read every frame")
    cap.add_argument("--fps", type=int, default=FPS)
    cap.add_argument("--stats", help="write frame/drop counts here on exit")
    cap.add_argument("--hls-dir", help="also write a live HLS stream (live/stream.py) here")
    pr = sub.add_parser(
        "prune", help="delete the oldest runs while the disk is near full (root: FBOT_VIDEOS)"
    )
    pr.add_argument(
        "--above", type=float, help=f"prune above this used fraction ({VIDEO_PRUNE_ABOVE})"
    )
    pr.add_argument("--target", type=float, help=f"delete until at or below ({VIDEO_PRUNE_TARGET})")
    pr.add_argument("--keep", action="append", default=[], help="a run id never deleted (repeat)")
    pr.add_argument(
        "--dry-run", action="store_true", help="print what would be deleted, delete nothing"
    )
    args = ap.parse_args(argv)
    # Every file is resolved and kept to the checkout, the cwd (the run's own,
    # see RunRecorder.start), the video root or the project's cache tree.
    roots = capture_roots()
    if args.command == "prune":
        root = video_root()  # FBOT_VIDEOS moves it; no path argument to confine
        try:
            prune_thresholds(args.above, args.target)
        except ValueError as exc:
            ap.error(str(exc))
        doomed = prune(root, args.above, args.target, set(args.keep), dry_run=args.dry_run)
        print(f"[video] {'would delete' if args.dry_run else 'deleted'} {len(doomed)} run(s)")
        return 0
    try:
        fb = confined(args.fb, *roots)
        out = confined(args.out, *roots)
        overlay = confined(args.overlay, *roots) if args.overlay else None
        stats = confined(args.stats, *roots) if args.stats else None
        hls_dir = confined(args.hls_dir, *roots) if args.hls_dir else None
    except UnsafePathError as exc:
        print(f"[video] refusing to capture: {exc}", file=sys.stderr, flush=True)
        return 2
    return capture(fb, out, overlay, fps=args.fps, stats=stats, hls_dir=hls_dir)


if __name__ == "__main__":
    sys.exit(main())
