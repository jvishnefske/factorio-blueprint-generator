"""Low-latency X11 input and frame capture for the tick-accurate mover.

The original driver shells out to xdotool for every key event (~several ms of
fork/exec per event, with scheduler jitter) and to ImageMagick `import` for
every screenshot (~hundreds of ms). Tick-accurate control needs both to cost
far less than one game tick (16.7 ms):

- ``XInput``: one persistent python-xlib connection; key/button events are
  XTEST fake_input calls followed by a flush — tens of microseconds each, and
  the timestamp of the flush is a usable estimate of when the server got it.
- ``FrameBuffer``: Xvfb is started with ``-fbdir``; it then backs the screen
  with an XWD-format file that we mmap once and re-read per frame — a frame
  grab is a memcpy (no process, no X round-trip). Tearing is possible but
  harmless for scroll estimation.

Both are read-only toward the game (achievement-safe: synthetic input only).
python-xlib comes from the nix shell (see live/MOVER.md), not the repo venv —
import stays lazy so modules that merely import this file do not need Xlib.
"""

from __future__ import annotations

import mmap
import struct
import time
from dataclasses import dataclass
from pathlib import Path

import numpy as np

# X11 keysym names for the keys the mover uses; extend as needed.
_KEYSYMS = {
    "w": "w",
    "a": "a",
    "s": "s",
    "d": "d",
    "Escape": "Escape",
    "Tab": "Tab",
    "e": "e",
}


class XInput:
    """Persistent XTEST key/pointer injection on one Display connection."""

    def __init__(self, display: str):
        from Xlib import XK, X
        from Xlib.display import Display
        from Xlib.ext import xtest

        self._X = X
        self._xtest = xtest
        self.disp = Display(display)
        if not self.disp.query_extension("XTEST"):
            raise RuntimeError(f"XTEST extension missing on {display}")
        self._keycode: dict[str, int] = {}
        for name, sym_name in _KEYSYMS.items():
            sym = XK.string_to_keysym(sym_name)
            code = self.disp.keysym_to_keycode(sym)
            if code:
                self._keycode[name] = code

    def _key_event(self, name: str, press: bool) -> int:
        code = self._keycode[name]
        kind = self._X.KeyPress if press else self._X.KeyRelease
        self._xtest.fake_input(self.disp, kind, code)
        self.disp.flush()
        return time.monotonic_ns()

    def key_down(self, name: str) -> int:
        """Press and hold; returns monotonic_ns just after the flush."""
        return self._key_event(name, True)

    def key_up(self, name: str) -> int:
        return self._key_event(name, False)

    def set_keys(self, want: set[str], held: set[str]) -> tuple[set[str], int]:
        """Transition the held key set to `want`; returns (new held, t_ns).

        Releases and presses are queued on the one connection and flushed
        together, so a direction change is a single server round, which keeps
        both edges inside the same game frame whenever possible.
        """
        for k in held - want:
            self._xtest.fake_input(self.disp, self._X.KeyRelease, self._keycode[k])
        for k in want - held:
            self._xtest.fake_input(self.disp, self._X.KeyPress, self._keycode[k])
        self.disp.flush()
        return set(want), time.monotonic_ns()

    def release_all(self, keys: tuple[str, ...] = ("w", "a", "s", "d")) -> None:
        for k in keys:
            self._xtest.fake_input(self.disp, self._X.KeyRelease, self._keycode[k])
        self.disp.flush()

    def close(self) -> None:
        self.disp.close()


# -- XWD framebuffer ---------------------------------------------------------

_XWD_HEADER = struct.Struct(">25I")  # all fields big-endian 4-byte


@dataclass(frozen=True)
class XwdFormat:
    header_size: int
    width: int
    height: int
    bits_per_pixel: int
    bytes_per_line: int
    ncolors: int
    byte_order: int  # 0 = LSBFirst, 1 = MSBFirst

    @property
    def data_offset(self) -> int:
        # header (incl. window name) + colormap entries (12 bytes each)
        return self.header_size + 12 * self.ncolors


def parse_xwd_header(buf: bytes) -> XwdFormat:
    """Parse the fixed part of an XWD file header (pure logic, testable)."""
    f = _XWD_HEADER.unpack_from(buf, 0)
    (header_size, version, pixmap_format) = f[0:3]
    if version != 7 or pixmap_format != 2:  # ZPixmap expected from Xvfb
        raise ValueError(f"unsupported XWD: version={version} format={pixmap_format}")
    return XwdFormat(
        header_size=header_size,
        width=f[4],
        height=f[5],
        bits_per_pixel=f[11],
        bytes_per_line=f[12],
        ncolors=f[19],
        byte_order=f[7],
    )


class FrameBuffer:
    """Zero-copy-ish frame grabs from Xvfb's -fbdir XWD file."""

    def __init__(self, fb_path: Path):
        self.path = Path(fb_path)
        self._file = self.path.open("rb")
        self._mm = mmap.mmap(self._file.fileno(), 0, prot=mmap.PROT_READ)
        self.fmt = parse_xwd_header(self._mm[:100])
        if self.fmt.bits_per_pixel != 32:
            raise ValueError(f"expected 32 bpp framebuffer, got {self.fmt.bits_per_pixel}")

    def frame_bgrx(self) -> np.ndarray:
        """Current frame as (h, w, 4) uint8 (BGRX for LSBFirst servers)."""
        fmt = self.fmt
        start = fmt.data_offset
        n = fmt.bytes_per_line * fmt.height
        raw = np.frombuffer(self._mm, dtype=np.uint8, count=n, offset=start)
        img = raw.reshape(fmt.height, fmt.bytes_per_line)[:, : fmt.width * 4]
        img = img.reshape(fmt.height, fmt.width, 4)
        if fmt.byte_order == 1:  # MSBFirst: XRGB -> reverse to BGRX view order
            img = img[:, :, ::-1]
        return img.copy()

    def gray(self) -> np.ndarray:
        """Current frame as float32 (h, w): the green channel (~2 ms at 720p).

        Scroll estimation only needs texture, not colorimetric grayscale, and
        a single-channel slice is 4x cheaper than a weighted conversion."""
        fmt = self.fmt
        n = fmt.bytes_per_line * fmt.height
        raw = np.frombuffer(self._mm, dtype=np.uint8, count=n, offset=fmt.data_offset)
        img = raw.reshape(fmt.height, fmt.bytes_per_line)[:, : fmt.width * 4]
        green = img.reshape(fmt.height, fmt.width, 4)[:, :, 2 if fmt.byte_order else 1]
        return green.astype(np.float32)

    def close(self) -> None:
        self._mm.close()
        self._file.close()


def bench_input(xi: XInput, n: int = 200) -> dict[str, float]:
    """Per-event cost of persistent XTEST key events, in ms (down+up pairs)."""
    t0 = time.monotonic_ns()
    for _ in range(n):
        xi.key_down("w")
        xi.key_up("w")
    dt_ms = (time.monotonic_ns() - t0) / 1e6
    return {"events": 2 * n, "total_ms": dt_ms, "per_event_ms": dt_ms / (2 * n)}


def bench_grab(fb: FrameBuffer, n: int = 100) -> dict[str, float]:
    """Per-frame cost of mmap framebuffer grabs, in ms."""
    t0 = time.monotonic_ns()
    for _ in range(n):
        fb.gray()
    dt_ms = (time.monotonic_ns() - t0) / 1e6
    return {"frames": n, "total_ms": dt_ms, "per_frame_ms": dt_ms / n}
