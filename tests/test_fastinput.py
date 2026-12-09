"""Unit tests for live/fastinput.py XWD framebuffer parsing (no X needed)."""

import struct
import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from live.fastinput import FrameBuffer, parse_xwd_header  # noqa: E402


def xwd_bytes(width=4, height=2, byte_order=0, ncolors=2, pixels=None) -> bytes:
    header_size = 100 + 8  # fixed header + 8-byte window name
    fields = [0] * 25
    fields[0] = header_size
    fields[1] = 7  # version
    fields[2] = 2  # ZPixmap
    fields[3] = 24  # depth
    fields[4] = width
    fields[5] = height
    fields[7] = byte_order
    fields[8] = 32  # bitmap_unit — must NOT be confused with byte_order
    fields[11] = 32  # bits_per_pixel
    fields[12] = width * 4  # bytes_per_line
    fields[19] = ncolors
    buf = struct.pack(">25I", *fields) + b"name\0\0\0\0" + b"\0" * (12 * ncolors)
    if pixels is None:
        pixels = bytes(range(width * height * 4))
    return buf + pixels


class TestParseXwdHeader:
    def test_fields(self):
        fmt = parse_xwd_header(xwd_bytes())
        assert (fmt.width, fmt.height) == (4, 2)
        assert fmt.bits_per_pixel == 32
        assert fmt.bytes_per_line == 16
        assert fmt.byte_order == 0  # not the bitmap_unit (32)
        assert fmt.ncolors == 2
        assert fmt.data_offset == 108 + 24

    def test_rejects_wrong_version(self):
        bad = bytearray(xwd_bytes())
        struct.pack_into(">I", bad, 4, 6)
        with pytest.raises(ValueError):
            parse_xwd_header(bytes(bad))


class TestFrameBuffer:
    def test_frame_and_gray(self, tmp_path):
        # pixel = B,G,R,X per LSBFirst 32bpp; green channel index 1
        px = bytes([10, 20, 30, 0] * 8)
        path = tmp_path / "Xvfb_screen0"
        path.write_bytes(xwd_bytes(pixels=px))
        fb = FrameBuffer(path)
        img = fb.frame_bgrx()
        assert img.shape == (2, 4, 4)
        assert img[0, 0].tolist() == [10, 20, 30, 0]
        gray = fb.gray()
        assert gray.shape == (2, 4)
        assert float(gray[1, 3]) == 20.0
        assert gray.dtype == np.float32
        fb.close()

    def test_msbfirst_channel_pick(self, tmp_path):
        # MSBFirst stores X,R,G,B; green is byte index 2
        px = bytes([0, 30, 20, 10] * 8)
        path = tmp_path / "Xvfb_screen0"
        path.write_bytes(xwd_bytes(byte_order=1, pixels=px))
        fb = FrameBuffer(path)
        assert float(fb.gray()[0, 0]) == 20.0
        fb.close()
