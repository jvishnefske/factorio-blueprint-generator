"""live.video: tool lookup and screen-file rejection paths the recorder tests miss.

First drafts by a local model (mimo-v2.6 via llama.cpp, card t_61cf6fe0), kept only where
they passed, then reviewed: the ffmpeg lookups no longer depend on what this host has
installed, the 16 bpp screen file is a valid XWD apart from its depth, and eight
assertion-free "remux" tests were thrown out.
"""

import struct

from live import video
from tests.test_video import xwd_file


def test_ffmpeg_path_prefers_the_pinned_build(monkeypatch, tmp_path):
    pinned = tmp_path / "ffmpeg"
    pinned.write_text("#!/bin/sh\nexit 0\n")
    monkeypatch.setattr(video, "FFMPEG_FULL", str(pinned))
    monkeypatch.setattr(video.shutil, "which", lambda name: f"/usr/bin/{name}")
    assert video.ffmpeg_path() == str(pinned)


def test_ffmpeg_path_falls_back_to_path(monkeypatch, tmp_path):
    monkeypatch.setattr(video, "FFMPEG_FULL", str(tmp_path / "absent"))
    monkeypatch.setattr(video.shutil, "which", lambda name: f"/usr/bin/{name}")
    assert video.ffmpeg_path() == "/usr/bin/ffmpeg"


def test_ffprobe_path_is_none_without_ffmpeg(monkeypatch):
    monkeypatch.setattr(video, "ffmpeg_path", lambda: None)
    assert video.ffprobe_path() is None


def test_open_reports_false_for_a_missing_screen_file(tmp_path):
    source = video.FrameSource(tmp_path / "Xvfb_screen0")
    opened = source.open()
    assert opened is False
    assert source.stale()
    assert source.size is None


def test_open_rejects_a_16bpp_screen_file(tmp_path):
    fb = tmp_path / "Xvfb_screen0"
    xwd_file(fb)
    accepted = video.FrameSource(fb)
    opened = accepted.open()
    assert opened  # the same file is fine at 32 bpp
    accepted.close()
    raw = bytearray(fb.read_bytes())
    raw[44:48] = struct.pack(">I", 16)  # bits_per_pixel, field 11 of the header
    fb.write_bytes(bytes(raw))
    source = video.FrameSource(fb)
    opened = source.open()
    assert opened is False
    assert source.stale()
    assert source.size is None
