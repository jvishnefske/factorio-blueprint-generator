"""Tests for GameSession.screenshot and GameSession.pixels hardening (live/driver.py).

These tests simulate ImageMagick (`import` / `magick`) via monkeypatched subprocess.run
to verify option-injection defenses, path resolution, and session directory boundaries
without launching a live game or production server.
"""

from __future__ import annotations

import contextlib
import errno
import os
import shutil
import stat
import struct
import subprocess
import sys
import threading
from pathlib import Path
from types import SimpleNamespace

import pytest

from live import driver

FAKE_PNG = b"\x89PNG\r\n\x1a\nFAKEPNGDATA"


def _forbid_subprocess(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(driver, "tool", lambda name: f"/fake/{name}")
    monkeypatch.setattr(
        driver.subprocess,
        "run",
        lambda *a, **kw: pytest.fail(f"subprocess.run must not be called: {a!r}"),
    )


# -- normal functionality ------------------------------------------------------


def test_screenshot_captures_via_constant_argv_and_writes_resolved_png(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    seen: list[tuple[list[str], dict]] = []

    def fake_run(cmd: list[str], **kw: object) -> subprocess.CompletedProcess[bytes]:
        seen.append((list(cmd), dict(kw)))
        return subprocess.CompletedProcess(cmd, 0, stdout=FAKE_PNG, stderr=b"")

    monkeypatch.setattr(driver, "tool", lambda name: f"/fake/{name}")
    monkeypatch.setattr(driver.subprocess, "run", fake_run)

    sess = driver.GameSession(workdir=tmp_path, display=":197")
    target = tmp_path / "shot.png"
    out = sess.screenshot(target)

    assert out == target.resolve()
    assert out.read_bytes() == FAKE_PNG
    assert len(seen) == 1
    cmd, kw = seen[0]
    assert cmd == ["/fake/import", "-window", "root", "png:-"]
    assert not kw.get("shell", False)
    assert kw["check"] is True
    assert kw["capture_output"] is True
    assert kw["env"]["DISPLAY"] == ":197"


def test_screenshot_allows_dotfile_and_subdir_inside_workdir(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(driver, "tool", lambda name: f"/fake/{name}")
    monkeypatch.setattr(
        driver.subprocess,
        "run",
        lambda cmd, **kw: subprocess.CompletedProcess(cmd, 0, stdout=FAKE_PNG, stderr=b""),
    )

    sess = driver.GameSession(workdir=tmp_path)
    probe = sess.screenshot(tmp_path / ".probe.png")
    assert probe == (tmp_path / ".probe.png").resolve()
    assert probe.read_bytes() == FAKE_PNG

    sub = tmp_path / "run-2026"
    driver.ensure_private_dir(sub)
    nested = sess.screenshot(sub / "checkpoint_m1.png")
    assert nested == (sub / "checkpoint_m1.png").resolve()
    assert nested.read_bytes() == FAKE_PNG


def test_screenshot_allows_shared_run_dir_when_fbdir_sits_beside_workdir(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """speedrun.py and rig.py set workdir=<run>/game, fbdir=<run>/fb and write <run>/final.png."""
    monkeypatch.setattr(driver, "tool", lambda name: f"/fake/{name}")
    monkeypatch.setattr(
        driver.subprocess,
        "run",
        lambda cmd, **kw: subprocess.CompletedProcess(cmd, 0, stdout=FAKE_PNG, stderr=b""),
    )

    run_dir = tmp_path / "run-1"
    driver.ensure_private_dir(run_dir / "game")
    driver.ensure_private_dir(run_dir / "fb")
    sess = driver.GameSession(workdir=run_dir / "game", fbdir=run_dir / "fb")

    final = sess.screenshot(run_dir / "final.png")
    assert final == (run_dir / "final.png").resolve()
    assert final.read_bytes() == FAKE_PNG

    inside_game = sess.screenshot(run_dir / "game" / ".probe.png")
    assert inside_game == (run_dir / "game" / ".probe.png").resolve()


def test_pixels_passes_png_on_stdin_without_file_path_in_magick_argv(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    calls: list[tuple[list[str], dict]] = []

    def fake_run(cmd: list[str], **kw: object) -> subprocess.CompletedProcess[bytes]:
        calls.append((list(cmd), dict(kw)))
        if cmd[0] == "/fake/import":
            return subprocess.CompletedProcess(cmd, 0, stdout=FAKE_PNG, stderr=b"")
        return subprocess.CompletedProcess(
            cmd,
            0,
            stdout=b"srgb(10,20,30)\nsrgb(200,150,100)\n",
            stderr=b"",
        )

    monkeypatch.setattr(driver, "tool", lambda name: f"/fake/{name}")
    monkeypatch.setattr(driver.subprocess, "run", fake_run)

    sess = driver.GameSession(workdir=tmp_path)
    result = sess.pixels([(10, 20), (640, 360)])

    assert result == [(10, 20, 30), (200, 150, 100)]
    assert len(calls) == 2
    import_cmd, _ = calls[0]
    magick_cmd, magick_kw = calls[1]
    assert import_cmd == ["/fake/import", "-window", "root", "png:-"]
    assert magick_cmd == [
        "/fake/magick",
        "png:-",
        "-format",
        "%[pixel:p{10,20}]\n%[pixel:p{640,360}]",
        "info:",
    ]
    assert magick_kw["input"] == FAKE_PNG
    assert not magick_kw.get("shell", False)


# -- malicious cases: option injection, traversal, symlinks, coder magic -------


@pytest.mark.parametrize(
    "bad_raw",
    [
        "-",
        "-version",
        "--help",
        "-screen",
        "-window",
        "-evil.png",
        "",
        "   ",
    ],
)
def test_screenshot_rejects_dash_prefixed_and_empty_paths(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, bad_raw: str
) -> None:
    monkeypatch.chdir(tmp_path)
    _forbid_subprocess(monkeypatch)
    sess = driver.GameSession(workdir=tmp_path)
    with pytest.raises(ValueError):
        sess.screenshot(bad_raw)


@pytest.mark.parametrize(
    "rel_path",
    [
        "-version.png",
        "--help.png",
        "-screen.png",
        "-sub/shot.png",
        "ephemeral:evil.png",
        "|id.png",
        "@etc.png",
        "shot%d.png",
        "shot.png[0]",
        "bad\x00.png",
        "bad\n.png",
        "bad\r.png",
        "shot.jpg",
        "shot.mvg",
        "shot",
    ],
)
def test_screenshot_rejects_dash_components_coder_magic_and_bad_extensions(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, rel_path: str
) -> None:
    _forbid_subprocess(monkeypatch)
    sess = driver.GameSession(workdir=tmp_path)
    with pytest.raises(ValueError):
        sess.screenshot(tmp_path / rel_path)


def test_screenshot_rejects_traversal_and_outside_paths(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    _forbid_subprocess(monkeypatch)
    work = tmp_path / "game"
    driver.ensure_private_dir(work)
    dir_png = work / "dir.png"
    driver.ensure_private_dir(dir_png)
    sess = driver.GameSession(workdir=work)

    for bad in (
        tmp_path / "outside.png",  # parent without shared fbdir
        work / ".." / "escape.png",
        Path("/etc/evil.png"),
        work,  # root directory itself
        dir_png,  # existing directory inside workdir
    ):
        with pytest.raises(ValueError):
            sess.screenshot(bad)

    # Even with shared fbdir, escaping above the shared run dir is refused.
    run_dir = tmp_path / "run-1"
    driver.ensure_private_dir(run_dir / "game")
    driver.ensure_private_dir(run_dir / "fb")
    sess_shared = driver.GameSession(workdir=run_dir / "game", fbdir=run_dir / "fb")
    with pytest.raises(ValueError):
        sess_shared.screenshot(tmp_path / "outside.png")
    with pytest.raises(ValueError):
        sess_shared.screenshot(run_dir / ".." / "outside.png")


def test_screenshot_rejects_symlink_escapes(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    _forbid_subprocess(monkeypatch)
    work = tmp_path / "work"
    outside = tmp_path / "outside"
    work.mkdir()
    outside.mkdir()

    # Symlink file pointing outside workdir
    link_file = work / "escape.png"
    link_file.symlink_to(outside / "target.png")

    # Symlink directory pointing outside workdir
    link_dir = work / "sub"
    link_dir.symlink_to(outside)

    sess = driver.GameSession(workdir=work)
    with pytest.raises(ValueError):
        sess.screenshot(link_file)
    with pytest.raises(ValueError):
        sess.screenshot(link_dir / "shot.png")


def test_screenshot_raises_when_parent_directory_is_missing(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    _forbid_subprocess(monkeypatch)
    sess = driver.GameSession(workdir=tmp_path)
    with pytest.raises(FileNotFoundError):
        sess.screenshot(tmp_path / "no-such-dir" / "shot.png")


@pytest.mark.parametrize(
    "bad_coords",
    [
        [(-1, 0)],
        [(0, -5)],
        [(True, 0)],
        [("0", 0)],
    ],
)
def test_pixels_rejects_invalid_coordinates_before_magick(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, bad_coords: list
) -> None:
    monkeypatch.setattr(driver, "tool", lambda name: f"/fake/{name}")
    monkeypatch.setattr(
        driver.subprocess,
        "run",
        lambda cmd, **kw: (
            pytest.fail("magick must not run")
            if cmd[0] == "/fake/magick"
            else subprocess.CompletedProcess(cmd, 0, stdout=FAKE_PNG, stderr=b"")
        ),
    )
    sess = driver.GameSession(workdir=tmp_path)
    with pytest.raises(ValueError):
        sess.pixels(bad_coords)


def test_pixels_rejects_malicious_shot_path_before_any_subprocess(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    _forbid_subprocess(monkeypatch)
    sess = driver.GameSession(workdir=tmp_path)
    with pytest.raises(ValueError):
        sess.pixels([(1, 1)], shot=tmp_path / "-version.png")


def test_pixels_empty_coords_skips_magick(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(driver, "tool", lambda name: f"/fake/{name}")
    monkeypatch.setattr(
        driver.subprocess,
        "run",
        lambda cmd, **kw: (
            pytest.fail("magick must not run")
            if cmd[0] == "/fake/magick"
            else subprocess.CompletedProcess(cmd, 0, stdout=FAKE_PNG, stderr=b"")
        ),
    )
    sess = driver.GameSession(workdir=tmp_path)
    assert sess.pixels([]) == []


# -- TOCTOU / symlink-race and atomic write defenses ---------------------------


def test_screenshot_rejects_symlink_swapped_at_target_during_capture(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    work = tmp_path / "work"
    outside = tmp_path / "outside"
    driver.ensure_private_dir(work)
    driver.ensure_private_dir(outside)
    target = work / "shot.png"
    victim = outside / "pwned.png"

    def racing_import(cmd: list[str], **kw: object) -> subprocess.CompletedProcess[bytes]:
        target.symlink_to(victim)
        return subprocess.CompletedProcess(cmd, 0, stdout=FAKE_PNG, stderr=b"")

    monkeypatch.setattr(driver, "tool", lambda name: f"/fake/{name}")
    monkeypatch.setattr(driver.subprocess, "run", racing_import)

    sess = driver.GameSession(workdir=work)
    with pytest.raises(ValueError, match="symlink"):
        sess.screenshot(target)
    assert not victim.exists()
    assert [p.name for p in work.iterdir()] == ["shot.png"]


def test_screenshot_rejects_intermediate_dir_swapped_to_symlink_during_capture(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    work = tmp_path / "work"
    sub = work / "sub"
    outside = tmp_path / "outside"
    driver.ensure_private_dir(sub)
    driver.ensure_private_dir(outside)
    target = sub / "shot.png"

    def racing_import(cmd: list[str], **kw: object) -> subprocess.CompletedProcess[bytes]:
        sub.rmdir()
        sub.symlink_to(outside)
        return subprocess.CompletedProcess(cmd, 0, stdout=FAKE_PNG, stderr=b"")

    monkeypatch.setattr(driver, "tool", lambda name: f"/fake/{name}")
    monkeypatch.setattr(driver.subprocess, "run", racing_import)

    sess = driver.GameSession(workdir=work)
    with pytest.raises(ValueError, match="symlink"):
        sess.screenshot(target)
    assert not (outside / "shot.png").exists()


def test_screenshot_rejects_intra_root_symlinks(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    _forbid_subprocess(monkeypatch)
    work = tmp_path / "work"
    real_dir = work / "real"
    driver.ensure_private_dir(real_dir)
    real_file = work / "real.png"
    real_file.write_bytes(b"old")

    link_file = work / "alias.png"
    link_file.symlink_to(real_file)
    link_dir = work / "dir_alias"
    link_dir.symlink_to(real_dir)

    sess = driver.GameSession(workdir=work)
    with pytest.raises(ValueError, match="symlink"):
        sess.screenshot(link_file)
    with pytest.raises(ValueError, match="symlink"):
        sess.screenshot(link_dir / "shot.png")


def test_screenshot_rejects_target_replaced_with_directory_during_capture(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    work = tmp_path / "work"
    driver.ensure_private_dir(work)
    target = work / "shot.png"

    def racing_import(cmd: list[str], **kw: object) -> subprocess.CompletedProcess[bytes]:
        target.mkdir()
        return subprocess.CompletedProcess(cmd, 0, stdout=FAKE_PNG, stderr=b"")

    monkeypatch.setattr(driver, "tool", lambda name: f"/fake/{name}")
    monkeypatch.setattr(driver.subprocess, "run", racing_import)

    sess = driver.GameSession(workdir=work)
    with pytest.raises(ValueError, match="directory"):
        sess.screenshot(target)
    assert [p.name for p in work.iterdir()] == ["shot.png"]


def test_screenshot_atomically_overwrites_regular_file_without_temp_leftovers(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    work = tmp_path / "work"
    driver.ensure_private_dir(work)
    target = work / "shot.png"
    target.write_bytes(b"old-data")

    monkeypatch.setattr(driver, "tool", lambda name: f"/fake/{name}")
    monkeypatch.setattr(
        driver.subprocess,
        "run",
        lambda cmd, **kw: subprocess.CompletedProcess(cmd, 0, stdout=FAKE_PNG, stderr=b""),
    )

    sess = driver.GameSession(workdir=work)
    out = sess.screenshot(target)
    assert out == target.resolve()
    assert out.read_bytes() == FAKE_PNG
    assert [p.name for p in work.iterdir()] == ["shot.png"]


def test_screenshot_allows_trusted_symlink_ancestor_above_workdir(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Trust model: symlinks above the resolved session root (e.g. /tmp) are permitted."""
    real_parent = tmp_path / "real_parent"
    work = real_parent / "work"
    driver.ensure_private_dir(work)
    alias_parent = tmp_path / "alias_parent"
    alias_parent.symlink_to(real_parent)

    monkeypatch.setattr(driver, "tool", lambda name: f"/fake/{name}")
    monkeypatch.setattr(
        driver.subprocess,
        "run",
        lambda cmd, **kw: subprocess.CompletedProcess(cmd, 0, stdout=FAKE_PNG, stderr=b""),
    )

    sess = driver.GameSession(workdir=alias_parent / "work")
    out = sess.screenshot(alias_parent / "work" / "shot.png")
    assert out == (work / "shot.png").resolve()
    assert out.read_bytes() == FAKE_PNG


# -- rename-after-open & trust boundary (uid/gid/mode, ancestors, ACLs) --------


def test_writable_parent_rejected_before_rename_after_open_exploit(tmp_path, monkeypatch):
    """A writable parent must be rejected before an attacker can move the opened dirfd."""
    work = tmp_path / "work"
    sub = work / "sub"
    outside = tmp_path / "outside"
    sub.mkdir(parents=True)
    outside.mkdir()
    work.chmod(0o777)
    moved = outside / "moved"
    real_replace = os.replace
    attempted = []

    def race_replace(src, dst, **kwargs):
        attempted.append(True)
        sub.rename(moved)
        return real_replace(src, dst, **kwargs)

    monkeypatch.setattr(driver, "tool", lambda name: f"/fake/{name}")
    monkeypatch.setattr(
        driver.subprocess,
        "run",
        lambda cmd, **kw: subprocess.CompletedProcess(cmd, 0, stdout=FAKE_PNG, stderr=b""),
    )
    monkeypatch.setattr(driver.os, "replace", race_replace)
    try:
        with pytest.raises(PermissionError):
            driver.GameSession(workdir=work).screenshot(sub / "shot.png")
        assert not attempted
        assert not (moved / "shot.png").exists()
    finally:
        work.chmod(0o700)


def _make_fake_stat(real_st: os.stat_result, *, uid: int | None = None, mode: int | None = None):
    vals = list(real_st)
    if mode is not None:
        vals[stat.ST_MODE] = mode
    if uid is not None:
        vals[stat.ST_UID] = uid
    return os.stat_result(vals)


def _build_posix_acl(entries: list[tuple[int, int, int]], *, version: int = 2) -> bytes:
    buf = bytearray(struct.pack("<I", version))
    for tag, perm, entry_id in entries:
        buf += struct.pack("<HHI", tag, perm, entry_id)
    return bytes(buf)


def test_screenshot_rejects_workdir_renamed_away_during_capture(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Adversarial: renaming workdir after pre-capture open must not redirect write."""
    work = tmp_path / "work"
    outside = tmp_path / "outside"
    driver.ensure_private_dir(work)
    driver.ensure_private_dir(outside)
    moved = outside / "moved_work"
    target = work / "shot.png"

    def racing_import(cmd: list[str], **kw: object) -> subprocess.CompletedProcess[bytes]:
        work.rename(moved)
        return subprocess.CompletedProcess(cmd, 0, stdout=FAKE_PNG, stderr=b"")

    monkeypatch.setattr(driver, "tool", lambda name: f"/fake/{name}")
    monkeypatch.setattr(driver.subprocess, "run", racing_import)

    sess = driver.GameSession(workdir=work)
    with pytest.raises(FileNotFoundError):
        sess.screenshot(target)
    assert not (moved / "shot.png").exists()
    assert list(moved.iterdir()) == []


def test_screenshot_rejects_workdir_renamed_and_replaced_with_symlink_during_capture(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Adversarial: renaming workdir and planting a symlink during capture must fail."""
    work = tmp_path / "work"
    outside = tmp_path / "outside"
    driver.ensure_private_dir(work)
    driver.ensure_private_dir(outside)
    moved = outside / "moved_work"
    target = work / "shot.png"

    def racing_import(cmd: list[str], **kw: object) -> subprocess.CompletedProcess[bytes]:
        work.rename(moved)
        work.symlink_to(outside)
        return subprocess.CompletedProcess(cmd, 0, stdout=FAKE_PNG, stderr=b"")

    monkeypatch.setattr(driver, "tool", lambda name: f"/fake/{name}")
    monkeypatch.setattr(driver.subprocess, "run", racing_import)

    sess = driver.GameSession(workdir=work)
    with pytest.raises(ValueError, match="symlink"):
        sess.screenshot(target)
    assert not (moved / "shot.png").exists()
    assert not (outside / "shot.png").exists()


def test_screenshot_rejects_permissions_degraded_during_capture(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Adversarial: loosening workdir permissions during capture must fail closed post-capture."""
    work = tmp_path / "work"
    work.mkdir(mode=0o700)
    work.chmod(0o700)
    target = work / "shot.png"

    def racing_import(cmd: list[str], **kw: object) -> subprocess.CompletedProcess[bytes]:
        work.chmod(0o777)
        return subprocess.CompletedProcess(cmd, 0, stdout=FAKE_PNG, stderr=b"")

    monkeypatch.setattr(driver, "tool", lambda name: f"/fake/{name}")
    monkeypatch.setattr(driver.subprocess, "run", racing_import)

    sess = driver.GameSession(workdir=work)
    try:
        with pytest.raises(PermissionError):
            sess.screenshot(target)
        assert not target.exists()
    finally:
        work.chmod(0o700)


@pytest.mark.parametrize("bad_mode", [0o777, 0o775, 0o770, 0o702])
@pytest.mark.parametrize("level", ["parent", "grandparent"])
def test_screenshot_rejects_writable_nonsticky_ancestor(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, bad_mode: int, level: str
) -> None:
    """Non-sticky group/world-writable ancestors allow cross-UID rename-after-open."""
    _forbid_subprocess(monkeypatch)
    grand = tmp_path / "grand"
    parent = grand / "parent"
    work = parent / "work"
    work.mkdir(parents=True)
    work.chmod(0o700)

    weak_dir = parent if level == "parent" else grand
    weak_dir.chmod(bad_mode)
    try:
        sess = driver.GameSession(workdir=work)
        with pytest.raises(PermissionError):
            sess.screenshot(work / "shot.png")
        assert not (work / "shot.png").exists()
    finally:
        weak_dir.chmod(0o700)


@pytest.mark.parametrize("ancestor_mode", [0o755, 0o1777])
def test_screenshot_rejects_ancestor_owned_by_other_uid(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, ancestor_mode: int
) -> None:
    """An ancestor owned by another non-root UID can rename our workdir even if sticky."""
    _forbid_subprocess(monkeypatch)
    parent = tmp_path / "parent"
    work = parent / "work"
    work.mkdir(parents=True)
    parent.chmod(ancestor_mode)
    work.chmod(0o700)
    parent_key = (parent.stat().st_dev, parent.stat().st_ino)
    real_fstat = os.fstat

    def fake_fstat(fd: int) -> os.stat_result:
        st = real_fstat(fd)
        if (st.st_dev, st.st_ino) == parent_key:
            return _make_fake_stat(st, uid=99999)
        return st

    monkeypatch.setattr(driver.os, "fstat", fake_fstat)
    try:
        sess = driver.GameSession(workdir=work)
        with pytest.raises(PermissionError, match="owner"):
            sess.screenshot(work / "shot.png")
    finally:
        parent.chmod(0o700)


@pytest.mark.parametrize("owner_uid", [None, 0])
def test_screenshot_allows_sticky_ancestor_owned_by_owner_or_root(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, owner_uid: int | None
) -> None:
    """A sticky ancestor (e.g. /tmp, 0o1777) owned by root or euid blocks other-UID rename."""
    monkeypatch.setattr(driver, "tool", lambda name: f"/fake/{name}")
    monkeypatch.setattr(
        driver.subprocess,
        "run",
        lambda cmd, **kw: subprocess.CompletedProcess(cmd, 0, stdout=FAKE_PNG, stderr=b""),
    )

    parent = tmp_path / "sticky_parent"
    work = parent / "work"
    work.mkdir(parents=True)
    parent.chmod(0o1777)
    work.chmod(0o700)

    if owner_uid is not None:
        parent_key = (parent.stat().st_dev, parent.stat().st_ino)
        real_fstat = os.fstat

        def fake_fstat(fd: int) -> os.stat_result:
            st = real_fstat(fd)
            if (st.st_dev, st.st_ino) == parent_key:
                return _make_fake_stat(st, uid=owner_uid)
            return st

        monkeypatch.setattr(driver.os, "fstat", fake_fstat)

    try:
        sess = driver.GameSession(workdir=work)
        out = sess.screenshot(work / "shot.png")
        assert out == (work / "shot.png").resolve()
        assert out.read_bytes() == FAKE_PNG
    finally:
        parent.chmod(0o700)


def test_screenshot_rejects_symlink_ancestor_in_untrusted_parent_or_other_uid(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Symlink ancestors must live in trusted parents and be owned by root or euid."""
    _forbid_subprocess(monkeypatch)
    real_parent = tmp_path / "real_parent"
    work = real_parent / "work"
    work.mkdir(parents=True)
    work.chmod(0o700)

    # Case 1: symlink ancestor inside a non-sticky world-writable parent
    weak_parent = tmp_path / "weak_parent"
    weak_parent.mkdir()
    alias = weak_parent / "alias"
    alias.symlink_to(real_parent)
    weak_parent.chmod(0o777)
    try:
        sess = driver.GameSession(workdir=alias / "work")
        with pytest.raises(PermissionError):
            sess.screenshot(alias / "work" / "shot.png")
    finally:
        weak_parent.chmod(0o700)

    # Case 2: symlink ancestor inside a trusted parent but owned by another UID
    trusted_parent = tmp_path / "trusted_parent"
    driver.ensure_private_dir(trusted_parent)
    other_alias = trusted_parent / "alias"
    other_alias.symlink_to(real_parent)
    real_lstat = os.lstat

    def fake_lstat(path, *, dir_fd=None):
        st = real_lstat(path, dir_fd=dir_fd)
        if os.fspath(path) == "alias" and stat.S_ISLNK(st.st_mode):
            return _make_fake_stat(st, uid=99999)
        return st

    monkeypatch.setattr(driver.os, "lstat", fake_lstat)
    sess2 = driver.GameSession(workdir=other_alias / "work")
    with pytest.raises(PermissionError, match="symlink"):
        sess2.screenshot(other_alias / "work" / "shot.png")


@pytest.mark.parametrize("bad_mode", [0o775, 0o777, 0o1777, 0o1775])
@pytest.mark.parametrize("which", ["root", "subdir"])
def test_screenshot_rejects_writable_session_dirs_even_when_sticky(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, bad_mode: int, which: str
) -> None:
    """Session roots and subdirectories must never be group/other writable, even with sticky bit."""
    _forbid_subprocess(monkeypatch)
    work = tmp_path / "work"
    sub = work / "sub"
    sub.mkdir(parents=True)
    work.chmod(0o700)
    sub.chmod(0o700)

    target_dir = work if which == "root" else sub
    target_dir.chmod(bad_mode)
    try:
        sess = driver.GameSession(workdir=work)
        with pytest.raises(PermissionError):
            sess.screenshot(sub / "shot.png")
    finally:
        target_dir.chmod(0o700)


@pytest.mark.parametrize("bad_uid", [99999, 0])
def test_screenshot_rejects_session_dir_not_owned_by_euid(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, bad_uid: int
) -> None:
    """Session root and subdirectories must be owned by the process effective UID."""
    if bad_uid == os.geteuid():
        pytest.skip("running as root")
    _forbid_subprocess(monkeypatch)
    work = tmp_path / "work"
    work.mkdir()
    work.chmod(0o700)
    work_key = (work.stat().st_dev, work.stat().st_ino)
    real_fstat = os.fstat

    def fake_fstat(fd: int) -> os.stat_result:
        st = real_fstat(fd)
        if (st.st_dev, st.st_ino) == work_key:
            return _make_fake_stat(st, uid=bad_uid)
        return st

    monkeypatch.setattr(driver.os, "fstat", fake_fstat)
    sess = driver.GameSession(workdir=work)
    with pytest.raises(PermissionError, match="owner"):
        sess.screenshot(work / "shot.png")


def test_screenshot_shared_root_allows_private_game_dir_but_rejects_sticky_shared_parent(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """If workdir=<shared>/game and fbdir=<shared>/fb where <shared> is 0o1777 (e.g. /tmp),
    writing into <shared>/game/shot.png succeeds, while writing into <shared>/final.png fails."""
    monkeypatch.setattr(driver, "tool", lambda name: f"/fake/{name}")
    monkeypatch.setattr(
        driver.subprocess,
        "run",
        lambda cmd, **kw: subprocess.CompletedProcess(cmd, 0, stdout=FAKE_PNG, stderr=b""),
    )

    shared = tmp_path / "shared_tmp"
    game = shared / "game"
    fb = shared / "fb"
    game.mkdir(parents=True)
    fb.mkdir(parents=True)
    shared.chmod(0o1777)
    game.chmod(0o700)
    fb.chmod(0o700)
    try:
        sess = driver.GameSession(workdir=game, fbdir=fb)
        out = sess.screenshot(game / "shot.png")
        assert out == (game / "shot.png").resolve()
        assert out.read_bytes() == FAKE_PNG

        with pytest.raises(PermissionError):
            sess.screenshot(shared / "final.png")
        assert not (shared / "final.png").exists()
    finally:
        shared.chmod(0o700)


def test_screenshot_enforces_posix_acls_real_setfacl(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Real POSIX ACLs: write/latent-write/default-write fail closed; read-only passes."""
    if shutil.which("setfacl") is None:
        pytest.skip("setfacl not available")

    real_run = subprocess.run
    monkeypatch.setattr(driver, "tool", lambda name: f"/fake/{name}")
    monkeypatch.setattr(
        driver.subprocess,
        "run",
        lambda cmd, **kw: (
            subprocess.CompletedProcess(cmd, 0, stdout=FAKE_PNG, stderr=b"")
            if cmd and cmd[0] == "/fake/import"
            else real_run(cmd, **kw)
        ),
    )

    parent = tmp_path / "acl_parent"
    work = parent / "work"
    work.mkdir(parents=True)
    parent.chmod(0o700)
    work.chmod(0o700)

    # Probe whether this filesystem supports POSIX ACLs.
    probe = real_run(["setfacl", "-m", "u:nobody:rx", str(work)], capture_output=True)
    if probe.returncode != 0:
        pytest.skip(f"filesystem does not support setfacl: {probe.stderr.decode(errors='ignore')}")

    sess = driver.GameSession(workdir=work)

    # 1. Strictly read-only POSIX ACL (u:nobody:rx, no write bits) is permitted.
    out = sess.screenshot(work / "ro.png")
    assert out.read_bytes() == FAKE_PNG

    # 2. Active write ACL on workdir (u:nobody:rwx) is rejected.
    real_run(["setfacl", "-m", "u:nobody:rwx", str(work)], check=True)
    with pytest.raises(PermissionError):
        sess.screenshot(work / "w1.png")
    assert not (work / "w1.png").exists()

    # 3. Latent write ACL hidden by mask (u:nobody:rwx + m::rx -> st_mode=0o750!) is rejected.
    real_run(["setfacl", "-m", "m::rx", str(work)], check=True)
    assert stat.S_IMODE(work.stat().st_mode) & 0o022 == 0
    with pytest.raises(PermissionError, match="ACL"):
        sess.screenshot(work / "w2.png")
    assert not (work / "w2.png").exists()

    # Clear access ACL, verify default write ACL on 0o700 workdir is rejected.
    real_run(["setfacl", "-b", str(work)], check=True)
    real_run(["setfacl", "-d", "-m", "u:nobody:rwx", str(work)], check=True)
    assert stat.S_IMODE(work.stat().st_mode) == 0o700
    with pytest.raises(PermissionError, match="ACL"):
        sess.screenshot(work / "w3.png")
    assert not (work / "w3.png").exists()
    real_run(["setfacl", "-k", str(work)], check=True)

    # 4. Latent write ACL on non-sticky parent ancestor is rejected.
    real_run(["setfacl", "-m", "u:nobody:rwx", str(parent)], check=True)
    real_run(["setfacl", "-m", "m::rx", str(parent)], check=True)
    assert stat.S_IMODE(parent.stat().st_mode) & 0o022 == 0
    with pytest.raises(PermissionError, match="ACL"):
        sess.screenshot(work / "w4.png")
    assert not (work / "w4.png").exists()
    real_run(["setfacl", "-b", str(parent)], check=True)


@pytest.mark.parametrize(
    "case",
    [
        "nfs4_acl",
        "richacl",
        "unknown_listxattr_acl",
        "malformed_posix_acl",
        "incomplete_posix_acl",
        "missing_base_posix_acl",
        "missing_mask_posix_acl",
        "bad_version_posix_acl",
        "unknown_tag_posix_acl",
        "group_write_posix_acl",
    ],
)
def test_screenshot_rejects_non_posix_and_malformed_acls(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, case: str
) -> None:
    """Fail closed on NFSv4/RichACL/unknown ACL xattrs and malformed/unsafe POSIX ACLs."""
    _forbid_subprocess(monkeypatch)
    work = tmp_path / "work"
    work.mkdir()
    work.chmod(0o700)
    work_key = (work.stat().st_dev, work.stat().st_ino)
    real_listxattr = os.listxattr
    real_getxattr = os.getxattr

    def is_work_fd(fd: int) -> bool:
        st = os.fstat(fd)
        return (st.st_dev, st.st_ino) == work_key

    def fake_listxattr(fd: int) -> list[str]:
        if isinstance(fd, int) and is_work_fd(fd) and case == "unknown_listxattr_acl":
            return ["security.cifs.acl"]
        return real_listxattr(fd)

    def fake_getxattr(fd: int, attr: str) -> bytes:
        if isinstance(fd, int) and is_work_fd(fd):
            if case == "nfs4_acl" and attr == "system.nfs4_acl":
                return b"\x00\x00\x00\x01"
            if case == "richacl" and attr == "system.richacl":
                return b"\x00\x00\x00\x01"
            if attr == "system.posix_acl_access":
                if case == "malformed_posix_acl":
                    return b"\x02\x00\x00"
                if case == "incomplete_posix_acl":
                    return _build_posix_acl([(0x01, 7, 0xFFFFFFFF), (0x20, 0, 0xFFFFFFFF)])
                if case == "missing_base_posix_acl":
                    return _build_posix_acl(
                        [(0x01, 7, 0xFFFFFFFF), (0x01, 7, 0xFFFFFFFF), (0x20, 0, 0xFFFFFFFF)]
                    )
                if case == "missing_mask_posix_acl":
                    return _build_posix_acl(
                        [
                            (0x01, 7, 0xFFFFFFFF),
                            (0x02, 5, 65534),
                            (0x04, 0, 0xFFFFFFFF),
                            (0x20, 0, 0xFFFFFFFF),
                        ]
                    )
                if case == "bad_version_posix_acl":
                    return _build_posix_acl(
                        [(0x01, 7, 0xFFFFFFFF), (0x04, 0, 0xFFFFFFFF), (0x20, 0, 0xFFFFFFFF)],
                        version=99,
                    )
                if case == "unknown_tag_posix_acl":
                    return _build_posix_acl(
                        [
                            (0x01, 7, 0xFFFFFFFF),
                            (0x99, 5, 1234),
                            (0x04, 0, 0xFFFFFFFF),
                            (0x20, 0, 0xFFFFFFFF),
                        ]
                    )
                if case == "group_write_posix_acl":
                    return _build_posix_acl(
                        [
                            (0x01, 7, 0xFFFFFFFF),
                            (0x04, 0, 0xFFFFFFFF),
                            (0x08, 7, 100),
                            (0x10, 5, 0xFFFFFFFF),
                            (0x20, 0, 0xFFFFFFFF),
                        ]
                    )
        return real_getxattr(fd, attr)

    monkeypatch.setattr(driver.os, "listxattr", fake_listxattr)
    monkeypatch.setattr(driver.os, "getxattr", fake_getxattr)

    sess = driver.GameSession(workdir=work)
    with pytest.raises(PermissionError, match="ACL"):
        sess.screenshot(work / "shot.png")


@pytest.mark.parametrize(
    "failure_mode",
    [
        "listxattr_eopnotsupp",
        "listxattr_eacces",
        "posix_acl_eopnotsupp",
        "posix_acl_eacces",
        "nfs4_acl_eacces",
    ],
)
def test_screenshot_fails_closed_when_xattr_inspection_fails(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, failure_mode: str
) -> None:
    """When ACL/xattr inspection fails or is unsupported, trust cannot be proved -> fail closed."""
    _forbid_subprocess(monkeypatch)
    work = tmp_path / "work"
    work.mkdir()
    work.chmod(0o700)
    work_key = (work.stat().st_dev, work.stat().st_ino)
    real_listxattr = os.listxattr
    real_getxattr = os.getxattr

    def is_work_fd(fd: int) -> bool:
        st = os.fstat(fd)
        return (st.st_dev, st.st_ino) == work_key

    def fake_listxattr(fd: int) -> list[str]:
        if isinstance(fd, int) and is_work_fd(fd):
            if failure_mode == "listxattr_eopnotsupp":
                raise OSError(errno.EOPNOTSUPP, "Operation not supported")
            if failure_mode == "listxattr_eacces":
                raise OSError(errno.EACCES, "Permission denied")
        return real_listxattr(fd)

    def fake_getxattr(fd: int, attr: str) -> bytes:
        if isinstance(fd, int) and is_work_fd(fd):
            if failure_mode == "posix_acl_eopnotsupp" and attr == "system.posix_acl_access":
                raise OSError(errno.EOPNOTSUPP, "Operation not supported")
            if failure_mode == "posix_acl_eacces" and attr == "system.posix_acl_access":
                raise OSError(errno.EACCES, "Permission denied")
            if failure_mode == "nfs4_acl_eacces" and attr == "system.nfs4_acl":
                raise OSError(errno.EACCES, "Permission denied")
        return real_getxattr(fd, attr)

    monkeypatch.setattr(driver.os, "listxattr", fake_listxattr)
    monkeypatch.setattr(driver.os, "getxattr", fake_getxattr)

    sess = driver.GameSession(workdir=work)
    with pytest.raises(PermissionError):
        sess.screenshot(work / "shot.png")


@pytest.mark.parametrize("missing_attr", ["O_NOFOLLOW", "listxattr"])
def test_screenshot_fails_closed_when_os_primitives_missing(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, missing_attr: str
) -> None:
    """Missing OS symlink/xattr primitives must fail closed rather than degrading silently."""
    _forbid_subprocess(monkeypatch)
    work = tmp_path / "work"
    work.mkdir()
    work.chmod(0o700)
    monkeypatch.delattr(driver.os, missing_attr, raising=False)

    sess = driver.GameSession(workdir=work)
    with pytest.raises(PermissionError):
        sess.screenshot(work / "shot.png")


def test_screenshot_rejects_existing_target_owned_by_other_uid(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Refuse to overwrite an existing regular file owned by another UID."""
    _forbid_subprocess(monkeypatch)
    work = tmp_path / "work"
    work.mkdir()
    work.chmod(0o700)
    target = work / "shot.png"
    target.write_bytes(b"other-user-file")
    real_lstat = os.lstat

    def fake_lstat(path, *, dir_fd=None):
        st = real_lstat(path, dir_fd=dir_fd)
        if os.fspath(path) == "shot.png":
            return _make_fake_stat(st, uid=99999)
        return st

    monkeypatch.setattr(driver.os, "lstat", fake_lstat)
    sess = driver.GameSession(workdir=work)
    with pytest.raises(PermissionError, match="owned"):
        sess.screenshot(target)
    assert target.read_bytes() == b"other-user-file"


def test_screenshot_handles_relative_symlink_ancestor_and_nested_subdirs(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Trusted relative symlink ancestors using '..' and multi-level trusted subdirs work."""
    monkeypatch.setattr(driver, "tool", lambda name: f"/fake/{name}")
    monkeypatch.setattr(
        driver.subprocess,
        "run",
        lambda cmd, **kw: subprocess.CompletedProcess(cmd, 0, stdout=FAKE_PNG, stderr=b""),
    )

    real_parent = tmp_path / "real_parent"
    work = real_parent / "work"
    nested = work / "a" / "b"
    driver.ensure_private_dir(nested)

    holder = tmp_path / "holder"
    driver.ensure_private_dir(holder)
    rel_alias = holder / "rel_alias"
    rel_alias.symlink_to("../real_parent")

    sess = driver.GameSession(workdir=rel_alias / "work")
    out = sess.screenshot(rel_alias / "work" / "a" / "b" / "shot.png")
    assert out == (nested / "shot.png").resolve()
    assert out.read_bytes() == FAKE_PNG


def test_screenshot_rejects_symlink_loop_and_non_dir_components(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Symlink loops in ancestor resolution and file-as-directory components fail closed."""
    _forbid_subprocess(monkeypatch)
    loop_a = tmp_path / "loop_a"
    loop_b = tmp_path / "loop_b"
    loop_a.symlink_to(loop_b)
    loop_b.symlink_to(loop_a)
    with pytest.raises(ValueError, match="symbolic links"):
        driver.GameSession._open_trusted_root(loop_a / "work", allow_symlinks=True)

    work = tmp_path / "work"
    driver.ensure_private_dir(work)
    not_a_dir = work / "file_not_dir"
    not_a_dir.write_bytes(b"hi")
    sess = driver.GameSession(workdir=work)
    with pytest.raises(ValueError, match="not a directory"):
        sess.screenshot(not_a_dir / "shot.png")


def test_screenshot_allows_well_formed_posix_acl_on_sticky_ancestor(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A sticky ancestor owned by euid/root with a valid POSIX ACL still blocks other-UID rename."""
    monkeypatch.setattr(driver, "tool", lambda name: f"/fake/{name}")
    monkeypatch.setattr(
        driver.subprocess,
        "run",
        lambda cmd, **kw: subprocess.CompletedProcess(cmd, 0, stdout=FAKE_PNG, stderr=b""),
    )

    parent = tmp_path / "sticky_acl_parent"
    work = parent / "work"
    work.mkdir(parents=True)
    parent.chmod(0o1777)
    work.chmod(0o700)

    parent_key = (parent.stat().st_dev, parent.stat().st_ino)
    real_getxattr = os.getxattr
    valid_acl = _build_posix_acl(
        [
            (0x01, 7, 0xFFFFFFFF),
            (0x02, 5, 65534),
            (0x04, 7, 0xFFFFFFFF),
            (0x10, 7, 0xFFFFFFFF),
            (0x20, 7, 0xFFFFFFFF),
        ]
    )

    def fake_getxattr(fd: int, attr: str) -> bytes:
        if isinstance(fd, int) and attr == "system.posix_acl_access":
            st = os.fstat(fd)
            if (st.st_dev, st.st_ino) == parent_key:
                return valid_acl
        return real_getxattr(fd, attr)

    monkeypatch.setattr(driver.os, "getxattr", fake_getxattr)
    try:
        sess = driver.GameSession(workdir=work)
        out = sess.screenshot(work / "shot.png")
        assert out.read_bytes() == FAKE_PNG
    finally:
        parent.chmod(0o700)


# -- umask 0002 & secure private run/session directory creation ----------------


@contextlib.contextmanager
def _with_umask(mask: int):
    prev = os.umask(mask)
    try:
        yield prev
    finally:
        os.umask(prev)


def _forbid_chmod(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(
        driver.os,
        "chmod",
        lambda *a, **kw: pytest.fail(f"os.chmod must not be called: {a!r} {kw!r}"),
    )
    if hasattr(driver.os, "fchmod"):
        monkeypatch.setattr(
            driver.os,
            "fchmod",
            lambda *a, **kw: pytest.fail(f"os.fchmod must not be called: {a!r} {kw!r}"),
        )


@pytest.mark.parametrize("mask", [0o002, 0o000, 0o022, 0o077])
def test_ensure_private_dir_creates_0700_chain_under_permissive_umask(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, mask: int
) -> None:
    """Every newly created intermediate and leaf directory is 0o700 regardless of umask."""
    _forbid_chmod(monkeypatch)
    target = tmp_path / "runs" / "run-2026" / "game"
    with _with_umask(mask):
        created = driver.ensure_private_dir(target)
        # Process umask itself must not be mutated.
        observed_mask = os.umask(mask)
        assert observed_mask == mask

    assert created == target.resolve()
    for d in (tmp_path / "runs", tmp_path / "runs" / "run-2026", target):
        assert d.is_dir()
        assert stat.S_IMODE(d.stat().st_mode) == 0o700


def test_session_start_and_screenshot_succeed_under_umask_0002(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Under umask 0002, GameSession.start creates private run/game/fb dirs and screenshots pass."""
    _forbid_chmod(monkeypatch)
    monkeypatch.setattr(driver, "tool", lambda name: f"/fake/{name}")
    monkeypatch.setattr(driver, "_x_listening", lambda _d: False)

    class _FakeProc:
        pid = 4321

        def poll(self):
            return None

    procs = [_FakeProc(), _FakeProc()]
    monkeypatch.setattr(driver.subprocess, "Popen", lambda cmd, **kw: procs.pop(0))

    def fake_run(cmd: list[str], **kw: object) -> subprocess.CompletedProcess[bytes]:
        if cmd[0] == "/fake/import":
            return subprocess.CompletedProcess(cmd, 0, stdout=FAKE_PNG, stderr=b"")
        return subprocess.CompletedProcess(cmd, 0, stdout=b"srgb(50,50,50)\n", stderr=b"")

    monkeypatch.setattr(driver.subprocess, "run", fake_run)

    run_dir = tmp_path / "cache" / "run-umask0002"
    sess = driver.GameSession(workdir=run_dir / "game", fbdir=run_dir / "fb", display=":196")
    monkeypatch.setattr(sess, "_x_ready", lambda: True)
    monkeypatch.setattr(sess, "_xdotool", lambda *a, **kw: "77777\n")

    with _with_umask(0o002):
        sess.start(timeout=5.0)
        final_png = sess.screenshot(run_dir / "final.png")
        probe_png = sess.screenshot(run_dir / "game" / ".probe.png")
        px = sess.pixels([(1, 1)])

    for d in (tmp_path / "cache", run_dir, run_dir / "game", run_dir / "fb"):
        assert stat.S_IMODE(d.stat().st_mode) == 0o700
    assert final_png.read_bytes() == FAKE_PNG
    assert probe_png.read_bytes() == FAKE_PNG
    assert px == [(50, 50, 50)]


def test_lab_create_save_and_speedrun_run_dirs_are_private_under_umask_0002(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """lab.create_save and speedrun run-dir setup create 0o700 dirs compatible with screenshots."""
    from live import lab, speedrun

    _forbid_chmod(monkeypatch)
    monkeypatch.setattr(driver, "tool", lambda name: f"/fake/{name}")

    def fake_run(cmd: list[str], **kw: object) -> subprocess.CompletedProcess:
        if cmd and cmd[0] == "/fake/import":
            return subprocess.CompletedProcess(cmd, 0, stdout=FAKE_PNG, stderr=b"")
        staged = Path(cmd[cmd.index("--create") + 1])
        staged.write_bytes(b"PK save")
        return subprocess.CompletedProcess(cmd, 0, "", "")

    monkeypatch.setattr(driver.subprocess, "run", fake_run)

    with _with_umask(0o002):
        lab_run = tmp_path / "lab-parent" / "lab-run"
        save = lab.create_save(lab_run)
        assert save.exists()
        assert stat.S_IMODE((tmp_path / "lab-parent").stat().st_mode) == 0o700
        assert stat.S_IMODE(lab_run.stat().st_mode) == 0o700
        assert stat.S_IMODE((lab_run / "saves").stat().st_mode) == 0o700

        # GameSession inside lab_run can write both game/.probe.png and lab_run/final.png.
        sess = driver.GameSession(workdir=lab_run / "game", fbdir=lab_run / "fb")
        sess.write_config()
        driver.ensure_private_dir(lab_run / "fb")
        assert sess.screenshot(lab_run / "final.png").read_bytes() == FAKE_PNG
        assert sess.screenshot(lab_run / "game" / ".probe.png").read_bytes() == FAKE_PNG

    # speedrun.cmd_live creates a private run dir under umask 0002 before GameSession.
    # Stub optional numpy-dependent live.fastinput so the test runs in minimal venvs.
    monkeypatch.setitem(sys.modules, "live.fastinput", SimpleNamespace(XInput=object))
    monkeypatch.setitem(sys.modules, "live.poselock", SimpleNamespace(find=lambda *a, **k: None))
    monkeypatch.setitem(sys.modules, "live.ticksensor", SimpleNamespace(TickSensor=object))
    sr_run = tmp_path / "sr-runs" / "run-live"
    monkeypatch.setattr(speedrun, "run_dir", lambda _w: sr_run)
    monkeypatch.setattr(speedrun, "save_file", lambda p: Path(p))
    fake_save = tmp_path / "seed.zip"
    fake_save.write_bytes(b"PK")

    class _StopAfterCreate(RuntimeError):
        pass

    monkeypatch.setattr(
        speedrun,
        "build_mission",
        lambda _args: (_ for _ in ()).throw(_StopAfterCreate("stop")),
    )
    args = SimpleNamespace(workdir=str(sr_run), fresh=False, save=str(fake_save), display=":195")
    with _with_umask(0o002), pytest.raises(_StopAfterCreate):
        speedrun.cmd_live(args)
    assert stat.S_IMODE((tmp_path / "sr-runs").stat().st_mode) == 0o700
    assert stat.S_IMODE(sr_run.stat().st_mode) == 0o700

    # speedrun.cmd_run also creates a private run dir under umask 0002.
    sr_cmd_run = tmp_path / "sr-cmd-runs" / "run-supervised"
    monkeypatch.setattr(speedrun, "run_dir", lambda _w: sr_cmd_run)
    monkeypatch.setattr(
        speedrun,
        "Tee",
        lambda _p: (_ for _ in ()).throw(_StopAfterCreate("stop-run")),
    )
    with _with_umask(0o002), pytest.raises(_StopAfterCreate):
        speedrun.cmd_run(SimpleNamespace(workdir=str(sr_cmd_run), fresh=False))
    assert stat.S_IMODE((tmp_path / "sr-cmd-runs").stat().st_mode) == 0o700
    assert stat.S_IMODE(sr_cmd_run.stat().st_mode) == 0o700

    # Preexisting unsafe run dir must fail closed in speedrun.cmd_live & cmd_run without chmod.
    bad_sr_run = tmp_path / "bad-sr-run"
    driver.ensure_private_dir(bad_sr_run)
    monkeypatch.undo()
    real_chmod = os.chmod
    real_chmod(bad_sr_run, 0o775)
    monkeypatch.setitem(sys.modules, "live.fastinput", SimpleNamespace(XInput=object))
    monkeypatch.setitem(sys.modules, "live.poselock", SimpleNamespace(find=lambda *a, **k: None))
    monkeypatch.setitem(sys.modules, "live.ticksensor", SimpleNamespace(TickSensor=object))
    monkeypatch.setattr(speedrun, "run_dir", lambda _w: bad_sr_run)
    _forbid_chmod(monkeypatch)
    try:
        with pytest.raises(PermissionError):
            speedrun.cmd_live(
                SimpleNamespace(
                    workdir=str(bad_sr_run), fresh=False, save=str(fake_save), display=":195"
                )
            )
        with pytest.raises(PermissionError):
            speedrun.cmd_run(SimpleNamespace(workdir=str(bad_sr_run), fresh=False))
        assert stat.S_IMODE(bad_sr_run.stat().st_mode) == 0o775
    finally:
        real_chmod(bad_sr_run, 0o700)


def test_scale_ramp_x11_dirs_are_private_under_umask_0002(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """X11 scale ramp creates private out/games dirs under umask 0002; unsafe dirs fail closed."""
    import live.netserver as netserver
    from live.scale import ramp

    monkeypatch.setattr(ramp, "SCRATCH_ROOT", tmp_path)

    class _StopAfterPrepare(RuntimeError):
        pass

    def fake_ensure_template(root: Path) -> Path:
        base = root / "base"
        base.mkdir(parents=True, exist_ok=True)
        save = base / "proto.zip"
        save.write_bytes(b"PK")
        return save

    monkeypatch.setattr(netserver, "ensure_template", fake_ensure_template)
    monkeypatch.setattr(
        ramp,
        "SubprocessLauncher",
        lambda *a, **k: (_ for _ in ()).throw(_StopAfterPrepare("stop")),
    )
    monkeypatch.setattr(driver, "tool", lambda name: f"/fake/bin/{name}")
    capture_calls = []

    def fake_capture(cmd, **kwargs):
        capture_calls.append(cmd)
        return subprocess.CompletedProcess(cmd, 0, stdout=FAKE_PNG, stderr=b"")

    monkeypatch.setattr(driver.subprocess, "run", fake_capture)

    out = tmp_path / "scale-parent" / "x11-run"
    with _with_umask(0o002), pytest.raises(_StopAfterPrepare):
        ramp.main(
            [
                "--mode",
                "x11",
                "--out",
                str(out),
                "--steps",
                "1",
                "--allow-unlimited-cgroup",
            ]
        )
    assert stat.S_IMODE((tmp_path / "scale-parent").stat().st_mode) == 0o700
    assert stat.S_IMODE(out.stat().st_mode) == 0o700
    assert stat.S_IMODE((out / "games").stat().st_mode) == 0o700

    with _with_umask(0o002):
        sess = driver.GameSession(workdir=out / "games" / "x001")
        sess.write_config()
        assert sess.screenshot(out / "games" / "x001" / ".probe.png").read_bytes() == FAKE_PNG
    assert capture_calls == [["/fake/bin/import", "-window", "root", "png:-"]]

    bad_out = tmp_path / "bad-x11-run"
    driver.ensure_private_dir(bad_out)
    real_chmod = os.chmod
    real_chmod(bad_out, 0o775)
    _forbid_chmod(monkeypatch)
    try:
        with pytest.raises(PermissionError):
            ramp.main(
                [
                    "--mode",
                    "x11",
                    "--out",
                    str(bad_out),
                    "--steps",
                    "1",
                    "--allow-unlimited-cgroup",
                ]
            )
        assert stat.S_IMODE(bad_out.stat().st_mode) == 0o775
    finally:
        real_chmod(bad_out, 0o700)


@pytest.mark.parametrize("safe_mode", [0o700, 0o750, 0o755])
def test_ensure_private_dir_preserves_preexisting_safe_dir_without_chmod(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, safe_mode: int
) -> None:
    """Preexisting safe directories are accepted as-is and never chmodded."""
    existing = tmp_path / "existing"
    existing.mkdir()
    existing.chmod(safe_mode)
    _forbid_chmod(monkeypatch)

    out = driver.ensure_private_dir(existing)
    assert out == existing.resolve()
    assert stat.S_IMODE(existing.stat().st_mode) == safe_mode


@pytest.mark.parametrize("unsafe_mode", [0o775, 0o777, 0o770, 0o702, 0o1777, 0o1775])
def test_ensure_private_dir_fails_closed_on_unsafe_existing_dir_without_chmod(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, unsafe_mode: int
) -> None:
    """Preexisting group/other-writable dirs fail closed and are never chmodded."""
    real_chmod = os.chmod
    bad = tmp_path / "bad_dir"
    bad.mkdir()
    real_chmod(bad, unsafe_mode)
    _forbid_chmod(monkeypatch)
    try:
        with pytest.raises(PermissionError):
            driver.ensure_private_dir(bad)
        assert stat.S_IMODE(bad.stat().st_mode) == unsafe_mode

        # GameSession.write_config / start must fail closed before writing config or starting Xvfb.
        monkeypatch.setattr(
            driver.subprocess,
            "Popen",
            lambda *a, **kw: pytest.fail("Popen must not run on unsafe dir"),
        )
        sess = driver.GameSession(workdir=bad)
        with pytest.raises(PermissionError):
            sess.start()
        assert stat.S_IMODE(bad.stat().st_mode) == unsafe_mode
        assert not (bad / "config.ini").exists()
    finally:
        real_chmod(bad, 0o700)


@pytest.mark.parametrize("bad_ancestor_mode", [0o775, 0o777, 0o770, 0o702])
def test_ensure_private_dir_fails_closed_on_unsafe_existing_ancestor_without_chmod(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, bad_ancestor_mode: int
) -> None:
    """Preexisting non-sticky group/other-writable ancestor fails closed without chmod or mkdir."""
    real_chmod = os.chmod
    parent = tmp_path / "unsafe_parent"
    parent.mkdir()
    real_chmod(parent, bad_ancestor_mode)
    child = parent / "work"
    _forbid_chmod(monkeypatch)
    try:
        with pytest.raises(PermissionError):
            driver.ensure_private_dir(child)
        assert stat.S_IMODE(parent.stat().st_mode) == bad_ancestor_mode
        assert not child.exists()
    finally:
        real_chmod(parent, 0o700)


def test_ensure_private_dir_allows_sticky_ancestor_but_rejects_sticky_target(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Sticky root/euid ancestor (e.g. /tmp) may hold a new 0o700 child, but not be the target."""
    real_chmod = os.chmod
    sticky = tmp_path / "sticky"
    sticky.mkdir()
    real_chmod(sticky, 0o1777)
    _forbid_chmod(monkeypatch)
    try:
        with pytest.raises(PermissionError):
            driver.ensure_private_dir(sticky)
        assert stat.S_IMODE(sticky.stat().st_mode) == 0o1777

        with _with_umask(0o002):
            child = driver.ensure_private_dir(sticky / "run" / "game")
        assert child == (sticky / "run" / "game").resolve()
        assert stat.S_IMODE(sticky.stat().st_mode) == 0o1777
        assert stat.S_IMODE((sticky / "run").stat().st_mode) == 0o700
        assert stat.S_IMODE((sticky / "run" / "game").stat().st_mode) == 0o700
    finally:
        real_chmod(sticky, 0o700)


def test_ensure_private_dir_rejects_symlinks_non_dirs_invalid_paths_and_foreign_owners(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Security boundary: target symlinks, bad ancestor symlinks, files, bad paths, foreign UIDs."""
    _forbid_chmod(monkeypatch)

    for bad_path in ("", "   ", "bad\x00name", "/"):
        with pytest.raises(ValueError):
            driver.ensure_private_dir(bad_path)

    # Target directory itself is a symlink -> rejected even when pointing to a 0o700 dir.
    real_dir = driver.ensure_private_dir(tmp_path / "real_dir")
    sym_target = tmp_path / "sym_target"
    sym_target.symlink_to(real_dir)
    with pytest.raises(ValueError, match="symlink"):
        driver.ensure_private_dir(sym_target)

    # Trusted ancestor symlink -> allowed and creates canonical 0o700 child.
    alias = tmp_path / "alias"
    alias.symlink_to(real_dir)
    with _with_umask(0o002):
        created = driver.ensure_private_dir(alias / "sub")
    assert created == (real_dir / "sub").resolve()
    assert stat.S_IMODE((real_dir / "sub").stat().st_mode) == 0o700

    # Foreign-owned ancestor symlink -> rejected.
    real_lstat = os.lstat

    def fake_lstat(path, *, dir_fd=None):
        st = real_lstat(path, dir_fd=dir_fd)
        if os.fspath(path) == "alias" and stat.S_ISLNK(st.st_mode):
            return _make_fake_stat(st, uid=99999)
        return st

    monkeypatch.setattr(driver.os, "lstat", fake_lstat)
    with pytest.raises(PermissionError, match="symlink"):
        driver.ensure_private_dir(alias / "sub2")
    monkeypatch.undo()
    _forbid_chmod(monkeypatch)

    # Non-directory component (regular file at leaf or intermediate) -> rejected.
    reg = tmp_path / "regular"
    reg.write_bytes(b"data")
    with pytest.raises(ValueError, match="not a directory"):
        driver.ensure_private_dir(reg)
    with pytest.raises(ValueError, match="not a directory"):
        driver.ensure_private_dir(reg / "child")

    # Foreign-owned existing target directory -> rejected without chmod.
    foreign = driver.ensure_private_dir(tmp_path / "foreign")
    foreign_key = (foreign.stat().st_dev, foreign.stat().st_ino)
    real_fstat = os.fstat

    def fake_fstat(fd: int) -> os.stat_result:
        st = real_fstat(fd)
        if (st.st_dev, st.st_ino) == foreign_key:
            return _make_fake_stat(st, uid=99999)
        return st

    monkeypatch.setattr(driver.os, "fstat", fake_fstat)
    with pytest.raises(PermissionError, match="owner"):
        driver.ensure_private_dir(foreign)


def test_ensure_private_dir_rejects_inherited_default_write_acl(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Newly created dirs that inherit a write-granting POSIX default ACL must fail closed."""
    parent = driver.ensure_private_dir(tmp_path / "acl_parent")
    target = parent / "work"
    _forbid_chmod(monkeypatch)

    # Simulated default write ACL on the newly created directory fd.
    real_getxattr = os.getxattr
    parent_key = (parent.stat().st_dev, parent.stat().st_ino)
    bad_default_acl = _build_posix_acl(
        [
            (0x01, 7, 0xFFFFFFFF),
            (0x02, 7, 65534),
            (0x04, 0, 0xFFFFFFFF),
            (0x10, 0, 0xFFFFFFFF),
            (0x20, 0, 0xFFFFFFFF),
        ]
    )

    def fake_getxattr(fd: int, attr: str) -> bytes:
        if isinstance(fd, int) and attr == "system.posix_acl_default":
            st = os.fstat(fd)
            if target.exists() and (st.st_dev, st.st_ino) == (
                target.stat().st_dev,
                target.stat().st_ino,
            ):
                assert (st.st_dev, st.st_ino) != parent_key
                return bad_default_acl
        return real_getxattr(fd, attr)

    monkeypatch.setattr(driver.os, "getxattr", fake_getxattr)
    with pytest.raises(PermissionError, match="ACL"):
        driver.ensure_private_dir(target)


def test_ensure_private_dir_handles_benign_eexist_race_without_chmod(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Concurrent peer creating the dir as 0o700 between open(ENOENT) and mkdir(EEXIST) succeeds."""
    _forbid_chmod(monkeypatch)
    target = tmp_path / "raced_run" / "game"
    real_mkdir = os.mkdir
    triggered = []

    def racing_mkdir(path, mode=0o777, *, dir_fd=None):
        if os.fspath(path) == "raced_run" and not triggered:
            triggered.append(True)
            real_mkdir(path, 0o700, dir_fd=dir_fd)
        return real_mkdir(path, mode, dir_fd=dir_fd)

    monkeypatch.setattr(driver.os, "mkdir", racing_mkdir)
    with _with_umask(0o002):
        out = driver.ensure_private_dir(target)
    assert triggered == [True]
    assert out == target.resolve()
    assert stat.S_IMODE((tmp_path / "raced_run").stat().st_mode) == 0o700
    assert stat.S_IMODE(target.stat().st_mode) == 0o700


@pytest.mark.parametrize(
    ("race_kind", "exc_type"),
    [
        ("symlink", ValueError),
        ("file", ValueError),
        ("mode_775", PermissionError),
        ("mode_777", PermissionError),
        ("mode_1777", PermissionError),
        ("foreign_uid", PermissionError),
    ],
)
@pytest.mark.parametrize("level", ["intermediate", "leaf"])
def test_ensure_private_dir_fails_closed_on_adversarial_eexist_race(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    race_kind: str,
    exc_type: type[Exception],
    level: str,
) -> None:
    """Adversarial EEXIST races (symlink, file, unsafe mode, foreign owner) must fail closed."""
    outside = driver.ensure_private_dir(tmp_path / "outside")
    base = driver.ensure_private_dir(tmp_path / "base")
    target = base / "mid" / "leaf"
    raced_name = "mid" if level == "intermediate" else "leaf"
    raced_path = (base / "mid") if level == "intermediate" else target

    real_mkdir = os.mkdir
    real_chmod = os.chmod
    real_fstat = os.fstat
    raced_key: list[tuple[int, int]] = []

    def adversarial_mkdir(path, mode=0o777, *, dir_fd=None):
        if os.fspath(path) == raced_name and not raced_key:
            if race_kind == "symlink":
                os.symlink(str(outside), path, dir_fd=dir_fd)
            elif race_kind == "file":
                fd = os.open(
                    path,
                    os.O_WRONLY | os.O_CREAT | os.O_EXCL | os.O_CLOEXEC,
                    0o600,
                    dir_fd=dir_fd,
                )
                os.close(fd)
            else:
                real_mkdir(path, 0o700, dir_fd=dir_fd)
                if race_kind == "mode_775":
                    real_chmod(raced_path, 0o775)
                elif race_kind == "mode_777":
                    real_chmod(raced_path, 0o777)
                elif race_kind == "mode_1777":
                    real_chmod(raced_path, 0o1777)
                st = raced_path.stat()
                raced_key.append((st.st_dev, st.st_ino))
        return real_mkdir(path, mode, dir_fd=dir_fd)

    def fake_fstat(fd: int) -> os.stat_result:
        st = real_fstat(fd)
        if race_kind == "foreign_uid" and raced_key and (st.st_dev, st.st_ino) == raced_key[0]:
            return _make_fake_stat(st, uid=99999)
        return st

    _forbid_chmod(monkeypatch)
    monkeypatch.setattr(driver.os, "mkdir", adversarial_mkdir)
    monkeypatch.setattr(driver.os, "fstat", fake_fstat)
    try:
        with pytest.raises(exc_type):
            driver.ensure_private_dir(target)
        assert list(outside.iterdir()) == []
        if race_kind == "mode_775":
            assert stat.S_IMODE(raced_path.stat().st_mode) == 0o775
        elif race_kind == "mode_777":
            assert stat.S_IMODE(raced_path.stat().st_mode) == 0o777
        elif race_kind == "mode_1777":
            assert stat.S_IMODE(raced_path.stat().st_mode) == 0o1777
    finally:
        if raced_path.exists() and not raced_path.is_symlink() and raced_path.is_dir():
            real_chmod(raced_path, 0o700)


@pytest.mark.parametrize(
    ("swap_kind", "exc_type"),
    [
        ("symlink", ValueError),
        ("chmod_777", PermissionError),
        ("unlink", FileNotFoundError),
    ],
)
def test_ensure_private_dir_fails_closed_on_post_mkdir_replacement_race(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    swap_kind: str,
    exc_type: type[Exception],
) -> None:
    """If an attacker swaps or weakens the dir between mkdir() and open(), fail closed."""
    outside = driver.ensure_private_dir(tmp_path / "outside")
    base = driver.ensure_private_dir(tmp_path / "base")
    target = base / "work"
    real_mkdir = os.mkdir
    real_chmod = os.chmod

    def racing_mkdir(path, mode=0o777, *, dir_fd=None):
        real_mkdir(path, mode, dir_fd=dir_fd)
        if os.fspath(path) == "work":
            if swap_kind == "symlink":
                os.rmdir(path, dir_fd=dir_fd)
                os.symlink(str(outside), path, dir_fd=dir_fd)
            elif swap_kind == "chmod_777":
                real_chmod(target, 0o777)
            elif swap_kind == "unlink":
                os.rmdir(path, dir_fd=dir_fd)

    _forbid_chmod(monkeypatch)
    monkeypatch.setattr(driver.os, "mkdir", racing_mkdir)
    try:
        with pytest.raises(exc_type):
            driver.ensure_private_dir(target)
        assert list(outside.iterdir()) == []
    finally:
        if target.exists() and not target.is_symlink() and target.is_dir():
            real_chmod(target, 0o700)


def test_ensure_private_dir_multithreaded_concurrent_creation_under_umask_0002(
    tmp_path: Path,
) -> None:
    """Many threads racing to create the same nested run/session path under umask 0002 succeed."""
    target = tmp_path / "mt" / "run-1" / "game"
    barrier = threading.Barrier(8)
    results: list[Path] = []
    errors: list[BaseException] = []

    def worker() -> None:
        try:
            barrier.wait()
            results.append(driver.ensure_private_dir(target))
        except BaseException as exc:
            errors.append(exc)

    with _with_umask(0o002):
        threads = [threading.Thread(target=worker) for _ in range(8)]
        for t in threads:
            t.start()
        for t in threads:
            t.join()

    assert errors == []
    assert len(results) == 8
    assert all(p == target.resolve() for p in results)
    for d in (tmp_path / "mt", tmp_path / "mt" / "run-1", target):
        assert stat.S_IMODE(d.stat().st_mode) == 0o700
