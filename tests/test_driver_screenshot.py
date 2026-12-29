"""Tests for GameSession.screenshot and GameSession.pixels hardening (live/driver.py).

These tests simulate ImageMagick (`import` / `magick`) via monkeypatched subprocess.run
to verify option-injection defenses, path resolution, and session directory boundaries
without launching a live game or production server.
"""

from __future__ import annotations

import subprocess
from pathlib import Path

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
    sub.mkdir()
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
    (run_dir / "game").mkdir(parents=True)
    (run_dir / "fb").mkdir(parents=True)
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
    work.mkdir()
    dir_png = work / "dir.png"
    dir_png.mkdir()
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
    (run_dir / "game").mkdir(parents=True)
    (run_dir / "fb").mkdir(parents=True)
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
    work.mkdir()
    outside.mkdir()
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
    sub.mkdir(parents=True)
    outside.mkdir()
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
    real_dir.mkdir(parents=True)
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
    work.mkdir()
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
    work.mkdir()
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
    work.mkdir(parents=True)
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
