"""factorio_bot.safepath: CLI path arguments stay inside the roots we own."""

from __future__ import annotations

import os
from pathlib import Path

import pytest

from factorio_bot import safepath
from factorio_bot.safepath import UnsafePathError, confine, confined, x_display


@pytest.fixture
def area(tmp_path, monkeypatch):
    """A working directory with a file and a subdirectory, and a sibling outside it."""
    cwd = tmp_path / "work"
    (cwd / "runs").mkdir(parents=True)
    (cwd / "plan.json").write_text("{}")
    outside = tmp_path / "elsewhere"
    outside.mkdir()
    (outside / "secret.txt").write_text("x")
    monkeypatch.chdir(cwd)
    return cwd.resolve(), outside.resolve()


def test_relative_and_absolute_paths_inside_the_cwd_are_resolved(area):
    cwd, _ = area
    assert confine("plan.json") == str(cwd / "plan.json")
    assert confine(cwd / "runs" / "new-dir") == str(cwd / "runs" / "new-dir")  # need not exist
    assert confined("runs/./a/../b") == cwd / "runs" / "b"


def test_paths_inside_the_checkout_are_accepted_from_anywhere(area):
    inside = Path(safepath.REPO_ROOT) / "live" / "runs" / "x"
    assert confine(inside) == str(inside)


@pytest.mark.parametrize(
    "bad",
    [
        "../elsewhere/secret.txt",  # traversal out of the cwd
        "runs/../../elsewhere",
        "/etc/passwd",  # absolute, outside every root
        ".",  # a root itself is not a place to write into
    ],
)
def test_escapes_are_refused(area, bad):
    with pytest.raises(UnsafePathError, match="outside"):
        confine(bad)


def test_a_symlink_pointing_out_of_the_cwd_is_refused(area):
    cwd, outside = area
    (cwd / "link").symlink_to(outside)
    with pytest.raises(UnsafePathError):
        confine("link/secret.txt")
    (cwd / "inner").symlink_to(cwd / "runs")  # a symlink that stays inside is fine
    assert confine("inner/x") == str(cwd / "runs" / "x")


def test_a_prefix_lookalike_root_is_not_inside(area, tmp_path):
    cwd, _ = area
    twin = tmp_path / (cwd.name + "-evil")  # /…/work-evil starts with "/…/work"
    twin.mkdir()
    with pytest.raises(UnsafePathError):
        confine(twin / "f")


def test_extra_roots_widen_the_allowed_set(area):
    _, outside = area
    assert confine(outside / "secret.txt", outside) == str(outside / "secret.txt")
    assert confined(outside / "d", os.fspath(outside)) == outside / "d"
    with pytest.raises(UnsafePathError):
        confine(outside.parent / "other", outside)


def test_allowed_roots_lists_repo_cwd_and_extras(area):
    cwd, outside = area
    assert safepath.allowed_roots(outside) == [safepath.REPO_ROOT, str(cwd), str(outside)]


@pytest.mark.parametrize(
    ("spec", "want"),
    [(":95", ":95"), ("95", ":95"), (":0099", ":99"), (":99.0", ":99.0"), (" :7 ", ":7")],
)
def test_x_display_canonical_form(spec, want):
    assert x_display(spec) == want


@pytest.mark.parametrize(
    "bad", ["", ":", "host:0", ":95; rm -rf /", "-display", ":95.0.1", ":abc", ":12345"]
)
def test_x_display_refuses_anything_else(bad):
    with pytest.raises(ValueError, match="not a local X display"):
        x_display(bad)


@pytest.mark.parametrize(
    "ok",
    [
        "127.0.0.1",
        "127.0.0.9",
        "10.0.0.1",
        "10.255.255.254",
        "172.16.0.1",
        "172.31.255.254",
        "192.168.0.1",
        "192.168.1.50",
    ],
)
def test_local_bind_address_accepts_loopback_and_rfc1918(ok):
    assert safepath.local_bind_address(ok) == ok


@pytest.mark.parametrize(
    "bad",
    [
        "",
        "   ",
        "0.0.0.0",
        "8.8.8.8",
        "172.15.0.1",
        "172.32.0.1",
        "100.64.0.1",
        "169.254.169.254",
        "192.0.2.1",
        "203.0.113.77",
        "224.0.0.1",
        "255.255.255.255",
        "0127.0.0.1",
        "999.0.0.1",
        "::1",
        "localhost",
        "example.com",
        "127.0.0.1:8097",
        "http://127.0.0.1",
        " 127.0.0.1 ",
        "-b",
        "127.0.0.1; id",
    ],
)
def test_local_bind_address_rejects_unsafe_or_malformed(bad):
    with pytest.raises(ValueError):
        safepath.local_bind_address(bad)
