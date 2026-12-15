"""Confine file paths that come from a command line to directories we own.

Every CLI in this repo (the planner TUI, the live/ harnesses, tools/, verify/)
takes file and directory paths as arguments, and many of them are run by an
agent rather than typed by a person. A path argument is resolved here, with
every symlink followed, and accepted only when it lands strictly inside an
allowed root: the repository checkout, the caller's working directory, or a
root the CLI names for its own data (the video directory, the Nix store a game
binary lives in, ...). Anything else - ``../`` escapes, absolute paths
elsewhere, a symlink that points out of a root - raises `UnsafePathError`.

The resolved path is what callers must use from then on, never the raw
argument: a later symlink swap of an intermediate component then cannot move
the target out from under the check.
"""

from __future__ import annotations

import os
import re
from pathlib import Path

#: The checkout this package was loaded from (factorio_bot/..).
REPO_ROOT = os.path.realpath(os.path.join(os.path.dirname(os.path.abspath(__file__)), os.pardir))

#: Read-only, content-addressed: where the game binary and its data live.
NIX_STORE = "/nix/store"

#: The per-user scratch tree live runs and protocol captures are recorded under.
SCRATCH_ROOT = os.path.join(os.path.expanduser("~"), ".hermes", "cache", "scratch")


class UnsafePathError(ValueError):
    """A path argument resolved to somewhere outside every allowed root."""


def allowed_roots(*extra: str | os.PathLike[str]) -> list[str]:
    """The resolved roots a path may live in: the repo, the cwd, then `extra`."""
    roots = [REPO_ROOT, os.path.realpath(os.getcwd())]
    roots += [os.path.realpath(os.fspath(r)) for r in extra]
    return roots


def confine(user_path: str | os.PathLike[str], *extra_roots: str | os.PathLike[str]) -> str:
    """`user_path` resolved, if it lies strictly inside an allowed root.

    Relative paths resolve against the working directory. A root itself is
    not accepted (a run directory equal to the checkout or the cwd would let
    a later ``rmtree`` of it wipe the root).
    """
    full = os.path.realpath(os.fspath(user_path))
    roots = allowed_roots(*extra_roots)
    for root in roots:
        if full.startswith(root + os.sep):
            return full
    raise UnsafePathError(
        f"{os.fspath(user_path)!r} resolves to {full}, which is outside " + ", ".join(roots)
    )


def confined(user_path: str | os.PathLike[str], *extra_roots: str | os.PathLike[str]) -> Path:
    """`confine` as a Path."""
    return Path(confine(user_path, *extra_roots))


_DISPLAY_RE = re.compile(r":?(\d{1,4})(?:\.(\d{1,2}))?")


def x_display(spec: str) -> str:
    """A local X display spec (``:95``, ``95``, ``:95.0``) in canonical form.

    Rebuilt from its numbers, so whatever reaches an X tool's argv is ``:N``
    or ``:N.S`` and nothing else (no host part, no option-like text).
    """
    m = _DISPLAY_RE.fullmatch(spec.strip())
    if m is None:
        raise ValueError(f"not a local X display: {spec!r} (expected e.g. ':95')")
    display = f":{int(m.group(1))}"
    if m.group(2) is not None:
        display += f".{int(m.group(2))}"
    return display
