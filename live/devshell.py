"""The live bot's external tools come from this repo's flake (`botTools`).

Run under `nix develop` or a `nix run .#<app>` wrapper and every tool is
already on PATH: `tool` just finds it there. Run from a plain shell (e.g. the
documented `nix-shell -p python3...` command, which provides only python),
and a tool missing from PATH is looked up in the dev shell's environment
instead: `nix develop <repo> --command env` once per process (~3 s), then
reused. There is no second tool list here and no /nix/store path: the flake
and its lock decide which build of each tool is used.

Factorio itself is not provided by the flake (unfree; the memory offsets are
tied to one exact build), so its path stays pinned in driver.py.
"""

from __future__ import annotations

import functools
import os
import shutil
import subprocess
from pathlib import Path

REPO = Path(__file__).resolve().parent.parent
# the environment variables of the dev shell this module reads
WANTED = ("PATH", "FBOT_FONT")


@functools.cache
def devshell_env(repo: Path = REPO) -> dict[str, str]:
    """PATH and FBOT_FONT as the repo's `nix develop` shell sets them."""
    nix = shutil.which("nix")
    if nix is None:
        raise RuntimeError("nix is not installed")
    if not (repo / "flake.nix").exists():
        raise RuntimeError(f"no flake.nix in {repo}")
    proc = subprocess.run(
        [nix, "develop", str(repo), "--command", "env", "-0"],
        capture_output=True,
        text=True,
        timeout=1800,
    )
    if proc.returncode != 0:
        why = proc.stderr.strip().splitlines()[-1:] or ["no output"]
        raise RuntimeError(f"`nix develop {repo}` failed: {why[0]}")
    env = dict(v.split("=", 1) for v in proc.stdout.split("\0") if "=" in v)
    return {k: env[k] for k in WANTED if k in env}


def tool(name: str) -> str:
    """The `name` executable: from PATH, else from the repo's dev shell."""
    found = shutil.which(name)
    if found:
        return found
    hint = f"{name} is not on PATH: run under `nix develop` (or `nix run .#<app>`)"
    try:
        path = devshell_env().get("PATH", "")
    except RuntimeError as e:
        raise RuntimeError(f"{hint}; looking in the dev shell failed: {e}") from None
    found = shutil.which(name, path=path)
    if not found:
        raise RuntimeError(f"{hint}; the dev shell has no {name} either (flake.nix botTools)")
    return found


def find_tool(name: str) -> str | None:
    """`tool`, or None where there is no such tool (a host without nix, CI)."""
    try:
        return tool(name)
    except RuntimeError:
        return None


def font() -> str | None:
    """The overlay font: $FBOT_FONT (set by the dev shell and the wrappers), else
    the dev shell's, else None (the video then goes without the burned-in text)."""
    if os.environ.get("FBOT_FONT"):
        return os.environ["FBOT_FONT"]
    try:
        return devshell_env().get("FBOT_FONT") or None
    except RuntimeError:
        return None
