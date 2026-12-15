"""Exec a command with Kernel Samepage Merging switched on for the whole process tree.

``prctl(PR_SET_MEMORY_MERGE, 1)`` (Linux 6.4+) marks the calling process's memory
as mergeable by ksmd; the setting survives fork and exec, so the wrapped game is
covered. The wrapper keeps its pid across the exec: whoever started it still has
the child pid it knows (and, for the bot, is still the parent that may read
``/proc/<pid>/mem``).

    python -m live.scale.ksmwrap [--require] -- cmd args...

One JSON line on stderr reports the outcome: ``{"ksm_prctl": "ok"}`` or
``{"ksm_prctl": "errno 22: Invalid argument"}``. A refusal (kernel < 6.4) is not
fatal unless ``--require`` is given.
"""

from __future__ import annotations

import argparse
import ctypes
import errno
import json
import os
import sys
from collections.abc import Callable
from pathlib import Path

PR_SET_MEMORY_MERGE = 67

#: exit status when --require is given and the prctl was refused
EXIT_REFUSED = 3
#: exit status when the command cannot be executed
EXIT_NO_COMMAND = 127


def real_prctl(option: int, arg2: int, arg3: int, arg4: int, arg5: int) -> int:
    """libc ``prctl``; returns the result and leaves errno in ``ctypes.get_errno()``."""
    libc = ctypes.CDLL(None, use_errno=True)
    return int(libc.prctl(option, arg2, arg3, arg4, arg5))


def enable_merge(prctl: Callable[..., int] = real_prctl) -> str:
    """Turn memory merging on for this process; ``"ok"`` or ``"errno N: text"``."""
    ctypes.set_errno(0)
    if prctl(PR_SET_MEMORY_MERGE, 1, 0, 0, 0) == 0:
        return "ok"
    err = ctypes.get_errno() or errno.EINVAL
    return f"errno {err}: {os.strerror(err)}"


def ksm_prefix() -> list[str]:
    """Words that put this wrapper in front of a command (for ``launcher_prefix``).

    The script path, not ``-m``, so it works from any working directory; ``-I``
    keeps the current directory and the environment's PYTHON* out of the import path."""
    return [sys.executable, "-I", str(Path(__file__).resolve()), "--"]


def parse_args(argv: list[str]) -> argparse.Namespace:
    ap = argparse.ArgumentParser(
        prog="ksmwrap", description="Enable PR_SET_MEMORY_MERGE, then exec a command."
    )
    ap.add_argument("--require", action="store_true", help="fail if the prctl is refused")
    ap.add_argument("cmd", nargs=argparse.REMAINDER, help="-- command and its arguments")
    args = ap.parse_args(argv)
    if args.cmd and args.cmd[0] == "--":
        args.cmd = args.cmd[1:]
    if not args.cmd:
        ap.error("no command given (usage: ksmwrap [--require] -- cmd args...)")
    return args


def main(
    argv: list[str] | None = None,
    prctl: Callable[..., int] = real_prctl,
    execvp: Callable[[str, list[str]], None] = os.execvp,
    err=sys.stderr,
) -> int:
    args = parse_args(sys.argv[1:] if argv is None else argv)
    outcome = enable_merge(prctl)
    print(json.dumps({"ksm_prctl": outcome}), file=err, flush=True)
    if outcome != "ok" and args.require:
        return EXIT_REFUSED
    try:
        execvp(args.cmd[0], args.cmd)
    except OSError as e:
        print(json.dumps({"ksm_exec": f"{args.cmd[0]}: {e.strerror}"}), file=err, flush=True)
        return EXIT_NO_COMMAND
    return 0  # only reached when a fake execvp returns


if __name__ == "__main__":
    raise SystemExit(main())
