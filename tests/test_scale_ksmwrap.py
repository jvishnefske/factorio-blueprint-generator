"""live/scale/ksmwrap.py: argument handling, the injectable prctl, and the real thing."""

from __future__ import annotations

import ctypes
import io
import json
import subprocess
import sys
from pathlib import Path

import pytest

from live.scale import ksmwrap

REPO = Path(__file__).resolve().parent.parent


def fake_prctl(result: int, errno_value: int = 0):
    calls: list[tuple] = []

    def prctl(*args):
        calls.append(args)
        ctypes.set_errno(errno_value)
        return result

    prctl.calls = calls  # type: ignore[attr-defined]
    return prctl


def test_enable_merge_ok_passes_the_kernel_constants():
    prctl = fake_prctl(0)
    assert ksmwrap.enable_merge(prctl) == "ok"
    assert prctl.calls == [(67, 1, 0, 0, 0)]  # PR_SET_MEMORY_MERGE, enable


def test_enable_merge_reports_errno():
    assert ksmwrap.enable_merge(fake_prctl(-1, 22)) == "errno 22: Invalid argument"


def test_enable_merge_without_errno_reports_einval():
    assert ksmwrap.enable_merge(fake_prctl(-1, 0)).startswith("errno 22")


def test_real_prctl_returns_the_libc_result():
    # an option no kernel knows: -1/EINVAL, and nothing about this process changes
    assert ksmwrap.real_prctl(0x7FFFFFF0, 0, 0, 0, 0) == -1
    assert ctypes.get_errno() == 22


def test_parse_args_with_and_without_the_separator():
    a = ksmwrap.parse_args(["--require", "--", "echo", "hi"])
    assert a.require
    assert a.cmd == ["echo", "hi"]
    b = ksmwrap.parse_args(["echo", "hi"])
    assert not b.require
    assert b.cmd == ["echo", "hi"]


def test_parse_args_needs_a_command():
    with pytest.raises(SystemExit):
        ksmwrap.parse_args(["--require", "--"])


def run_main(argv, prctl, execvp=None):
    execs: list[tuple] = []

    def default_exec(file, args):
        execs.append((file, args))

    err = io.StringIO()
    rc = ksmwrap.main(argv, prctl=prctl, execvp=execvp or default_exec, err=err)
    return rc, execs, err.getvalue()


def test_main_execs_after_a_good_prctl():
    rc, execs, err = run_main(["--", "sh", "-c", "true"], fake_prctl(0))
    assert rc == 0
    assert execs == [("sh", ["sh", "-c", "true"])]
    assert json.loads(err) == {"ksm_prctl": "ok"}


def test_main_continues_when_the_prctl_is_refused():
    rc, execs, err = run_main(["--", "true"], fake_prctl(-1, 22))
    assert rc == 0
    assert execs == [("true", ["true"])]
    assert json.loads(err)["ksm_prctl"] == "errno 22: Invalid argument"


def test_main_require_stops_when_refused():
    rc, execs, err = run_main(["--require", "--", "true"], fake_prctl(-1, 22))
    assert rc == ksmwrap.EXIT_REFUSED
    assert execs == []
    assert "errno 22" in err


def test_main_require_runs_when_ok():
    rc, execs, _ = run_main(["--require", "--", "true"], fake_prctl(0))
    assert rc == 0
    assert execs == [("true", ["true"])]


def test_main_reports_a_missing_command():
    def no_such(file, args):
        raise FileNotFoundError(2, "No such file or directory")

    rc, _, err = run_main(["--", "nope"], fake_prctl(0), execvp=no_such)
    assert rc == ksmwrap.EXIT_NO_COMMAND
    assert json.loads(err.splitlines()[1])["ksm_exec"].startswith("nope:")


def test_main_reads_sys_argv_by_default(monkeypatch):
    monkeypatch.setattr(sys, "argv", ["ksmwrap", "--", "true"])
    execs = []
    rc = ksmwrap.main(
        prctl=fake_prctl(0), execvp=lambda f, a: execs.append((f, a)), err=io.StringIO()
    )
    assert rc == 0
    assert execs == [("true", ["true"])]


def test_ksm_prefix_names_this_script_and_the_interpreter():
    prefix = ksmwrap.ksm_prefix()
    assert prefix[0] == sys.executable
    assert prefix[-1] == "--"
    assert Path(prefix[-2]).name == "ksmwrap.py"
    assert Path(prefix[-2]).exists()


def test_real_execvp_runs_the_command_and_reports_the_prctl():
    """A real process: the command runs with our pid, the outcome is one JSON line.

    Whether the kernel accepts PR_SET_MEMORY_MERGE depends on the host (6.4+), so the
    outcome is recorded, not asserted."""
    res = subprocess.run(
        [sys.executable, "-m", "live.scale.ksmwrap", "--", "sh", "-c", "echo pid=$$; echo $0", "x"],
        cwd=REPO,
        capture_output=True,
        text=True,
        timeout=30,
    )
    assert res.returncode == 0, res.stderr
    outcome = json.loads(res.stderr.strip().splitlines()[0])["ksm_prctl"]
    assert outcome == "ok" or outcome.startswith("errno ")
    assert res.stdout.splitlines()[1] == "x"
    print("real ksm prctl outcome:", outcome)


def test_real_require_exit_status_follows_the_outcome():
    res = subprocess.run(
        [sys.executable, "-m", "live.scale.ksmwrap", "--require", "--", "true"],
        cwd=REPO,
        capture_output=True,
        text=True,
        timeout=30,
    )
    outcome = json.loads(res.stderr.strip().splitlines()[0])["ksm_prctl"]
    assert res.returncode == (0 if outcome == "ok" else ksmwrap.EXIT_REFUSED)


def test_the_prefix_works_from_any_directory(tmp_path):
    res = subprocess.run(
        [*ksmwrap.ksm_prefix(), "sh", "-c", "exit 7"],
        cwd=tmp_path,
        capture_output=True,
        text=True,
        timeout=30,
    )
    assert res.returncode == 7
    assert "ksm_prctl" in res.stderr
