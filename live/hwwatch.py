"""Hardware watchpoint experiment: who writes the pose, and when?

ctypes ptrace (no gdb on this host) arms x86-64 debug registers (DR0 + DR7)
on the game's threads so a WRITE to the watched address raises SIGTRAP; the
tracer then records (tid, rip, new value, tick) and continues the thread.
Used once per investigation to learn which code writes the authoritative
MapPosition and in which phase of the tick — NOT part of the control loop
(every trap stops a game thread for ~100 µs).

Strictly read-only toward game state: debug registers live in the *tracer's
per-thread user area*, not in game memory; the game's memory and registers
are never modified. Yama ptrace_scope 1 permits this because the game is our
child. Writer RIPs are resolved to symbol names via live/elfsym.py.
"""

from __future__ import annotations

import contextlib
import ctypes
import os
import signal
import struct
import sys
import time
from dataclasses import dataclass
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

PTRACE_PEEKUSER = 3
PTRACE_POKEUSER = 6
PTRACE_CONT = 7
PTRACE_GETREGS = 12
PTRACE_ATTACH = 16
PTRACE_DETACH = 17

_libc = ctypes.CDLL("libc.so.6", use_errno=True)
_libc.ptrace.restype = ctypes.c_long
_libc.ptrace.argtypes = (ctypes.c_long, ctypes.c_long, ctypes.c_void_p, ctypes.c_void_p)


def _ptrace(req: int, tid: int, addr: int = 0, data: int = 0) -> int:
    ctypes.set_errno(0)
    res = _libc.ptrace(req, tid, ctypes.c_void_p(addr), ctypes.c_void_p(data))
    err = ctypes.get_errno()
    if res == -1 and err != 0:
        raise OSError(err, f"ptrace({req}, {tid}): {os.strerror(err)}")
    return res


class UserRegs(ctypes.Structure):
    _fields_ = [
        (n, ctypes.c_ulonglong)
        for n in (
            "r15",
            "r14",
            "r13",
            "r12",
            "rbp",
            "rbx",
            "r11",
            "r10",
            "r9",
            "r8",
            "rax",
            "rcx",
            "rdx",
            "rsi",
            "rdi",
            "orig_rax",
            "rip",
            "cs",
            "eflags",
            "rsp",
            "ss",
            "fs_base",
            "gs_base",
            "ds",
            "es",
            "fs",
            "gs",
        )
    ]


class _UserArea(ctypes.Structure):
    """glibc x86-64 `struct user` layout, for offsetof(u_debugreg)."""

    _fields_ = [
        ("regs", UserRegs),
        ("u_fpvalid", ctypes.c_int),
        ("pad0", ctypes.c_int),
        ("i387", ctypes.c_byte * 512),
        ("u_tsize", ctypes.c_ulong),
        ("u_dsize", ctypes.c_ulong),
        ("u_ssize", ctypes.c_ulong),
        ("start_code", ctypes.c_ulong),
        ("start_stack", ctypes.c_ulong),
        ("signal", ctypes.c_long),
        ("reserved", ctypes.c_int),
        ("pad1", ctypes.c_int),
        ("u_ar0", ctypes.c_void_p),
        ("u_fpstate", ctypes.c_void_p),
        ("magic", ctypes.c_ulong),
        ("u_comm", ctypes.c_char * 32),
        ("u_debugreg", ctypes.c_ulong * 8),
    ]


DEBUGREG_OFFSET = _UserArea.u_debugreg.offset
# DR7: local-enable DR0 (bit 0), condition=write (0b01 at bits 16-17),
# length=4 bytes (0b11 at bits 18-19)
DR7_WRITE4_DR0 = 0x1 | (0b01 << 16) | (0b11 << 18)
# DR7: local-enable DR0, condition=instruction execution (RW=00), LEN=00
DR7_EXEC_DR0 = 0x1


@dataclass
class Hit:
    tid: int
    rip: int
    t_ns: int
    value_raw: tuple[int, int]
    tick: int


def _tids(pid: int) -> list[int]:
    return sorted(int(t) for t in os.listdir(f"/proc/{pid}/task"))


def _wait_stopped(tid: int) -> int:
    _, status = os.waitpid(tid, WALL)
    return status


SYS_TGKILL = 234  # x86-64
WALL = 0x40000000  # __WALL: wait for any child type, clone threads included


def _tgkill(pid: int, tid: int, sig: int) -> None:
    if _libc.syscall(SYS_TGKILL, pid, tid, sig) != 0:
        err = ctypes.get_errno()
        raise OSError(err, f"tgkill({pid}, {tid}, {sig}): {os.strerror(err)}")


def stop_thread(
    pid: int,
    tid: int,
    timeout_s: float = 2.0,
    send=_tgkill,
    waitpid=os.waitpid,
    clock=time.monotonic,
    sleep=time.sleep,
) -> bool:
    """Stop ONE traced thread and reap its stop. False if it never reported.

    The signal has to be thread-directed (tgkill). ``kill(tid, SIGSTOP)`` is
    process-directed whatever id it is given, so *any* thread of the game may
    take the stop - and a tracer that then blocks in ``waitpid(tid)`` for the
    thread it named waits forever, with the game frozen. That happened on a
    live run: one game thread sat in tracing-stop, ninety slept, and the bot
    hung in the cleanup of a breakpoint that had already done its job. The
    wait is bounded for the same reason: no cleanup path may block a run.
    """
    try:
        send(pid, tid, signal.SIGSTOP)
    except OSError:
        return False  # the thread is gone
    deadline = clock() + timeout_s
    while True:
        try:
            got, _status = waitpid(tid, os.WNOHANG | WALL)
        except ChildProcessError:
            return False
        if got == tid:
            return True
        if clock() >= deadline:
            return False
        sleep(0.0005)


def release_threads(pid: int, attached: list[int], log=None) -> int:
    """Disarm the debug registers and detach every traced thread.

    Returns how many threads could not be stopped in time (they are detached
    by the kernel when the tracer exits; their breakpoint is one-shot or
    already harmless). Ends with one SIGCONT, which also discards any stop
    signal still queued for a thread that reported a different stop first.
    """
    stuck = 0
    for tid in attached:
        if not stop_thread(pid, tid):
            stuck += 1
            continue
        try:
            _ptrace(PTRACE_POKEUSER, tid, DEBUGREG_OFFSET + 7 * 8, 0)
            _ptrace(PTRACE_POKEUSER, tid, DEBUGREG_OFFSET + 6 * 8, 0)
            _ptrace(PTRACE_DETACH, tid)
        except OSError:
            stuck += 1
    with contextlib.suppress(OSError):
        os.kill(pid, signal.SIGCONT)
    if stuck and log is not None:
        log(f"[hw] {stuck} of {len(attached)} threads did not stop for the detach")
    return stuck


def watch_writes(
    pid: int,
    addr: int,
    tick_addr: int,
    mem_fd: int,
    n_hits: int = 12,
    timeout_s: float = 10.0,
    log=print,
) -> list[Hit]:
    """Arm a 4-byte write watchpoint at `addr` on every thread; collect hits.

    Returns the writer RIPs with the raw (x, y) value and tick at each trap.
    All threads are detached (debug registers cleared) before returning, even
    on error.
    """
    attached: list[int] = []
    hits: list[Hit] = []
    try:
        for tid in _tids(pid):
            try:
                _ptrace(PTRACE_ATTACH, tid)
                _wait_stopped(tid)
                _ptrace(PTRACE_POKEUSER, tid, DEBUGREG_OFFSET + 0 * 8, addr)  # DR0
                _ptrace(PTRACE_POKEUSER, tid, DEBUGREG_OFFSET + 6 * 8, 0)  # clear DR6
                _ptrace(PTRACE_POKEUSER, tid, DEBUGREG_OFFSET + 7 * 8, DR7_WRITE4_DR0)
                _ptrace(PTRACE_CONT, tid)
                attached.append(tid)
            except OSError as e:
                log(f"[hw] tid {tid}: {e} (skipped)")
        log(f"[hw] watching 0x{addr:x} on {len(attached)} threads")

        deadline = time.monotonic() + timeout_s
        while len(hits) < n_hits and time.monotonic() < deadline:
            try:
                tid, status = os.waitpid(-1, os.WNOHANG)
            except ChildProcessError:
                break
            if tid == 0:
                time.sleep(0.0005)
                continue
            if os.WIFSTOPPED(status) and os.WSTOPSIG(status) == signal.SIGTRAP:
                regs = UserRegs()
                _ptrace(PTRACE_GETREGS, tid, 0, ctypes.addressof(regs))
                raw = os.pread(mem_fd, 8, addr)
                (k,) = struct.unpack("<I", os.pread(mem_fd, 4, tick_addr))
                hits.append(
                    Hit(
                        tid=tid,
                        rip=regs.rip,
                        t_ns=time.monotonic_ns(),
                        value_raw=struct.unpack("<ii", raw),
                        tick=k,
                    )
                )
                _ptrace(PTRACE_POKEUSER, tid, DEBUGREG_OFFSET + 6 * 8, 0)  # clear DR6
                _ptrace(PTRACE_CONT, tid)  # swallow the trap
            elif os.WIFSTOPPED(status):
                # forward any unrelated signal untouched
                _ptrace(PTRACE_CONT, tid, 0, os.WSTOPSIG(status))
    finally:
        release_threads(pid, attached)
    return hits


@dataclass
class ExecHit:
    """One hardware EXECUTE-breakpoint hit: the full register file at entry."""

    tid: int
    t_ns: int
    stop_ns: int  # how long the thread was held stopped while we harvested
    regs: dict  # name -> value, System V argument registers included


def watch_exec(
    pid: int,
    addr: int,
    max_hits: int = 4,
    timeout_s: float = 10.0,
    log=print,
) -> list[ExecHit]:
    """One-shot hardware EXECUTE breakpoint at `addr` on every thread of `pid`.

    x86 instruction breakpoints fault BEFORE the instruction executes, so on
    the SIGTRAP the thread's argument registers hold the function's arguments
    (rdi = `this` for a C++ member). To resume without the Resume Flag dance
    (which would mean writing eflags) the breakpoint is simply DISABLED on the
    hitting thread before continuing — one harvest per thread is all we need.

    Strictly read-only toward the game: we only read registers and memory;
    the only writes are to the tracer-side per-thread debug registers.
    """
    attached: list[int] = []
    armed: set[int] = set()
    hits: list[ExecHit] = []
    try:
        for tid in _tids(pid):
            try:
                _ptrace(PTRACE_ATTACH, tid)
                _wait_stopped(tid)
                _ptrace(PTRACE_POKEUSER, tid, DEBUGREG_OFFSET + 0 * 8, addr)  # DR0
                _ptrace(PTRACE_POKEUSER, tid, DEBUGREG_OFFSET + 6 * 8, 0)  # clear DR6
                _ptrace(PTRACE_POKEUSER, tid, DEBUGREG_OFFSET + 7 * 8, DR7_EXEC_DR0)
                _ptrace(PTRACE_CONT, tid)
                attached.append(tid)
                armed.add(tid)
            except OSError as e:
                log(f"[hw] tid {tid}: {e} (skipped)")
        log(f"[hw] exec breakpoint @ 0x{addr:x} armed on {len(armed)} threads")

        deadline = time.monotonic() + timeout_s
        while len(hits) < max_hits and time.monotonic() < deadline:
            try:
                tid, status = os.waitpid(-1, os.WNOHANG)
            except ChildProcessError:
                break
            if tid == 0:
                time.sleep(0.0005)
                continue
            if os.WIFSTOPPED(status) and os.WSTOPSIG(status) == signal.SIGTRAP:
                t0 = time.monotonic_ns()
                regs = UserRegs()
                _ptrace(PTRACE_GETREGS, tid, 0, ctypes.addressof(regs))
                # one-shot: disable this thread's breakpoint, then let it run
                _ptrace(PTRACE_POKEUSER, tid, DEBUGREG_OFFSET + 7 * 8, 0)
                _ptrace(PTRACE_POKEUSER, tid, DEBUGREG_OFFSET + 6 * 8, 0)
                _ptrace(PTRACE_CONT, tid)
                armed.discard(tid)
                hits.append(
                    ExecHit(
                        tid=tid,
                        t_ns=t0,
                        stop_ns=time.monotonic_ns() - t0,
                        regs={
                            n: getattr(regs, n)
                            for n, _ in UserRegs._fields_  # noqa: SLF001
                        },
                    )
                )
            elif os.WIFSTOPPED(status):
                _ptrace(PTRACE_CONT, tid, 0, os.WSTOPSIG(status))
    finally:
        release_threads(pid, attached)
    return hits


def annotate(hits: list[Hit], exe_path: str, maps_text: str):
    """Attach symbol names to hit RIPs via the ELF symtab (slow: full parse)."""
    from live.elfsym import SymTab, load_base, min_load_vaddr

    st = SymTab.load(exe_path)
    base = load_base(maps_text, exe_path, min_load_vaddr(exe_path)) or 0
    out = []
    for h in hits:
        found = st.addr_to_sym(h.rip - base)
        name, off = (found[0].name, found[1]) if found else ("?", 0)
        out.append((h, name, off))
    return out
