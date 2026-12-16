"""live.scale.procstat against fake /proc and /sys trees, plus the real ones."""

from __future__ import annotations

import dataclasses
import os
from pathlib import Path

import pytest

from live.scale import procstat as ps

MEMINFO = """\
MemTotal:       65802524 kB
MemFree:         1203456 kB
MemAvailable:   40123456 kB
Buffers:          123456 kB
Cached:          9876543 kB
SwapTotal:       8388604 kB
SwapFree:        8000000 kB
Shmem:           2222222 kB
Active(anon):     555555 kB
HugePages_Total:       0
"""

SMAPS_ROLLUP = """\
00400000-7ffd1a1b8000 ---p 00000000 00:00 0                              [rollup]
Rss:              100000 kB
Pss:               60000 kB
Pss_Dirty:         50000 kB
Pss_Anon:          40000 kB
Pss_File:          15000 kB
Pss_Shmem:          5000 kB
Shared_Clean:      30000 kB
Shared_Dirty:       2000 kB
Private_Clean:     10000 kB
Private_Dirty:     58000 kB
Referenced:       100000 kB
Anonymous:         70000 kB
LazyFree:              0 kB
AnonHugePages:         0 kB
Swap:               1234 kB
SwapPss:             600 kB
Locked:                0 kB
"""

STATUS = """\
Name:\tfactorio
State:\tS (sleeping)
VmSize:\t 4000000 kB
VmRSS:\t  100000 kB
Threads:\t12
"""


def stat_line(
    pid: int,
    comm: str = "factorio",
    state: str = "S",
    ppid: int = 1,
    utime: int = 100,
    stime: int = 20,
    threads: int = 12,
    starttime: int = 5000,
) -> str:
    """A /proc/<pid>/stat line with the 52 fields of a modern kernel."""
    f = [str(0)] * 49  # fields 4..52
    f[0] = str(ppid)  # 4
    f[10] = str(utime)  # 14
    f[11] = str(stime)  # 15
    f[16] = str(threads)  # 20
    f[18] = str(starttime)  # 22
    return f"{pid} ({comm}) {state} " + " ".join(f) + "\n"


def make_proc(
    root: Path,
    pid: int,
    *,
    ppid: int = 1,
    comm: str = "factorio",
    utime: int = 100,
    stime: int = 20,
    starttime: int = 5000,
    nfds: int = 3,
    smaps: str | None = SMAPS_ROLLUP,
    children: str | None = None,
) -> Path:
    d = root / str(pid)
    d.mkdir(parents=True)
    (d / "stat").write_text(
        stat_line(pid, comm=comm, ppid=ppid, utime=utime, stime=stime, starttime=starttime)
    )
    (d / "status").write_text(STATUS)
    if smaps is not None:
        (d / "smaps_rollup").write_text(smaps)
    if nfds is not None:
        (d / "fd").mkdir()
        for i in range(nfds):
            (d / "fd" / str(i)).write_text("")
    task = d / "task" / str(pid)
    task.mkdir(parents=True)
    if children is not None:
        (task / "children").write_text(children)
    return d


# ----------------------------------------------------------------- pure parsers


def test_parse_meminfo():
    m = ps.parse_meminfo(MEMINFO)
    assert m["MemTotal"] == 65802524
    assert m["MemAvailable"] == 40123456
    assert m["Cached"] == 9876543
    assert m["Shmem"] == 2222222
    assert m["SwapTotal"] == 8388604
    assert m["SwapFree"] == 8000000
    assert m["Active(anon)"] == 555555
    assert "HugePages_Total" not in m


def test_parse_kb_fields_smaps_rollup_skips_header():
    f = ps.parse_kb_fields(SMAPS_ROLLUP)
    assert f["Rss"] == 100000
    assert f["Pss"] == 60000
    assert f["Swap"] == 1234
    assert f["Anonymous"] == 70000
    assert not any("00400000" in k or "rollup" in k for k in f)
    assert len(f) == 17


def test_parse_kb_fields_status_ignores_text_lines():
    f = ps.parse_kb_fields(STATUS)
    assert f == {"VmSize": 4000000, "VmRSS": 100000}


def test_parse_kb_fields_empty():
    assert ps.parse_kb_fields("") == {}


def test_parse_stat_plain():
    s = ps.parse_stat(stat_line(42, ppid=7, utime=11, stime=22, threads=5, starttime=999))
    assert s == ps.StatFields(state="S", ppid=7, utime=11, stime=22, num_threads=5, starttime=999)


def test_parse_stat_comm_with_spaces_and_parens():
    line = stat_line(42, comm="(a b) c", state="R", ppid=3, utime=1, stime=2, starttime=77)
    assert "((a b) c)" in line
    s = ps.parse_stat(line)
    assert (s.state, s.ppid, s.utime, s.stime, s.starttime) == ("R", 3, 1, 2, 77)


def test_parse_stat_no_paren_raises():
    with pytest.raises(ValueError, match="no comm"):
        ps.parse_stat("42 factorio S 1")


def test_parse_stat_short_raises():
    with pytest.raises(ValueError, match="too short"):
        ps.parse_stat("42 (x) S 1 2 3")


# ------------------------------------------------------------------ per process


def test_read_starttime(tmp_path):
    make_proc(tmp_path, 10, starttime=4321)
    assert ps.read_starttime(10, str(tmp_path)) == 4321


def test_read_starttime_gone_and_garbled(tmp_path):
    assert ps.read_starttime(10, str(tmp_path)) is None
    make_proc(tmp_path, 11)
    (tmp_path / "11" / "stat").write_text("garbage")
    assert ps.read_starttime(11, str(tmp_path)) is None


def test_read_proc_values(tmp_path):
    make_proc(tmp_path, 10, utime=300, stime=40, starttime=4321, nfds=4)
    s = ps.read_proc(10, str(tmp_path))
    assert s == ps.ProcSample(
        pid=10,
        starttime=4321,
        rss_kb=100000,
        pss_kb=60000,
        shared_clean_kb=30000,
        shared_dirty_kb=2000,
        private_clean_kb=10000,
        private_dirty_kb=58000,
        anonymous_kb=70000,
        swap_kb=1234,
        vmsize_kb=4000000,
        threads=12,
        fds=4,
        utime=300,
        stime=40,
    )


def test_read_proc_is_frozen(tmp_path):
    make_proc(tmp_path, 10)
    s = ps.read_proc(10, str(tmp_path))
    with pytest.raises(dataclasses.FrozenInstanceError):
        s.pid = 3


def test_read_proc_gone(tmp_path):
    assert ps.read_proc(99, str(tmp_path)) is None


def test_read_proc_missing_smaps_is_none(tmp_path):
    make_proc(tmp_path, 10, smaps=None)
    assert ps.read_proc(10, str(tmp_path)) is None


def test_read_proc_garbled_stat_is_none(tmp_path):
    make_proc(tmp_path, 10)
    (tmp_path / "10" / "stat").write_text("nonsense")
    assert ps.read_proc(10, str(tmp_path)) is None


def test_read_proc_permission_and_lookup_errors(tmp_path, monkeypatch):
    make_proc(tmp_path, 10)

    def raiser(exc):
        def fake(path):
            raise exc

        return fake

    monkeypatch.setattr(ps, "_read", raiser(PermissionError("denied")))
    assert ps.read_proc(10, str(tmp_path)) is None
    monkeypatch.setattr(ps, "_read", raiser(ProcessLookupError("ESRCH")))
    assert ps.read_proc(10, str(tmp_path)) is None


def test_read_proc_missing_fields_default_zero(tmp_path):
    make_proc(tmp_path, 10, smaps="00400000-7ffd1a1b8000 ---p 00000000 00:00 0 [rollup]\n")
    (tmp_path / "10" / "status").write_text("Name:\tx\n")
    s = ps.read_proc(10, str(tmp_path))
    assert s is not None
    assert (s.rss_kb, s.pss_kb, s.swap_kb, s.vmsize_kb) == (0, 0, 0, 0)


def test_read_proc_unreadable_fd_dir_gives_zero(tmp_path):
    make_proc(tmp_path, 10, nfds=None)  # no fd directory at all
    assert ps.read_proc(10, str(tmp_path)).fds == 0


def test_read_proc_fd_dir_permission_denied(tmp_path, monkeypatch):
    make_proc(tmp_path, 10, nfds=2)

    def denied(path):
        raise PermissionError("denied")

    monkeypatch.setattr(ps.os, "listdir", denied)
    s = ps.read_proc(10, str(tmp_path))
    assert s is not None
    assert s.fds == 0


# ------------------------------------------------------------------ process tree


def test_children_from_children_file(tmp_path):
    make_proc(tmp_path, 100, children="101 102 \n")
    make_proc(tmp_path, 101, ppid=100)
    make_proc(tmp_path, 102, ppid=100)
    make_proc(tmp_path, 103, ppid=100)  # not listed: the children file wins
    assert ps.children(100, str(tmp_path)) == [101, 102]


def test_children_merges_threads(tmp_path):
    make_proc(tmp_path, 100, children="105\n")
    second = tmp_path / "100" / "task" / "101"
    second.mkdir()
    (second / "children").write_text("104 105\n")
    assert ps.children(100, str(tmp_path)) == [104, 105]


def test_children_empty_children_file_is_authoritative(tmp_path):
    make_proc(tmp_path, 100, children="")
    make_proc(tmp_path, 101, ppid=100)
    assert ps.children(100, str(tmp_path)) == []


def test_children_fallback_scans_ppid(tmp_path):
    make_proc(tmp_path, 100)  # task dir but no children file
    make_proc(tmp_path, 103, ppid=100)
    make_proc(tmp_path, 101, ppid=100)
    make_proc(tmp_path, 102, ppid=999)
    (tmp_path / "self").mkdir()  # non-numeric entry is ignored
    (tmp_path / "104").mkdir()  # no stat: vanished mid-scan
    make_proc(tmp_path, 105, ppid=100)
    (tmp_path / "105" / "stat").write_text("junk")  # unparsable
    assert ps.children(100, str(tmp_path)) == [101, 103]


def test_children_pid_gone_and_root_missing(tmp_path):
    make_proc(tmp_path, 7, ppid=1)
    assert ps.children(100, str(tmp_path)) == []
    assert ps.children(100, str(tmp_path / "nonexistent")) == []


def test_descendants_breadth_first(tmp_path):
    make_proc(tmp_path, 1, children="2 3")
    make_proc(tmp_path, 2, children="4")
    make_proc(tmp_path, 3, children="5 6")
    make_proc(tmp_path, 4, children="7")
    for pid in (5, 6, 7):
        make_proc(tmp_path, pid, children="")
    assert ps.descendants(1, str(tmp_path)) == [2, 3, 4, 5, 6, 7]
    assert ps.descendants(7, str(tmp_path)) == []


def test_descendants_cycle_safe(tmp_path):
    make_proc(tmp_path, 1, children="2")
    make_proc(tmp_path, 2, children="3")
    make_proc(tmp_path, 3, children="1 2")  # loops back to the root and to itself
    assert ps.descendants(1, str(tmp_path)) == [2, 3]


# ------------------------------------------------------------------- system wide


def fake_sys_proc(root: Path, loadavg: str = "1.50 0.75 0.25 3/456 7890\n") -> None:
    root.mkdir(exist_ok=True)
    (root / "meminfo").write_text(MEMINFO)
    (root / "loadavg").write_text(loadavg)


def test_read_sys(tmp_path):
    fake_sys_proc(tmp_path)
    s = ps.read_sys(str(tmp_path))
    assert s == ps.SysSample(
        mem_available_kb=40123456,
        cached_kb=9876543,
        shmem_kb=2222222,
        swap_used_kb=8388604 - 8000000,
        mem_total_kb=65802524,
        load1=1.5,
        load5=0.75,
        load15=0.25,
        running=3,
    )


def test_read_sys_missing_fields_default_zero(tmp_path):
    (tmp_path / "meminfo").write_text("MemTotal: 10 kB\n")
    (tmp_path / "loadavg").write_text("0.00 0.00 0.00 1/2 3\n")
    s = ps.read_sys(str(tmp_path))
    assert (s.mem_available_kb, s.swap_used_kb, s.mem_total_kb, s.running) == (0, 0, 10, 1)


def test_read_ksm_all_and_partial(tmp_path):
    ksm = tmp_path / "kernel" / "mm" / "ksm"
    ksm.mkdir(parents=True)
    for i, name in enumerate(ps.KSM_FILES):
        (ksm / name).write_text(f"{i * 10}\n")
    (ksm / "general_profit").write_text("-42\n")
    got = ps.read_ksm(str(tmp_path))
    assert list(got) == list(ps.KSM_FILES)
    assert got["run"] == 0
    assert got["pages_sharing"] == 20
    assert got["general_profit"] == -42
    (ksm / "pages_volatile").unlink()
    (ksm / "run").write_text("not a number\n")
    got = ps.read_ksm(str(tmp_path))
    assert "pages_volatile" not in got
    assert "run" not in got
    assert got["pages_shared"] == 10


def test_read_ksm_absent(tmp_path):
    assert ps.read_ksm(str(tmp_path)) == {}


def test_read_thp(tmp_path):
    thp = tmp_path / "kernel" / "mm" / "transparent_hugepage"
    thp.mkdir(parents=True)
    (thp / "enabled").write_text("always [madvise] never\n")
    (thp / "defrag").write_text("always defer defer+madvise madvise [never]\n")
    (thp / "shmem_enabled").write_text("always within_size advise [never] deny force\n")
    assert ps.read_thp(str(tmp_path)) == {
        "enabled": "madvise",
        "defrag": "never",
        "shmem_enabled": "never",
    }


def test_read_thp_unbracketed_and_missing(tmp_path):
    thp = tmp_path / "kernel" / "mm" / "transparent_hugepage"
    thp.mkdir(parents=True)
    (thp / "enabled").write_text("always\n")
    assert ps.read_thp(str(tmp_path)) == {"enabled": "always"}
    assert ps.read_thp(str(tmp_path / "nowhere")) == {}


# --------------------------------------------------------------------------- CPU


def test_cpu_ticks_per_second_is_clk_tck():
    assert ps.cpu_ticks_per_second() == os.sysconf("SC_CLK_TCK")
    assert ps.cpu_ticks_per_second() > 0


def sample(pid: int, utime: int, stime: int, starttime: int = 1) -> ps.ProcSample:
    return ps.ProcSample(
        pid=pid,
        starttime=starttime,
        rss_kb=0,
        pss_kb=0,
        shared_clean_kb=0,
        shared_dirty_kb=0,
        private_clean_kb=0,
        private_dirty_kb=0,
        anonymous_kb=0,
        swap_kb=0,
        vmsize_kb=0,
        threads=1,
        fds=0,
        utime=utime,
        stime=stime,
    )


class FakeClock:
    def __init__(self) -> None:
        self.t = 100.0

    def __call__(self) -> float:
        return self.t


def test_cpu_meter_cores():
    clock = FakeClock()
    m = ps.CpuMeter(clock=clock, clk_tck=100)
    assert m.update([sample(1, 0, 0), sample(2, 0, 0)]) == 0.0  # baseline
    clock.t += 2.0
    # 150 + 50 ticks over 2 s at 100 Hz = 1.0 core
    assert m.update([sample(1, 100, 50), sample(2, 25, 25)]) == pytest.approx(1.0)
    clock.t += 1.0
    assert m.update([sample(1, 100, 50), sample(2, 25, 25)]) == 0.0  # idle


def test_cpu_meter_vanished_new_and_reused_pids():
    clock = FakeClock()
    m = ps.CpuMeter(clock=clock, clk_tck=100)
    m.update([sample(1, 1000, 0), sample(2, 500, 0), sample(3, 10, 0, starttime=1)])
    clock.t += 1.0
    # pid 2 vanished (dropped, not negative); pid 4 is new (no baseline);
    # pid 3 was reused with another starttime (a different process, no baseline)
    got = m.update([sample(1, 1050, 0), sample(3, 5, 0, starttime=2), sample(4, 900, 0)])
    assert got == pytest.approx(0.5)


def test_cpu_meter_never_negative_when_ticks_go_backwards():
    clock = FakeClock()
    m = ps.CpuMeter(clock=clock, clk_tck=100)
    m.update([sample(1, 500, 0), sample(2, 0, 0)])
    clock.t += 1.0
    assert m.update([sample(1, 100, 0), sample(2, 100, 0)]) == pytest.approx(1.0)


def test_cpu_meter_no_time_elapsed():
    clock = FakeClock()
    m = ps.CpuMeter(clock=clock, clk_tck=100)
    m.update([sample(1, 0, 0)])
    assert m.update([sample(1, 100, 0)]) == 0.0


def test_cpu_meter_defaults_to_real_clock_and_tck():
    m = ps.CpuMeter()
    assert m.update([]) == 0.0
    assert m.update([]) == 0.0


# -------------------------------------------------------------------- real /proc


def test_real_proc_self_and_sys():
    sys_sample = ps.read_sys()
    assert sys_sample.mem_available_kb > 0
    assert sys_sample.mem_total_kb >= sys_sample.mem_available_kb
    assert sys_sample.load1 >= 0.0
    assert sys_sample.running >= 1

    me = os.getpid()
    s = ps.read_proc(me)
    assert s is not None
    assert s.pid == me
    assert s.pss_kb > 0
    assert s.rss_kb >= s.pss_kb
    assert s.vmsize_kb > 0
    assert s.threads >= 1
    assert s.fds >= 3
    assert s.starttime == ps.read_starttime(me)
    assert ps.parse_stat(Path("/proc/self/stat").read_text()).starttime == s.starttime


def test_real_proc_tree_finds_a_child():
    import subprocess
    import sys

    proc = subprocess.Popen([sys.executable, "-c", "import time; time.sleep(30)"])
    try:
        me = os.getpid()
        assert proc.pid in ps.children(me)
        assert proc.pid in ps.descendants(me)
        assert proc.pid in ps._ppid_scan(me, "/proc")
    finally:
        proc.kill()
        proc.wait()
    assert ps.read_starttime(proc.pid) is None
    assert ps.read_proc(proc.pid) is None
