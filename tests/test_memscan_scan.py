"""The PoseSensor and CountSensor scans, run on a simulated process.

The "process memory" is a temporary file read through the same descriptor calls as
/proc/<pid>/mem; the fakes below move a player or mine items by writing into it, the way
the game would. SIGSTOP and the real sleeps are replaced, so a whole scan runs in
milliseconds and its filtering can be checked end to end.
"""

from __future__ import annotations

import contextlib
import os
import signal
import struct
import subprocess
import sys
import time
from types import SimpleNamespace

import numpy as np
import pytest

from live import memscan
from live.memscan import COUNT_ENCODINGS, ENCODINGS, CountSensor, PoseSensor, Region

PAGE = memscan.PAGE
REGION = Region(PAGE, 3 * PAGE)
POSE = PAGE + 512  # the player's x (float64); y follows
TILE = PAGE + 1024  # a whole-tile mirror (a chart centre)
SCRATCH = PAGE + 1536  # a frame-scratch copy: written on long walks only
DRIFT = PAGE + 2048  # a value that rises on every walk, whatever the direction


@pytest.fixture
def memory(tmp_path):
    fd = os.open(tmp_path / "mem", os.O_RDWR | os.O_CREAT, 0o600)
    os.pwrite(fd, bytes(REGION.end), 0)
    ours = os.fstat(fd)
    yield fd
    with contextlib.suppress(OSError):  # unless a sensor closed it (and the number was reused)
        now = os.fstat(fd)
        if (now.st_dev, now.st_ino) == (ours.st_dev, ours.st_ino):
            os.close(fd)


@pytest.fixture
def no_wait(monkeypatch):
    """Scans run without stopping anything or sleeping; returns the sleep log."""
    slept: list[float] = []
    monkeypatch.setattr(memscan, "stopped", lambda pid: contextlib.nullcontext())
    monkeypatch.setattr(memscan, "parse_maps", lambda text, **kw: [REGION])
    monkeypatch.setattr(
        memscan, "time", SimpleNamespace(monotonic=time.monotonic, sleep=slept.append)
    )
    return slept


STEP = {"d": (1.5, 0.0), "a": (-1.5, 0.0), "s": (0.0, 1.5), "w": (0.0, -1.5)}


class Walker:
    """A player at (x, y) whose position the game keeps in several places."""

    pid = os.getpid()

    def __init__(self, fd, *, blocked=(), strict=True, moves=True):
        self.fd = fd
        self.x, self.y = 10.3, -4.6
        self.drift = 100.25
        self.blocked = list(blocked)  # keys whose next hold does not move
        self.strict = strict  # key_down/key_up move the player
        self.moves = moves
        self.held: list[str] = []
        self.write(scratch=True)

    def write(self, scratch=False):
        os.pwrite(self.fd, struct.pack("<dd", self.x, self.y), POSE)
        os.pwrite(self.fd, struct.pack("<dd", np.floor(self.x), np.floor(self.y)), TILE)
        os.pwrite(self.fd, struct.pack("<d", self.drift), DRIFT)
        if scratch:
            os.pwrite(self.fd, struct.pack("<dd", self.x, self.y), SCRATCH)

    def step(self, key, share):
        dx, dy = STEP[key]
        self.x += dx * share
        self.y += dy * share

    def hold(self, key, seconds):
        if not self.moves:  # a frozen game: nothing in memory changes
            return
        self.drift += 0.5
        if key not in self.blocked:
            self.step(key, 1.0)
        elif key in self.blocked:
            self.blocked.remove(key)
        self.write(scratch=True)

    def key_down(self, key):
        self.held.append(key)
        if self.strict:
            self.step(key, 0.5)
        self.write()

    def key_up(self, key):
        self.held.remove(key)
        if self.strict:
            self.step(key, 0.5)
        self.write()


def test_a_pose_scan_locks_the_sub_tile_position(memory, no_wait, capsys):
    game = Walker(memory)
    sensor = PoseSensor._find_on(memory, game, settle=0.25)
    assert sensor.mem_fd == memory
    assert sensor.encoding.name == "float64"
    assert sensor.addr == POSE
    assert sensor.read() == pytest.approx((game.x, game.y))
    assert sensor.mirrors == [POSE, TILE]
    assert sensor.info["subtile"] is True
    assert sensor.info["survivors"]["float64"] == 2
    assert sensor.info["passes"] == 9
    assert sensor.info["snapshot_bytes"] == REGION.size
    assert game.held == []
    assert 0.25 in no_wait
    sensor.close()
    with pytest.raises(OSError):
        os.fstat(memory)  # the sensor owned the descriptor
    sensor.close()  # closing twice is harmless
    out = capsys.readouterr().out
    assert f"[scan] locked float64 @ 0x{POSE:x} (sub-tile" in out
    assert "pass 1 (east)" in out


def test_a_walk_that_is_blocked_keeps_the_candidates(memory, no_wait, capsys):
    game = Walker(memory, blocked=["a"])
    sensor = PoseSensor._find_on(memory, game)
    assert sensor.addr == POSE
    assert "blocked? keeping candidates" in capsys.readouterr().out


def test_a_quiet_scan_prints_nothing(memory, no_wait, capsys):
    sensor = PoseSensor._find_on(memory, Walker(memory), verbose=False)
    assert sensor.addr == POSE
    assert capsys.readouterr().out == ""


def test_an_expected_position_ranks_the_candidates_near_it_first(memory, no_wait, capsys):
    game = Walker(memory)
    sensor = PoseSensor._find_on(memory, game, expect=(11.0, -4.0), expect_tol=5.0)
    assert sensor.addr == POSE
    assert "WARNING" not in capsys.readouterr().out


def test_no_candidate_near_the_expected_position_is_a_warning(memory, no_wait, capsys):
    sensor = PoseSensor._find_on(memory, Walker(memory), expect=(900.0, 900.0), expect_tol=5.0)
    assert sensor.addr == POSE  # sub-tile still ranks first among the far ones
    assert "no candidate near expected position" in capsys.readouterr().out


def test_a_tile_mirror_alone_is_locked_as_tile_quantized(memory, no_wait, capsys):
    game = Walker(memory)
    game.write = lambda scratch=False: os.pwrite(
        memory, struct.pack("<dd", np.floor(game.x), np.floor(game.y)), TILE
    )
    game.write()
    sensor = PoseSensor._find_on(memory, game)
    assert sensor.addr == TILE
    assert sensor.info["subtile"] is False
    assert "TILE-QUANTIZED" in capsys.readouterr().out


def test_a_player_who_never_moves_loses_every_candidate(memory, no_wait):
    game = Walker(memory, moves=False)
    with pytest.raises(RuntimeError, match="lost all candidates"):
        PoseSensor._find_on(memory, game, verbose=False)


def test_a_north_walk_that_does_not_move_fails_live_verification(memory, no_wait):
    game = Walker(memory, blocked=["w"])
    with pytest.raises(RuntimeError, match="no candidate survived live verification"):
        PoseSensor._find_on(memory, game, verbose=False)


def test_mirrors_written_on_long_walks_only_fail_strict_verification(memory, no_wait):
    game = Walker(memory, strict=False)
    with pytest.raises(RuntimeError, match="strict live verification; y-check finalists had"):
        PoseSensor._find_on(memory, game, verbose=False)


# -- the item-count scan -------------------------------------------------------------------

STACK = PAGE + 256  # the inventory stack (int32)
TOTAL = PAGE + 768  # lifetime production statistics (int32)
TICKS = PAGE + 1280  # a counter that runs while time passes


class Miner:
    """Each burst mines two items; time passing moves a tick counter."""

    def __init__(self, fd, *, total=True, skip=0, mines=True, int16=False):
        self.fd = fd
        self.int16 = int16  # an int16 stack beside a constant: no int32 reading of it fits
        self.stack, self.total, self.ticks = 7, 5000, 50
        self.with_total = total
        self.skip = skip  # bursts (after the first) that mine nothing
        self.mines = mines
        self.bursts = 0
        self.write()

    def write(self):
        stack = struct.pack("<hh", self.stack, 5) if self.int16 else struct.pack("<i", self.stack)
        os.pwrite(self.fd, stack, STACK)
        os.pwrite(self.fd, struct.pack("<i", self.ticks), TICKS)
        if self.with_total:
            os.pwrite(self.fd, struct.pack("<i", self.total), TOTAL)

    def __call__(self):
        self.bursts += 1
        if self.mines and not (self.bursts > 1 and self.skip):
            self.stack += 2
            self.total += 2
        elif self.skip and self.bursts > 1:
            self.skip -= 1
        self.write()

    def tick(self, seconds):
        self.ticks += 3
        self.write()


class StillPose:
    def __init__(self, *poses):
        self.poses = list(poses) or [(0.0, 0.0)]

    def read(self):
        return self.poses.pop(0) if len(self.poses) > 1 else self.poses[0]


@pytest.fixture
def ticking(monkeypatch, no_wait):
    """Time passing (the scan's sleeps) advances the miner's tick counter."""
    holder: dict[str, Miner] = {}

    def sleep(seconds):
        no_wait.append(seconds)
        if "miner" in holder:
            holder["miner"].tick(seconds)

    monkeypatch.setattr(memscan, "time", SimpleNamespace(monotonic=time.monotonic, sleep=sleep))
    return holder


def count_scan(memory, miner, **kw):
    return CountSensor._find_on(memory, SimpleNamespace(pid=os.getpid()), StillPose(), miner, **kw)


def test_a_count_scan_locks_the_stack_and_not_the_lifetime_total(memory, ticking, capsys):
    ticking["miner"] = miner = Miner(memory)
    sensor = count_scan(memory, miner)
    assert sensor.encoding.name == "int32"
    assert sensor.addr == STACK
    assert sensor.read() == miner.stack
    assert sensor.info["value_at_lock"] == 7 + 2 * miner.bursts
    assert sensor.info["bursts"] == 4
    assert sensor.info["idles"] == 3
    assert sensor.info["survivors"] == {"int32": 2, "int16": 2}
    assert sensor.mirrors == [STACK, TOTAL]
    sensor.close()
    with pytest.raises(OSError):
        os.fstat(memory)  # the sensor owned the descriptor
    sensor.close()  # closing twice is harmless
    out = capsys.readouterr().out
    assert f"[count] locked int32 @ 0x{STACK:x} value=" in out
    assert "WARNING" not in out


def test_a_converged_count_scan_stops_early(memory, ticking):
    ticking["miner"] = miner = Miner(memory, total=False)
    sensor = count_scan(memory, miner, rounds=20, verbose=False)
    assert sensor.addr == STACK
    assert sensor.info["idles"] == 2
    assert sensor.info["bursts"] == 3


def test_extra_rounds_run_until_the_candidates_converge(memory, ticking):
    ticking["miner"] = miner = Miner(memory)
    sensor = count_scan(memory, miner, rounds=0, converge_at=1, max_extra=4, verbose=False)
    assert sensor.addr == STACK
    assert sensor.info["idles"] == 2
    assert sensor.info["bursts"] == 3


def test_a_stack_kept_as_int16_is_locked_as_int16(memory, ticking):
    ticking["miner"] = miner = Miner(memory, total=False, int16=True)
    sensor = count_scan(memory, miner, verbose=False)
    assert sensor.encoding.name == "int16"
    assert sensor.addr == STACK
    assert sensor.read() == miner.stack
    assert sensor.info["survivors"] == {"int32": 0, "int16": 1}


def test_a_burst_that_mines_nothing_keeps_the_candidates(memory, ticking, capsys):
    ticking["miner"] = miner = Miner(memory, skip=1)
    sensor = count_scan(memory, miner)
    assert sensor.addr == STACK
    assert "no survivors, keeping candidates (retry)" in capsys.readouterr().out


def test_no_count_in_the_expected_range_and_a_drifting_player_are_warnings(memory, ticking, capsys):
    ticking["miner"] = miner = Miner(memory)
    session = SimpleNamespace(pid=os.getpid())
    pose = StillPose((0.0, 0.0), (3.0, 4.0))
    sensor = CountSensor._find_on(memory, session, pose, miner, expect_range=(100, 200))
    assert sensor.addr == STACK  # plausible small totals still rank first
    assert sensor.info["pose_drift"] == pytest.approx(5.0)
    out = capsys.readouterr().out
    assert "no candidate value inside expected range (100, 200)" in out
    assert "player drifted 5.00 tiles" in out


def test_a_count_scan_that_mines_nothing_fails(memory, ticking):
    ticking["miner"] = miner = Miner(memory, mines=False)
    with pytest.raises(RuntimeError, match="count scan lost all candidates"):
        count_scan(memory, miner, verbose=False)


def test_the_encodings_keep_their_preference_order():
    assert [e.name for e in ENCODINGS] == ["float64", "float32", "int32"]
    assert [e.name for e in COUNT_ENCODINGS] == ["int32", "int16"]


# -- process memory access -----------------------------------------------------------------


def test_stopped_stops_the_process_and_always_continues_it():
    child = subprocess.Popen([sys.executable, "-c", "import time; time.sleep(30)"])
    try:
        states: list[str] = []

        def failing_body():
            with memscan.stopped(child.pid):
                states.append(memscan._proc_state(child.pid))
                raise KeyError("the body failed")

        with pytest.raises(KeyError):
            failing_body()
        assert states[0] in ("T", "t")
        deadline = time.monotonic() + 5
        while memscan._proc_state(child.pid) in ("T", "t") and time.monotonic() < deadline:
            time.sleep(0.01)
        assert memscan._proc_state(child.pid) not in ("T", "t")
    finally:
        child.kill()
        child.wait()


def test_the_state_of_a_process_that_is_gone_is_unknown():
    child = subprocess.Popen([sys.executable, "-c", "pass"])
    child.wait()
    assert memscan._proc_state(child.pid) == "?"


def test_stopped_gives_up_waiting_for_a_process_that_does_not_stop(monkeypatch):
    sent: list[tuple[int, int]] = []
    monkeypatch.setattr(memscan.os, "kill", lambda pid, sig: sent.append((pid, sig)))
    monkeypatch.setattr(memscan, "_proc_state", lambda pid: "S")
    monkeypatch.setattr(memscan, "time", SimpleNamespace(sleep=lambda s: None))
    with memscan.stopped(12345):
        pass
    assert sent == [(12345, signal.SIGSTOP), (12345, signal.SIGCONT)]


def test_reads_end_at_the_first_failure_or_the_end_of_memory(memory):
    os.pwrite(memory, b"\x01" * 16, PAGE)
    assert memscan._pread_all(memory, 16, PAGE) == b"\x01" * 16
    assert memscan._pread_all(memory, 64, REGION.end - 8) == bytes(8)  # short at the end
    assert memscan._pread_all(-1, 16, 0) == b""  # unreadable
    snap = memscan.snapshot_all(memory, [REGION, Region(REGION.end, REGION.end + PAGE)])
    assert list(snap) == [REGION]  # nothing readable past the end
    vals = memscan.read_values(-1, np.array([PAGE]), ENCODINGS[0])
    assert np.isnan(vals).all()


def test_a_diff_skips_a_region_that_can_no_longer_be_read(memory):
    snap = {Region(REGION.end, REGION.end + PAGE): bytes(PAGE)}
    out = memscan.diff_against(memory, snap, ENCODINGS, sign=+1, lo=0.05, hi=80.0)
    assert all(len(addrs) == 0 for addrs, _ in out.values())


# -- closed-loop motion --------------------------------------------------------------------

VELOCITY = {"d": (1.0, 0.0), "a": (-1.0, 0.0), "s": (0.0, 1.0), "w": (0.0, -1.0)}


class Body:
    """A player that walks `speed` tiles a second along every held key while time passes."""

    def __init__(self, speed=10.0, moves=True):
        self.x = self.y = 0.0
        self.speed = speed if moves else 0.0
        self.down: set[str] = set()
        self.log: list[str] = []

    def read(self):
        return self.x, self.y

    def key_down(self, key):
        self.down.add(key)
        self.log.append("+" + key)

    def key_up(self, key):
        self.down.discard(key)
        self.log.append("-" + key)

    def hold(self, key, seconds):
        dx, dy = VELOCITY[key]
        self.x += dx * self.speed * seconds
        self.y += dy * self.speed * seconds

    def sleep(self, seconds):
        for key in self.down:
            self.hold(key, seconds)


@pytest.fixture
def body(monkeypatch):
    b = Body()
    monkeypatch.setattr(memscan, "time", SimpleNamespace(monotonic=time.monotonic, sleep=b.sleep))
    return b


def test_walk_speed_is_measured_east_and_south(body):
    speeds = memscan.calibrate_speed(body, body, duration=2.0)
    assert speeds == pytest.approx({"east": 10.0, "south": 10.0})


def test_walk_to_reaches_the_target_and_releases_every_key(body):
    x, y = memscan.walk_to(body, body, 6.0, -3.0)
    assert abs(x - 6.0) <= 0.4
    assert abs(y + 3.0) <= 0.4
    assert body.down == set()
    assert "+d" in body.log
    assert "+w" in body.log


def test_walk_to_gives_up_after_its_timeout_with_the_keys_released(body):
    body.speed = 0.0
    with pytest.raises(TimeoutError, match=r"walk_to\(5.0,0.0\): still 5.00 tiles away"):
        memscan.walk_to(body, body, 5.0, 0.0, timeout=-1.0)
    assert body.down == set()


def test_walk_to_releases_the_keys_it_holds_when_it_fails(body, monkeypatch):
    reads = iter([(0.0, 0.0)])
    monkeypatch.setattr(body, "read", lambda: next(reads))
    with pytest.raises(StopIteration):
        memscan.walk_to(body, body, 5.0, 5.0)
    assert sorted(body.log[:2]) == ["+d", "+s"]  # pressed, in either order
    assert sorted(body.log[2:]) == ["-d", "-s"]  # then released
    assert body.down == set()


def test_the_keys_wanted_cover_both_axes_outside_the_deadband():
    assert memscan._wanted_keys(1.0, -1.0, 0.5) == {"d", "w"}
    assert memscan._wanted_keys(-1.0, 1.0, 0.5) == {"a", "s"}
    assert memscan._wanted_keys(0.2, -0.2, 0.5) == set()
