"""Sensor acquisition and supervision for multi-hour runs (roadmap R11).

The first live runs lost a sensor in 3 of 8 attempts, always in one of two
places: the differential *pose* scan ("lost every candidate") and the *tick*
scan ("no candidate froze on pause", or a later wait timing out). A run that
has to survive hours cannot depend on either scan succeeding first time, so
this module changes the shape of the problem instead of tuning the scans:

- **The pose is not scanned for at all.** The M0 state reader already holds
  the ``CharacterController*`` (one hardware breakpoint, live/state.py), the
  controller points at the ``Character``, and a character is an entity like
  any other: its ``MapPosition`` sits at ``Entity+0x50`` (validated 988/988
  against the oracle in R2). :class:`CharacterPose` reads exactly that - two
  preads, no walking, no candidates to lose, and it follows the character
  across a respawn because the pointer is re-read every time.
- **The tick scan is retried and its result is checked.** A scan that locks
  is only accepted once the counter is seen advancing at a plausible rate;
  each attempt starts from a known GUI state (the pause discriminator opens
  the menu, and a scan that dies halfway leaves it open).
- **Locks are supervised.** :class:`SensorSuite` answers "are the sensors
  still telling the truth?" between steps, and repairs what is not: a frozen
  tick is first treated as a paused game (close the menu), then re-scanned
  *in place* so the mover and the state reader keep their references.

Everything here is read-only towards the game, like the sensors it wraps.
"""

from __future__ import annotations

import functools
import os
import struct
import time

from live.engine import FatalError
from live.state import CONTROLLER_CHARACTER_OFF, ENT_POS_OFF, FIXED_SCALE

# Plausible simulation rates. The game targets 60 UPS; under software
# rendering it sags, and an autosave stalls it for a moment. In fast mode
# (live/fastmode.py, game.speed = N) the top of the band scales with N.
RATE_LO_HZ = 5.0
RATE_HI_HZ = 240.0


def rate_band(speed: float = 1.0) -> tuple[float, float]:
    """(lowest, highest) ticks/s a running game at `speed` can show."""
    return RATE_LO_HZ, RATE_HI_HZ * max(1.0, float(speed))


MIRROR_QUORUM = 3  # cells that must agree before one is trusted as the tick

MOVE_KEYS = ("w", "a", "s", "d")
MODIFIER_KEYS = ("ctrl", "shift")


class SensorError(RuntimeError):
    """A sensor cannot be read or could not be (re)acquired."""


class CharacterDead(SensorError, FatalError):
    """The controller has no character: it died (the respawn dialog is up)."""


#: What the controller's ``Character*`` holds once the character is dead: the
#: game overwrites it with this marker (read live as the "You have been
#: defeated" dialog came up, run-20270101-103430's autosave, m5-0718). Every
#: read through it fails with EIO, which is how the death used to show:
#: "pose read failed: [Errno 5]" and a crashed run.
DEAD_CHARACTER_PTR = 0xBADC0DE


class CharacterPose:
    """The character's position, read from the character entity itself.

    `read_mem(addr, size) -> bytes` is the memory reader (the state reader's
    ``_read``); `controller` is the harvested ``CharacterController*``.
    """

    def __init__(self, read_mem, controller: int):
        self._read = read_mem
        self.controller = controller
        self.info = {"method": "character-entity"}
        #: The last position read, for saying where the character died.
        self.last: tuple[float, float] | None = None

    @classmethod
    def from_state(cls, state) -> CharacterPose:
        return cls(state._read, state.controller)

    def read(self) -> tuple[float, float]:
        try:
            (char,) = struct.unpack("<Q", self._read(self.controller + CONTROLLER_CHARACTER_OFF, 8))
            if char in (0, DEAD_CHARACTER_PTR):
                where = (
                    f" near ({self.last[0]:.1f}, {self.last[1]:.1f})"
                    if self.last is not None
                    else ""
                )
                raise CharacterDead(
                    f"the character is dead{where}: the controller holds no character "
                    f"({char:#x}); the game shows its respawn dialog and the simulation is paused"
                )
            rx, ry = struct.unpack("<ii", self._read(char + ENT_POS_OFF, 8))
        except (OSError, struct.error) as exc:
            raise SensorError(f"pose read failed: {exc}") from exc
        self.last = (rx / FIXED_SCALE, ry / FIXED_SCALE)
        return self.last

    def close(self) -> None:  # the memory handle belongs to the state reader
        return None


def tick_rate(tick, sample_s: float = 0.5, sleep=time.sleep, clock=time.monotonic) -> float:
    """Ticks per second over a wall interval."""
    t0, k0 = clock(), tick.read()
    sleep(sample_s)
    t1, k1 = clock(), tick.read()
    if t1 <= t0:
        return 0.0
    return (k1 - k0) / (t1 - t0)


def tick_healthy(
    tick,
    sample_s: float = 0.5,
    sleep=time.sleep,
    clock=time.monotonic,
    tries: int = 3,
    speed: float = 1.0,
) -> bool:
    """True when the counter is advancing at a rate a running game could have.

    Sampled up to `tries` times: on a busy host the simulation stalls for a
    few hundred milliseconds and catches up, and one unlucky window is not a
    dead sensor.
    """
    lo, hi = rate_band(speed)
    for _ in range(tries):
        try:
            rate = tick_rate(tick, sample_s, sleep=sleep, clock=clock)
        except (OSError, struct.error):
            return False
        if lo <= rate <= hi:
            return True
    return False


def acquire_tick(
    session,
    find=None,
    attempts: int = 5,
    prepare=None,
    sleep=time.sleep,
    clock=time.monotonic,
    log=print,
    speed: float = 1.0,
):
    """A tick sensor that has been *seen* advancing, or :class:`SensorError`.

    `prepare` runs before every attempt; the live caller passes something
    that gets the game back to the world view, because the scan's pause
    discriminator toggles the menu and a failed attempt can leave it open.
    `speed` is the game speed (fast mode): the scan and the health check
    accept a tick rate up to that many times the normal one.
    """
    if find is None:
        from live.ticksensor import TickSensor

        find = TickSensor.find
        if speed != 1:
            find = functools.partial(TickSensor.find, speed=speed)
    last = "no attempt made"
    for attempt in range(1, attempts + 1):
        if prepare is not None:
            prepare()
        try:
            tick = find(session)
        except (RuntimeError, TimeoutError, OSError) as exc:
            last = f"{type(exc).__name__}: {exc}"
            log(f"[sensors] tick scan attempt {attempt}/{attempts} failed: {last}")
            sleep(2.0 + attempt)
            continue
        if tick_healthy(tick, sleep=sleep, clock=clock, speed=speed):
            return tick
        last = "locked a counter that does not advance like a tick"
        log(f"[sensors] tick scan attempt {attempt}/{attempts}: {last}")
        tick.close()
        sleep(2.0 + attempt)
    raise SensorError(f"no tick lock after {attempts} attempts (last: {last})")


class SensorSuite:
    """The locked sensors of one game session, with a health check and repair."""

    def __init__(
        self,
        session,
        tick,
        pose,
        state,
        find_tick=None,
        sleep=time.sleep,
        clock=time.monotonic,
        log=print,
        read_at=None,
        speed: float = 1.0,
    ):
        #: Game speed (fast mode): the plausible tick rate scales with it.
        self.speed = speed
        self._read_at = read_at  # addr -> u32 | None; default reads the tick's mem_fd
        self.promotions = 0
        self.session = session
        self.tick = tick
        self.pose = pose
        self.state = state
        self._find_tick = find_tick
        self.sleep = sleep
        self.clock = clock
        self.log = log
        self.relocks = 0
        self.unpauses = 0

    def health(self) -> list[str]:
        """Human-readable problems; empty when every sensor reads sanely."""
        problems = []
        if not tick_healthy(self.tick, sleep=self.sleep, clock=self.clock, speed=self.speed):
            problems.append("tick: not advancing at a plausible rate")
        try:
            self.pose.read()
        except SensorError as exc:
            problems.append(f"pose: {exc}")
        try:
            self.state.read_inventory()
        except (RuntimeError, OSError, struct.error) as exc:
            problems.append(f"inventory: {exc}")
        return problems

    def release_keys(self) -> None:
        """Let go of everything a dead step may have left held."""
        for key in (*MOVE_KEYS, *MODIFIER_KEYS):
            self.session.key_up(key)

    def _read_tick_at(self, addr: int) -> int | None:
        try:
            (value,) = struct.unpack("<I", os.pread(self.tick.mem_fd, 4, addr))
        except (OSError, struct.error, AttributeError):
            return None
        return value

    def promote_mirror(self, sample_s: float = 0.3) -> bool:
        """Put the tick sensor on a mirror that the others agree with.

        The scan finds ~140 cells holding the tick and reads the first. Live,
        that first cell was freed within a minute (it read 0 from then on)
        while the others kept counting - so before paying for a new scan, ask
        the mirrors we already know. The winner comes from the largest group
        of cells that count *and* agree on the value, which is what real tick
        mirrors do. A lone cell that happens to be counting is not a quorum:
        taking one of those (the simulation was stalled for a moment and only
        some unrelated counter moved) made the mover overshoot by five tiles.

        Returns True when the sensor now reads a quorum-backed cell - whether
        it had to move or was already on one.
        """
        read_at = self._read_at or self._read_tick_at
        mirrors = list(dict.fromkeys([self.tick.addr, *getattr(self.tick, "mirrors", [])]))
        if len(mirrors) < 2:
            return False
        first = {a: read_at(a) for a in mirrors}
        t0 = self.clock()
        self.sleep(sample_s)
        elapsed = max(self.clock() - t0, 1e-6)
        groups: dict[int, list[int]] = {}
        lo, hi = rate_band(self.speed)
        for addr in mirrors:
            before, now = first[addr], read_at(addr)
            if before is None or now is None:
                continue
            if lo <= (now - before) / elapsed <= hi:
                groups.setdefault(now, []).append(addr)
        if not groups:
            return False
        alive = max(groups.values(), key=len)
        if len(alive) < max(MIRROR_QUORUM, len(mirrors) // 4):
            return False
        if self.tick.addr in alive:
            self.tick.mirrors = alive
            return True
        self.tick.addr = alive[0]
        self.tick.mirrors = alive
        self.promotions += 1
        self.log(f"[sensors] tick moved to mirror 0x{alive[0]:x} ({len(alive)} still counting)")
        return True

    def tick_alive(self, sample_s: float = 0.06) -> bool:
        """A fast check that the tick moved at all (before trusting a walk to it)."""
        try:
            k0 = self.tick.read()
            self.sleep(sample_s)
            return self.tick.read() > k0
        except (OSError, struct.error):
            return False

    def precheck(self) -> bool:
        """Called before anything that is timed on the tick counter."""
        if self.tick_alive() or self.tick_alive(0.25):
            return True
        return self.ensure()

    def relock_tick(self) -> None:
        """Re-scan for the tick and move the existing sensor onto the result.

        In place, because the mover and the state reader hold this object.
        """
        fresh = acquire_tick(
            self.session,
            find=self._find_tick,
            prepare=self.session.close_guis,
            sleep=self.sleep,
            clock=self.clock,
            log=self.log,
            speed=self.speed,
        )
        self.tick.addr = fresh.addr
        self.tick.mirrors = list(fresh.mirrors)
        self.tick.ups = fresh.ups
        if getattr(fresh, "mem_fd", None) is not None and hasattr(self.tick, "mem_fd"):
            old = self.tick.mem_fd
            self.tick.mem_fd = fresh.mem_fd
            fresh.mem_fd = old
        if fresh is not self.tick:
            fresh.close()
        self.relocks += 1

    def dead(self) -> bool:
        """True when the pose sensor says the character died."""
        try:
            self.pose.read()
        except CharacterDead:
            return True
        except SensorError:
            return False
        return False

    def ensure(self) -> bool:
        """Repair what can be repaired; True when the sensors are trustworthy."""
        if self.dead():
            # Every sensor reads through the character, and the tick stands
            # still behind the respawn dialog: nothing here is broken, and an
            # Escape or a re-scan would only disturb the evidence.
            self.log("[sensors] the character is dead; nothing to repair")
            return False
        problems = self.health()
        if not problems:
            return True
        self.log(f"[sensors] unhealthy: {'; '.join(problems)}")
        if any(p.startswith("tick") for p in problems):
            # Cheapest explanation first: the simulation is paused behind a
            # menu or a dialog. Only if it stays frozen is the lock itself
            # suspect.
            self.unpauses += 1
            try:
                self.session.close_guis()
            except RuntimeError as exc:
                self.log(f"[sensors] could not get back to the world view: {exc}")
            healthy = functools.partial(
                tick_healthy, self.tick, sleep=self.sleep, clock=self.clock, speed=self.speed
            )
            if not healthy() and not (self.promote_mirror() and healthy()):
                try:
                    self.relock_tick()
                except SensorError as exc:
                    self.log(f"[sensors] {exc}")
                    return False
        problems = self.health()
        if problems:
            self.log(f"[sensors] still unhealthy: {'; '.join(problems)}")
        return not problems
