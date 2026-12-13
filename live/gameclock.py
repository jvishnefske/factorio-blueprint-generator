"""Time measured on the game's tick counter, not the wall clock.

Everything the bot waits for happens in the simulation: a furnace smelts in
ticks, a craft finishes in ticks, an autosave comes every 7200 ticks. Under
jitter the game runs below 60 UPS, and in fast mode (``game.speed`` = N, see
live/fastmode.py) it runs at up to 60·N UPS - so a deadline in wall seconds is
either too short or N times too long. :class:`GameClock` gives the bot two
clocks built on the tick counter:

- :meth:`GameClock.game` - **game seconds** (ticks / 60). For anything the
  simulation does: wait-step timeouts and polls, crafting and mining stalls,
  research confirmation, the launch.
- :meth:`GameClock.realtime` - **speed-adjusted seconds** (game seconds / N).
  For anything paced by rendered frames: pauses between a key and the next
  input, GUI settle times, "did the hand pick it up" polls. The game renders
  at most one frame per N ticks at speed N, so a frame-paced pause of `s`
  seconds is `60·s·N` ticks. At target UPS this equals wall time; when the
  game falls behind it stretches with it, which is what a frame-paced pause
  needs (live/DESIGN.md lesson 7: scale by measured UPS).

**The game is sometimes frozen** - the menu and the technology screen pause a
single-player game, and an autosave stalls it for a moment. A clock that only
counted ticks would then never reach any deadline and a wait would hang. So
once the counter has not moved for :data:`FREEZE_S` wall seconds, wall time
counts instead, at the game's nominal rate (N game seconds per wall second).
A counter that goes backwards (a reloaded save) or jumps further than the
game could have run (a torn read, a dead mirror) also counts as wall time.
Both clocks are monotonic.

At ``speed=1`` and 60 UPS both clocks run at wall speed: the default path's
timing is unchanged when the game keeps up.
"""

from __future__ import annotations

import time

TICKS_PER_SECOND = 60
#: Wall seconds without a tick before the game counts as frozen. Longer than
#: any gap between two ticks of a running game (an early-game tick is under a
#: millisecond; host stalls of a few hundred ms are bursts, not freezes).
FREEZE_S = 0.5
#: A tick delta above this many times what the nominal rate allows over the
#: wall interval is not believed (torn read, freed mirror): wall time counts.
JUMP_FACTOR = 4.0
JUMP_SLACK_TICKS = 120
#: Longest single wall sleep inside a game-time sleep, and the shortest.
SLEEP_CHUNK_MAX = 0.05
SLEEP_CHUNK_MIN = 0.0005


class GameClock:
    """Game-time and speed-adjusted clocks on a tick counter.

    `read_tick()` returns the game tick (raising OSError/ValueError when the
    sensor cannot be read; that counts as frozen). `speed` is the game speed
    the run asked for (1 by default).
    """

    def __init__(
        self,
        read_tick,
        speed: float = 1.0,
        wall=time.monotonic,
        wall_sleep=time.sleep,
        freeze_s: float = FREEZE_S,
    ):
        if speed <= 0:
            raise ValueError(f"game speed must be positive, got {speed}")
        self.read_tick = read_tick
        self.speed = float(speed)
        self.wall = wall
        self.wall_sleep = wall_sleep
        self.freeze_s = freeze_s
        self._acc = 0.0  # game seconds counted so far
        self._racc = 0.0  # speed-adjusted seconds: each game second / the speed then
        self._last_wall = wall()
        self._last_tick = self._read()
        self._moved_wall = self._last_wall  # wall time the tick last advanced
        #: Wall seconds that were counted because the game was frozen.
        self.frozen_s = 0.0

    def _read(self) -> int | None:
        try:
            return int(self.read_tick())
        except (OSError, ValueError, TypeError, OverflowError, AttributeError):
            return None

    def _count(self, game_s: float) -> None:
        self._acc += game_s
        self._racc += game_s / self.speed

    def _advance(self) -> None:
        now = self.wall()
        tick = self._read()
        d_wall = max(0.0, now - self._last_wall)
        last = self._last_tick
        if tick is not None and last is not None and tick > last:
            d_tick = tick - last
            nominal = d_wall * TICKS_PER_SECOND * self.speed
            if d_tick <= nominal * JUMP_FACTOR + JUMP_SLACK_TICKS:
                self._count(d_tick / TICKS_PER_SECOND)
                self._moved_wall = now
            else:  # not a believable advance: count the wall time instead
                self._count(d_wall * self.speed)
                self._moved_wall = now
        elif tick is not None and last is not None and tick < last:
            # A new counter (a reloaded save): the interval counts as wall
            # time, and the new value is the baseline from here on.
            self._count(d_wall * self.speed)
            self._moved_wall = now
        else:
            # Frozen (or unreadable): only the part of the gap beyond the
            # freeze threshold counts, at nominal speed.
            frozen_from = max(self._last_wall, self._moved_wall + self.freeze_s)
            if now > frozen_from:
                self._count((now - frozen_from) * self.speed)
                self.frozen_s += now - frozen_from
                if tick is None:
                    # Wall time stood in for a counter we could not read; the
                    # ticks it ran meanwhile must not be counted again when
                    # it reads again, so the next value is a fresh baseline.
                    self._last_tick = None
        self._last_wall = now
        if tick is not None:
            self._last_tick = tick

    # -- clocks ------------------------------------------------------------

    def game(self) -> float:
        """Game seconds since this clock was made (monotonic)."""
        self._advance()
        return self._acc

    def realtime(self) -> float:
        """Speed-adjusted seconds: game seconds / speed (monotonic).

        Accumulated, so a speed change (fast mode slowing down for an exact
        input, live/fastmode.py) neither jumps it nor runs it backwards.
        """
        self._advance()
        return self._racc

    def set_speed(self, speed: float) -> None:
        """The game now runs at `speed`: count what passed so far at the old one."""
        if speed <= 0:
            raise ValueError(f"game speed must be positive, got {speed}")
        self._advance()
        self.speed = float(speed)

    # -- sleeps ------------------------------------------------------------

    def sleep_game(self, seconds: float) -> None:
        """Sleep until `seconds` of game time have passed."""
        target = self.game() + max(0.0, float(seconds))
        while True:
            remaining = target - self.game()
            if remaining <= 0:
                return
            # At target UPS, `remaining` game seconds take remaining/speed
            # wall seconds; wake halfway there (a read costs microseconds).
            chunk = remaining / self.speed / 2
            self.wall_sleep(min(SLEEP_CHUNK_MAX, max(SLEEP_CHUNK_MIN, chunk)))

    def sleep(self, seconds: float) -> None:
        """Sleep `seconds` of speed-adjusted time (a frame-paced pause)."""
        target = self.realtime() + max(0.0, float(seconds))
        while True:
            remaining = target - self.realtime()
            if remaining <= 0:
                return
            self.wall_sleep(min(SLEEP_CHUNK_MAX, max(SLEEP_CHUNK_MIN, remaining / 2)))

    def describe(self) -> dict:
        return {"speed": self.speed, "game_s": round(self._acc, 3), "frozen_s": self.frozen_s}
