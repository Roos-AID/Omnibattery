"""Choice of the fewest inverters for a battery with several of them.

A small command is converted more efficiently by one inverter near its working
range than by several that each carry a little of it. Pure logic without I/O or Home
Assistant, used by a driver that takes a setpoint per inverter.
"""

from __future__ import annotations

import math
from typing import Hashable, Mapping, Optional

# Add an inverter above this fraction of the rated power per inverter, drop one
# below the lower fraction. 80 % leaves headroom for a load step before the next
# inverter joins (1,600 W and 3,200 W with 2,000 W inverters); 65 % puts the way
# back at 1,300 W and 2,600 W. The gap and the hold keep a load that hovers
# around a switching point from toggling an inverter.
_ADD_FRACTION = 0.80
_DROP_FRACTION = 0.65
# Also the idle time after which the choice starts afresh, so the inverters take
# turns between sessions and not during one.
_HOLD_S = 120.0
# Limits closer together than this count as equally roomy: phase room changes with
# every meter reading, and a few watts must not outweigh the usage ranking.
_LIMIT_STEP_W = 100


class InverterSelector:
    """Pick which inverters carry a command, as few as sensible.

    More inverters are added at once; fewer are only used after the command has
    been low enough for the hold time. Running inverters are kept while they can
    carry the command. A new one is the inverter with the most room and, with
    equal room, the one that delivered the least since the start.
    """

    def __init__(self, rated_w: float) -> None:
        self.rated_w = float(rated_w)
        self._active: tuple[Hashable, ...] = ()
        self._low_since: Optional[float] = None
        self._last_running: Optional[float] = None
        self._usage: dict[Hashable, float] = {}

    @property
    def active(self) -> tuple[Hashable, ...]:
        return self._active

    def note_running(self, powers: Mapping[Hashable, float], step_s: float, now: float) -> None:
        """Account the applied power per inverter since the previous reading."""
        for key, watts in powers.items():
            self._usage[key] = self._usage.get(key, 0.0) + abs(watts) * step_s
        if any(powers.values()):
            self._last_running = now

    def _count(self, power_w: float, fraction: float, available: int) -> int:
        return max(1, min(available, math.ceil(power_w / (self.rated_w * fraction))))

    def choose(self, power_w: float, limits: Mapping[Hashable, float], now: float) -> tuple[Hashable, ...]:
        """Inverters for ``power_w``; ``limits`` is the most each may carry.

        When the inverters cannot carry the command together, all are returned
        and the caller's own limits apply.
        """
        power_w = abs(float(power_w))
        if power_w <= 0 or not limits:
            return tuple(limits)
        if self._last_running is None or now - self._last_running > _HOLD_S:
            self._active, self._low_since = (), None  # was idle: choose afresh
        self._last_running = now

        active = tuple(key for key in self._active if key in limits)
        # Up is immediate (the power is needed now); down waits for the hold.
        # The hold is checked on a call, so a drop needs a command after it ends.
        wanted = self._count(power_w, _ADD_FRACTION, len(limits))
        if len(active) > wanted:
            lower = self._count(power_w, _DROP_FRACTION, len(limits))
            if lower >= len(active):
                wanted, self._low_since = len(active), None
            else:
                if self._low_since is None:
                    self._low_since = now
                if now - self._low_since >= _HOLD_S:
                    wanted, self._low_since = lower, None
                else:
                    wanted = len(active)
        else:
            self._low_since = None

        # Room above the rating does not count: 2,000 W and 2,500 W of room are
        # equally good, so usage decides between them.
        ranked = sorted(limits, key=lambda key: (
            -math.floor(min(limits[key], self.rated_w) / _LIMIT_STEP_W),
            self._usage.get(key, 0.0),
        ))
        kept = [key for key in ranked if key in active]
        others = [key for key in ranked if key not in active]
        chosen = tuple(limits)
        # Per count, first try to keep what runs, then the roomiest set; only
        # when neither can carry the command does another inverter join.
        for count in range(wanted, len(limits) + 1):
            for order in (kept + others, ranked):
                pick = order[:count]
                if sum(limits[key] for key in pick) >= power_w:
                    chosen = tuple(pick)
                    break
            else:
                continue
            break
        self._active = chosen
        return chosen
