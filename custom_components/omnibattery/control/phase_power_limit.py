"""Per-phase AC current safety limits for three-phase installations.

The global controller intentionally knows nothing about the phase meters. This
module is a safety envelope around automatic battery assignments: it reconstructs
the non-battery phase current from the live RMS current reading and the measured
AC battery power, then limits the next battery order in either direction.
"""
from __future__ import annotations

import logging
import math
from dataclasses import dataclass
from datetime import datetime
from typing import Any

from homeassistant.helpers import issue_registry as ir
from homeassistant.util import dt as dt_util

from ..drivers.base import AC_REGISTER_THEN_CELL
from ..const import (
    CONF_BATTERY_PHASE,
    CONF_METER_INVERTED,
    CONF_PHASE_1_CURRENT_SENSOR,
    CONF_PHASE_1_FUSE_SIZE,
    CONF_PHASE_2_CURRENT_SENSOR,
    CONF_PHASE_2_FUSE_SIZE,
    CONF_PHASE_3_CURRENT_SENSOR,
    CONF_PHASE_3_FUSE_SIZE,
    CONF_SLOT_ENABLED,
    CONF_SLOT_MODE,
    CONF_THREE_PHASE_ENABLED,
    CONF_TIME_SLOTS,
    DEFAULT_THREE_PHASE_ENABLED,
    MAX_SENSOR_STALE_S,
    PHASE_BATTERY_POWER_FACTOR,
    PHASE_CONFIG,
    PHASE_L1,
    PHASE_L2,
    PHASE_L3,
    PHASE_ALL,
    PHASE_NOMINAL_VOLTAGE_V,
    PHASE_SENSOR_DEGRADED_REPAIR_S,
    PHASE_UNASSIGNED,
    PHASE_VALUES,
    SLOT_MODE_MANUAL,
    normalize_battery_phase,
)

_LOGGER = logging.getLogger(__name__)

PHASE_SENSOR_KEYS = {
    PHASE_L1: CONF_PHASE_1_CURRENT_SENSOR,
    PHASE_L2: CONF_PHASE_2_CURRENT_SENSOR,
    PHASE_L3: CONF_PHASE_3_CURRENT_SENSOR,
}
PHASE_LIMIT_KEYS = {
    PHASE_L1: CONF_PHASE_1_FUSE_SIZE,
    PHASE_L2: CONF_PHASE_2_FUSE_SIZE,
    PHASE_L3: CONF_PHASE_3_FUSE_SIZE,
}
PHASE_LABELS = {PHASE_L1: "L1", PHASE_L2: "L2", PHASE_L3: "L3", PHASE_ALL: "L1+L2+L3"}
# Share of a three-phase battery's power that each phase carries when there is no
# split per phase (no per-phase setpoint, or none made this cycle).
THREE_PHASE_SHARE = 1.0 / len(PHASE_VALUES)
ROUNDING_W = 5


@dataclass(frozen=True)
class PhaseSensorReading:
    """Normalized phase current reading and its safety status."""

    value_a: float | None
    reason: str | None = None
    age_s: float | None = None


def _state_timestamp(state: Any) -> datetime | None:
    """Return the newest publication timestamp available on a HA state."""
    if state is None:
        return None
    return getattr(state, "last_reported", None) or getattr(
        state, "last_updated", None
    )


def normalize_current_sensor_state(
    state: Any,
    *,
    meter_inverted: bool = False,
    now: datetime | None = None,
    max_age_s: float = MAX_SENSOR_STALE_S,
) -> PhaseSensorReading:
    """Normalize an A/mA sensor using the integration's grid-meter convention.

    Positive values mean import and negative values mean export.  A missing
    timestamp is accepted for duck-typed unit tests and old HA state objects;
    current Home Assistant ``State`` objects always provide one.
    """
    if state is None:
        return PhaseSensorReading(None, "sensor_not_found")

    raw_state = getattr(state, "state", None)
    if raw_state in (None, "unknown", "unavailable"):
        return PhaseSensorReading(None, "sensor_unavailable")

    try:
        value = float(raw_state)
    except (TypeError, ValueError):
        return PhaseSensorReading(None, "sensor_not_numeric")
    if not math.isfinite(value):
        return PhaseSensorReading(None, "sensor_not_numeric")

    attributes = getattr(state, "attributes", {}) or {}
    unit = attributes.get("unit_of_measurement")
    if unit == "mA":
        value /= 1000.0
    elif unit != "A":
        return PhaseSensorReading(None, "sensor_invalid_unit")

    timestamp = _state_timestamp(state)
    age_s = None
    if timestamp is not None:
        reference = now or dt_util.utcnow()
        try:
            age_s = max(0.0, (reference - timestamp).total_seconds())
        except (TypeError, ValueError):
            return PhaseSensorReading(None, "sensor_invalid_timestamp")
        if age_s > max_age_s:
            return PhaseSensorReading(None, "sensor_stale", age_s)

    if meter_inverted:
        value = -value
    return PhaseSensorReading(value, age_s=age_s)


def calculate_phase_budgets(
    grid_a: float,
    battery_current_a: float,
    limit_a: float,
) -> dict[str, float]:
    """Return base current and safe charge/discharge budgets for one phase.

    ``battery_current_a`` follows the controller convention: positive is charge
    and negative is discharge. The grid reading already includes that battery
    current, hence the explicit base-current reconstruction. The configured
    phase limit is also an absolute cap on the battery current equivalent in
    either direction; the base-current calculation can reduce that cap but
    must never enlarge it.
    """
    base_a = float(grid_a) - float(battery_current_a)
    limit = max(0.0, float(limit_a))

    # The phase meter must stay inside [-limit, +limit]. Battery current uses
    # the controller sign (+charge/-discharge), so the meter constraint gives
    # the signed battery interval [(-limit - base), (limit - base)]. Apply the
    # same absolute limit to the battery command itself and intersect both
    # intervals before exposing directional magnitudes to the distributor.
    battery_min_a = max(-limit, -limit - base_a)
    battery_max_a = min(limit, limit - base_a)
    return {
        "base_a": base_a,
        "charge_budget_a": max(0.0, battery_max_a),
        "discharge_budget_a": max(0.0, -battery_min_a),
    }


def _battery_current_from_power(power_w: float) -> float:
    """Estimate signed battery AC current from its active-power telemetry.

    Battery commands and telemetry are in active watts, while the phase safety
    sensor measures RMS current. The fixed nominal-voltage/power-factor pair is
    deliberately conservative and keeps the user-facing configuration focused
    on the actual fuse rating.
    """
    watts_per_amp = PHASE_NOMINAL_VOLTAGE_V * PHASE_BATTERY_POWER_FACTOR
    if watts_per_amp <= 0:
        return 0.0
    return float(power_w) / watts_per_amp


def _current_budget_to_power(budget_a: float) -> float:
    """Convert an available RMS-current budget to a conservative watt cap."""
    return max(0.0, float(budget_a)) * PHASE_NOMINAL_VOLTAGE_V * PHASE_BATTERY_POWER_FACTOR


def _round_down(value: float, granularity: int = ROUNDING_W) -> int:
    """Round a safety value down so rounding can never cross a limit."""
    if value <= 0:
        return 0
    return int(math.floor((float(value) + 1e-9) / granularity) * granularity)


class PhasePowerLimiter:
    """Read phase current telemetry and constrain automatic assignments."""

    def __init__(
        self,
        hass: Any,
        config_entry: Any,
        controller: Any | None = None,
        *,
        max_age_s: float = MAX_SENSOR_STALE_S,
        rounding_w: int = ROUNDING_W,
    ) -> None:
        self.hass = hass
        self.config_entry = config_entry
        self.controller = controller
        self.max_age_s = max_age_s
        self.rounding_w = rounding_w
        self.enabled = False
        self.meter_inverted = False
        self._phase_settings: dict[str, tuple[str | None, float]] = {}
        self._snapshots: dict[str, dict[str, Any]] = {}
        # Survives begin_cycle(): the discharge a phase was last measured
        # delivering while its sensor was healthy, used as the fallback when
        # telemetry is lost.  See _degraded_budget.
        self._hold_discharge_w: dict[str, int] = {}
        self._degraded_since: dict[str, datetime] = {}
        self._degraded_warning_phases: set[str] = set()
        # Phases whose persisted Repair this run has cleared. The issue survives
        # a restart while the set above starts empty, so without this a phase that
        # recovered during the restart kept a warning nothing would ever delete.
        self._degraded_warning_cleared: set[str] = set()
        self._planned: dict[Any, tuple[bool, int]] = {}
        # Per-phase split of a battery that takes a setpoint per phase, as
        # (is_charging, {phase: W}) for this cycle's allocation.
        self._phase_splits: dict[Any, tuple[bool, dict[str, float]]] = {}
        # The last split per battery, for diagnostics only. A cycle without a new
        # meter value keeps the command and makes no split, which must not read
        # as 0 W per phase.
        self._reported_splits: dict[Any, tuple[bool, dict[str, float]]] = {}
        self._limited_batteries: dict[Any, dict[str, Any]] = {}
        self._previous_limited: dict[Any, dict[str, Any]] = {}
        self._last_log_signature: dict[str, tuple[Any, ...]] = {}
        self._manual_warning_created = False
        self.refresh_config()

    @property
    def phase_values(self) -> tuple[str, ...]:
        """Normalized phase values accepted by runtime configuration."""
        return PHASE_VALUES

    def refresh_config(self) -> None:
        """Reload configuration and update coordinator phase metadata."""
        data = getattr(self.config_entry, "data", {}) or {}
        self.enabled = bool(data.get(CONF_THREE_PHASE_ENABLED, DEFAULT_THREE_PHASE_ENABLED))
        self.meter_inverted = bool(data.get(CONF_METER_INVERTED, False))
        self._phase_settings = {}
        for phase in PHASE_VALUES:
            sensor_key, limit_key = PHASE_CONFIG[phase]
            raw_limit = data.get(limit_key)
            try:
                limit = float(raw_limit)
            except (TypeError, ValueError):
                limit = 0.0
            self._phase_settings[phase] = (data.get(sensor_key), limit)

        for coordinator in getattr(self.controller, "coordinators", []) or []:
            if hasattr(coordinator, "_config_entry"):
                battery_data = next(
                    (
                        battery
                        for battery in data.get("batteries", [])
                        if battery.get("host") == getattr(coordinator, "host", None)
                        and battery.get("port") == getattr(coordinator, "port", None)
                        and battery.get("slave_id", 1)
                        == getattr(coordinator, "slave_id", 1)
                    ),
                    None,
                )
                if battery_data is not None:
                    coordinator.phase = normalize_battery_phase(
                        battery_data.get(CONF_BATTERY_PHASE)
                    )

    def begin_cycle(self) -> None:
        """Forget distribution plans from the previous control cycle."""
        self._planned.clear()
        self._previous_limited = self._limited_batteries
        self._limited_batteries = {}
        self._phase_splits.clear()
        for coordinator in getattr(self.controller, "coordinators", []) or []:
            if getattr(coordinator, "phase_split_w", None) is not None:
                coordinator.phase_split_w = None

    def keep_last_orders(self) -> None:
        """Keep reporting the previous cycle's caps: its orders are still running."""
        self._limited_batteries = {**self._previous_limited, **self._limited_batteries}

    def _battery_phase(self, coordinator: Any) -> str | None:
        phase = getattr(coordinator, "phase", None)
        if phase not in PHASE_VALUES:
            phase = getattr(coordinator, CONF_BATTERY_PHASE, None)
        return phase if phase in PHASE_VALUES else None

    def _is_three_phase(self, coordinator: Any) -> bool:
        """Return whether the battery spreads its power over L1, L2 and L3."""
        phase = getattr(coordinator, "phase", None)
        if phase not in PHASE_VALUES and phase != PHASE_ALL:
            phase = getattr(coordinator, CONF_BATTERY_PHASE, None)
        return phase == PHASE_ALL

    def _phase_share(self, coordinator: Any, phase: str) -> float:
        """Fraction of the battery's power that flows through ``phase``."""
        if self._battery_phase(coordinator) == phase:
            return 1.0
        if phase in PHASE_VALUES and self._is_three_phase(coordinator):
            return THREE_PHASE_SHARE
        return 0.0

    def _per_phase_cap(self, coordinator: Any) -> float | None:
        """Most one phase of a per-phase-controlled battery may carry.

        None when the battery is not three-phase or takes no per-phase setpoint;
        ``math.inf`` when its driver declares no separate per-phase ceiling.
        """
        if not self._is_three_phase(coordinator):
            return None
        capabilities = getattr(getattr(coordinator, "driver", None), "capabilities", None)
        if getattr(capabilities, "per_phase_setpoint", False) is not True:
            return None
        try:
            cap = float(getattr(capabilities, "per_phase_max_power_w", 0) or 0)
        except (TypeError, ValueError):
            cap = 0.0
        return cap if cap > 0 else math.inf

    def _phase_caps(self, coordinator: Any, cap: float) -> dict[str, float]:
        """``cap`` per phase, lowered to what the driver allows per phase now."""
        caps = {phase: cap for phase in PHASE_VALUES}
        getter = getattr(getattr(coordinator, "driver", None), "phase_limits_w", None)
        live = getter() if callable(getter) else None
        if isinstance(live, dict):
            for phase in PHASE_VALUES:
                if phase in live:
                    caps[phase] = min(cap, max(0.0, float(live[phase])))
        return caps

    def _phase_power(self, coordinator: Any, power: float, phase: str) -> float:
        """Part of ``power`` that ``phase`` carries for this battery.

        A battery split per phase this cycle carries its split (scaled to
        ``power``); any other battery its fixed share. A battery commanded in an
        earlier cycle but not split in this one therefore counts as a third per
        phase, even when its power sits on one phase.
        """
        split = self._phase_splits.get(coordinator)
        if split is not None:
            total = sum(split[1].values())
            if total > 0:
                return split[1].get(phase, 0.0) * float(power) / total
            return 0.0
        return float(power) * self._phase_share(coordinator, phase)

    def _phase_rooms(
        self,
        used_per_phase: dict[str, float],
        is_charging: bool,
        *,
        skip_degraded: bool = False,
    ) -> dict[str, float | None]:
        """Watts each phase may still take; None for a phase without a limit."""
        rooms: dict[str, float | None] = {}
        for phase in PHASE_VALUES:
            snapshot = self._snapshots.get(phase) or self.phase_snapshot(phase)
            if skip_degraded and snapshot["degraded"]:
                rooms[phase] = 0.0
                continue
            budget = self._phase_budget(snapshot, is_charging)
            rooms[phase] = (
                None if budget is None
                else max(0.0, budget - used_per_phase.get(phase, 0.0))
            )
        return rooms

    def _battery_three_phase_room(
        self,
        coordinator: Any,
        used_per_phase: dict[str, float],
        is_charging: bool,
        *,
        skip_degraded: bool = False,
    ) -> float | None:
        """Total watts a three-phase battery may take on top of ``used_per_phase``.

        A battery with a per-phase setpoint may fill every phase up to its room
        (and its per-phase ceiling); any other three-phase battery gets three
        times the tightest phase.
        """
        cap = self._per_phase_cap(coordinator)
        if cap is None:
            return self._three_phase_room(
                used_per_phase, is_charging, skip_degraded=skip_degraded
            )
        rooms = self._phase_rooms(
            used_per_phase, is_charging, skip_degraded=skip_degraded
        )
        caps = self._phase_caps(coordinator, cap)
        room_w = sum(
            min(caps[phase], math.inf if room is None else room)
            for phase, room in rooms.items()
        )
        return None if room_w == math.inf else room_w

    @staticmethod
    def _water_fill(total: float, limits: dict[str, float]) -> dict[str, float]:
        """Spread ``total`` as evenly as the per-phase ``limits`` allow."""
        split = {phase: 0.0 for phase in limits}
        remaining = max(0.0, float(total))
        open_phases = [phase for phase, limit in limits.items() if limit > 0]
        while remaining > 1e-6 and open_phases:
            share = remaining / len(open_phases)
            still_open = []
            for phase in open_phases:
                add = min(share, limits[phase] - split[phase])
                split[phase] += add
                remaining -= add
                if limits[phase] - split[phase] > 1e-6:
                    still_open.append(phase)
            if len(still_open) == len(open_phases):
                break
            open_phases = still_open
        return split

    @staticmethod
    def _whole_watts(split: dict[str, float]) -> dict[str, int]:
        """Round to whole watts, keeping the total (largest remainder first)."""
        floors = {phase: math.floor(value) for phase, value in split.items()}
        missing = round(sum(split.values())) - sum(floors.values())
        by_remainder = sorted(split, key=lambda p: split[p] - floors[p], reverse=True)
        for phase in by_remainder[: max(0, missing)]:
            floors[phase] += 1
        return floors

    @staticmethod
    def _consolidated_limits(
        coordinator: Any, power: float, limits: dict[str, float]
    ) -> dict[str, float]:
        """``limits`` with the phases the driver leaves idle for ``power`` at 0."""
        driver = getattr(coordinator, "driver", None)
        capabilities = getattr(driver, "capabilities", None)
        if getattr(capabilities, "phase_consolidation", False) is not True or power <= 0:
            return limits
        # The driver chooses, because only it knows which inverters run and how
        # long; the protection keeps the last word on the limits.
        preferred = driver.preferred_phases(power, dict(limits))
        if not preferred:
            return limits
        reduced = {
            phase: limit if phase in preferred else 0.0
            for phase, limit in limits.items()
        }
        # Never deliver less than the protection allows.
        if sum(reduced.values()) < min(float(power), sum(limits.values())):
            return limits
        return reduced

    def _assign_three_phase_split(
        self,
        coordinator: Any,
        power: float,
        used_per_phase: dict[str, float],
        is_charging: bool,
        *,
        skip_degraded: bool = False,
    ) -> None:
        """Record where ``power`` goes per phase and add it to ``used_per_phase``."""
        cap = self._per_phase_cap(coordinator)
        if cap is None:
            for phase in PHASE_VALUES:
                used_per_phase[phase] = (
                    used_per_phase.get(phase, 0.0) + float(power) * THREE_PHASE_SHARE
                )
            return
        rooms = self._phase_rooms(
            used_per_phase, is_charging, skip_degraded=skip_degraded
        )
        caps = self._phase_caps(coordinator, cap)
        limits = {
            phase: min(caps[phase], math.inf if room is None else room)
            for phase, room in rooms.items()
        }
        limits = self._consolidated_limits(coordinator, power, limits)
        split = self._whole_watts(self._water_fill(power, limits))
        self._phase_splits[coordinator] = (is_charging, split)
        self._reported_splits[coordinator] = (is_charging, split)
        sign = 1 if is_charging else -1
        coordinator.phase_split_w = (
            {phase: sign * value for phase, value in split.items()}
            if power > 0 else None
        )
        for phase, value in split.items():
            used_per_phase[phase] = used_per_phase.get(phase, 0.0) + value

    def _is_protected(self, coordinator: Any) -> bool:
        """Return whether the battery sits inside the phase envelope."""
        return self._battery_phase(coordinator) is not None or self._is_three_phase(coordinator)

    def _phase_has_batteries(self, phase: str) -> bool:
        """Return whether a battery is assigned to a physical phase."""
        return any(
            self._phase_share(coordinator, phase) > 0
            for coordinator in getattr(self.controller, "coordinators", []) or []
        )

    def _phase_budget(
        self, snapshot: dict[str, Any], is_charging: bool
    ) -> float | None:
        """Watts the phase allows in this direction; None when it is unlimited."""
        if snapshot.get("reason") == "not_configured":
            return None
        if snapshot["degraded"]:
            return float(self._degraded_budget(snapshot, is_charging))
        return float(
            snapshot["charge_budget_w" if is_charging else "discharge_budget_w"]
        )

    def _three_phase_room(
        self,
        used_per_phase: dict[str, float],
        is_charging: bool,
        *,
        skip_degraded: bool = False,
    ) -> float | None:
        """Total watts a three-phase battery may add: three times the tightest phase.

        ``used_per_phase`` is the power already placed on each phase. None means
        no phase limits it. With ``skip_degraded`` a degraded phase allows nothing.
        """
        room: float | None = None
        for phase in PHASE_VALUES:
            snapshot = self._snapshots.get(phase) or self.phase_snapshot(phase)
            if skip_degraded and snapshot["degraded"]:
                return 0.0
            budget = self._phase_budget(snapshot, is_charging)
            if budget is None:
                continue
            phase_room = max(0.0, budget - used_per_phase.get(phase, 0.0))
            room = phase_room if room is None else min(room, phase_room)
        return None if room is None else room * len(PHASE_VALUES)

    def _three_phase_reason(self) -> str:
        """The limit reason for a three-phase battery: a degraded phase wins."""
        for phase in PHASE_VALUES:
            snapshot = self._snapshots.get(phase) or {}
            if snapshot.get("degraded"):
                return snapshot.get("reason") or "phase_degraded"
        return "phase_limit"

    def _battery_power(self, coordinator: Any) -> float:
        """Read measured AC power in the controller's +charge/-discharge form."""
        if self.controller is not None:
            getter = getattr(self.controller, "_coordinator_delivered_power", None)
            if getter is not None:
                try:
                    value = getter(coordinator)
                    if value is not None and math.isfinite(float(value)):
                        return float(value)
                except (TypeError, ValueError):
                    pass

        data = getattr(coordinator, "data", None) or {}
        try:
            value = coordinator.driver.ac_contribution_w(data, AC_REGISTER_THEN_CELL)
        except (TypeError, ValueError):
            return 0.0
        return 0.0 if value is None else value

    def _read_phase(self, phase: str) -> tuple[PhaseSensorReading, float]:
        sensor_id, _ = self._phase_settings.get(phase, (None, 0.0))
        state = self.hass.states.get(sensor_id) if sensor_id else None
        reading = normalize_current_sensor_state(
            state,
            meter_inverted=self.meter_inverted,
            max_age_s=self.max_age_s,
        )
        battery_power = sum(
            self._measured_phase_power(coordinator, phase)
            for coordinator in getattr(self.controller, "coordinators", []) or []
            if self._phase_share(coordinator, phase) > 0
        )
        return reading, battery_power

    def _measured_phase_power(self, coordinator: Any, phase: str) -> float:
        """Measured battery power on ``phase``, per phase where the battery reports it."""
        if self._is_three_phase(coordinator):
            driver = getattr(coordinator, "driver", None)
            getter = getattr(driver, "phase_powers_w", None)
            if getter is not None:
                try:
                    powers = getter(getattr(coordinator, "data", None) or {})
                except (TypeError, ValueError):
                    powers = None
                if powers and phase in powers:
                    try:
                        value = float(powers[phase])
                    except (TypeError, ValueError):
                        value = math.nan
                    if math.isfinite(value):
                        return value
        return self._battery_power(coordinator) * self._phase_share(coordinator, phase)

    def phase_snapshot(self, phase: str) -> dict[str, Any]:
        """Return the current phase calculation, including degradation reason."""
        sensor_id, limit = self._phase_settings.get(phase, (None, 0.0))
        snapshot: dict[str, Any] = {
            "phase": phase,
            "sensor": sensor_id,
            "configured": bool(sensor_id) and limit > 0,
            "reading_a": None,
            "limit_a": limit if limit > 0 else None,
            "base_a": None,
            "charge_budget_a": 0.0,
            "discharge_budget_a": 0.0,
            "charge_budget_w": 0.0,
            "discharge_budget_w": 0.0,
            "assigned_power_w": 0.0,
            "requested_power_w": 0.0,
            "degraded": False,
            "reason": None,
            "age_s": None,
            "hold_discharge_w": 0,
        }
        if not self.enabled:
            snapshot["reason"] = "disabled"
            self._snapshots[phase] = snapshot
            return snapshot
        if not sensor_id and limit <= 0:
            snapshot["reason"] = "not_configured"
            self._snapshots[phase] = snapshot
            return snapshot
        if not sensor_id or limit <= 0:
            snapshot.update({"degraded": True, "reason": "invalid_configuration"})
            self._log_state_change(snapshot)
            self._snapshots[phase] = snapshot
            return snapshot

        reading, battery_power = self._read_phase(phase)
        if reading.value_a is None:
            snapshot.update(
                {
                    "degraded": True,
                    "reason": reading.reason,
                    "age_s": reading.age_s,
                    "hold_discharge_w": self._hold_discharge_w.get(phase, 0),
                }
            )
            self._degraded_since.setdefault(phase, dt_util.utcnow())
            self._log_state_change(snapshot)
            self._snapshots[phase] = snapshot
            return snapshot

        budgets = calculate_phase_budgets(
            reading.value_a,
            _battery_current_from_power(battery_power),
            limit,
        )
        snapshot.update(
            {
                "reading_a": reading.value_a,
                "limit_a": limit,
                "base_a": budgets["base_a"],
                "charge_budget_a": budgets["charge_budget_a"],
                "discharge_budget_a": budgets["discharge_budget_a"],
                "charge_budget_w": _round_down(
                    _current_budget_to_power(budgets["charge_budget_a"]),
                    self.rounding_w,
                ),
                "discharge_budget_w": _round_down(
                    _current_budget_to_power(budgets["discharge_budget_a"]),
                    self.rounding_w,
                ),
                "age_s": reading.age_s,
            }
        )
        # Remember what this phase is actually delivering, not what it is
        # allowed to: a later telemetry loss may hold that discharge but must
        # never raise it.  The budget cap keeps the hold inside the fuse.
        self._hold_discharge_w[phase] = _round_down(
            min(max(0.0, -battery_power), float(snapshot["discharge_budget_w"])),
            self.rounding_w,
        )
        self._degraded_since.pop(phase, None)
        self._snapshots[phase] = snapshot
        return snapshot

    def all_snapshots(self) -> dict[str, dict[str, Any]]:
        """Refresh and return all phase diagnostics."""
        return {phase: self.phase_snapshot(phase) for phase in PHASE_VALUES}

    def has_degraded_phase(self) -> bool:
        """Return whether any configured phase currently fails safe."""
        if not self.enabled:
            return False
        return any(
            snapshot["degraded"]
            and (
                snapshot.get("configured", False)
                or self._phase_has_batteries(phase)
            )
            for phase, snapshot in self.all_snapshots().items()
        )

    def _degraded_budget(self, snapshot: dict[str, Any], is_charging: bool) -> int:
        """Return what a phase may still do once its telemetry is untrusted.

        The two directions are not symmetric against the fuse.  Charging adds
        import current to the phase, so it stops at once.  Discharging is
        serving the house: zeroing it hands that load back to the grid and
        pushes the phase current *up*, the opposite of what this envelope is
        for.  So the discharge holds at whatever the phase was last measured
        delivering, which was recorded under a valid reading and is therefore
        already inside the fuse rating.
        """
        if is_charging:
            return 0
        # ponytail: the hold does not expire.  A timeout would only re-create
        # the inversion above, and the held value is bounded by the phase cap.
        return max(0, int(snapshot.get("hold_discharge_w") or 0))

    def _individual_limit(self, coordinator: Any, is_charging: bool) -> float:
        if self.controller is not None:
            getter = getattr(self.controller, "_battery_power_limit", None)
            if getter is not None:
                try:
                    return max(0.0, float(getter(coordinator, is_charging)))
                except (TypeError, ValueError):
                    return 0.0
        key = "max_charge_power" if is_charging else "max_discharge_power"
        try:
            return max(0.0, float(getattr(coordinator, key, 0)))
        except (TypeError, ValueError):
            return 0.0

    def _record_limited_battery(
        self,
        coordinator: Any,
        phase: str,
        requested: float,
        assigned: float,
        is_charging: bool,
        reason: str = "phase_limit",
    ) -> None:
        """Remember a battery whose automatic order was reduced by this guard."""
        requested = max(0.0, float(requested))
        assigned = max(0.0, min(requested, float(assigned)))
        if (phase not in PHASE_VALUES and phase != PHASE_ALL) or assigned >= requested:
            self._limited_batteries.pop(coordinator, None)
            return

        self._limited_batteries[coordinator] = {
            "battery": str(getattr(coordinator, "name", coordinator)),
            "phase": phase,
            "direction": "charging" if is_charging else "discharging",
            "requested_power_w": int(requested),
            "assigned_power_w": int(assigned),
            "limited_power_w": int(requested - assigned),
            "reason": reason or "phase_limit",
        }

    def _record_allocation_limits(
        self,
        requested_allocation: dict[Any, float],
        allocation: dict[Any, int],
        is_charging: bool,
    ) -> None:
        """Record per-battery reductions after overflow has been redistributed."""
        for coordinator, requested in requested_allocation.items():
            phase = self._battery_phase(coordinator)
            requested_power = max(0.0, float(requested))
            assigned_power = max(0.0, float(allocation.get(coordinator, 0)))
            if self._is_three_phase(coordinator):
                if assigned_power < requested_power:
                    self._record_limited_battery(
                        coordinator,
                        PHASE_ALL,
                        requested_power,
                        assigned_power,
                        is_charging,
                        self._three_phase_reason(),
                    )
                else:
                    self._limited_batteries.pop(coordinator, None)
                continue
            if phase not in PHASE_VALUES:
                self._limited_batteries.pop(coordinator, None)
                continue

            if assigned_power < requested_power:
                snapshot = self._snapshots.get(phase) or self.phase_snapshot(phase)
                reason = (
                    snapshot.get("reason")
                    if snapshot.get("degraded")
                    else "phase_limit"
                )
                self._record_limited_battery(
                    coordinator,
                    phase,
                    requested_power,
                    assigned_power,
                    is_charging,
                    reason or "phase_limit",
                )
            else:
                self._limited_batteries.pop(coordinator, None)

    def _cap_group_allocation(
        self,
        total: int,
        requested: dict[Any, int],
    ) -> dict[Any, int]:
        """Scale an existing plan down without changing its participating set."""
        limits = {
            coordinator: _round_down(value, self.rounding_w)
            for coordinator, value in requested.items()
        }
        capacity = sum(limits.values())
        total = min(max(0, int(total)), capacity)
        if total <= 0 or capacity <= 0:
            return {coordinator: 0 for coordinator in requested}

        allocation = {
            coordinator: _round_down(
                total * limits[coordinator] / capacity,
                self.rounding_w,
            )
            for coordinator in requested
        }
        remaining = total - sum(allocation.values())
        # Fill whole increments in the original plan order without allowing any
        # battery to exceed the power chosen by the normal distributor.
        while remaining >= self.rounding_w:
            changed = False
            for coordinator in requested:
                room = limits[coordinator] - allocation[coordinator]
                if room >= self.rounding_w and remaining >= self.rounding_w:
                    allocation[coordinator] += self.rounding_w
                    remaining -= self.rounding_w
                    changed = True
            if not changed:
                break
        return allocation

    def limit_allocation(
        self,
        requested_allocation: dict[Any, float],
        is_charging: bool,
        available_batteries: list[Any] | None = None,
    ) -> dict[Any, int]:
        """Cap protected phases and leave unassigned batteries unrestricted."""
        allocation = {coordinator: 0 for coordinator in requested_allocation}
        if not self.enabled:
            return {
                coordinator: max(0, int(power))
                for coordinator, power in requested_allocation.items()
            }

        # A battery explicitly marked Unassigned is outside this safety
        # envelope. Preserve its normal allocation so enabling phase protection
        # does not change its operation.
        for coordinator in requested_allocation:
            if not self._is_protected(coordinator):
                allocation[coordinator] = max(
                    0, int(requested_allocation[coordinator])
                )

        refreshed: set[str] = set()
        for phase in PHASE_VALUES:
            phase_request = {
                coordinator: max(0, int(power))
                for coordinator, power in requested_allocation.items()
                if self._battery_phase(coordinator) == phase
            }
            if not phase_request:
                continue

            snapshot = self.phase_snapshot(phase)
            refreshed.add(phase)
            requested_total = sum(phase_request.values())
            if snapshot["degraded"]:
                budget = self._degraded_budget(snapshot, is_charging)
            elif snapshot.get("reason") == "not_configured":
                budget = requested_total
            else:
                budget = int(
                    snapshot[
                        "charge_budget_w" if is_charging else "discharge_budget_w"
                    ]
                )
            group_alloc = self._cap_group_allocation(
                min(requested_total, budget),
                phase_request,
            )
            for coordinator, value in group_alloc.items():
                allocation[coordinator] = value
            assigned = sum(group_alloc.values())
            snapshot["requested_power_w"] = requested_total
            snapshot["assigned_power_w"] = (
                assigned if is_charging else -assigned
            )
            if assigned < requested_total:
                self._log_limit(snapshot, requested_total, assigned)

        # Three-phase batteries carry a third of their power on every phase, so
        # they get what the tightest phase leaves after the single-phase ones.
        three_phase_request = {
            coordinator: max(0, int(power))
            for coordinator, power in requested_allocation.items()
            if self._is_three_phase(coordinator)
        }
        if three_phase_request:
            # Read the phases no single-phase battery refreshed this cycle.
            for phase in PHASE_VALUES:
                if phase not in refreshed:
                    self.phase_snapshot(phase)
            requested_total = sum(three_phase_request.values())
            used = {
                phase: float(sum(
                    power
                    for coordinator, power in allocation.items()
                    if self._battery_phase(coordinator) == phase
                ))
                for phase in PHASE_VALUES
            }
            if any(self._per_phase_cap(c) is not None for c in three_phase_request):
                # One battery after the other: each fills the room the ones
                # before it left on every phase. Single-phase batteries are
                # already in ``used``: they have only one phase to go to.
                group_alloc = {}
                for coordinator, power in three_phase_request.items():
                    room = self._battery_three_phase_room(coordinator, used, is_charging)
                    value = power if room is None else min(power, int(room))
                    value = _round_down(max(0, value), self.rounding_w)
                    group_alloc[coordinator] = value
                    self._assign_three_phase_split(coordinator, value, used, is_charging)
            else:
                room = self._three_phase_room(used, is_charging)
                budget = requested_total if room is None else int(room)
                group_alloc = self._cap_group_allocation(
                    min(requested_total, budget),
                    three_phase_request,
                )
            allocation.update(group_alloc)
            assigned = sum(group_alloc.values())
            if assigned < requested_total:
                for phase in PHASE_VALUES:
                    snapshot = self._snapshots.get(phase) or {}
                    if snapshot.get("reading_a") is not None:
                        self._log_limit(
                            snapshot,
                            requested_total * THREE_PHASE_SHARE,
                            assigned * THREE_PHASE_SHARE,
                        )

        # Restore the normal plan's aggregate request using only spare capacity
        # on healthy phases. Existing selected batteries keep priority; additional
        # batteries are activated only when a capped phase left real overflow.
        remaining = _round_down(
            sum(max(0, int(power)) for power in requested_allocation.values())
            - sum(allocation.values()),
            self.rounding_w,
        )
        candidates: list[Any] = list(requested_allocation)
        for coordinator in available_batteries or []:
            if coordinator not in candidates:
                candidates.append(coordinator)
                allocation[coordinator] = 0

        for coordinator in candidates:
            if remaining < self.rounding_w:
                break
            phase = self._battery_phase(coordinator)
            if self._per_phase_cap(coordinator) is not None:
                used = {
                    p: float(sum(
                        self._phase_power(battery, power, p)
                        for battery, power in allocation.items()
                        if battery is not coordinator
                    ))
                    for p in PHASE_VALUES
                }
                room = self._battery_three_phase_room(
                    coordinator, used, is_charging, skip_degraded=True
                )
                own = allocation[coordinator]
                battery_room = _round_down(
                    self._individual_limit(coordinator, is_charging) - own,
                    self.rounding_w,
                )
                phase_room = (
                    remaining if room is None
                    else _round_down(max(0.0, room - own), self.rounding_w)
                )
                extra = min(remaining, phase_room, battery_room)
                if extra <= 0:
                    continue
                allocation[coordinator] += extra
                remaining -= extra
                self._assign_three_phase_split(
                    coordinator, allocation[coordinator], used, is_charging,
                    skip_degraded=True,
                )
                continue
            if self._is_three_phase(coordinator):
                used = {
                    p: float(sum(
                        self._phase_power(battery, power, p)
                        for battery, power in allocation.items()
                    ))
                    for p in PHASE_VALUES
                }
                room = self._three_phase_room(used, is_charging, skip_degraded=True)
                battery_room = _round_down(
                    self._individual_limit(coordinator, is_charging)
                    - allocation[coordinator],
                    self.rounding_w,
                )
                phase_room = remaining if room is None else _round_down(room, self.rounding_w)
                extra = min(remaining, phase_room, battery_room)
                if extra <= 0:
                    continue
                allocation[coordinator] += extra
                remaining -= extra
                continue
            if phase not in PHASE_VALUES:
                battery_room = _round_down(
                    self._individual_limit(coordinator, is_charging)
                    - allocation[coordinator],
                    self.rounding_w,
                )
                extra = min(remaining, battery_room)
                if extra <= 0:
                    continue
                allocation[coordinator] += extra
                remaining -= extra
                continue
            snapshot = self._snapshots.get(phase) or self.phase_snapshot(phase)
            if snapshot["degraded"]:
                continue
            assigned_on_phase = sum(
                self._phase_power(battery, power, phase)
                for battery, power in allocation.items()
            )
            if snapshot.get("reason") == "not_configured":
                phase_room = remaining
            else:
                budget = int(
                    snapshot[
                        "charge_budget_w" if is_charging else "discharge_budget_w"
                    ]
                )
                phase_room = _round_down(
                    budget - assigned_on_phase,
                    self.rounding_w,
                )
            battery_room = _round_down(
                self._individual_limit(coordinator, is_charging)
                - allocation[coordinator],
                self.rounding_w,
            )
            extra = min(remaining, phase_room, battery_room)
            if extra <= 0:
                continue
            allocation[coordinator] += extra
            remaining -= extra

        # Refresh final per-phase assigned values after overflow placement.
        for phase, snapshot in self._snapshots.items():
            if phase not in PHASE_VALUES:
                continue
            assigned = round(sum(
                self._phase_power(coordinator, power, phase)
                for coordinator, power in allocation.items()
            ))
            snapshot["assigned_power_w"] = assigned if is_charging else -assigned

        self._record_allocation_limits(
            requested_allocation,
            allocation,
            is_charging,
        )
        self._planned.update({
            coordinator: (is_charging, value)
            for coordinator, value in allocation.items()
        })
        active = [coordinator for coordinator, value in allocation.items() if value > 0]
        if self.controller is not None:
            if is_charging:
                self.controller._active_charge_batteries = active
            else:
                self.controller._active_discharge_batteries = active
        for snapshot in self._snapshots.values():
            self._log_state_change(snapshot)
        return allocation

    def _current_splits(self) -> dict[Any, tuple[bool, dict[str, float]]]:
        """This cycle's splits, or the last one while its command still runs."""
        splits = {
            coordinator: split
            for coordinator, split in self._reported_splits.items()
            if self._commanded_direction_power(coordinator, split[0]) > 0
        }
        splits.update(self._phase_splits)
        return splits

    def _commanded_direction_power(self, coordinator: Any, is_charging: bool) -> float:
        key = "commanded_charge_power" if is_charging else "commanded_discharge_power"
        try:
            return max(0.0, float(getattr(coordinator, key, 0) or 0))
        except (TypeError, ValueError):
            return 0.0

    def limit_single_command(
        self,
        coordinator: Any,
        charge_power: float,
        discharge_power: float,
    ) -> tuple[int, int]:
        """Apply the aggregate phase budget to a non-distribution command."""
        if not self.enabled or (charge_power <= 0 and discharge_power <= 0):
            return max(0, int(charge_power)), max(0, int(discharge_power))
        if charge_power > 0 and discharge_power > 0:
            return 0, 0

        is_charging = charge_power > 0
        requested = charge_power if is_charging else discharge_power
        planned = self._planned.get(coordinator)
        if (
            planned is not None
            and planned[0] == is_charging
            and abs(float(planned[1]) - float(requested)) < self.rounding_w
        ):
            return (planned[1], 0) if is_charging else (0, planned[1])

        phase = self._battery_phase(coordinator)
        if self._is_three_phase(coordinator):
            return self._limit_three_phase_command(coordinator, requested, is_charging)
        if phase not in PHASE_VALUES:
            own_limit = _round_down(
                self._individual_limit(coordinator, is_charging), self.rounding_w
            )
            allowed = _round_down(min(float(requested), own_limit), self.rounding_w)
            self._limited_batteries.pop(coordinator, None)
            return (allowed, 0) if is_charging else (0, allowed)
        snapshot = self.phase_snapshot(phase)
        own_limit = _round_down(
            self._individual_limit(coordinator, is_charging), self.rounding_w
        )
        if snapshot.get("reason") == "not_configured":
            allowed = _round_down(
                min(float(requested), own_limit),
                self.rounding_w,
            )
            self._limited_batteries.pop(coordinator, None)
            return (allowed, 0) if is_charging else (0, allowed)

        if snapshot["degraded"]:
            budget = self._degraded_budget(snapshot, is_charging)
        else:
            budget = (
                snapshot["charge_budget_w"]
                if is_charging
                else snapshot["discharge_budget_w"]
            )
        other_power = sum(
            self._phase_power(
                other, self._commanded_direction_power(other, is_charging), phase
            )
            for other in getattr(self.controller, "coordinators", []) or []
            if (
                other is not coordinator
                and not getattr(other, "battery_manual_mode_enabled", False)
            )
        )
        allowed = _round_down(
            min(float(requested), max(0.0, float(budget) - other_power), own_limit),
            self.rounding_w,
        )
        phase_available = max(0.0, float(budget) - other_power)
        if phase_available < requested:
            self._record_limited_battery(
                coordinator,
                phase,
                requested,
                allowed,
                is_charging,
                (snapshot.get("reason") or "phase_degraded")
                if snapshot["degraded"]
                else "phase_limit",
            )
            snapshot["requested_power_w"] = requested
            snapshot["assigned_power_w"] = allowed if is_charging else -allowed
            if not snapshot["degraded"]:
                # A degraded phase has no reading to quote; _log_state_change
                # already reported it.
                self._log_limit(snapshot, requested, allowed)
        else:
            self._limited_batteries.pop(coordinator, None)
        return (allowed, 0) if is_charging else (0, allowed)

    def _limit_three_phase_command(
        self,
        coordinator: Any,
        requested: float,
        is_charging: bool,
    ) -> tuple[int, int]:
        """Cap one three-phase battery's command by the tightest phase."""
        for phase in PHASE_VALUES:
            self.phase_snapshot(phase)
        used = {
            phase: sum(
                self._phase_power(
                    other, self._commanded_direction_power(other, is_charging), phase
                )
                for other in getattr(self.controller, "coordinators", []) or []
                if (
                    other is not coordinator
                    and not getattr(other, "battery_manual_mode_enabled", False)
                )
            )
            for phase in PHASE_VALUES
        }
        room = self._battery_three_phase_room(coordinator, used, is_charging)
        own_limit = _round_down(
            self._individual_limit(coordinator, is_charging), self.rounding_w
        )
        limits = [float(requested), own_limit]
        if room is not None:
            limits.append(room)
        allowed = _round_down(min(limits), self.rounding_w)
        if self._per_phase_cap(coordinator) is not None:
            self._assign_three_phase_split(coordinator, allowed, used, is_charging)
        if room is not None and room < requested:
            self._record_limited_battery(
                coordinator,
                PHASE_ALL,
                requested,
                allowed,
                is_charging,
                self._three_phase_reason(),
            )
        else:
            self._limited_batteries.pop(coordinator, None)
        return (allowed, 0) if is_charging else (0, allowed)

    def _log_state_change(self, snapshot: dict[str, Any]) -> None:
        phase = snapshot.get("phase", "?")
        signature = (
            snapshot.get("degraded"),
            snapshot.get("reason"),
            round(float(snapshot.get("assigned_power_w") or 0) / 50),
            round(float(snapshot.get("requested_power_w") or 0) / 50),
        )
        previous = self._last_log_signature.get(phase)
        if previous == signature:
            return
        self._last_log_signature[phase] = signature
        if snapshot.get("degraded"):
            age_s = snapshot.get("age_s")
            _LOGGER.warning(
                "Three-phase current protection %s degraded: sensor=%s reason=%s "
                "age=%s; charging on this phase is blocked and its discharge is "
                "held at %d W",
                PHASE_LABELS.get(phase, phase),
                snapshot.get("sensor"),
                snapshot.get("reason"),
                f"{age_s:.0f}s" if age_s is not None else "unknown",
                snapshot.get("hold_discharge_w") or 0,
            )
        elif previous and previous[0]:
            _LOGGER.info(
                "Three-phase current protection %s recovered: reading=%.1fA limit=%.1fA",
                PHASE_LABELS.get(phase, phase),
                snapshot.get("reading_a") or 0,
                snapshot.get("limit_a") or 0,
            )

    def _log_limit(
        self,
        snapshot: dict[str, Any],
        requested: float,
        allowed: float,
    ) -> None:
        phase = snapshot.get("phase", "?")
        signature = (
            round(float(snapshot.get("reading_a") or 0) * 2),
            round(float(snapshot.get("limit_a") or 0) * 2),
            round(float(requested) / 50),
            round(float(allowed) / 50),
        )
        log_key = f"limit:{phase}"
        if self._last_log_signature.get(log_key) == signature:
            return
        self._last_log_signature[log_key] = signature
        _LOGGER.info(
            "Three-phase current protection %s limit active: reading=%.1fA limit=%.1fA "
            "request=%.0fW result=%.0fW",
            PHASE_LABELS.get(phase, phase),
            snapshot.get("reading_a") or 0,
            snapshot.get("limit_a") or 0,
            requested,
            allowed,
        )

    def diagnostics(self) -> dict[str, Any]:
        """Return configuration and current per-phase safety state."""
        phases = self.all_snapshots()
        phase_batteries = {phase: [] for phase in PHASE_VALUES}
        unassigned_batteries: list[str] = []
        three_phase_batteries: list[str] = []
        coordinators = list(getattr(self.controller, "coordinators", []) or [])
        for coordinator in coordinators:
            name = str(getattr(coordinator, "name", coordinator))
            phase = self._battery_phase(coordinator)
            if phase in phase_batteries:
                phase_batteries[phase].append(name)
            elif self._is_three_phase(coordinator):
                three_phase_batteries.append(name)
                for batteries in phase_batteries.values():
                    batteries.append(name)
            else:
                unassigned_batteries.append(name)

        for phase, snapshot in phases.items():
            snapshot["batteries"] = phase_batteries.get(phase, [])

        limited_details = [
            dict(self._limited_batteries[coordinator])
            for coordinator in coordinators
            if coordinator in self._limited_batteries
        ]
        degraded_phases = [
            phase
            for phase, snapshot in phases.items()
            if snapshot.get("degraded")
            and (snapshot.get("configured") or phase_batteries.get(phase))
        ]
        # A managed EV charger is held to the phase limits without a battery there.
        has_charger = getattr(self.controller, "_ev_charging_mgr", None) is not None
        if not self.enabled:
            state = "disabled"
            limited_details = []
        elif degraded_phases:
            state = "degraded"
        elif limited_details:
            state = "limiting"
        elif not any(
            snapshot["configured"] and (phase_batteries[phase] or has_charger)
            for phase, snapshot in phases.items()
        ):
            state = "not_configured"
        else:
            state = "active"

        return {
            "state": state,
            "enabled": self.enabled,
            "protection_enabled": self.enabled,
            "meter_inverted": self.meter_inverted,
            "limited_batteries": [
                detail["battery"] for detail in limited_details
            ],
            "limited_battery_details": limited_details,
            "unassigned_batteries": unassigned_batteries,
            "three_phase_batteries": three_phase_batteries,
            "three_phase_splits": {
                str(getattr(coordinator, "name", coordinator)): {
                    "direction": "charging" if split[0] else "discharging",
                    **{phase: round(value) for phase, value in split[1].items()},
                }
                for coordinator, split in self._current_splits().items()
            },
            "degraded_phases": degraded_phases,
            "sensors": {
                PHASE_SENSOR_KEYS[phase]: self._phase_settings.get(phase, (None, 0.0))[0]
                for phase in PHASE_VALUES
            },
            "fuse_sizes_a": {
                PHASE_LIMIT_KEYS[phase]: self._phase_settings.get(phase, (None, 0.0))[1]
                for phase in PHASE_VALUES
            },
            "current_conversion": {
                "nominal_voltage_v": PHASE_NOMINAL_VOLTAGE_V,
                "battery_power_factor": PHASE_BATTERY_POWER_FACTOR,
                "watts_per_amp": PHASE_NOMINAL_VOLTAGE_V * PHASE_BATTERY_POWER_FACTOR,
            },
            "phases": phases,
            "manual_mode_warning": self._manual_warning_created,
        }

    def update_degraded_warning(self) -> None:
        """Surface a phase whose sensor has been unusable for a long while.

        A short gap is already handled by holding the discharge, but a sensor
        that stays unreadable leaves the phase running blind, and the warning
        log is not something a user ever sees.
        """
        entry_id = getattr(self.config_entry, "entry_id", "") or ""
        now = dt_util.utcnow()
        for phase in PHASE_VALUES:
            since = self._degraded_since.get(phase)
            stuck = (
                self.enabled
                and since is not None
                and (now - since).total_seconds() >= PHASE_SENSOR_DEGRADED_REPAIR_S
            )
            if stuck == (phase in self._degraded_warning_phases) and (
                stuck or phase in self._degraded_warning_cleared
            ):
                continue
            issue_id = f"three_phase_sensor_degraded_{entry_id}_{phase}"
            if stuck:
                snapshot = self._snapshots.get(phase) or {}
                ir.async_create_issue(
                    self.hass,
                    "omnibattery",
                    issue_id,
                    is_fixable=False,
                    is_persistent=True,
                    issue_domain="omnibattery",
                    severity=ir.IssueSeverity.WARNING,
                    translation_key="three_phase_sensor_degraded",
                    translation_placeholders={
                        "phase": PHASE_LABELS.get(phase, phase),
                        "sensor": str(snapshot.get("sensor") or "?"),
                        "reason": str(snapshot.get("reason") or "?"),
                    },
                )
                self._degraded_warning_phases.add(phase)
                self._degraded_warning_cleared.discard(phase)
            else:
                ir.async_delete_issue(self.hass, "omnibattery", issue_id)
                self._degraded_warning_phases.discard(phase)
                self._degraded_warning_cleared.add(phase)

    def _has_manual_time_slot(self) -> bool:
        """Return whether an enabled manual operation slot is configured."""
        data = getattr(self.config_entry, "data", {}) or {}
        slots = data.get(CONF_TIME_SLOTS, [])
        if isinstance(slots, dict):
            slots = [slots]
        if not isinstance(slots, list):
            return False
        return any(
            isinstance(slot, dict)
            and slot.get(CONF_SLOT_ENABLED, True)
            and slot.get(CONF_SLOT_MODE) == SLOT_MODE_MANUAL
            for slot in slots
        )

    def update_manual_mode_warning(self, entry_id: str, enabled: bool) -> None:
        """Expose active manual-register or manual-slot bypasses in Repairs."""
        issue_id = f"three_phase_manual_mode_{entry_id}"
        if self.enabled and (enabled or self._has_manual_time_slot()):
            ir.async_create_issue(
                self.hass,
                "omnibattery",
                issue_id,
                is_fixable=False,
                is_persistent=True,
                issue_domain="omnibattery",
                severity=ir.IssueSeverity.WARNING,
                translation_key="three_phase_manual_mode",
            )
            self._manual_warning_created = True
        else:
            ir.async_delete_issue(self.hass, "omnibattery", issue_id)
            self._manual_warning_created = False
