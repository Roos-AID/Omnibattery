"""Local HTTP driver for a Sessy Plus home battery (local API V2).

The Sessy Plus (serial numbers starting with ``S``) has three integrated
inverters, one per phase, of 2,500 W each. It speaks the same local JSON API as
the Sessy dongle for the power strategy and the setpoint, but reads its
telemetry from ``/api/v2/power/status`` and has no ``/api/v1/energy/status``
(HTTP 404). Omnibattery therefore synthesises the charge and discharge energy
totals by integrating battery power.

Differences from the dongle that matter here, checked against firmware 5.3.5:

* ``sessy.state_of_charge`` is a percentage in V2 (V1: a 0..1 fraction).
* ``sessy.total_power`` replaces ``sessy.power`` (Sessy sign: positive =
  discharge). ``total_setpoint_power`` stays ``null`` under the API strategy,
  so the applied setpoint is the sum of ``inverters[].actual_setpoint_power``.
* ``solar.pv_power`` is a list with one value per phase.
* ``operating_state`` is a set of booleans instead of a ``system_state`` enum.
* ``total_power_range_start``/``_end`` give the live envelope (for example
  -6000..0 W with a nearly empty battery).

Per phase: ``POST /api/v1/power/setpoint`` also takes
``{"distributed": [{"inverter_index", "setpoint"}]}``, one setpoint per
inverter in the same Sessy sign. The driver declares ``per_phase_setpoint``, so
with three-phase current protection on, Omnibattery splits a command over the
phases by their room and sends it distributed. Without a split it sends the
plain total and the firmware divides it (small totals then land on one
inverter). Each inverter reports its phase (1..3) in the V2 status, which maps
an inverter index to L1, L2 or L3.

Energy: firmware from December 2026 serves ``/api/v2/energy/status`` with
lifetime ``import_wh`` (charge) and ``export_wh`` (discharge) per inverter and
the PV energy per phase. When the driver finds it on connect it reports
``has_energy_counters`` and reads those totals, like the dongle's
``/api/v1/energy/status``; on older firmware (HTTP 404) Omnibattery keeps
integrating battery power instead.

Power budget: with a continuous limit per inverter set (the Plus is rated
2 kW per phase continuous, 2.5 kW peak), an inverter may run above it for at
most the configured peak minutes. The driver counts that time from the
``actual_setpoint_power`` of every status read; once the budget is spent the
inverter is held at the continuous limit until it has spent as long clearly
below it (running at the limit keeps it held). Every non-zero command is then
sent ``distributed`` so each inverter gets its own cap, and
``dynamic_*_limit_w`` report the live total so the allocation follows.
``phase_limits_w`` reports the cap per phase, so with only some inverters held
the phase split moves the rest to the others. ``setpoint_exceeds_limits`` makes
the controller repeat an unchanged command once an inverter becomes held;
without it the skipped write would leave that inverter at its peak power.

Fewest inverters (option): a small command goes to one or two inverters, always
sent ``distributed``, because the conversion loss while delivering is lower with
fewer inverters running. Measured on firmware 998.1120.4 at about 740 W
discharge: 163 W lost with three inverters, 119 W with two, 61 W with one.
Charging was not measured. This is separate from standby: at setpoint 0 that
firmware already draws almost nothing. With three-phase protection on, the
phases with room are preferred; see ``inverter_selection``.
"""

from __future__ import annotations

import asyncio
import dataclasses
import logging
import time
from typing import Any, Optional

from .base import (
    DriverCapabilities,
    DriverTraits,
    ReadGroup,
    SetpointResult,
    TelemetrySnapshot,
)
import aiohttp

from .inverter_selection import InverterSelector
from .sessy import _API_STRATEGY, _HTTP_TIMEOUT, SessyLocalDriver
from .sessy_plus_flow import (
    CONF_CONTINUOUS_POWER_W,
    CONF_FEWEST_INVERTERS,
    CONF_INVERTER_PHASES,
    CONF_PEAK_MINUTES,
    SESSY_PLUS_SETUP,
    continuous_power_w,
    inverter_phase_order,
    peak_minutes,
)

_LOGGER = logging.getLogger(__name__)

_STATUS_PATH = "/api/v2/power/status"
_ENERGY_PATH = "/api/v2/energy/status"
_SYSTEM_INFO_PATH = "/api/v1/system/info"
_SERIAL_PREFIX = "S"
_INVERTER_COUNT = 3
_INVERTER_MAX_POWER_W = 2500
# Continuous rating per inverter. The inverter count is based on this and not on
# the 2,500 W peak, so choosing fewer inverters does not eat into the peak budget.
_INVERTER_RATED_POWER_W = 2000
# How long the phase limits of the last protection cycle stay valid for a
# command that arrives without a split. Long enough to bridge a few cycles, short
# enough that an old house load does not decide the phase.
_PHASE_LIMITS_MAX_AGE_S = 120.0
_MAX_CHARGE_POWER_W = _INVERTER_COUNT * _INVERTER_MAX_POWER_W
_MAX_DISCHARGE_POWER_W = _INVERTER_COUNT * _INVERTER_MAX_POWER_W

# Longest gap between two status reads counted for the power budget. After a
# longer outage it is unknown what the inverter did, so only this much counts.
_BUDGET_MAX_STEP_S = 120.0
# Below the continuous limit by at least this much counts as recovery. Without
# the margin an inverter held at the limit would earn its peak back under the
# same load and swing between peak and continuous power.
_BUDGET_RECOVERY_MARGIN_W = 100

# operating_state flag -> Omnibattery key
_PHASE_NAMES = {1: "l1", 2: "l2", 3: "l3"}
# Until a status names the phases: inverter 0 on L1, 1 on L2, 2 on L3.
_DEFAULT_INVERTER_PHASES = {0: "l1", 1: "l2", 2: "l3"}

_OPERATING_FLAGS = {
    "full": "plus_battery_full",
    "empty": "plus_battery_empty",
    "standby": "plus_standby",
    "error": "plus_error",
    "grid_directives_active": "plus_grid_directives_active",
}

SENSOR_DEFINITIONS = [
    {"key": "battery_soc", "name": "Battery SOC", "unit": "%", "device_class": "battery", "state_class": "measurement", "scale": 1, "precision": 0, "scan_interval": "medium", "enabled_by_default": True},
    {"key": "battery_power", "name": "Battery Power", "unit": "W", "device_class": "power", "state_class": "measurement", "scale": 1, "precision": 0, "scan_interval": "high", "enabled_by_default": True},
    {"key": "battery_voltage", "name": "Battery Voltage", "unit": "V", "device_class": "voltage", "state_class": "measurement", "scale": 0.001, "precision": 1, "scan_interval": "medium", "enabled_by_default": True},
    {"key": "power_setpoint", "name": "Power Setpoint", "unit": "W", "device_class": "power", "state_class": "measurement", "scale": 1, "precision": 0, "scan_interval": "medium", "enabled_by_default": False},
    {"key": "pv_power", "name": "PV Power", "unit": "W", "device_class": "power", "state_class": "measurement", "scale": 1, "precision": 0, "scan_interval": "high", "enabled_by_default": False},
    {"key": "plus_power_range_start", "name": "Power Range Start", "unit": "W", "device_class": "power", "state_class": "measurement", "scale": 1, "precision": 0, "category": "diagnostic", "scan_interval": "high", "enabled_by_default": False},
    {"key": "plus_power_range_end", "name": "Power Range End", "unit": "W", "device_class": "power", "state_class": "measurement", "scale": 1, "precision": 0, "category": "diagnostic", "scan_interval": "high", "enabled_by_default": False},
    *[
        {"key": f"plus_inverter{i}_power", "name": f"Inverter {i} Power", "unit": "W", "device_class": "power", "state_class": "measurement", "scale": 1, "precision": 0, "scan_interval": "high", "enabled_by_default": False}
        for i in range(1, _INVERTER_COUNT + 1)
    ],
    *[
        {"key": f"plus_inverter{i}_setpoint", "name": f"Inverter {i} Setpoint", "unit": "W", "device_class": "power", "state_class": "measurement", "scale": 1, "precision": 0, "category": "diagnostic", "scan_interval": "high", "enabled_by_default": False}
        for i in range(1, _INVERTER_COUNT + 1)
    ],
    {"key": "wifi_signal_strength", "name": "WiFi Signal Strength", "unit": "dBm", "device_class": "signal_strength", "state_class": "measurement", "scale": 1, "precision": 0, "icon": "mdi:wifi", "category": "diagnostic", "scan_interval": "low", "enabled_by_default": True},
    {"key": "software_version", "name": "Software Version", "data_type": "char", "icon": "mdi:ticket-confirmation-outline", "category": "diagnostic", "scan_interval": "low", "enabled_by_default": True},
]

BINARY_SENSOR_DEFINITIONS = [
    {"key": "plus_battery_full", "name": "Battery Full", "icon": "mdi:battery", "scan_interval": "high", "enabled_by_default": True},
    {"key": "plus_battery_empty", "name": "Battery Empty", "icon": "mdi:battery-outline", "scan_interval": "high", "enabled_by_default": True},
    {"key": "plus_standby", "name": "Standby", "icon": "mdi:sleep", "category": "diagnostic", "scan_interval": "high", "enabled_by_default": False},
    {"key": "plus_error", "name": "Error", "device_class": "problem", "category": "diagnostic", "scan_interval": "high", "enabled_by_default": True},
    {"key": "plus_grid_directives_active", "name": "Grid Directives Active", "category": "diagnostic", "scan_interval": "high", "enabled_by_default": False},
]

_POWER_KEYS = frozenset({
    "battery_soc",
    "battery_power",
    "battery_voltage",
    "power_setpoint",
    "pv_power",
    "plus_power_range_start",
    "plus_power_range_end",
    *(f"plus_inverter{i}_power" for i in range(1, _INVERTER_COUNT + 1)),
    *(f"plus_inverter{i}_setpoint" for i in range(1, _INVERTER_COUNT + 1)),
    *_OPERATING_FLAGS.values(),
})
_INVERTER_KEYS = frozenset(
    f"plus_inverter{i}_{kind}"
    for i in range(1, _INVERTER_COUNT + 1)
    for kind in ("power", "setpoint")
)
_DEVICE_INFO_KEYS = frozenset({"wifi_signal_strength", "software_version"})

_ENERGY_SENSOR = {"unit": "kWh", "device_class": "energy", "state_class": "total_increasing",
                  "scale": 0.001, "precision": 3, "scan_interval": "low"}
# Only defined once the firmware is found to serve /api/v2/energy/status.
ENERGY_SENSOR_DEFINITIONS = [
    {"key": "total_charging_energy", "name": "Total Charging Energy", **_ENERGY_SENSOR, "enabled_by_default": True},
    {"key": "total_discharging_energy", "name": "Total Discharging Energy", **_ENERGY_SENSOR, "enabled_by_default": True},
    *[
        {"key": f"inverter_{i}_{direction}_energy", "name": f"Inverter {i} {label} Energy",
         **_ENERGY_SENSOR, "category": "diagnostic", "enabled_by_default": False}
        for i in range(1, _INVERTER_COUNT + 1)
        for direction, label in (("charging", "Charging"), ("discharging", "Discharging"))
    ],
    *[
        {"key": f"pv_energy_l{p}", "name": f"PV Energy L{p}", **_ENERGY_SENSOR, "enabled_by_default": False}
        for p in range(1, _INVERTER_COUNT + 1)
    ],
]
_ENERGY_KEYS = frozenset(d["key"] for d in ENERGY_SENSOR_DEFINITIONS)


def _number(value: Any) -> Optional[float]:
    """A JSON number, or None for null/missing/non-numeric values (not bools)."""
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        return None
    return value


def _sum_numbers(values: Any) -> Optional[float]:
    """Sum of the numeric entries of a list; None when there are none."""
    if not isinstance(values, list):
        return None
    numbers = [n for n in (_number(v) for v in values) if n is not None]
    return sum(numbers) if numbers else None


def _applied_setpoint(sessy: dict) -> Optional[float]:
    """Setpoint the Plus is applying, in Sessy sign (positive = discharge).

    ``total_setpoint_power`` is null under the API strategy, so fall back to
    the sum of the per-inverter ``actual_setpoint_power`` values.
    """
    total = _number(sessy.get("total_setpoint_power"))
    if total is not None:
        return total
    inverters = sessy.get("inverters")
    if not isinstance(inverters, list):
        return None
    return _sum_numbers([
        inv.get("actual_setpoint_power") for inv in inverters if isinstance(inv, dict)
    ])


def _even_split(total: int, parts: int) -> list[int]:
    """``total`` in ``parts`` whole watts that differ by at most 1 W."""
    quotient, remainder = divmod(abs(int(total)), parts)
    sign = -1 if total < 0 else 1
    return [sign * (quotient + (1 if i < remainder else 0)) for i in range(parts)]


def _capped_split(total: int, caps: dict[int, int]) -> dict[int, int]:
    """``total`` over the inverters in ``caps``, evenly but never above a cap."""
    sign = -1 if total < 0 else 1
    left = min(abs(int(total)), sum(caps.values()))
    open_caps = dict(caps)
    watts: dict[int, int] = {}
    while open_caps and left > 0:
        shares = dict(zip(sorted(open_caps), _even_split(left, len(open_caps))))
        full = {i for i, share in shares.items() if share >= open_caps[i]}
        if not full:
            watts.update(shares)
            left = 0
            break
        for index in full:
            watts[index] = open_caps.pop(index)
            left -= watts[index]
    return {index: sign * watts.get(index, 0) for index in caps}


def parse_power_status(status: dict) -> dict:
    """Map a ``/api/v2/power/status`` body to Omnibattery keys (raw units)."""
    sessy = status.get("sessy") or {}
    snapshot: dict[str, Any] = {
        "battery_soc": _number(sessy.get("state_of_charge")),
        "battery_voltage": _number(sessy.get("pack_voltage")),
        "power_setpoint": _applied_setpoint(sessy),
        "pv_power": _sum_numbers((status.get("solar") or {}).get("pv_power")),
        "plus_power_range_start": _number(sessy.get("total_power_range_start")),
        "plus_power_range_end": _number(sessy.get("total_power_range_end")),
    }
    total_power = _number(sessy.get("total_power"))
    # Sessy positive = discharge; Omnibattery positive = charge.
    snapshot["battery_power"] = -total_power if total_power is not None else None

    inverters = sessy.get("inverters")
    if isinstance(inverters, list):
        for inv in inverters:
            if not isinstance(inv, dict):
                continue
            index = inv.get("index")
            if not (isinstance(index, int) and 0 <= index < _INVERTER_COUNT):
                continue
            power = _number(inv.get("power"))
            if power is not None:
                snapshot[f"plus_inverter{index + 1}_power"] = power
            setpoint = _number(inv.get("actual_setpoint_power"))
            if setpoint is not None:
                snapshot[f"plus_inverter{index + 1}_setpoint"] = setpoint

    operating = sessy.get("operating_state")
    if isinstance(operating, dict):
        for flag, key in _OPERATING_FLAGS.items():
            if isinstance(operating.get(flag), bool):
                snapshot[key] = operating[flag]
    return snapshot


def parse_energy_status(body: dict) -> dict:
    """Map a ``/api/v2/energy/status`` body to Omnibattery keys (Wh).

    ``sessy_energy.inverterN`` counts what inverter N took from the grid
    (``import_wh``, charging) and fed back (``export_wh``, discharging), like
    the dongle's ``sessy_energy`` meter; the totals are their sums.
    """
    snapshot: dict[str, Any] = {}
    sessy = body.get("sessy_energy")
    if isinstance(sessy, dict):
        charged, discharged = [], []
        for i in range(1, _INVERTER_COUNT + 1):
            meter = sessy.get(f"inverter{i}")
            if not isinstance(meter, dict):
                continue
            imported, exported = _number(meter.get("import_wh")), _number(meter.get("export_wh"))
            if imported is not None:
                snapshot[f"inverter_{i}_charging_energy"] = imported
                charged.append(imported)
            if exported is not None:
                snapshot[f"inverter_{i}_discharging_energy"] = exported
                discharged.append(exported)
        # Only a complete set: a missing inverter must not make the total drop.
        if len(charged) == _INVERTER_COUNT:
            snapshot["total_charging_energy"] = sum(charged)
        if len(discharged) == _INVERTER_COUNT:
            snapshot["total_discharging_energy"] = sum(discharged)
    solar = body.get("solar_energy")
    if isinstance(solar, dict):
        for p in range(1, _INVERTER_COUNT + 1):
            phase = solar.get(f"phase{p}")
            value = _number(phase.get("export_wh")) if isinstance(phase, dict) else None
            if value is not None:
                snapshot[f"pv_energy_l{p}"] = value
    return snapshot


def inverter_phases(status: dict) -> dict[int, str]:
    """Inverter index -> phase ("l1".."l3") as the V2 status reports it."""
    phases: dict[int, str] = {}
    inverters = (status.get("sessy") or {}).get("inverters")
    if not isinstance(inverters, list):
        return phases
    for inv in inverters:
        if not isinstance(inv, dict):
            continue
        index, phase = inv.get("index"), inv.get("phase")
        if (
            isinstance(index, int) and 0 <= index < _INVERTER_COUNT
            and not isinstance(phase, bool) and phase in _PHASE_NAMES
        ):
            phases[index] = _PHASE_NAMES[phase]
    return phases


class SessyPlusDriver(SessyLocalDriver):
    """Poll and control one Sessy Plus using its local API V2."""

    BRAND = "sessy_plus"
    SETUP = SESSY_PLUS_SETUP
    TRAITS = DriverTraits(supports_voltage_taper=False, fixed_power_envelope=True, ip_addressed=True,
                          capacity_field="required", min_soc_range=(0, 30, 5))
    LABEL = "Sessy Plus"
    MANUFACTURER = "Sessy"
    DEFAULT_MODEL = "Sessy Plus"

    @classmethod
    def from_config(cls, battery_config, context) -> "SessyPlusDriver":
        driver = super().from_config(battery_config, context)
        driver.set_inverter_phase_order(inverter_phase_order(battery_config.get(CONF_INVERTER_PHASES)))
        driver.set_power_budget(continuous_power_w(battery_config.get(CONF_CONTINUOUS_POWER_W)),
                                peak_minutes(battery_config.get(CONF_PEAK_MINUTES)))
        driver.set_fewest_inverters(battery_config.get(CONF_FEWEST_INVERTERS) is True)
        return driver

    def __init__(
        self,
        host: str,
        *,
        max_charge_power_w: int = _MAX_CHARGE_POWER_W,
        max_discharge_power_w: int = _MAX_DISCHARGE_POWER_W,
        **kwargs,
    ) -> None:
        super().__init__(host, **kwargs)
        max_charge_power_w = max(0, min(int(max_charge_power_w), _MAX_CHARGE_POWER_W))
        max_discharge_power_w = max(0, min(int(max_discharge_power_w), _MAX_DISCHARGE_POWER_W))
        self._capabilities = DriverCapabilities(False, False, False, max_charge_power_w,
            max_discharge_power_w, False, False, False,
            # No /api/v1/energy/status on the Plus: the integration integrates
            # battery power into lifetime and daily charge/discharge totals.
            has_energy_counters=False,
            has_daily_energy_counters=False,
            has_nominal_capacity=False,
            cycles_from_discharge_only=True,
            # Same standby transition timing as the dongle until measured.
            actuator_latency_s=1.5,
            readback_latency_s=65.0,
            engage_grace_s=65.0,
            per_phase_setpoint=True,
            per_phase_max_power_w=_INVERTER_MAX_POWER_W)
        self._inverter_phases: dict[int, str] = dict(_DEFAULT_INVERTER_PHASES)
        # Set from the options: phases fixed by the user win over the status.
        self._fixed_inverter_phases = False
        # Power budget: continuous W per inverter (0 = off) and peak seconds above it.
        self._continuous_w = 0
        self._peak_s = 0.0
        self._overload_s = dict.fromkeys(range(_INVERTER_COUNT), 0.0)
        self._held = dict.fromkeys(range(_INVERTER_COUNT), False)
        self._budget_tick: Optional[float] = None
        # Fewest inverters: None = off (every command over all three).
        self._selector: Optional[InverterSelector] = None
        self._selector_tick: Optional[float] = None
        self._phase_limits: Optional[tuple[float, dict[str, float]]] = None
        self._energy_counters = False
        self._read_groups = [
            ReadGroup("high", tuple(sorted(_POWER_KEYS))),
            ReadGroup("low", tuple(sorted(_DEVICE_INFO_KEYS))),
        ]

    @property
    def model_label(self) -> Optional[str]: return "Sessy Plus"
    @property
    def sensor_definitions(self) -> list[dict]:
        return SENSOR_DEFINITIONS + (ENERGY_SENSOR_DEFINITIONS if self._energy_counters else [])
    @property
    def binary_sensor_definitions(self) -> list[dict]: return BINARY_SENSOR_DEFINITIONS
    @property
    def all_definitions(self) -> list[dict]: return self.sensor_definitions + BINARY_SENSOR_DEFINITIONS

    async def connect(self) -> bool:
        connected = await super().connect()
        if connected and not self._energy_counters:
            energy = await self._probe_energy()
            if isinstance(energy, dict) and parse_energy_status(energy).keys() >= {
                "total_charging_energy", "total_discharging_energy"
            }:
                self._enable_energy_counters()
        return connected

    async def _probe_energy(self) -> Optional[dict]:
        """GET the energy endpoint once, quietly: older firmware answers 404."""
        try:
            async with self._ensure_session().get(
                self._base_url + _ENERGY_PATH, timeout=_HTTP_TIMEOUT
            ) as response:
                if response.status != 200:
                    _LOGGER.debug("Sessy Plus %s returned HTTP %s", _ENERGY_PATH, response.status)
                    return None
                body = await response.json(content_type=None)
        except (asyncio.TimeoutError, aiohttp.ClientError, ValueError) as exc:
            _LOGGER.debug("Sessy Plus %s failed: %s", _ENERGY_PATH, exc)
            return None
        return body if isinstance(body, dict) else None

    def _enable_energy_counters(self) -> None:
        """Switch from integrated power to the firmware's energy counters.

        Sticky for the driver's lifetime: the sensor platform creates its
        energy entities once, so a later reconnect must not flip it back.
        """
        self._energy_counters = True
        self._capabilities = dataclasses.replace(self._capabilities, has_energy_counters=True)
        self._read_groups = [*self._read_groups, ReadGroup("low", tuple(sorted(_ENERGY_KEYS)))]
        _LOGGER.info("Sessy Plus at %s reports energy counters; using them", self._base_url)

    async def _get_status(self) -> Optional[dict]:
        status = await self._get_json(_STATUS_PATH)
        if status:
            self._track_budget(status)
            self._track_usage(status)
        if status and not self._fixed_inverter_phases:
            phases = inverter_phases(status)
            if len(phases) == _INVERTER_COUNT and len(set(phases.values())) == _INVERTER_COUNT:
                self._inverter_phases = phases
        return status

    def set_inverter_phase_order(self, order: Optional[tuple[str, ...]]) -> None:
        """Fix the phase of inverters 1..3 (e.g. ("l3", "l2", "l1")), or None for auto.

        The Sessy reports a phase per inverter, but that number need not match
        the phase names of the grid meter the three-phase protection reads.
        """
        if order and len(order) == _INVERTER_COUNT and set(order) == set(_PHASE_NAMES.values()):
            self._inverter_phases = dict(enumerate(order))
            self._fixed_inverter_phases = True
            _LOGGER.info("Sessy Plus at %s: inverter phases fixed to %s", self._base_url, "/".join(order))
        else:
            self._fixed_inverter_phases = False

    def set_power_budget(self, continuous_w: int, peak_minutes_: int) -> None:
        """Hold each inverter at ``continuous_w`` after ``peak_minutes_`` above it (0 W = off)."""
        self._continuous_w = max(0, min(_INVERTER_MAX_POWER_W, int(continuous_w or 0)))
        self._peak_s = max(0.0, float(peak_minutes_ or 0) * 60.0)
        if self._continuous_w >= _INVERTER_MAX_POWER_W:
            self._continuous_w = 0  # the hardware ceiling already holds
        if self._continuous_w:
            _LOGGER.info("Sessy Plus at %s: %s W continuous per inverter, up to %s W for %s min",
                         self._base_url, self._continuous_w, _INVERTER_MAX_POWER_W,
                         int(self._peak_s // 60))

    def set_fewest_inverters(self, enabled: bool) -> None:
        """Carry a small command on one or two inverters instead of all three."""
        # A continuous limit below the rating also lowers the switching points, so
        # call this after ``set_power_budget``.
        rated = min(_INVERTER_RATED_POWER_W, self._continuous_w or _INVERTER_RATED_POWER_W)
        self._selector = InverterSelector(rated) if enabled else None
        self._capabilities = dataclasses.replace(self._capabilities, phase_consolidation=bool(enabled))
        if enabled:
            _LOGGER.info("Sessy Plus at %s: using as few inverters as possible", self._base_url)

    def _track_usage(self, status: dict, now: Optional[float] = None) -> None:
        """Tell the selector what each inverter has been delivering.

        Uses the applied setpoint, like the power budget: it does not ripple the
        way the measured power does, and it is exactly 0 for an idle inverter.
        """
        if self._selector is None:
            return
        now = time.monotonic() if now is None else now
        step = 0.0 if self._selector_tick is None else min(_BUDGET_MAX_STEP_S, max(0.0, now - self._selector_tick))
        self._selector_tick = now
        inverters = (status.get("sessy") or {}).get("inverters")
        if not isinstance(inverters, list):
            return
        powers = {}
        for inv in inverters:
            if isinstance(inv, dict) and inv.get("index") in range(_INVERTER_COUNT):
                setpoint = _number(inv.get("actual_setpoint_power"))
                if setpoint is not None:
                    powers[inv["index"]] = setpoint
        self._selector.note_running(powers, step, now)

    def _select_inverters(self, power_w: float, limits: dict[int, float]) -> tuple[int, ...]:
        """Inverters for ``power_w``, within their caps and ``limits``."""
        caps = self._inverter_caps()
        return self._selector.choose(
            power_w, {i: min(cap, limits.get(i, cap)) for i, cap in caps.items()}, time.monotonic())

    def preferred_phases(self, power_w: float, limits: dict[str, float]) -> Optional[tuple[str, ...]]:
        if self._selector is None or set(limits) != set(self._inverter_phases.values()):
            return None
        # Kept for a command that arrives without a split (see _selected_caps).
        self._phase_limits = (time.monotonic(), dict(limits))
        chosen = self._select_inverters(
            power_w, {i: limits[phase] for i, phase in self._inverter_phases.items()})
        return tuple(self._inverter_phases[i] for i in chosen)

    def _track_budget(self, status: dict, now: Optional[float] = None) -> None:
        """Count time above the continuous limit per inverter from its applied setpoint."""
        if not self._continuous_w or not self._peak_s:
            return  # off, or no peak allowed: the caps hold the limit
        now = time.monotonic() if now is None else now
        step = 0.0 if self._budget_tick is None else min(_BUDGET_MAX_STEP_S, max(0.0, now - self._budget_tick))
        self._budget_tick = now
        inverters = (status.get("sessy") or {}).get("inverters")
        if not isinstance(inverters, list):
            return
        for inv in inverters:
            if not isinstance(inv, dict):
                continue
            index, setpoint = inv.get("index"), _number(inv.get("actual_setpoint_power"))
            if not (isinstance(index, int) and index in self._overload_s) or setpoint is None:
                continue
            # Above the limit spends the peak budget; only clearly below it
            # (less demand) earns it back. Running at the limit, as a held
            # inverter does under a continuing load, keeps the budget as it is,
            # so a long charge stays at the continuous power.
            watts = abs(setpoint)
            if watts > self._continuous_w + _INVERTER_COUNT:
                delta = step
            elif watts < self._continuous_w - _BUDGET_RECOVERY_MARGIN_W:
                delta = -step
            else:
                delta = 0.0
            used = self._overload_s[index] + delta
            self._overload_s[index] = max(0.0, min(self._peak_s, used))
            if not self._held[index] and self._overload_s[index] >= self._peak_s:
                self._held[index] = True
                _LOGGER.info("Sessy Plus at %s: inverter %s held at %s W (peak budget spent)",
                             self._base_url, index, self._continuous_w)
            elif self._held[index] and self._overload_s[index] <= 0:
                self._held[index] = False
                _LOGGER.info("Sessy Plus at %s: inverter %s may peak again", self._base_url, index)

    def _inverter_caps(self) -> dict[int, int]:
        """Most each inverter may take now, by Sessy index."""
        caps = {}
        for index in range(_INVERTER_COUNT):
            held = self._continuous_w and (self._held[index] or not self._peak_s)
            caps[index] = self._continuous_w if held else _INVERTER_MAX_POWER_W
        return caps

    def phase_limits_w(self) -> Optional[dict[str, float]]:
        if not self._continuous_w:
            return None
        caps = self._inverter_caps()
        return {phase: float(caps[index]) for index, phase in self._inverter_phases.items()}

    def setpoint_exceeds_limits(self, data: dict) -> bool:
        if not self._continuous_w:
            return False
        for index, cap in self._inverter_caps().items():
            setpoint = _number(data.get(f"plus_inverter{index + 1}_setpoint"))
            # Same rounding margin as the budget count.
            if setpoint is not None and abs(setpoint) > cap + _INVERTER_COUNT:
                return True
        return False

    def _live_limit_w(self) -> Optional[int]:
        return sum(self._inverter_caps().values()) if self._continuous_w else None

    def dynamic_charge_limit_w(self, data: dict) -> Optional[int]:
        return self._live_limit_w()

    def dynamic_discharge_limit_w(self, data: dict) -> Optional[int]:
        return self._live_limit_w()

    def _capped_body(self, net_power_w: int, phase_split: Optional[dict[str, float]]) -> tuple[dict, dict]:
        """The ``distributed`` body and its echo under the power budget.

        A phase split is kept per inverter but cut to each cap; otherwise the
        command is split evenly over the inverters, never above their caps.
        """
        caps = self._inverter_caps()
        ceiling = sum(caps.values())
        applied = max(-min(ceiling, self._capabilities.max_discharge_power_w),
                      min(min(ceiling, self._capabilities.max_charge_power_w), int(net_power_w)))
        index_by_phase = {phase: index for index, phase in self._inverter_phases.items()}
        if phase_split and set(index_by_phase) == set(phase_split):
            watts = {}
            for phase, value in phase_split.items():
                index = index_by_phase[phase]
                watts[index] = max(-caps[index], min(caps[index], int(round(value))))
        else:
            if self._selector is not None and applied:
                caps = self._selected_caps(applied, caps)
            watts = _capped_split(applied, caps)
        entries, echo = [], {}
        for index in range(_INVERTER_COUNT):
            # Sessy positive = generation (discharge); Omnibattery positive = charge.
            setpoint = -watts.get(index, 0)
            entries.append({"inverter_index": index, "setpoint": setpoint})
            echo[f"plus_inverter{index + 1}_setpoint"] = setpoint
        return {"distributed": entries}, echo

    def _selected_caps(self, applied: int, caps: dict[int, int]) -> dict[int, int]:
        """``caps`` of the selected inverters for a command without a split.

        Limits from a recent protection cycle still count, so the choice avoids a
        phase without room. They only steer the choice: the power is then split
        up to the inverter caps, not up to these limits, and they do not record
        whether they were for charging or discharging. A command without a split
        is the exception with protection on, and the next cycle splits it again.
        """
        limits: dict[int, float] = {}
        if self._phase_limits and time.monotonic() - self._phase_limits[0] <= _PHASE_LIMITS_MAX_AGE_S:
            limits = {i: self._phase_limits[1][phase] for i, phase in self._inverter_phases.items()}
        chosen = self._select_inverters(applied, limits)
        return {index: cap for index, cap in caps.items() if index in chosen}

    def _per_phase(self, data: dict, kind: str) -> Optional[dict[str, float]]:
        """Per-inverter values from ``data`` by phase, in Omnibattery sign."""
        values: dict[str, float] = {}
        for index, phase in self._inverter_phases.items():
            value = _number(data.get(f"plus_inverter{index + 1}_{kind}"))
            if value is None:
                return None
            values[phase] = -value  # Sessy positive = discharge
        return values

    def phase_powers_w(self, data: dict) -> Optional[dict[str, float]]:
        return self._per_phase(data, "power")

    def phase_setpoints_w(self, data: dict) -> Optional[dict[str, float]]:
        return self._per_phase(data, "setpoint")

    @property
    def control_dependency_keys(self) -> frozenset:
        return frozenset({"power_setpoint", *_INVERTER_KEYS})

    async def read_telemetry(self, keys: Optional[list[str]] = None) -> TelemetrySnapshot:
        requested = set(keys) if keys is not None else set(_POWER_KEYS | _DEVICE_INFO_KEYS | (_ENERGY_KEYS if self._energy_counters else set()))
        snapshot: dict[str, Any] = {}

        if requested & _POWER_KEYS:
            status = await self._get_status()
            if status:
                snapshot.update(parse_power_status(status))

        if self._energy_counters and requested & _ENERGY_KEYS:
            energy = await self._get_json(_ENERGY_PATH)
            if energy:
                snapshot.update(parse_energy_status(energy))

        if "wifi_signal_strength" in requested:
            network = await self._get_json("/api/v1/network/status")
            wifi = network.get("wifi_sta", {}) if network else {}
            snapshot["wifi_signal_strength"] = wifi.get("rssi")

        if "software_version" in requested:
            ota = await self._get_json("/api/v1/ota/status")
            ota_self = ota.get("self", {}) if ota else {}
            installed = ota_self.get("installed_firmware", {})
            snapshot["software_version"] = installed.get("version")

        snapshot = {key: value for key, value in snapshot.items() if value is not None}
        return snapshot if keys is None else {key: value for key, value in snapshot.items() if key in keys}

    def _distributed_body(self, phase_split: dict[str, float]) -> Optional[tuple[dict, dict]]:
        """The ``distributed`` setpoint body and its telemetry echo, or None."""
        index_by_phase = {phase: index for index, phase in self._inverter_phases.items()}
        if set(index_by_phase) != set(phase_split):
            return None
        entries, echo = [], {}
        for phase, value in phase_split.items():
            watts = max(-_INVERTER_MAX_POWER_W, min(_INVERTER_MAX_POWER_W, int(round(value))))
            index = index_by_phase[phase]
            # Sessy positive = generation (discharge); Omnibattery positive = charge.
            entries.append({"inverter_index": index, "setpoint": -watts})
            echo[f"plus_inverter{index + 1}_setpoint"] = -watts
        entries.sort(key=lambda entry: entry["inverter_index"])
        return {"distributed": entries}, echo

    async def apply_setpoint(self, net_power_w: int, *, mode_hint: Optional[str] = None,
                             read_back: bool = True,
                             phase_split: Optional[dict[str, float]] = None) -> SetpointResult:
        distributed = self._distributed_body(phase_split) if phase_split and net_power_w else None
        # Either option decides per inverter, so the plain total (which lets the
        # firmware choose the inverters) is only used when both are off.
        if (self._continuous_w or self._selector) and net_power_w:
            distributed = self._capped_body(net_power_w, phase_split)
        if distributed is None:
            result = await super().apply_setpoint(net_power_w, mode_hint=mode_hint, read_back=False)
        else:
            body, echo = distributed
            applied_total = -sum(entry["setpoint"] for entry in body["distributed"])
            if not await self._post_json("/api/v1/power/active_strategy", {"strategy": _API_STRATEGY}):
                return SetpointResult(False, applied_total, False, failure_reason="strategy_write_failed")
            if not await self._post_json("/api/v1/power/setpoint", body):
                return SetpointResult(False, applied_total, False, failure_reason="setpoint_write_failed")
            result = SetpointResult(True, applied_total, False,
                                    applied={"power_setpoint": -applied_total, **echo})
        if not result.ok or not read_back:
            return result
        applied = result.net_power_w
        status = await self._get_status()
        parsed = parse_power_status(status) if status else {}
        setpoint = parsed.get("power_setpoint")
        measured = parsed.get("battery_power")
        # The per-inverter setpoints are whole watts that may not add up to the
        # requested total exactly (e.g. 1000 W split as 333 + 333 + 333).
        confirmed = setpoint is not None and abs(setpoint + applied) <= _INVERTER_COUNT
        inverter_echo = {key: parsed[key] for key in _INVERTER_KEYS if key in parsed}
        return SetpointResult(True, applied, confirmed, battery_power_w=measured,
            applied={"power_setpoint": -applied, **inverter_echo,
                     **({"battery_power": measured} if measured is not None else {})})

    async def is_sessy_plus(self) -> bool:
        """True when ``/api/v1/system/info`` reports a Sessy Plus serial (``S...``)."""
        info = await self._get_json(_SYSTEM_INFO_PATH)
        serial = str((info or {}).get("self_serial") or "").strip().upper()
        if not serial.startswith(_SERIAL_PREFIX):
            if info is not None and not self._shutting_down:
                _LOGGER.warning(
                    "Device at %s is not a Sessy Plus (serial %r); "
                    "use the Sessy brand for a Sessy dongle",
                    self._base_url, serial or None,
                )
            return False
        return True

    @classmethod
    async def probe(
        cls, host: str, port: int = 80, username: str = "", password: str = ""
    ) -> bool:
        driver = cls(host, port=port, username=username, password=password)
        try:
            return await driver.connect() and await driver.is_sessy_plus()
        finally:
            await driver.close()
