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
"""

from __future__ import annotations

import logging
from typing import Any, Optional

from .base import (
    DriverCapabilities,
    DriverTraits,
    ReadGroup,
    SetpointResult,
    TelemetrySnapshot,
)
from .sessy import _API_STRATEGY, SessyLocalDriver
from .sessy_plus_flow import SESSY_PLUS_SETUP

_LOGGER = logging.getLogger(__name__)

_STATUS_PATH = "/api/v2/power/status"
_SYSTEM_INFO_PATH = "/api/v1/system/info"
_SERIAL_PREFIX = "S"
_INVERTER_COUNT = 3
_INVERTER_MAX_POWER_W = 2500
_MAX_CHARGE_POWER_W = _INVERTER_COUNT * _INVERTER_MAX_POWER_W
_MAX_DISCHARGE_POWER_W = _INVERTER_COUNT * _INVERTER_MAX_POWER_W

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
        self._read_groups = [
            ReadGroup("high", tuple(sorted(_POWER_KEYS))),
            ReadGroup("low", tuple(sorted(_DEVICE_INFO_KEYS))),
        ]

    @property
    def model_label(self) -> Optional[str]: return "Sessy Plus"
    @property
    def sensor_definitions(self) -> list[dict]: return SENSOR_DEFINITIONS
    @property
    def binary_sensor_definitions(self) -> list[dict]: return BINARY_SENSOR_DEFINITIONS
    @property
    def all_definitions(self) -> list[dict]: return SENSOR_DEFINITIONS + BINARY_SENSOR_DEFINITIONS

    async def _get_status(self) -> Optional[dict]:
        status = await self._get_json(_STATUS_PATH)
        if status:
            phases = inverter_phases(status)
            if len(phases) == _INVERTER_COUNT and len(set(phases.values())) == _INVERTER_COUNT:
                self._inverter_phases = phases
        return status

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
        requested = set(keys) if keys is not None else set(_POWER_KEYS | _DEVICE_INFO_KEYS)
        snapshot: dict[str, Any] = {}

        if requested & _POWER_KEYS:
            status = await self._get_status()
            if status:
                snapshot.update(parse_power_status(status))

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
