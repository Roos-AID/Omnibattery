"""Sessy Plus config flow: the Sessy forms with their own step ids and ceilings.

Imports only ``drivers.setup`` (through ``sessy_flow``), ``const`` and Home
Assistant. ``sessy_plus.py`` imports ``SESSY_PLUS_SETUP`` from here, so the
driver class is imported inside the functions (cycle), as in ``sessy_flow``.
"""
from __future__ import annotations

import logging
from typing import Any

import voluptuous as vol
from homeassistant.helpers.selector import (
    NumberSelector,
    NumberSelectorConfig,
    NumberSelectorMode,
    SelectSelector,
    SelectSelectorConfig,
    SelectSelectorMode,
)

from .setup import FlowKind, SetupContext
from .sessy_flow import _SessySetup

_LOGGER = logging.getLogger(__name__)

STEP_CONNECTION = "battery_connection_sessy_plus"
STEP_RECONFIGURE = "reconfigure_battery_sessy_plus"

# Three inverters of 2,500 W each (one per phase).
_SESSY_PLUS_MAX_CHARGE_POWER_W = 7500
_SESSY_PLUS_MAX_DISCHARGE_POWER_W = 7500


async def _probe(host: str, port: int, username: str, password: str) -> bool:
    from .sessy_plus import SessyPlusDriver  # local: sessy_plus.py imports this module

    _LOGGER.info("Probing Sessy Plus device at %s:%s", host, port)
    return await SessyPlusDriver.probe(host, port, username, password)


def _driver_class():
    from .sessy_plus import SessyPlusDriver  # local: sessy_plus.py imports this module

    return SessyPlusDriver


# Phase of inverter 1, 2 and 3. "auto" uses the phase each inverter reports in
# /api/v2/power/status; a fixed order overrides it when that report does not
# match the phase names of the grid meter Omnibattery protects.
CONF_INVERTER_PHASES = "sessy_plus_inverter_phases"
INVERTER_PHASES_AUTO = "auto"
INVERTER_PHASE_ORDERS = (
    "l1_l2_l3",
    "l1_l3_l2",
    "l2_l1_l3",
    "l2_l3_l1",
    "l3_l1_l2",
    "l3_l2_l1",
)


def inverter_phase_order(value: Any) -> tuple[str, str, str] | None:
    """Fixed phases of inverters 1..3 from the stored option, or None for auto."""
    if value in INVERTER_PHASE_ORDERS:
        return tuple(value.split("_"))  # type: ignore[return-value]
    return None


# Standby draw per inverter (W) that Omnibattery leaves out of the reported
# power while the inverter is idle. An idle inverter reports about 25 W that an
# external meter does not see. 0 = no compensation.
CONF_STANDBY_COMPENSATION_W = "sessy_plus_standby_compensation_w"
STANDBY_COMPENSATION_MAX_W = 100


def standby_compensation_w(value: Any) -> int:
    """Stored standby compensation per inverter in W, clamped; 0 when unset."""
    try:
        watts = int(round(float(value)))
    except (TypeError, ValueError):
        return 0
    return max(0, min(STANDBY_COMPENSATION_MAX_W, watts))


# Inverter (Sessy index 0..2) that Omnibattery leaves out of control, for
# example while it shows a fault: it gets setpoint 0 and the command is split
# over the other two. "none" = control all three.
CONF_EXCLUDED_INVERTER = "sessy_plus_excluded_inverter"
EXCLUDED_INVERTER_NONE = "none"
EXCLUDED_INVERTER_OPTIONS = ("0", "1", "2")


def excluded_inverters(value: Any) -> frozenset[int]:
    """Sessy indexes of the inverters left out of control (empty when none)."""
    if isinstance(value, int) and not isinstance(value, bool):
        value = str(value)
    if value in EXCLUDED_INVERTER_OPTIONS:
        return frozenset({int(value)})
    return frozenset()


# Power budget per inverter. The Plus is rated 2 kW per phase continuous and
# 2.5 kW per inverter for a short while. With a continuous limit set, an
# inverter may run above it for at most ``peak minutes`` and then stays at the
# continuous limit while the load lasts, until it has spent as long clearly
# below it (0 W = off).
CONF_CONTINUOUS_POWER_W = "sessy_plus_continuous_power_w"
CONTINUOUS_POWER_MIN_W = 500
CONTINUOUS_POWER_MAX_W = 2500
CONF_PEAK_MINUTES = "sessy_plus_peak_minutes"
PEAK_MINUTES_DEFAULT = 10
PEAK_MINUTES_MAX = 60


def continuous_power_w(value: Any) -> int:
    """Stored continuous limit per inverter in W; 0 (off) when unset or invalid."""
    try:
        watts = int(round(float(value)))
    except (TypeError, ValueError):
        return 0
    if watts <= 0:
        return 0
    return max(CONTINUOUS_POWER_MIN_W, min(CONTINUOUS_POWER_MAX_W, watts))


def peak_minutes(value: Any) -> int:
    """Stored peak minutes above the continuous limit, clamped; default when unset."""
    if value is None:
        return PEAK_MINUTES_DEFAULT
    try:
        minutes = int(round(float(value)))
    except (TypeError, ValueError):
        return PEAK_MINUTES_DEFAULT
    return max(0, min(PEAK_MINUTES_MAX, minutes))


class _SessyPlusSetup(_SessySetup):
    """Sessy forms plus the inverter phases, standby compensation and an excluded inverter."""

    def limits_schema(self, battery_data: dict, base_fields: dict, ctx: SetupContext) -> dict:
        fields = super().limits_schema(battery_data, base_fields, ctx)
        saved = INVERTER_PHASES_AUTO
        if ctx.kind is FlowKind.OPTIONS and ctx.battery is not None:
            saved = (ctx.battery | battery_data).get(CONF_INVERTER_PHASES, INVERTER_PHASES_AUTO)
        if saved not in INVERTER_PHASE_ORDERS:
            saved = INVERTER_PHASES_AUTO
        fields[vol.Required(CONF_INVERTER_PHASES, default=saved)] = SelectSelector(
            SelectSelectorConfig(
                options=[INVERTER_PHASES_AUTO, *INVERTER_PHASE_ORDERS],
                translation_key=CONF_INVERTER_PHASES,
                mode=SelectSelectorMode.DROPDOWN,
            )
        )
        standby = 0
        if ctx.kind is FlowKind.OPTIONS and ctx.battery is not None:
            standby = standby_compensation_w(
                (ctx.battery | battery_data).get(CONF_STANDBY_COMPENSATION_W)
            )
        fields[vol.Required(CONF_STANDBY_COMPENSATION_W, default=standby)] = NumberSelector(
            NumberSelectorConfig(
                min=0, max=STANDBY_COMPENSATION_MAX_W, step=1,
                unit_of_measurement="W", mode=NumberSelectorMode.BOX,
            )
        )
        excluded = EXCLUDED_INVERTER_NONE
        if ctx.kind is FlowKind.OPTIONS and ctx.battery is not None:
            excluded = str((ctx.battery | battery_data).get(CONF_EXCLUDED_INVERTER, EXCLUDED_INVERTER_NONE))
        if excluded not in EXCLUDED_INVERTER_OPTIONS:
            excluded = EXCLUDED_INVERTER_NONE
        fields[vol.Required(CONF_EXCLUDED_INVERTER, default=excluded)] = SelectSelector(
            SelectSelectorConfig(
                options=[EXCLUDED_INVERTER_NONE, *EXCLUDED_INVERTER_OPTIONS],
                translation_key=CONF_EXCLUDED_INVERTER,
                mode=SelectSelectorMode.DROPDOWN,
            )
        )
        continuous, peak = 0, PEAK_MINUTES_DEFAULT
        if ctx.kind is FlowKind.OPTIONS and ctx.battery is not None:
            saved_battery = ctx.battery | battery_data
            continuous = continuous_power_w(saved_battery.get(CONF_CONTINUOUS_POWER_W))
            peak = peak_minutes(saved_battery.get(CONF_PEAK_MINUTES))
        fields[vol.Required(CONF_CONTINUOUS_POWER_W, default=continuous)] = NumberSelector(
            NumberSelectorConfig(
                min=0, max=CONTINUOUS_POWER_MAX_W, step=50,
                unit_of_measurement="W", mode=NumberSelectorMode.BOX,
            )
        )
        fields[vol.Required(CONF_PEAK_MINUTES, default=peak)] = NumberSelector(
            NumberSelectorConfig(
                min=0, max=PEAK_MINUTES_MAX, step=1,
                unit_of_measurement="min", mode=NumberSelectorMode.BOX,
            )
        )
        return fields

    def finalize_limits(
        self, merged: dict, user_input: dict, battery_data: dict, ctx: SetupContext
    ) -> None:
        super().finalize_limits(merged, user_input, battery_data, ctx)
        value = user_input.get(CONF_INVERTER_PHASES, INVERTER_PHASES_AUTO)
        merged[CONF_INVERTER_PHASES] = (
            value if value in INVERTER_PHASE_ORDERS else INVERTER_PHASES_AUTO
        )
        merged[CONF_STANDBY_COMPENSATION_W] = standby_compensation_w(
            user_input.get(CONF_STANDBY_COMPENSATION_W, 0)
        )
        value = user_input.get(CONF_EXCLUDED_INVERTER, EXCLUDED_INVERTER_NONE)
        merged[CONF_EXCLUDED_INVERTER] = (
            value if value in EXCLUDED_INVERTER_OPTIONS else EXCLUDED_INVERTER_NONE
        )
        merged[CONF_CONTINUOUS_POWER_W] = continuous_power_w(user_input.get(CONF_CONTINUOUS_POWER_W, 0))
        merged[CONF_PEAK_MINUTES] = peak_minutes(user_input.get(CONF_PEAK_MINUTES))


SESSY_PLUS_SETUP = _SessyPlusSetup(
    brand="sessy_plus",
    label="Sessy Plus",
    connection_step=STEP_CONNECTION,
    reconfigure_step=STEP_RECONFIGURE,
    probe=lambda *args: _probe(*args),  # late-bound so tests can patch _probe
    driver_class=_driver_class,
    max_charge_power_w=_SESSY_PLUS_MAX_CHARGE_POWER_W,
    max_discharge_power_w=_SESSY_PLUS_MAX_DISCHARGE_POWER_W,
)
