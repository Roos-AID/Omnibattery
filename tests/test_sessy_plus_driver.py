"""Tests for the Sessy Plus local HTTP driver (local API V2)."""

import copy
from types import SimpleNamespace
from unittest.mock import AsyncMock, MagicMock

import pytest
from homeassistant.const import CONF_PASSWORD, CONF_USERNAME
from homeassistant.helpers.update_coordinator import DataUpdateCoordinator

from custom_components.omnibattery.config_flow import (
    MarstekVenusConfigFlow,
    OptionsFlowHandler,
)
from custom_components.omnibattery.drivers import registry
from custom_components.omnibattery.drivers.sessy import SessyLocalDriver
from custom_components.omnibattery.drivers.sessy_plus import (
    SessyPlusDriver,
    parse_energy_status,
    parse_power_status,
)
from custom_components.omnibattery.infra.coordinator import (
    MarstekVenusDataUpdateCoordinator,
)

# /api/v2/power/status as read from a Sessy Plus (firmware 5.3.5) charging at 3 kW.
V2_STATUS = {
    "status": "ok",
    "sessy": {
        "state_of_charge": 4,
        "pack_voltage": 160463,
        "operating_state": {
            "initialising": False, "error": False, "standby": False, "empty": False,
            "full": False, "grid_directives_active": False, "battery_recovery": False,
            "battery_dead": False,
        },
        "total_power": -3013,
        "external_power": 0,
        "total_power_range_start": -6000,
        "total_power_range_end": 0,
        "total_setpoint_power": None,
        "override_setpoint": None,
        "inverters": [
            {"index": 0, "power": -1003, "current": -4286, "phase": 1, "actual_setpoint_power": -1000,
             "strategy_setpoint_power": -1000, "power_range_start": -2500, "power_range_end": 2500},
            {"index": 1, "power": -1005, "current": -4271, "phase": 2, "actual_setpoint_power": -1000,
             "strategy_setpoint_power": -1000, "power_range_start": -2500, "power_range_end": 2500},
            {"index": 2, "power": -1005, "current": -4201, "phase": 3, "actual_setpoint_power": -1000,
             "strategy_setpoint_power": -1000, "power_range_start": -2500, "power_range_end": 2500},
        ],
    },
    "grid": {"phase_voltage": [233234, 229440, 229801], "frequency": 50014},
    "solar": {"pv_power": [120, 0, 30], "pv_current": [0, 0, 0]},
}


class _Response:
    def __init__(self, status=200, data=None):
        self.status = status
        self._data = data if data is not None else {}

    async def json(self, content_type=None):
        return self._data

    async def read(self):
        return b"{}"


class _Context:
    def __init__(self, response): self.response = response
    async def __aenter__(self): return self.response
    async def __aexit__(self, *args): return False


def _session(*responses):
    session = MagicMock()
    session.closed = False
    session.get.side_effect = [_Context(_Response(status, data)) for status, data in responses]
    session.post.return_value = _Context(_Response(200))
    return session


def _with_setpoints(*values):
    status = copy.deepcopy(V2_STATUS)
    for inverter, value in zip(status["sessy"]["inverters"], values):
        inverter["actual_setpoint_power"] = value
    return status


def test_parse_maps_v2_status_to_omnibattery_keys_and_sign():
    parsed = parse_power_status(V2_STATUS)
    assert parsed["battery_soc"] == 4  # V2 reports percent, not a fraction
    assert parsed["battery_power"] == 3013  # Omnibattery positive = charging
    assert parsed["battery_voltage"] == 160463
    assert parsed["power_setpoint"] == -3000  # sum of the inverter setpoints
    assert parsed["pv_power"] == 150
    assert parsed["plus_power_range_start"] == -6000
    assert parsed["plus_power_range_end"] == 0
    assert parsed["plus_inverter1_power"] == -1003
    assert parsed["plus_inverter3_power"] == -1005
    assert parsed["plus_battery_full"] is False
    assert parsed["plus_error"] is False


def test_parse_prefers_total_setpoint_and_tolerates_missing_fields():
    assert parse_power_status({"sessy": {"total_setpoint_power": 500}})["power_setpoint"] == 500
    parsed = parse_power_status({"sessy": {}})
    assert all(value is None for value in parsed.values())
    assert parse_power_status({})["battery_power"] is None


@pytest.mark.asyncio
async def test_telemetry_reads_v2_status_and_skips_energy_endpoint():
    session = _session(
        (200, V2_STATUS),
        (200, {"wifi_sta": {"rssi": -58}}),
        (200, {"self": {"installed_firmware": {"version": "5.3.5"}}}),
    )
    snapshot = await SessyPlusDriver("plus.local", session=session).read_telemetry()

    urls = [call.args[0] for call in session.get.call_args_list]
    assert urls == [
        "http://plus.local/api/v2/power/status",
        "http://plus.local/api/v1/network/status",
        "http://plus.local/api/v1/ota/status",
    ]
    assert not any("energy" in url for url in urls)
    assert snapshot["battery_soc"] == 4
    assert snapshot["battery_power"] == 3013
    assert snapshot["plus_battery_empty"] is False
    assert snapshot["wifi_signal_strength"] == -58
    assert snapshot["software_version"] == "5.3.5"
    assert "total_charging_energy" not in snapshot


def test_capabilities_use_synthetic_energy_and_plus_envelope():
    caps = SessyPlusDriver("plus.local").capabilities
    assert caps.has_energy_counters is False
    assert caps.has_daily_energy_counters is False
    assert caps.has_nominal_capacity is False
    assert caps.cycles_from_discharge_only is True
    assert caps.max_charge_power_w == 7500
    assert caps.max_discharge_power_w == 7500

    clamped = SessyPlusDriver("plus.local", max_charge_power_w=9000, max_discharge_power_w=4000)
    assert clamped.capabilities.max_charge_power_w == 7500
    assert clamped.capabilities.max_discharge_power_w == 4000


def test_dongle_driver_is_unchanged():
    caps = SessyLocalDriver("sessy.local").capabilities
    assert caps.has_energy_counters is True
    assert caps.max_charge_power_w == 2200
    assert caps.max_discharge_power_w == 1700


@pytest.mark.asyncio
async def test_setpoint_selects_api_strategy_and_inverts_sign_above_dongle_limit():
    session = _session()
    result = await SessyPlusDriver("plus.local", session=session).apply_setpoint(4500, read_back=False)
    assert result.ok and result.net_power_w == 4500
    assert session.post.call_args_list[0].kwargs["json"] == {"strategy": "POWER_STRATEGY_API"}
    assert session.post.call_args_list[1].kwargs["json"] == {"setpoint": -4500}


@pytest.mark.asyncio
async def test_setpoint_confirms_against_sum_of_inverter_setpoints():
    session = _session((200, V2_STATUS))
    result = await SessyPlusDriver("plus.local", session=session).apply_setpoint(3000)
    assert result.confirmed is True
    assert result.battery_power_w == 3013
    assert session.get.call_args_list[0].args[0] == "http://plus.local/api/v2/power/status"


@pytest.mark.asyncio
async def test_setpoint_confirmation_tolerates_per_inverter_rounding():
    session = _session((200, _with_setpoints(-333, -333, -333)))
    result = await SessyPlusDriver("plus.local", session=session).apply_setpoint(1000)
    assert result.confirmed is True

    session = _session((200, _with_setpoints(0, 0, 0)))
    result = await SessyPlusDriver("plus.local", session=session).apply_setpoint(1000)
    assert result.ok is True and result.confirmed is False


def test_control_readback_uses_inverse_sessy_sign():
    driver = SessyPlusDriver("plus.local", session=MagicMock(closed=False))
    assert driver.net_power_from_data({"power_setpoint": -3000}) == 3000


@pytest.mark.asyncio
async def test_probe_accepts_only_a_plus_serial(monkeypatch):
    async def run(serial):
        session = _session(
            (200, {"strategy": "POWER_STRATEGY_NOM"}),
            (200, V2_STATUS),
            (404, None),
            (200, {"self_serial": serial}),
        )
        original_init = SessyPlusDriver.__init__

        def init(self, host, **kwargs):
            original_init(self, host, session=session, **kwargs)

        monkeypatch.setattr(SessyPlusDriver, "__init__", init)
        try:
            return await SessyPlusDriver.probe("plus.local", 80, "user", "pw")
        finally:
            monkeypatch.setattr(SessyPlusDriver, "__init__", original_init)

    assert await run("S0123456") is True
    assert await run("s0123456") is True
    assert await run("A0123456") is False
    assert await run("") is False


def test_registered_as_its_own_brand():
    assert registry.DRIVERS["sessy_plus"] is SessyPlusDriver
    assert registry.DRIVERS["sessy"] is SessyLocalDriver
    assert SessyPlusDriver.LABEL == "Sessy Plus"
    assert SessyPlusDriver.SETUP is not SessyLocalDriver.SETUP
    assert SessyPlusDriver.SETUP.power_ceilings({}) == (7500, 7500)
    assert SessyLocalDriver.SETUP.power_ceilings({}) == (2200, 1700)
    keys = {d["key"] for d in SessyPlusDriver("plus.local").all_definitions}
    assert {"plus_battery_full", "plus_inverter2_power", "battery_soc"} <= keys
    assert "total_charging_energy" not in keys


def test_coordinator_builds_with_plus_envelope(monkeypatch):
    monkeypatch.setattr(DataUpdateCoordinator, "__init__", lambda *_args, **_kwargs: None)
    coordinator = MarstekVenusDataUpdateCoordinator(
        MagicMock(),
        {
            "name": "Sessy Plus", "host": "plus.local", "port": 80, "brand": "sessy_plus",
            "username": "user", "password": "pw",
            "max_charge_power": 9000, "max_discharge_power": 6000,
            "max_soc": 100, "min_soc": 5,
        },
        "sensor.grid_power",
    )
    assert isinstance(coordinator.driver, SessyPlusDriver)
    assert coordinator.max_charge_power == 7500
    assert coordinator.max_discharge_power == 6000
    assert coordinator.capabilities.has_energy_counters is False


@pytest.mark.asyncio
async def test_config_flow_limits_offer_plus_ceilings_and_capacity():
    flow = MarstekVenusConfigFlow()
    flow.config_data = {"num_batteries": 1}
    flow._current_battery_data = {"brand": "sessy_plus"}

    form = await flow.async_step_battery_limits()
    fields = {marker.schema: selector for marker, selector in form["data_schema"].schema.items()}
    assert "battery_capacity_kwh" in fields
    assert fields["max_charge_power"].config["max"] == 7500
    assert fields["max_discharge_power"].config["max"] == 7500
    assert fields["min_soc"].config["max"] == 30


@pytest.mark.asyncio
async def test_options_flow_offers_and_configures_sessy_plus(monkeypatch):
    entry = SimpleNamespace(entry_id="test-entry", data={"batteries": []})
    flow = OptionsFlowHandler(entry)
    flow.hass = SimpleNamespace(
        config_entries=SimpleNamespace(
            async_get_known_entry=lambda entry_id: entry if entry_id == entry.entry_id else None
        )
    )
    flow.handler = entry.entry_id

    form = await flow.async_step_battery_brand()
    selector = next(iter(form["data_schema"].schema.values()))
    options = {option["value"]: option["label"] for option in selector.config["options"]}
    assert options["sessy_plus"] == "Sessy Plus"
    assert options["sessy"] == "Sessy"

    form = await flow.async_step_battery_brand({"brand": "sessy_plus"})
    assert form["step_id"] == "battery_connection_sessy_plus"

    probe = AsyncMock(return_value=True)
    monkeypatch.setattr(SessyPlusDriver, "probe", probe)
    flow.async_step_battery_limits = AsyncMock(return_value={"type": "form"})
    result = await flow.async_step_battery_connection_sessy_plus(
        {"name": "Sessy Plus", "host": "10.0.0.2", "port": 80,
         CONF_USERNAME: "S0123456", CONF_PASSWORD: "secret"}
    )
    assert result == {"type": "form"}
    probe.assert_awaited_once_with("10.0.0.2", 80, "S0123456", "secret")
    assert flow._current_battery_data["brand"] == "sessy_plus"


@pytest.mark.asyncio
async def test_options_flow_rejects_a_failed_plus_probe(monkeypatch):
    entry = SimpleNamespace(entry_id="test-entry", data={"batteries": []})
    flow = OptionsFlowHandler(entry)
    flow.hass = SimpleNamespace(
        config_entries=SimpleNamespace(
            async_get_known_entry=lambda entry_id: entry if entry_id == entry.entry_id else None
        )
    )
    flow.handler = entry.entry_id
    await flow.async_step_battery_brand({"brand": "sessy_plus"})
    monkeypatch.setattr(SessyPlusDriver, "probe", AsyncMock(return_value=False))
    form = await flow.async_step_battery_connection_sessy_plus(
        {"name": "Sessy Plus", "host": "10.0.0.2", "port": 80,
         CONF_USERNAME: "A0123456", CONF_PASSWORD: "secret"}
    )
    assert form["step_id"] == "battery_connection_sessy_plus"
    assert form["errors"] == {"base": "cannot_connect"}


# --------------------------------------------------------------------------- #
# Per-phase (distributed) setpoint
# --------------------------------------------------------------------------- #

def test_capabilities_declare_a_setpoint_per_phase():
    caps = SessyPlusDriver("plus.local", session=MagicMock(closed=False)).capabilities
    assert caps.per_phase_setpoint is True
    assert caps.per_phase_max_power_w == 2500
    dongle = SessyLocalDriver("sessy.local", session=MagicMock(closed=False)).capabilities
    assert dongle.per_phase_setpoint is False


@pytest.mark.asyncio
async def test_phase_split_is_sent_as_distributed_setpoint_in_sessy_sign():
    session = _session()
    driver = SessyPlusDriver("plus.local", session=session)
    result = await driver.apply_setpoint(
        4000, read_back=False, phase_split={"l1": 2500, "l2": 1000, "l3": 500}
    )
    assert result.ok and result.net_power_w == 4000
    assert session.post.call_args_list[0].kwargs["json"] == {"strategy": "POWER_STRATEGY_API"}
    assert session.post.call_args_list[1].kwargs["json"] == {"distributed": [
        {"inverter_index": 0, "setpoint": -2500},
        {"inverter_index": 1, "setpoint": -1000},
        {"inverter_index": 2, "setpoint": -500},
    ]}
    assert result.applied["power_setpoint"] == -4000
    assert result.applied["plus_inverter3_setpoint"] == -500


@pytest.mark.asyncio
async def test_distributed_setpoint_follows_the_reported_inverter_phases():
    status = copy.deepcopy(V2_STATUS)
    # Wired the other way round: inverter 0 on L3, inverter 2 on L1.
    status["sessy"]["inverters"][0]["phase"] = 3
    status["sessy"]["inverters"][2]["phase"] = 1
    session = _session((200, status))
    driver = SessyPlusDriver("plus.local", session=session)
    await driver.read_telemetry(["battery_power"])

    await driver.apply_setpoint(
        -1500, read_back=False, phase_split={"l1": -1000, "l2": -500, "l3": 0}
    )
    body = session.post.call_args_list[1].kwargs["json"]
    assert body == {"distributed": [
        {"inverter_index": 0, "setpoint": 0},
        {"inverter_index": 1, "setpoint": 500},
        {"inverter_index": 2, "setpoint": 1000},
    ]}


@pytest.mark.asyncio
async def test_without_a_split_the_plain_total_is_sent():
    session = _session()
    await SessyPlusDriver("plus.local", session=session).apply_setpoint(
        0, read_back=False, phase_split={"l1": 100, "l2": 100, "l3": 100}
    )
    assert session.post.call_args_list[1].kwargs["json"] == {"setpoint": 0}


def test_per_phase_power_and_setpoints_in_omnibattery_sign():
    driver = SessyPlusDriver("plus.local", session=MagicMock(closed=False))
    data = parse_power_status(V2_STATUS)
    assert driver.phase_powers_w(data) == {"l1": 1003, "l2": 1005, "l3": 1005}
    assert driver.phase_setpoints_w(data) == {"l1": 1000, "l2": 1000, "l3": 1000}
    assert driver.phase_setpoints_w({}) is None
    assert "plus_inverter1_setpoint" in driver.control_dependency_keys


# --------------------------------------------------------------------------- #
# Energy counters (/api/v2/energy/status, firmware from December 2026)
# --------------------------------------------------------------------------- #

V2_ENERGY = {
    "status": "ok",
    "solar_energy": {
        "phase1": {"import_wh": 0, "export_wh": 6486},
        "phase2": {"import_wh": 0, "export_wh": 0},
        "phase3": {"import_wh": 0, "export_wh": 0},
    },
    "backup_energy": {f"phase{p}": {"import_wh": 0, "export_wh": 0} for p in (1, 2, 3)},
    "sessy_energy": {
        "inverter1": {"import_wh": 13053, "export_wh": 9333},
        "inverter2": {"import_wh": 8822, "export_wh": 8053},
        "inverter3": {"import_wh": 18246, "export_wh": 9922},
    },
}


def test_energy_status_sums_the_inverter_meters():
    parsed = parse_energy_status(V2_ENERGY)
    assert parsed["total_charging_energy"] == 13053 + 8822 + 18246
    assert parsed["total_discharging_energy"] == 9333 + 8053 + 9922
    assert parsed["inverter_2_charging_energy"] == 8822
    assert parsed["inverter_3_discharging_energy"] == 9922
    assert parsed["pv_energy_l1"] == 6486


def test_energy_total_is_left_out_when_an_inverter_is_missing():
    body = copy.deepcopy(V2_ENERGY)
    del body["sessy_energy"]["inverter2"]
    parsed = parse_energy_status(body)
    assert "total_charging_energy" not in parsed
    assert parsed["inverter_1_charging_energy"] == 13053


def _connecting_driver(energy_response):
    session = _session(
        (200, {"strategy": "POWER_STRATEGY_API"}),
        (200, V2_STATUS),
        energy_response,
    )
    return SessyPlusDriver("plus.local", session=session, username="u", password="p"), session


@pytest.mark.asyncio
async def test_connect_switches_to_firmware_energy_counters():
    driver, session = _connecting_driver((200, V2_ENERGY))
    assert driver.capabilities.has_energy_counters is False

    assert await driver.connect() is True

    assert driver.capabilities.has_energy_counters is True
    assert driver.capabilities.per_phase_setpoint is True  # the rest is kept
    keys = {d["key"] for d in driver.sensor_definitions}
    assert {"total_charging_energy", "inverter_1_charging_energy", "pv_energy_l3"} <= keys
    assert any("total_charging_energy" in group.keys for group in driver.read_groups)

    session.get.side_effect = [_Context(_Response(200, V2_ENERGY))]
    snapshot = await driver.read_telemetry(["total_charging_energy", "total_discharging_energy"])
    assert snapshot == {"total_charging_energy": 40121, "total_discharging_energy": 27308}


@pytest.mark.asyncio
async def test_older_firmware_keeps_integrating_power():
    driver, _ = _connecting_driver((404, None))

    assert await driver.connect() is True

    assert driver.capabilities.has_energy_counters is False
    assert "total_charging_energy" not in {d["key"] for d in driver.sensor_definitions}


@pytest.mark.asyncio
async def test_fixed_inverter_phases_win_over_the_reported_phases():
    # The Sessy reports inverter 0 on phase 1, but the grid meter sees it on L3.
    session = _session((200, copy.deepcopy(V2_STATUS)))
    driver = SessyPlusDriver("plus.local", session=session)
    driver.set_inverter_phase_order(("l3", "l2", "l1"))
    await driver.read_telemetry(["battery_power"])

    await driver.apply_setpoint(
        -1500, read_back=False, phase_split={"l1": -1000, "l2": -500, "l3": 0}
    )
    assert session.post.call_args_list[1].kwargs["json"] == {"distributed": [
        {"inverter_index": 0, "setpoint": 0},
        {"inverter_index": 1, "setpoint": 500},
        {"inverter_index": 2, "setpoint": 1000},
    ]}
    data = {"plus_inverter1_power": -300, "plus_inverter2_power": -200, "plus_inverter3_power": -100}
    assert driver.phase_powers_w(data) == {"l3": 300, "l2": 200, "l1": 100}


def test_inverter_phase_option_is_read_from_the_battery_config():
    context = SimpleNamespace(max_charge_power_w=7500, max_discharge_power_w=7500)
    config = {"host": "plus.local", "port": 80, "sessy_plus_inverter_phases": "l3_l2_l1"}
    driver = SessyPlusDriver.from_config(config, context)
    assert driver._inverter_phases == {0: "l3", 1: "l2", 2: "l1"}
    assert driver._fixed_inverter_phases is True

    auto = SessyPlusDriver.from_config({**config, "sessy_plus_inverter_phases": "auto"}, context)
    assert auto._fixed_inverter_phases is False
    assert auto._inverter_phases == {0: "l1", 1: "l2", 2: "l3"}


@pytest.mark.asyncio
async def test_limits_step_offers_the_inverter_phase_order():
    flow = MarstekVenusConfigFlow()
    flow.config_data = {"num_batteries": 1}
    flow._current_battery_data = {"brand": "sessy_plus"}

    form = await flow.async_step_battery_limits()
    fields = {marker.schema: (marker, selector) for marker, selector in form["data_schema"].schema.items()}
    marker, selector = fields["sessy_plus_inverter_phases"]
    assert marker.default() == "auto"
    assert "l3_l2_l1" in selector.config["options"]


def _idle_status(*powers):
    status = _with_setpoints(0, 0, 0)
    status["sessy"]["total_power"] = sum(powers)
    for inverter, power in zip(status["sessy"]["inverters"], powers):
        inverter["power"] = power
    return status


def test_standby_compensation_removes_idle_draw_per_inverter():
    # Idle Plus as read on a real install: each inverter reports ~25 W of draw
    # while the external meter on its phase sees next to nothing.
    status = _idle_status(-26, -25, -24)
    assert parse_power_status(status)["battery_power"] == 75  # unchanged without compensation

    parsed = parse_power_status(status, 25)
    assert parsed["plus_inverter1_power"] == -1
    assert parsed["plus_inverter2_power"] == 0
    assert parsed["plus_inverter3_power"] == 0  # never past 0 W
    assert parsed["battery_power"] == 1


def test_standby_compensation_leaves_active_inverters_alone():
    status = copy.deepcopy(V2_STATUS)  # charging 1,000 W per inverter
    assert parse_power_status(status, 25) == parse_power_status(status)

    mixed = _idle_status(-1003, -25, -24)
    mixed["sessy"]["inverters"][0]["actual_setpoint_power"] = -1000
    parsed = parse_power_status(mixed, 25)
    assert parsed["plus_inverter1_power"] == -1003
    assert parsed["battery_power"] == 1003

    # An idle inverter that reports a small discharge is not touched either.
    assert parse_power_status(_idle_status(10, -25, -25), 25)["plus_inverter1_power"] == 10


@pytest.mark.asyncio
async def test_driver_applies_standby_compensation_to_telemetry_and_phases():
    session = _session((200, _idle_status(-26, -25, -24)))
    driver = SessyPlusDriver("plus.local", session=session)
    driver.set_standby_compensation(25)
    data = await driver.read_telemetry(["battery_power", "plus_inverter1_power"])
    assert data["battery_power"] == 1
    assert data["plus_inverter1_power"] == -1


def test_standby_compensation_option_is_read_from_the_battery_config():
    context = SimpleNamespace(max_charge_power_w=7500, max_discharge_power_w=7500)
    config = {"host": "plus.local", "port": 80, "sessy_plus_standby_compensation_w": 25}
    assert SessyPlusDriver.from_config(config, context)._standby_w == 25
    assert SessyPlusDriver.from_config({"host": "plus.local", "port": 80}, context)._standby_w == 0
    assert SessyPlusDriver.from_config({**config, "sessy_plus_standby_compensation_w": "x"}, context)._standby_w == 0


@pytest.mark.asyncio
async def test_limits_step_offers_the_standby_compensation():
    flow = MarstekVenusConfigFlow()
    flow.config_data = {"num_batteries": 1}
    flow._current_battery_data = {"brand": "sessy_plus"}

    form = await flow.async_step_battery_limits()
    fields = {marker.schema: (marker, selector) for marker, selector in form["data_schema"].schema.items()}
    marker, selector = fields["sessy_plus_standby_compensation_w"]
    assert marker.default() == 0
    assert selector.config["max"] == 100


def _excluding_driver(session, *indexes):
    driver = SessyPlusDriver("plus.local", session=session)
    driver.set_excluded_inverters(frozenset(indexes))
    return driver


def test_excluded_inverter_shrinks_the_envelope_and_drops_per_phase_control():
    caps = _excluding_driver(MagicMock(closed=False), 2).capabilities
    assert caps.max_charge_power_w == 5000
    assert caps.max_discharge_power_w == 5000
    assert caps.per_phase_setpoint is False
    # Excluding every inverter is refused: all three stay controlled.
    caps = _excluding_driver(MagicMock(closed=False), 0, 1, 2).capabilities
    assert caps.max_charge_power_w == 7500 and caps.per_phase_setpoint is True


@pytest.mark.asyncio
async def test_excluded_inverter_gets_zero_and_the_rest_share_the_command():
    session = _session()
    driver = _excluding_driver(session, 2)
    result = await driver.apply_setpoint(3001, read_back=False)
    assert result.ok and result.net_power_w == 3001
    assert session.post.call_args_list[1].kwargs["json"] == {"distributed": [
        {"inverter_index": 0, "setpoint": -1501},
        {"inverter_index": 1, "setpoint": -1500},
        {"inverter_index": 2, "setpoint": 0},
    ]}
    assert result.applied["plus_inverter3_setpoint"] == 0


@pytest.mark.asyncio
async def test_excluded_inverter_caps_the_command_and_ignores_a_phase_split():
    session = _session()
    driver = _excluding_driver(session, 0)
    result = await driver.apply_setpoint(
        -7000, read_back=False, phase_split={"l1": -2500, "l2": -2500, "l3": -2000}
    )
    assert result.net_power_w == -5000
    assert session.post.call_args_list[1].kwargs["json"] == {"distributed": [
        {"inverter_index": 0, "setpoint": 0},
        {"inverter_index": 1, "setpoint": 2500},
        {"inverter_index": 2, "setpoint": 2500},
    ]}


@pytest.mark.asyncio
async def test_excluded_inverter_idle_command_stays_a_plain_zero():
    session = _session()
    await _excluding_driver(session, 2).apply_setpoint(0, read_back=False)
    assert session.post.call_args_list[1].kwargs["json"] == {"setpoint": 0}


@pytest.mark.asyncio
async def test_excluded_inverter_read_back_confirms_the_two_inverter_total():
    session = _session((200, _with_setpoints(-1000, -1000, 0)))
    result = await _excluding_driver(session, 2).apply_setpoint(2000)
    assert result.confirmed is True


def test_excluded_inverter_option_is_read_from_the_battery_config():
    context = SimpleNamespace(max_charge_power_w=7500, max_discharge_power_w=7500)
    config = {"host": "plus.local", "port": 80, "sessy_plus_excluded_inverter": "2"}
    assert SessyPlusDriver.from_config(config, context)._excluded == {2}
    assert SessyPlusDriver.from_config({**config, "sessy_plus_excluded_inverter": "none"}, context)._excluded == frozenset()
    assert SessyPlusDriver.from_config({"host": "plus.local", "port": 80}, context)._excluded == frozenset()


@pytest.mark.asyncio
async def test_limits_step_offers_the_excluded_inverter():
    flow = MarstekVenusConfigFlow()
    flow.config_data = {"num_batteries": 1}
    flow._current_battery_data = {"brand": "sessy_plus"}

    form = await flow.async_step_battery_limits()
    fields = {marker.schema: (marker, selector) for marker, selector in form["data_schema"].schema.items()}
    marker, selector = fields["sessy_plus_excluded_inverter"]
    assert marker.default() == "none"
    assert selector.config["options"] == ["none", "0", "1", "2"]


def _budget_driver(session, continuous=2000, minutes=10, excluded=()):
    driver = SessyPlusDriver("plus.local", session=session)
    driver.set_excluded_inverters(frozenset(excluded))
    driver.set_power_budget(continuous, minutes)
    return driver


def test_capped_split_fills_evenly_up_to_each_cap():
    from custom_components.omnibattery.drivers.sessy_plus import _capped_split
    assert _capped_split(4500, {0: 2500, 1: 2500, 2: 2000}) == {0: 1500, 1: 1500, 2: 1500}
    assert _capped_split(6500, {0: 2500, 1: 2500, 2: 1000}) == {0: 2500, 1: 2500, 2: 1000}
    assert _capped_split(-5000, {0: 2000, 1: 2500}) == {0: -2000, 1: -2500}
    assert _capped_split(9000, {0: 2000, 2: 2000}) == {0: 2000, 2: 2000}


def test_power_budget_off_by_default_and_at_the_hardware_ceiling():
    driver = SessyPlusDriver("plus.local", session=MagicMock(closed=False))
    assert driver.dynamic_charge_limit_w({}) is None
    driver.set_power_budget(2500, 10)
    assert driver.dynamic_discharge_limit_w({}) is None


@pytest.mark.asyncio
async def test_power_budget_allows_a_peak_then_holds_the_continuous_limit():
    driver = _budget_driver(MagicMock(closed=False), excluded=(2,))
    assert driver.dynamic_charge_limit_w({}) == 5000
    peak = _with_setpoints(-2500, -2500, 0)
    driver._track_budget(peak, now=0.0)
    for minute in range(1, 10):
        driver._track_budget(peak, now=minute * 60.0)
    assert driver.dynamic_charge_limit_w({}) == 5000  # 9 min spent
    driver._track_budget(peak, now=600.0)
    assert driver.dynamic_charge_limit_w({}) == 4000  # budget spent: 2 x 2000 W
    # A continuing load at the limit keeps the inverters held, however long.
    at_limit = _with_setpoints(-2000, -1950, 0)
    for t in range(660, 4200, 60):
        driver._track_budget(at_limit, now=float(t))
    assert driver.dynamic_charge_limit_w({}) == 4000
    # Only as long clearly below the limit earns the peak back.
    lower = _with_setpoints(-1500, -1500, 0)
    for t in range(4200, 4740, 60):  # last tick at the limit was 4140
        driver._track_budget(lower, now=float(t))
    assert driver.dynamic_charge_limit_w({}) == 4000  # 540 s below: not yet
    driver._track_budget(lower, now=4740.0)
    assert driver.dynamic_charge_limit_w({}) == 5000


@pytest.mark.asyncio
async def test_power_budget_caps_the_sent_setpoint_per_inverter():
    session = _session()
    driver = _budget_driver(session)
    driver._held[1] = True
    result = await driver.apply_setpoint(7500, read_back=False)
    assert result.net_power_w == 7000
    assert session.post.call_args_list[1].kwargs["json"] == {"distributed": [
        {"inverter_index": 0, "setpoint": -2500},
        {"inverter_index": 1, "setpoint": -2000},
        {"inverter_index": 2, "setpoint": -2500},
    ]}


@pytest.mark.asyncio
async def test_power_budget_cuts_a_phase_split_to_the_caps():
    session = _session()
    driver = _budget_driver(session, minutes=0)
    await driver.apply_setpoint(-6000, read_back=False,
                                phase_split={"l1": -2500, "l2": -2500, "l3": -1000})
    assert session.post.call_args_list[1].kwargs["json"] == {"distributed": [
        {"inverter_index": 0, "setpoint": 2000},
        {"inverter_index": 1, "setpoint": 2000},
        {"inverter_index": 2, "setpoint": 1000},
    ]}


def test_power_budget_options_are_read_from_the_battery_config():
    context = SimpleNamespace(max_charge_power_w=7500, max_discharge_power_w=7500)
    config = {"host": "plus.local", "port": 80,
              "sessy_plus_continuous_power_w": 2000, "sessy_plus_peak_minutes": 15}
    driver = SessyPlusDriver.from_config(config, context)
    assert (driver._continuous_w, driver._peak_s) == (2000, 900.0)
    driver = SessyPlusDriver.from_config({"host": "plus.local", "port": 80}, context)
    assert (driver._continuous_w, driver._peak_s) == (0, 600.0)


@pytest.mark.asyncio
async def test_limits_step_offers_the_power_budget():
    flow = MarstekVenusConfigFlow()
    flow.config_data = {"num_batteries": 1}
    flow._current_battery_data = {"brand": "sessy_plus"}

    form = await flow.async_step_battery_limits()
    fields = {marker.schema: (marker, selector) for marker, selector in form["data_schema"].schema.items()}
    assert fields["sessy_plus_continuous_power_w"][0].default() == 0
    assert fields["sessy_plus_peak_minutes"][0].default() == 10
