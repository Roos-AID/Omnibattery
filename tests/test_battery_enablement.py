"""A battery whose device is disabled is left out of setup (no polling, no commands)."""
from types import SimpleNamespace

import pytest

from custom_components.omnibattery import _setup_batteries_per_link
from custom_components.omnibattery.const import DOMAIN
from custom_components.omnibattery.infra.battery_enablement import (
    battery_device_disabled,
    battery_device_identifier,
    coordinator_at,
    coordinator_for_battery,
    device_enablement_changed,
)

PLUS = {"name": "Sessy Plus", "host": "10.0.0.239", "port": 80, "brand": "sessy_plus"}
MARSTEK = {"name": "Marstek", "host": "10.0.0.20", "port": 502, "slave_id": 1, "brand": "marstek"}
PROXIED = {"name": "Proxied", "host": "10.0.0.30", "port": 502, "slave_id": 2, "brand": "marstek"}


class FakeDeviceRegistry:
    def __init__(self, devices):
        self.devices = devices

    def async_get_device(self, identifiers):
        (identifier,) = identifiers
        return self.devices.get(identifier)


def _device(disabled_by=None, entries=("entry1",), identifier=(DOMAIN, "10.0.0.239_80")):
    return SimpleNamespace(
        disabled_by=disabled_by, config_entries=set(entries), identifiers={identifier}, name="dev"
    )


def test_identifier_matches_the_coordinator_device_key():
    assert battery_device_identifier(PLUS) == (DOMAIN, "10.0.0.239_80")
    assert battery_device_identifier(MARSTEK) == (DOMAIN, "10.0.0.20_502")
    assert battery_device_identifier(PROXIED) == (DOMAIN, "10.0.0.30_502_2")


def test_only_a_user_disabled_device_of_this_entry_counts():
    reg = FakeDeviceRegistry({(DOMAIN, "10.0.0.239_80"): _device(disabled_by="user")})
    assert battery_device_disabled(reg, "entry1", PLUS) is True
    assert battery_device_disabled(reg, "other_entry", PLUS) is False
    assert battery_device_disabled(reg, "entry1", MARSTEK) is False  # no device yet

    reg = FakeDeviceRegistry({(DOMAIN, "10.0.0.239_80"): _device()})
    assert battery_device_disabled(reg, "entry1", PLUS) is False


@pytest.mark.asyncio
async def test_setup_leaves_out_batteries_it_skips_and_keeps_config_indices():
    seen = []

    async def setup_battery(index, config):
        seen.append(index)
        return None if config is PLUS else SimpleNamespace(name=config["name"], index=index)

    coordinators = await _setup_batteries_per_link([MARSTEK, PLUS, PROXIED], setup_battery)

    assert sorted(seen) == [0, 1, 2]
    assert [c.name for c in coordinators] == ["Marstek", "Proxied"]
    assert [c.index for c in coordinators] == [0, 2]


def _coordinator(config):
    return SimpleNamespace(host=config["host"], port=config["port"], slave_id=config.get("slave_id", 1))


def test_coordinator_lookup_by_index_survives_a_left_out_battery():
    entry = SimpleNamespace(data={"batteries": [MARSTEK, PLUS, PROXIED]})
    marstek, proxied = _coordinator(MARSTEK), _coordinator(PROXIED)

    assert coordinator_at(entry, [marstek, proxied], 0) is marstek
    assert coordinator_at(entry, [marstek, proxied], 1) is None
    assert coordinator_at(entry, [marstek, proxied], 2) is proxied
    assert coordinator_at(entry, [marstek, proxied], 5) is None
    # All set up: plain index alignment, as before.
    plus = _coordinator(PLUS)
    assert coordinator_at(entry, [marstek, plus, proxied], 1) is plus
    assert coordinator_for_battery([marstek], None) is None


def test_only_enable_or_disable_of_our_device_triggers_a_reload():
    ours = _device(disabled_by="user")
    update = {"action": "update", "changes": {"disabled_by": None}}

    assert device_enablement_changed(update, ours, "entry1") is True
    assert device_enablement_changed(update, ours, "other_entry") is False
    assert device_enablement_changed({"action": "update", "changes": {"name": "x"}}, ours, "entry1") is False
    assert device_enablement_changed({"action": "create"}, ours, "entry1") is False
    assert device_enablement_changed(update, None, "entry1") is False
    foreign = _device(identifier=("sessy", "abc"))
    assert device_enablement_changed(update, foreign, "entry1") is False


def test_time_slot_battery_key_follows_the_configured_list():
    from custom_components.omnibattery import ChargeDischargeController

    controller = ChargeDischargeController.__new__(ChargeDischargeController)
    first = SimpleNamespace(battery_index=0)
    third = SimpleNamespace(battery_index=2)  # battery 2 has a disabled device
    controller.coordinators = [first, third]

    assert controller._slot_battery_key(first) == "battery_1"
    assert controller._slot_battery_key(third) == "battery_3"
    assert controller._slot_battery_key(SimpleNamespace(battery_index=1)) is None
    assert controller._slot_applies_to_battery({"battery_scope": "battery_3"}, third)
    assert not controller._slot_applies_to_battery({"battery_scope": "battery_2"}, third)
