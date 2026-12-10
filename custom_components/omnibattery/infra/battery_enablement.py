"""Batteries whose device the user disabled in Home Assistant.

Disabling a battery's device in the device registry used to hide its entities
only: the battery stayed in the config entry, so its driver kept polling and
the controller kept commanding it (a Sessy, for example, was switched back to
its API strategy on every command). A battery whose device is disabled is now
left out of setup entirely: no connection, no polling and no commands. The
entry reloads when such a device is enabled or disabled again.

Coordinators are then no longer aligned with ``entry.data["batteries"]`` by
index, so index lookups go through :func:`coordinator_for_battery`.
"""
from __future__ import annotations

from collections.abc import Iterable, Mapping
from typing import Any

from homeassistant.const import CONF_HOST, CONF_PORT

from ..const import CONF_SLAVE_ID, DEFAULT_SLAVE_ID, DOMAIN
from .mac_tracking import device_key_for


def battery_device_identifier(battery_config: Mapping[str, Any]) -> tuple[str, str]:
    """The device-registry identifier of a battery, as its coordinator builds it."""
    return (
        DOMAIN,
        device_key_for(
            battery_config.get(CONF_HOST),
            battery_config.get(CONF_PORT),
            battery_config.get(CONF_SLAVE_ID, DEFAULT_SLAVE_ID),
        ),
    )


def battery_device_disabled(
    dev_reg: Any, entry_id: str, battery_config: Mapping[str, Any]
) -> bool:
    """True when the battery's registry device exists and the user disabled it.

    A battery that has no device yet (first setup) is enabled.
    """
    device = dev_reg.async_get_device(
        identifiers={battery_device_identifier(battery_config)}
    )
    if device is None or device.disabled_by is None:
        return False
    config_entries = getattr(device, "config_entries", None)
    return not config_entries or entry_id in config_entries


def coordinator_for_battery(
    coordinators: Iterable[Any], battery_config: Mapping[str, Any] | None
) -> Any | None:
    """The live coordinator of a configured battery, matched on its endpoint."""
    if not battery_config:
        return None
    host = battery_config.get(CONF_HOST)
    port = battery_config.get(CONF_PORT)
    slave_id = battery_config.get(CONF_SLAVE_ID, DEFAULT_SLAVE_ID)
    for coordinator in coordinators or []:
        if (
            getattr(coordinator, "host", None) == host
            and getattr(coordinator, "port", None) == port
            and getattr(coordinator, "slave_id", DEFAULT_SLAVE_ID) == slave_id
        ):
            return coordinator
    return None


def battery_config_at(entry: Any, index: int) -> Mapping[str, Any] | None:
    """The stored config of battery ``index`` of ``entry``, or None."""
    batteries = (getattr(entry, "data", None) or {}).get("batteries") or []
    return batteries[index] if 0 <= index < len(batteries) else None


def coordinator_at(entry: Any, coordinators: list[Any], index: int) -> Any | None:
    """The live coordinator of battery ``index`` of ``entry``, or None.

    With every battery set up the lists align by index. When a battery was
    left out (its device is disabled) they do not, so match on the endpoint.
    """
    batteries = (getattr(entry, "data", None) or {}).get("batteries") or []
    if len(coordinators) == len(batteries):
        return coordinators[index] if 0 <= index < len(coordinators) else None
    return coordinator_for_battery(coordinators, battery_config_at(entry, index))


def device_enablement_changed(
    event_data: Mapping[str, Any], device: Any, entry_id: str
) -> bool:
    """True for a device-registry update that enabled or disabled one of our batteries."""
    if event_data.get("action") != "update":
        return False
    if "disabled_by" not in (event_data.get("changes") or {}):
        return False
    if device is None or entry_id not in (getattr(device, "config_entries", None) or ()):
        return False
    return any(domain == DOMAIN for domain, _ in getattr(device, "identifiers", ()) or ())
