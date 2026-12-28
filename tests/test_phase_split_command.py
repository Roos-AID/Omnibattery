"""The per-phase split travels from phase protection to the driver once."""

from types import SimpleNamespace

from custom_components.omnibattery import ChargeDischargeController
from custom_components.omnibattery.infra.coordinator import (
    MarstekVenusDataUpdateCoordinator,
)


def _coordinator(split, per_phase=True, setpoints=None):
    driver = SimpleNamespace(
        capabilities=SimpleNamespace(per_phase_setpoint=per_phase),
        phase_setpoints_w=lambda data: setpoints,
    )
    return SimpleNamespace(phase_split_w=split, driver=driver, data={})


def _take(coordinator, net):
    return MarstekVenusDataUpdateCoordinator._take_phase_split(coordinator, net)


def test_split_is_passed_once_and_scaled_down_with_a_smaller_command():
    coordinator = _coordinator({"l1": 2000, "l2": 1000, "l3": 1000})
    assert _take(coordinator, 2000) == {"l1": 1000, "l2": 500, "l3": 500}
    assert coordinator.phase_split_w is None
    assert _take(coordinator, 2000) is None


def test_split_is_dropped_for_another_direction_a_larger_command_or_idle():
    split = {"l1": -1000, "l2": -1000, "l3": -1000}
    assert _take(_coordinator(split), 3000) is None
    assert _take(_coordinator(split), -4000) is None
    assert _take(_coordinator(split), 0) is None
    assert _take(_coordinator(split), -3000) == split


def test_split_is_not_passed_to_a_driver_without_per_phase_setpoints():
    assert _take(_coordinator({"l1": 100, "l2": 100, "l3": 100}, per_phase=False), 300) is None


def test_unchanged_total_with_a_new_split_is_still_written():
    split = {"l1": 2500, "l2": 500, "l3": 0}
    same = _coordinator(split, setpoints={"l1": 2495, "l2": 500, "l3": 0})
    moved = _coordinator(split, setpoints={"l1": 1000, "l2": 1000, "l3": 1000})
    unknown = _coordinator(split, setpoints=None)
    assert ChargeDischargeController._phase_split_changed(same) is False
    assert ChargeDischargeController._phase_split_changed(moved) is True
    assert ChargeDischargeController._phase_split_changed(unknown) is True
    assert ChargeDischargeController._phase_split_changed(_coordinator(None)) is False
