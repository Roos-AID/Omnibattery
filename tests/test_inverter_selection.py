"""Fewest inverters for a small command (no Home Assistant needed)."""

from custom_components.omnibattery.drivers.inverter_selection import InverterSelector

FREE = {0: 2500, 1: 2500, 2: 2500}


def test_count_follows_the_power():
    for power, count in ((100, 1), (1600, 1), (1601, 2), (3200, 2), (3201, 3), (7500, 3)):
        assert len(InverterSelector(2000).choose(power, FREE, 0.0)) == count


def test_adds_at_once_and_drops_only_after_the_hold():
    sel = InverterSelector(2000)
    assert len(sel.choose(750, FREE, 0.0)) == 1
    assert len(sel.choose(5000, FREE, 10.0)) == 3
    assert len(sel.choose(750, FREE, 20.0)) == 3
    assert len(sel.choose(750, FREE, 100.0)) == 3
    assert len(sel.choose(5000, FREE, 110.0)) == 3  # restarts the hold
    assert len(sel.choose(750, FREE, 120.0)) == 3
    assert len(sel.choose(750, FREE, 239.0)) == 3
    assert len(sel.choose(750, FREE, 240.0)) == 1


def test_no_toggle_between_the_add_and_drop_threshold():
    sel = InverterSelector(2000)
    assert len(sel.choose(1700, FREE, 0.0)) == 2
    for t in range(10, 1000, 10):
        assert len(sel.choose(1400, FREE, float(t))) == 2


def test_most_room_goes_first_and_a_running_inverter_is_kept():
    sel = InverterSelector(2000)
    assert sel.choose(750, {0: 1000, 1: 2500, 2: 1500}, 0.0) == (1,)
    # Another phase has more room now, but inverter 1 still carries it.
    assert sel.choose(750, {0: 2500, 1: 900, 2: 2500}, 10.0) == (1,)
    # No longer: move to a phase that does.
    assert sel.choose(750, {0: 300, 1: 200, 2: 2500}, 20.0) == (2,)


def test_uses_more_inverters_when_one_phase_has_too_little_room():
    assert set(InverterSelector(2000).choose(1000, {0: 600, 1: 500, 2: 100}, 0.0)) == {0, 1}
    # Not even together: leave it to the caller's own limits.
    assert set(InverterSelector(2000).choose(3000, {0: 600, 1: 500, 2: 0}, 0.0)) == {0, 1, 2}


def test_alternates_after_an_idle_period():
    sel = InverterSelector(2000)
    used = []
    for run in range(3):
        start = run * 1000.0
        (index,) = sel.choose(750, FREE, start)
        sel.note_running({index: 750}, 60.0, start + 60.0)
        used.append(index)
    assert sorted(used) == [0, 1, 2]


def test_a_steady_run_without_new_commands_keeps_its_inverter():
    sel = InverterSelector(2000)
    (index,) = sel.choose(750, FREE, 0.0)
    for t in range(30, 600, 30):
        sel.note_running({index: 750}, 30.0, float(t))
    assert sel.choose(750, FREE, 600.0) == (index,)
