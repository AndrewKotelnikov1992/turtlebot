import pytest
from robot_bringup.charging import DockPower

DOCK = {"range_m": 0.214, "offset_m": -0.002}


def test_cold_start_and_lost_dock():
    p = DockPower()
    for i in range(12):
        assert not p.update(i / 4, DOCK, 16.72, True)
    assert p.update(3, DOCK, 16.72, True)
    assert p.update(3.25, None, 16.72, True)
    assert not p.update(4, None, 16.72, True)


@pytest.mark.parametrize(
    "dock, voltage, stationary",
    [
        (None, 16.72, True),
        (dict(DOCK, range_m=0.25), 16.72, True),
        (dict(DOCK, offset_m=0.03), 16.72, True),
        (DOCK, 16.72, False),
        (DOCK, None, True),
        (DOCK, float("nan"), True),
        (DOCK, 15.9, True),
        (DOCK, 16.653, True),  # boot while dock unplugged, nearly full pack
    ],
)
def test_no_power_evidence(dock, voltage, stationary):
    p = DockPower()
    for i in range(30):
        assert not p.update(i / 4, dock, voltage, stationary)


def test_lower_voltage_rise_then_disconnect():
    p = DockPower()
    for i in range(16):
        assert not p.update(i / 4, DOCK, 15.8 if i == 13 else 15.3, True)
    for i in range(16, 23):
        p.update(i / 4, DOCK, 15.5, True)
    assert p.likely
    for i in range(23, 45):
        p.update(i / 4, DOCK, 15.32, True)
    assert not p.likely


def test_loss_on_full_pack_and_motion():
    p = DockPower()
    for i in range(16):
        p.update(i / 4, DOCK, 16.73, True)
    assert p.likely
    for i in range(16, 40):
        p.update(i / 4, DOCK, 16.55, True)
    assert not p.likely
    for i in range(40, 48):
        p.update(i / 4, DOCK, 16.74, True)
    assert p.likely
    assert not p.update(12, DOCK, 16.74, False)


def test_measured_dock_steps_with_almost_full_pack():
    p = DockPower()
    for i in range(16):
        p.update(i / 4, DOCK, 16.729, True)
    assert p.likely
    # Short load dips must not look like disconnects.
    for i, v in enumerate([16.62, 16.62, 16.73, 16.73, 16.73], start=16):
        assert p.update(i / 4, DOCK, v, True)
    for i in range(21, 26):
        p.update(i / 4, DOCK, 16.648, True)
    assert not p.likely
    for i in range(26, 50):
        assert not p.update(i / 4, DOCK, 16.607, True)
    for i in range(50, 55):
        p.update(i / 4, DOCK, 16.706, True)
    assert p.likely
