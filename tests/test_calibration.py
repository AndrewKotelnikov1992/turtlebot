import math

import numpy as np
import pytest
from robot_bringup.calibration import match, predict, solve


def test_scan_alignment_and_geometry():
    # Three perpendicular wall segments and independently known geometry.
    u = np.linspace(-1.5, 1.5, 150)
    reference = np.vstack(
        [
            np.column_stack([u, u * 0 - 1.6]),
            np.column_stack([u, u * 0 + 1.6]),
            np.column_stack([u * 0 + 1.7, u]),
        ]
    )
    pairs = []
    for ticks in [
        [500, 500],
        [550, 550],
        [-450, -450],
        [400, 400],
        [-120, 120],
        [-150, 150],
        [120, -120],
        [140, -140],
    ]:
        x, y, a = predict(ticks, [67.8, 68.4, 216])
        c, s = math.cos(a), math.sin(a)
        scan = (reference - [x, y]) @ np.array([[c, -s], [s, c]])
        aligned = match(reference, scan, predict(ticks, [68, 68, 212.94]))
        assert aligned == pytest.approx([x, y, a], abs=0.001)
        pairs.append((ticks, aligned))
    result, error = solve(pairs)
    assert result == pytest.approx([67.8, 68.4, 216], abs=0.04)
    assert error < 0.5
    with pytest.raises(ValueError):
        solve(pairs[:4] * 3)
    with pytest.raises(ValueError):
        match(reference[:150], reference[:150], [0, 0, 0])
