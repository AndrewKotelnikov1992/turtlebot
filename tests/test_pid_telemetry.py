import pytest
from pid_telemetry import WheelReference

LINE = "POS X=0 FW=2 WD=400 EN=1 GEO=68.000,68.000,212.940 SPD L=11.00 mm/s R=-32.10 mm/s PWR V=16 I=0 A"


@pytest.mark.parametrize("linear, angular, expected", [
    (0.15, 0, "150.00 R=150.00"),
    (-0.08, 0, "-80.00 R=-80.00"),
    (0, 1, "-106.47 R=106.47"),
    (0.2, -1, "306.47 R=93.53"),
    (0.009, 0.099, "0.00 R=0.00"),
    (0.5, 1.0, "0.00 R=0.00"),
])
def test_reference(linear, angular, expected):
    ref = WheelReference()
    ref.command(2.0, linear, angular, 0.04)
    assert ref.sample(LINE, 2.08) == LINE + " REF L=" + expected
    assert ref.sample(LINE, 2.21).endswith("REF L=0.00 R=0.00")


def test_reference_geometry_staleness_and_ack():
    ref = WheelReference()
    ref.command(2, 0, 1, 0.0)
    assert ref.sample(LINE.replace("212.940", "200.000"), 2.1).endswith("REF L=-100.00 R=100.00")
    assert ref.sample(LINE.replace("EN=1", "EN=0"), 2.1).endswith("REF L=0.00 R=0.00")
    assert "REF" not in ref.sample(LINE.replace("GEO=", ""), 2.1)
    assert ref.sample("OK: Coefficients updated", 2.1) == "OK: Coefficients updated"
    ref.command(2.12, 0.3, 0, 0.5)
    assert ref.sample(LINE, 2.13).endswith("REF L=0.00 R=0.00")
