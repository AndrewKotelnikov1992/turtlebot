import sys
from pathlib import Path

ecu = Path(__file__).resolve().parents[1] / "src/ecu"
sys.path[:0] = [str(ecu), str(ecu / "ros2_ws/src/robot_bringup")]
