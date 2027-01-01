"""Exercise the mission API inside the simulation container."""

import json
import os
import socket
import sys
import time

assert os.environ.get("ROS_DOMAIN_ID") == "97" and not os.path.exists("/dev/ttyTHS2")
with socket.socket(socket.AF_UNIX, socket.SOCK_DGRAM) as s:
    s.settimeout(3)
    s.bind("")
    cmd = json.loads(sys.argv[1]) if len(sys.argv) > 1 else {"op": "state"}
    s.sendto(
        json.dumps(dict(cmd, time=time.monotonic())).encode(),
        os.environ["TB_DATA"] + "/home.sock",
    )
    data = json.loads(s.recv(210000))
    print({k: v for k, v in data.items() if k not in ("scan", "plan")})
