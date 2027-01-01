"""Integration checks inside the isolated simulation container only."""

import json
import math
import os
import socket
import time
from pathlib import Path

if (
    os.environ.get("TB_SIMULATION") != "1"
    or os.environ.get("ROS_DOMAIN_ID") != "97"
    or os.environ.get("TB_DATA") != "/tmp/mission"
    or Path("/dev/ttyTHS2").exists()
):
    raise SystemExit("Simulation only")
root = Path("/tmp/mission")


def request(op="state", **args):
    with socket.socket(socket.AF_UNIX, socket.SOCK_DGRAM) as sock:
        sock.settimeout(3)
        sock.bind("")
        sock.sendto(
            json.dumps(dict(args, op=op, time=time.monotonic())).encode(),
            str(root / "home.sock"),
        )
        reply = json.loads(sock.recv(200000))
        if "error" in reply:
            raise ValueError(reply["error"])
        return reply


def wait(predicate, timeout=40):
    until = time.monotonic() + timeout
    while time.monotonic() < until:
        try:
            state = request()
            if predicate(state):
                return state
        except OSError:
            pass
        except ValueError as exc:
            # During startup only the read-only poll can expire before spin().
            if str(exc) != "Запрос устарел":
                raise
        time.sleep(0.25)
    raise RuntimeError("timeout", request()["events"][:4])


if os.environ.get("TB_TEST_CASE") == "slip":
    start = wait(lambda s: s["mapping"] and not s["fault"])
    request("explore")
    moving = wait(lambda s: s["cmd"][0] > .10 and s["odom"][0] > .45, 28)
    (root / "slip_forward").touch()
    try:
        stall = wait(lambda s: s["mode"] == "recover" and s["contacts"], 6)
        assert not stall["scan_mismatch"] and stall["cmd"] == [0, 0], stall["events"][:4]
        assert math.dist(stall["odom"][:2], moving["odom"][:2]) < .05
        assert any("Пробуксовка" in e["text"] for e in stall["events"][:3])
        print("Wheel slip detected", moving["odom"], stall["odom"], flush=True)
        recovered = wait(lambda s: s["mode"] == "detour", 10)
        assert .06 < math.dist(stall["odom"][:2], recovered["odom"][:2]) < .32
        assert recovered["contacts"] and not recovered["scan_mismatch"]
        print("Retreat", recovered["odom"], recovered["contacts"], flush=True)
    finally:
        (root / "slip_forward").unlink(missing_ok=True)
    try:
        new = wait(lambda s: s["mode"]=="explore" and s["goal"] and s["cmd"] != [0, 0], 24)
        assert new["map_session"] == start["map_session"] and not new["scan_mismatch"]
        print("Exploration resumed", new["goal"], new["events"][:4], flush=True)
    finally:
        request("stop")
    assert request()["contacts"] and request()["cmd"] == [0, 0]
    raise SystemExit(0)


if os.environ.get("TB_TEST_CASE") in ("apartment", "mujoco"):
    physical = os.environ["TB_TEST_CASE"] == "mujoco"
    if physical:
        from mj_adapter import outcome

    duration = float(os.environ["TB_DURATION"])
    if not math.isfinite(duration) or duration <= 0:
        raise ValueError("TB_DURATION must be a positive number of seconds")
    initial = wait(lambda s: s["mapping"] and not s["fault"])
    if physical and initial["saved"]:
        raise RuntimeError("MuJoCo needs an empty mission directory")
    if physical:
        # Optional *user annotations* in the new SLAM frame. Never infer them
        # from the simulator's hidden geometry or from the reference grid.
        items = json.loads(Path("/scene.json").read_text()).get("items", [])
        if items:
            request("edit", items=items)
    request("explore")
    deadline = time.monotonic() + duration
    first = True
    try:
        while True:
            state = request()
            metrics = json.loads((root / "metrics.json").read_text())
            remaining = deadline - time.monotonic()
            if physical:
                # The first replay frame carries the full effective scene.
                if not first:
                    metrics.pop("scenario")
                first = False
                if not (0 <= metrics["coverage"] <= 1
                        and math.isfinite(metrics["metres"]) and metrics["metres"] >= 0
                        and math.isfinite(metrics["stamp"]) and metrics["stamp"] <= time.monotonic()):
                    raise RuntimeError("Invalid MuJoCo measurements")
                # The deadline also applies to an idle response that arrived late.
                metrics["timed_out"] = remaining <= 0
                result = outcome(metrics, state, metrics["timed_out"])
                if result == "complete" and (state["fault"] or state["cmd"] != [0, 0]):
                    result = "paused"
                metrics.update(result=result, cmd=state["cmd"], odom=state["odom"], fault=state["fault"])
            print(json.dumps(dict(**metrics, mode=state["mode"], goal=state["goal"],
                                  event=state["events"][0]["text"], saved=state["saved"]),
                             ensure_ascii=False), flush=True)
            if physical:
                if result != "running":
                    break
            elif metrics["contacts"]:
                raise AssertionError("Collision in apartment")
            if state["mode"] == "idle" or remaining <= 0:
                break
            # Poll through the final interval instead of sleeping past the deadline.
            time.sleep(min(.25 if physical else 2., remaining))
    finally:
        request("stop")
    assert request()["cmd"] == [0, 0]
    if physical:
        if result != "complete":
            raise AssertionError(f"MuJoCo apartment run failed ({result})")
        raise SystemExit(0)
    assert metrics["metres"] > 0.3, "Robot never left the starting bay"
    assert state["mode"] == "idle", "Exploration did not finish in time"
    assert state["saved"], "Exploration paused before completion"
    assert metrics["coverage"] >= .95, "Saved a map without observing most reachable floor"
    raise SystemExit(0)


def direct_control():
    (root / "jam").touch()
    (root / "obstacle").touch()
    session = None
    try:
        until = time.monotonic() + 1.4
        while time.monotonic() < until:
            session = request("manual", session=session, velocity=[0.22, 0])["session"]
            time.sleep(0.055)
        state = request()
        assert state["cmd"] == [0.22, 0] and state["speed"] == [0, 0], state["events"][
            :3
        ]
        assert any(0 < x < 0.12 and abs(y) < 0.02 for x, y in state["scan"])
        request("manual", session=session, velocity=[0, 0], release=True)
        assert request()["cmd"] == [0, 0]
        print("Manual control through obstacle and jam, release passed", flush=True)
    finally:
        request("stop")
        (root / "jam").unlink(missing_ok=True)
        (root / "obstacle").unlink(missing_ok=True)


def check_recovery():
    wait(lambda s: s["mapping"] and not s["fault"])
    (root / "dock").touch()
    (root / "dock_edge").touch()
    try:
        wait(lambda s: s["dock"] and s["dock"]["range_m"] < 0.25, 4)
        request("explore")
        state = wait(lambda s: s["mode"] == "explore", 9)
        assert 0.12 <= state["odom"][0] < 0.20 and state["cmd"] == [0, 0], state["odom"]
        assert "Отошёл от дока" in state["events"][0]["text"]
        print("Early departure handoff", state["odom"], flush=True)
    finally:
        (root / "dock_edge").unlink(missing_ok=True)
        (root / "dock").unlink(missing_ok=True)
    wait(lambda s: s["odom"][0] > 0.65, 20)
    request("stop")
    wait(lambda s: s["mode"] == "idle" and s["speed"] == [0, 0])

    import rclpy
    from rcl_interfaces.srv import SetParametersAtomically
    from rclpy.parameter import Parameter
    rclpy.init()
    node = rclpy.create_node("planner_fault_fixture")
    client = node.create_client(SetParametersAtomically, "/planner_server/set_parameters_atomically")
    assert client.wait_for_service(timeout_sec=5)

    def planner_iterations(limit):
        # The lattice can reach close goals analytically on the very first
        # iteration. Disable that shortcut only for this fault injection.
        params = [Parameter("GridBased.max_iterations", value=limit),
                  Parameter("GridBased.analytic_expansion_max_length",
                            value=.001 if limit == 1 else 1.5)]
        future = client.call_async(SetParametersAtomically.Request(
            parameters=[p.to_parameter_msg() for p in params]))
        rclpy.spin_until_future_complete(node, future, timeout_sec=8)
        assert future.done() and future.result().result.successful

    planner_iterations(1)
    try:
        (root / "leg").touch()
        (root / "reverse_gap").touch()
        request("explore")
        try:
            turn = wait(lambda s: any(
                "Пробую поворот в другую сторону" in e["text"] for e in s["events"]
            ) and abs(s["cmd"][1]) > 0.12, 12)
            assert not turn["saved"] and turn["cmd"][0] == 0
            print("Switched survey turn after leg blocked the first one", flush=True)
        finally:
            (root / "leg").unlink(missing_ok=True)
        recovery = wait(lambda s: s["mode"] == "recover", 30)
        print("Recovery after Nav2 aborts", recovery["events"][:4], flush=True)
    finally:
        planner_iterations(1000000)
        node.destroy_node()
        rclpy.shutdown()
    state = wait(lambda s: s["mode"] == "explore" and s["cmd"][0] > 0.05, 22)
    assert any("Жду полный обзор" in e["text"] for e in state["events"])
    assert any("Откат подтверждён" in e["text"] for e in state["events"])
    assert not state["saved"] and not state["avoid"]
    request("stop")
    print("Confirmed reverse, replan and automatic continuation passed", flush=True)


state = wait(lambda s: s["map"] and s["fw"])
if os.environ.get("TB_TEST_GO") == "1":
    wait(lambda s: not s["fault"])
    time.sleep(1.0)
    uturn = os.environ["TB_TEST_CASE"] == "uturn"
    target = [-1.20, 0.055] if uturn else [0.0, 1.05]
    if not uturn:
        request("go", p=target, yaw=1.57)
        wait(lambda s: s["mode"] == "recover", 6)
        (root / "rear").touch()
        try:
            stopped = wait(lambda s: s["mode"] == "idle", 4)
            assert "откат невозможен" in stopped["events"][0]["text"], stopped["events"][:4]
            assert math.hypot(*stopped["odom"][:2]) < 0.005
            print("Go with a blocked rear corridor stayed still", flush=True)
        finally:
            (root / "rear").unlink(missing_ok=True)
        time.sleep(1.0)
        request("go", p=target, yaw=1.57)
        wait(lambda s: s["mode"] == "recover", 6)
        request("stop")
        time.sleep(1.4)
        assert request()["mode"] == "idle" and request()["cmd"] == [0, 0]
        print("STOP prevented Go retry", flush=True)
    request("go", p=target, yaw=3.0 if uturn else 1.57)
    wait(lambda s: s["mode"] == "recover", 6)
    retreat = wait(lambda s: s["mode"] == "detour", 6)
    assert not retreat["avoid"] and retreat["cmd"] == [0, 0]
    assert abs(retreat["odom"][0] + (0.18 if uturn else 0.10)) < 0.025
    done = wait(lambda s: s["mode"] == "idle", 28)
    print("Trip after blocked pivot", done["odom"], done["events"][:6], flush=True)
    assert done["events"][0]["text"] == "На месте"
    assert sum("Отъезжаю назад" in e["text"] for e in done["events"]) == 1
    if uturn:
        assert any("поворачиваюсь вправо" in e["text"] for e in done["events"])
    assert math.dist(target, done["pose"][:2]) < 0.15 and not done["avoid"]
    raise SystemExit(0)
if os.environ.get("TB_TEST_RECOVERY") == "1":
    check_recovery()
    raise SystemExit(0)
if state["mapping"]:
    wait(lambda s: not s["fault"])
    # A closed pocket at startup must never be treated as a finished map.
    wall = {
        "kind": "wall",
        "name": "Старт",
        "points": [[-0.6, -0.6], [0.6, -0.6], [0.6, 0.6], [-0.6, 0.6], [-0.6, -0.6]],
    }
    request("edit", items=[wall])
    try:
        request("explore")
        paused = wait(lambda s: s["mode"] == "idle", 16)
        assert not paused["saved"] and paused["cmd"] == [0, 0], paused["events"][:4]
        assert "Не нашёл доступной цели" in paused["events"][0]["text"], paused["events"][:4]
        assert 0.45 < abs(paused["odom"][2]) < 0.72, paused["odom"]
        assert math.hypot(*paused["odom"][:2]) < 0.02
        print("Single survey turn, draft retained without autosave", flush=True)
    finally:
        request("stop")
        request("edit", items=[])
    time.sleep(1.0)
    (root / "turn_drag").touch()
    try:
        for yaw in (0.0, 0.55, 0.0):
            request("go", p=[0.0, 0.0], yaw=yaw)
            turn = wait(lambda s: s["mode"] == "idle", 8)
            assert (
                abs(turn["odom"][2] - yaw) < 0.20
                and math.hypot(*turn["odom"][:2]) < 0.02
            ), turn["odom"]
            assert turn["cmd"] == [0, 0]
        print("Turn from rest against simulated static friction passed", flush=True)
    finally:
        (root / "turn_drag").unlink(missing_ok=True)
    (root / "carried").touch()
    try:
        paused = wait(lambda s: s["scan_mismatch"], 5)
        assert not paused["pose"] and paused["mode"] == "idle"
        assert not paused["manual_fault"]
        direct_control()
        for op in ("save", "explore"):
            try:
                request(op)
                raise AssertionError(f"{op} allowed after carry")
            except ValueError as exc:
                assert "Укажите позицию" in str(exc)
    finally:
        (root / "carried").unlink(missing_ok=True)
    wait(lambda s: not s["fault"] and s["pose"], 5)
    print("Hand carry and recovery passed", flush=True)

    def resume_draft(expected, hint, yaw):
        paused = wait(lambda s: s["scan_mismatch"] and s["draft_id"], 6)
        token = paused["draft_id"]
        for pos, stale in [([-1.9, -1.9], token), (expected[:2], "stale")]:
            try:
                request("initial", p=pos, yaw=expected[2], draft_id=stale)
                raise AssertionError("Invalid draft pose accepted")
            except ValueError:
                assert request()["scan_mismatch"]
        fit = request("align", p=hint, yaw=yaw, session=paused["map_session"])["pose"]
        assert (
            math.dist(fit[:2], expected[:2]) < 0.09 and abs(fit[2] - expected[2]) < 0.06
        ), fit
        assert request()["scan_mismatch"] and not request()["pose"]
        request("initial", p=fit[:2], yaw=fit[2], draft_id=token)
        found = wait(
            lambda s: (
                not s["scan_mismatch"]
                and not s["fault"]
                and s["pose"]
                and s["map"]["revision"] > paused["map"]["revision"]
            ),
            16,
        )
        assert (
            math.dist(found["pose"][:2], expected[:2]) < 0.10
            and abs(found["pose"][2] - expected[2]) < 0.07
        ), found["pose"]
        assert found["map_session"] == state["map_session"] and not found["saved"]
        assert found["cmd"] == [0, 0] and found["odom"] == paused["odom"]
        assert all(abs(state["map"][k] - found["map"][k]) < 4 for k in ("w", "h"))
        print("Resumed draft", found["pose"], flush=True)

    (root / "turned").touch()
    try:
        resume_draft([1.0, 0.8, 1.15], [0.65, 0.55], 0.8)
    finally:
        (root / "turned").unlink(missing_ok=True)
    resume_draft(turn["odom"], [0.35, -0.28], None)

    def automatic_resume(expected):
        # Move the lidar without moving either wheel. No pose hint or initial
        # command is sent. Check the robot stays idle through graph reload.
        paused = wait(lambda s: s["scan_mismatch"] and s["draft_id"], 6)
        assert not paused["pose"]

        def confirmed(s):
            assert s["mode"] == "idle" and s["cmd"] == [0, 0]
            assert s["map_session"] == state["map_session"] and not s["saved"]
            return (
                not s["scan_mismatch"] and not s["fault"] and s["pose"]
                and s["map"]["revision"] > paused["map"]["revision"]
            )

        found = wait(confirmed, 24)
        assert math.dist(found["pose"][:2], expected[:2]) < 0.12, found["pose"]
        assert abs(math.remainder(found["pose"][2] - expected[2], math.tau)) < 0.09
        assert any("Нашёл позицию на черновике" in e["text"] for e in found["events"]
                   if e["time"] >= paused["events"][0]["time"])
        print("Automatically resumed draft at rest", found["pose"], flush=True)

    (root / "turned").touch()
    try:
        automatic_resume([1.0, 0.8, 1.15])
    finally:
        (root / "turned").unlink(missing_ok=True)
    automatic_resume(turn["odom"])
    (root / "dock").touch()
    try:
        wait(lambda s: s["dock"] and s["dock"]["range_m"] < 0.25, 4)
        (root / "jam").touch()
        try:
            request("explore")
            stopped = wait(lambda s: s["mode"] == "idle", 4)
            assert "Нет продвижения" in stopped["events"][0]["text"]
        finally:
            (root / "jam").unlink(missing_ok=True)
        request("explore")
        wait(lambda s: s["mode"] == "depart" and s["cmd"][0] > 0.14, 3)
        clear = wait(lambda s: s["mode"] == "explore", 4)
        assert 0.19 < clear["odom"][0] < 0.23 and clear["cmd"] == [0, 0]
        print("Departure over simulated lip and automatic jam stop passed", flush=True)
    finally:
        (root / "dock").unlink(missing_ok=True)

    def snag():
        wait(lambda s: s["cmd"][0] > 0.09 and s["odom"][0] > 0.49, 25)
        (root / "snag").touch()
        try:
            return wait(lambda s: s["mode"] == "recover" and s["cmd"][0] < 0, 6)
        finally:
            (root / "snag").unlink(missing_ok=True)

    snag()
    request("stop")
    time.sleep(1.4)
    stopped = request()
    assert (
        stopped["mode"] == "idle" and stopped["cmd"] == [0, 0] and not stopped["avoid"]
    )
    print("STOP during retreat passed", flush=True)
    request("explore")
    snag()
    (root / "rear").touch()
    try:
        stopped = wait(lambda s: s["mode"] == "idle", 3)
        assert (
            stopped["cmd"] == [0, 0]
            and "сзади перекрыт" in stopped["events"][0]["text"]
        )
        print("Moving rear obstacle stopped retreat", flush=True)
    finally:
        (root / "rear").unlink(missing_ok=True)
    time.sleep(0.7)
    request("explore")
    (root / "drive_drag").touch()
    try:
        backing = snag()
        print("Reverse started", backing["odom"], flush=True)
        bypass = wait(lambda s: s["mode"] == "detour", 5)
    finally:
        (root / "drive_drag").unlink(missing_ok=True)
    # The first poll can arrive 250 ms after the first reverse command.
    assert 0.07 < math.dist(backing["odom"][:2], bypass["odom"][:2]) < 0.135
    assert bypass["cmd"] == [0, 0] and len(bypass["avoid"]) == 1
    route = wait(lambda s: s["mode"] == "explore" and s["plan"], 10)
    distance = min(math.dist(p, bypass["avoid"][0]) for p in route["plan"])
    print("Replanned, closest approach", distance, flush=True)
    assert distance > 0.22
    result = wait(lambda s: s["mode"] == "idle", 180)
    assert not result["avoid"]
    assert result["saved"] and result["pose"][0] > 1.5, result["events"][:4]
    print("Map saved across doorway. Restart simulation and run this check again.")
else:
    start = wait(lambda s: not s["fault"] and s["pose"])
    assert math.hypot(*start["pose"][:2]) < 0.15
    print("Automatic startup pose", start["pose"], flush=True)
    for yaw in (None, 0.53):
        fitted = request(
            "align", p=[0.35, -0.28], yaw=yaw, session=start["map_session"]
        )
        assert (
            math.hypot(*fitted["pose"][:2]) < 0.08 and abs(fitted["pose"][2]) < 0.07
        ), fitted
        assert request()["odom"] == start["odom"] and request()["mode"] == "idle"
    print("Manual hint refined without motion", flush=True)
    (root / "relocated").touch()
    try:
        lost = wait(lambda s: s["locating"], 4)
        assert not lost["pose"] and lost["cmd"] == [0, 0]
        located = wait(lambda s: not s["fault"] and s["pose"], 20)
        assert math.dist(located["pose"][:2], [2.65, -0.78]) < 0.15, located["pose"]
        assert abs(located["pose"][2] - 1.3) < 0.12
        assert located["odom"] == start["odom"] and located["mode"] == "idle"
        print("Found after carry", located["pose"], flush=True)
    finally:
        (root / "relocated").unlink(missing_ok=True)
    wait(lambda s: s["locating"], 4)
    home_pose = wait(lambda s: not s["fault"] and s["pose"], 20)
    assert math.hypot(*home_pose["pose"][:2]) < 0.15
    print("Found after return", home_pose["pose"], flush=True)
    route = request("preview", p=[2.6, 0.8])["path"]
    assert math.dist(route[0], home_pose["pose"][:2]) < 0.12
    assert math.dist(route[-1], [2.6, 0.8]) < 0.12
    assert any(abs(x - 1.5) < 0.07 and abs(y) < 0.55 for x, y in route)
    after = request()
    assert after["mode"] == "idle" and after["goal"] is None and after["cmd"] == [0, 0]
    assert after["odom"] == home_pose["odom"] and not after["plan"]
    print("Preview through doorway, no movement", len(route), flush=True)
    rooms = request("rooms")["rooms"]
    print("Room proposals", len(rooms), flush=True)
    assert len(rooms) >= 2
    home = {"kind": "home", "points": [[0.55, 0]], "name": "Док", "yaw": 0}
    request("edit", items=[home] + rooms)
    goals = [request("destination", index=i + 1)["p"] for i in range(len(rooms))]
    assert max(g[0] for g in goals) > 1.5
    direct_control()
    session = request("manual", velocity=[0.06, 0])["session"]
    wait(lambda s: s["mode"] == "idle", 3)
    try:
        request("manual", session=session, velocity=[0.1, 0])
        raise AssertionError("expired manual session accepted")
    except ValueError:
        pass
    # The saved grid contains the dock touching the rear at the origin.
    # Recreate its live lidar returns on reboot so the normal departure runs.
    (root / "dock").touch()
    try:
        wait(lambda s: s["dock"] and s["dock"]["range_m"] < 0.27, 4)
        request("go", p=[2.7, 0])
        wait(lambda s: s["mode"] == "depart" and s["cmd"][0] > 0.05, 4)
        wait(lambda s: s["mode"] == "navigate" and s["cmd"][0] > 0.05, 10)
    finally:
        (root / "dock").unlink(missing_ok=True)
    (root / "blind").touch()
    try:
        stopped = wait(lambda s: s["mode"] == "idle", 3)
        assert stopped["cmd"] == [0, 0] and "LD19" in stopped["events"][0]["text"]
    finally:
        (root / "blind").unlink(missing_ok=True)
    wait(lambda s: not s["fault"])
    print("Joystick timeout and scan loss passed", flush=True)
    request("reserve", armed=True)
    request("stop")
    assert not request()["armed"]
    request("reserve", armed=True)
    (root / "low").touch()
    try:
        wait(lambda s: s["mode"] == "return", 16)
        done = wait(lambda s: s["mode"] == "idle")
        print(done["pose"], done["events"][:3], flush=True)
        assert "У дока" in done["events"][0]["text"] and not done["armed"]
        assert math.dist(done["pose"][:2], [0.55, 0]) < 0.15
    finally:
        (root / "low").unlink(missing_ok=True)
    request("go", p=[2.7, 0])
    done = wait(lambda s: s["mode"] == "idle", 60)
    print("Final pose", done["pose"], done["events"][:2])
    assert (
        done["events"][0]["text"] == "На месте"
        and math.dist(done["pose"][:2], [2.7, 0]) < 0.15
    )
