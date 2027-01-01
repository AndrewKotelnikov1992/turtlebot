"""Onboard mission owner. All ROS and request callbacks run on one executor."""

import fcntl
import json
import math
import os
import re
import socket
import shutil
import time
from collections import deque
from pathlib import Path

import numpy as np
import rclpy
from action_msgs.msg import GoalStatus
from ament_index_python.packages import get_package_share_directory
from geometry_msgs.msg import (
    PoseStamped,
    PoseWithCovarianceStamped,
    Twist,
    TwistStamped,
)
from nav2_msgs.action import ComputePathToPose, NavigateToPose
from nav_msgs.msg import OccupancyGrid, Odometry
from nav_msgs.msg import Path as Plan
from rclpy.action import ActionClient
from rclpy.node import Node
from rclpy.qos import DurabilityPolicy, QoSProfile, qos_profile_sensor_data
from sensor_msgs.msg import LaserScan
from slam_toolbox.srv import DeserializePoseGraph, SerializePoseGraph
from std_msgs.msg import String
from std_srvs.srv import Trigger
from tf2_ros import Buffer, TransformException, TransformListener

from .charging import DockPower
from .costmap import CostmapBridge
from .draft import DraftResume
from .floor import ContactMemory, Exploration, Floor, annotation, atomic, xy
from .motion import (
    MAX_LINEAR,
    MAX_TURN,
    ZERO,
    ClearanceStep,
    Progress,
    Reserve,
    Retreat,
    SurveyTurn,
    TripStart,
    turnaround,
    initial_turn,
    blocked,
    can_end_departure,
    passing_dock_support,
    coverage,
    dock,
    limited,
    project,
    RearView,
)
from .relocalize import DraftSearch, Search, near
from .scan_guard import ScanGuard

clock = time.monotonic
DATA = Path(os.environ.get("TB_DATA", "/data"))
POSE = "Задайте положение на карте"
SLIP = "Возможна пробуксовка. Проверьте низкие препятствия и укажите позицию на карте."
MOVED = "Карта на паузе. Укажите позицию в знакомой части карты или верните робота на прежнее место."


def angle(q):
    return math.atan2(2 * (q.w * q.z + q.x * q.y), 1 - 2 * (q.z * q.z + q.y * q.y))


def location(p):
    return [p.position.x, p.position.y, angle(p.orientation)]


class Home(Node):
    def __init__(self):
        super().__init__("home")
        self.pivot_tree = str(Path(get_package_share_directory("robot_bringup")) / "config/pivot.xml")
        self.mapping = self.declare_parameter("mapping", True).value
        DATA.mkdir(exist_ok=True, parents=True)
        self.update_lock = (DATA / "mcu.lock").open("a")
        self.slot = None
        self.items = (
            json.loads((DATA / "items.json").read_text())
            if (DATA / "items.json").exists()
            else []
        )
        self.events = []
        log = DATA / "events.jsonl"
        if log.exists():
            with log.open() as f:
                for line in reversed(deque(f, maxlen=19)):
                    try:
                        self.events.append(json.loads(line))
                    except ValueError:
                        continue
        self.recovery = self.nav_result = self.trip_start = None
        self.after_pivot = None
        self.avoid = []
        self.contacts = ContactMemory()
        self.departure = None
        self.survey = None
        self.step = self.settling = None
        self.manual_id = None
        self.reserve = Reserve()
        self.return_at = None
        self.floor = self.map_msg = self.pose = self.goal = self.goal_handle = None
        self.mode = "idle"
        self.sequence = 0
        self.plan = []
        self.exploration = Exploration()
        self.ready = self.exploring = False
        self.pending_initial = None
        self.nav_manager = self.create_client(
            Trigger, "/navigation_lifecycle/is_active"
        )
        self.last_active = self.checked_at = 0.0
        self.check = None
        self.manual = self.nav = self.last = self.speed = ZERO
        self.fw = self.pose_ok = False
        self.points = np.empty((0, 2))
        self.rear_view = RearView()
        self.blocked_turn = None
        self.observation = None
        self.voltage = self.current = None
        self.dock_power = DockPower()
        self.pulse = None
        self.led_check = self.led_renew = 0.0
        self.geometry = self.ticks = None
        self.odom_pose = None
        self.odom_source = "wheel"
        self.last_tick = clock()
        self.manual_until = self.nav_until = self.scan_at = self.odom_at = (
            self.power_at
        ) = 0.0
        self.recheck = self.next_goal = self.goal_at = self.blocked_at = (
            self.revision
        ) = 0
        self.progress = Progress()
        self.tf = Buffer()
        self.listener = TransformListener(self.tf, self)
        qos = QoSProfile(depth=1, durability=DurabilityPolicy.TRANSIENT_LOCAL)
        self.guard = ScanGuard()
        self.search = None
        self.fit_job = self.draft = None
        self.tf_stamp = 0
        self.bad_scans = 0
        self.verify_pose = None
        if self.mapping:
            self.save_graph = self.create_client(
                SerializePoseGraph, "/slam_toolbox/serialize_map"
            )
            self.load_graph = self.create_client(
                DeserializePoseGraph, "/slam_toolbox/deserialize_map"
            )
            self.create_subscription(
                PoseWithCovarianceStamped, "/pose", self.slam_pose, 10
            )
            self.mapping_scan = self.create_publisher(LaserScan, "/mapping/scan", 1)
        self.planning = self.create_publisher(OccupancyGrid, "/planning_map", qos)
        self.led = self.create_publisher(String, "/SET_LED", 1)
        self.drive = self.create_publisher(TwistStamped, "/drive/validated", 1)
        self.init_pose = self.create_publisher(
            PoseWithCovarianceStamped, "/initialpose", 1
        )
        self.create_subscription(OccupancyGrid, "/map", self.map_update, qos)
        self.create_subscription(Plan, "/plan", self.path, 1)
        self.create_subscription(Plan, "/lookahead_collision_arc", self.arc, 1)
        self.create_subscription(Twist, "/drive/nav", self.velocity, 1)
        self.create_subscription(String, "/ESP32_RAW", self.raw, 10)
        self.create_subscription(Odometry, "/odom", self.odom, 1)
        self.create_subscription(String, "/odom/source", self.odometry_source, 1)
        self.create_subscription(
            LaserScan, "/ldlidar_node/scan", self.scan, qos_profile_sensor_data
        )
        self.create_subscription(
            PoseWithCovarianceStamped, "/amcl_pose", self.localization, qos
        )
        self.client = ActionClient(self, NavigateToPose, "navigate_to_pose")
        self.planner = ActionClient(self, ComputePathToPose, "compute_path_to_pose")
        self.map_session = os.urandom(8).hex()
        self.costmap_bridge = CostmapBridge(self, DATA)
        self.sock = socket.socket(socket.AF_UNIX, socket.SOCK_DGRAM)
        self.sock.setblocking(False)
        endpoint = DATA / "home.sock"
        endpoint.unlink(missing_ok=True)
        self.sock.bind(str(endpoint))
        self.create_timer(0.025, self.requests)
        self.create_timer(0.05, self.tick)
        self.event("Создание карты" if self.mapping else POSE)

        if self.mapping and (DATA / "resume-once").is_dir():
            self.import_draft(DATA / "resume-once")

    def import_draft(self, folder):
        """One-shot handoff of a frozen draft across a navigation upgrade.

        The operator stages a *copy* of a graph and its original occupancy
        grid. Do not send live scans to a new graph or assume the last pose.
        """
        grid = OccupancyGrid()
        grid.header.frame_id = "map"
        grid.header.stamp = self.get_clock().now().to_msg()
        with np.load(folder / "grid.npz", allow_pickle=False) as data:
            cells = data["cells"]
            grid.info.height, grid.info.width = cells.shape
            grid.info.resolution = float(data["resolution"])
            origin = grid.info.origin
            origin.orientation.w = 1.
            origin.position.x, origin.position.y = map(float, data["origin"])
            grid.data.frombytes(cells.astype(np.int8).tobytes())
        self.guard.lost = True
        self.map_update(grid)
        # Consume only this request. A later reset must start with a clean map.
        staging = Path(self.draft.directory.name) / "checkpoint"
        shutil.move(str(folder), str(staging))
        self.draft.base = str(staging / "paused")
        self.draft.locked = True
        self.event("Черновик восстановлен. Ищу позицию по лидару")

    def event(self, text):
        event = {"time": int(time.time()), "text": text}
        self.events = [event] + self.events[:19]
        self.get_logger().info(text)
        with (DATA / "events.jsonl").open("a") as f:
            f.write(json.dumps(event, ensure_ascii=False) + "\n")

    def raw(self, msg):
        if not msg.data.startswith("POS "):
            return
        self.fw = " FW=2 WD=400 EN=1 " in msg.data
        slot = re.search(r" OTA=1 SLOT=(app[01]) ", msg.data)
        self.slot = slot[1] if slot else None
        pulse = re.search(r" PULSE=(-?\d+) ", msg.data)
        self.pulse = int(pulse[1]) if pulse else None
        enc = re.search(r"ENC L=(-?[0-9]+) R=(-?[0-9]+)", msg.data)
        self.ticks = list(map(int, enc.groups())) if enc else None
        m = re.search(r"GEO=([0-9.,]+)", msg.data)
        if m:
            self.geometry = m[1]
        m = re.search(r"PWR V=([-0-9.]+) I=([-0-9.]+)", msg.data)
        if m:
            try:
                self.voltage, self.current = map(float, m.groups())
            except ValueError:
                return
            self.power_at = clock()

    def fresh(self, stamp, timeout):
        age = (
            self.get_clock().now().nanoseconds - stamp.sec * 10**9 - stamp.nanosec
        ) * 1e-9
        return -0.10 <= age < timeout

    def scan(self, msg):
        if not self.fresh(msg.header.stamp, 0.45):
            return
        self.points = project(msg.ranges, msg.angle_min, msg.angle_increment)
        self.observation = dock(self.points)
        now = clock()
        if self.search and now - self.scan_at > 0.45:
            self.search.reset()
        self.scan_at = now if coverage(self.points) else 0.0
        if not (self.scan_at and self.odom_pose and now - self.odom_at < 0.35):
            if self.search:
                self.search.reset()
            return
        stamp = msg.header.stamp
        self.rear_view.add(stamp.sec + stamp.nanosec * 1e-9, self.odom_pose, self.points)
        if not self.mapping:
            self.check_position(now)
            return
        if self.draft and self.draft.stage:
            self.resume_scan(msg)
            return
        if self.draft and self.draft.locked:
            return self.try_draft_match(now, stamp)
        lost = self.guard.lost
        driving = self.mode not in ("manual", "idle") and self.last != ZERO
        if self.guard.accept(self.points, self.odom_pose, now if driving else None):
            self.mapping_scan.publish(msg)
            if lost:
                self.finish_draft()
        elif self.guard.lost and not lost:
            self.localization_lost(SLIP if self.guard.slipping else MOVED)
            self.pause_draft()
        elif self.draft:
            self.try_draft_match(now, stamp)

    def try_draft_match(self, now, stamp):
        if self.search.enabled and self.load_graph.service_is_ready() and self.save_graph.service_is_ready():
            # Give the short return-to-origin guard priority over graph reload.
            if not self.fit_ready() or self.fit_job or self.guard.good:
                self.search.reset()
                return
            try:
                match = self.search.candidate(
                    now, stamp.sec * 10**9 + stamp.nanosec, self.points, self.odom_pose
                )
                if match is not None:
                    self.draft.begin(match, self.odom_pose, automatic=True)
                    self.sequence += 1
                    self.event("Нашёл позицию на черновике. Проверяю привязку")
            except (ArithmeticError, IndexError, OSError, RuntimeError, ValueError, MemoryError) as exc:
                self.get_logger().warning(f"Automatic draft match failed: {exc}")
                self.search.disable()
                self.draft.cancel("Не удалось восстановить черновик. Укажите позицию")

    def pause_draft(self):
        if self.floor and not self.draft:
            self.draft = DraftResume(self.save_graph, self.load_graph)
            self.search = DraftSearch(self.floor)

    def finish_draft(self):
        if self.search:
            self.search.worker.shutdown(wait=False, cancel_futures=True)
        if self.draft:
            self.draft.directory.cleanup()
        self.draft = self.search = None
        self.event("Сканы снова совпадают. Построение карты продолжено")

    def slam_pose(self, msg):
        if self.draft and msg.header.frame_id == "map":
            self.draft.observe(msg.header.stamp, location(msg.pose.pose))

    def resume_scan(self, msg):
        draft = self.draft
        try:
            if (
                not self.fit_ready()
                or not near(self.odom_pose, draft.odom, 0.015, 0.025)
                or not draft.matches(self.search.locator, draft.target, self.points)
            ):
                raise ValueError("Скан изменился. Уточните позицию на карте")
            if draft.advance(
                msg,
                self.points,
                self.search.locator,
                self.mapping_scan.publish,
                self.pose,
                self.tf_stamp,
            ):
                self.guard = ScanGuard()
                self.guard.accept(self.points, self.odom_pose)
                self.finish_draft()
        except (OSError, RuntimeError, ValueError) as exc:
            self.get_logger().warning(str(exc))
            draft.cancel(
                str(exc)
                if isinstance(exc, ValueError)
                else "Не удалось восстановить черновик. Повторите выбор позиции"
            )

    def check_position(self, now):
        if not self.search or self.pending_initial:
            return
        if self.verify_pose:
            if now < self.verify_until:
                return
            self.verify_pose = None
        if self.pose_ok:
            self.guard.accept(self.points, self.odom_pose)
            if self.pose:
                score = self.search.locator.agreement(self.pose, self.points)
                self.bad_scans = self.bad_scans + 1 if score < 0.42 else 0
            if self.guard.lost or self.bad_scans >= 4:
                self.localization_lost("Положение потеряно. Ищу робота на карте")
            return
        if self.mode != "idle" or self.speed != ZERO or self.updating():
            self.search.reset()
            return
        try:
            candidate = self.search.update(now, self.points)
        except (
            ArithmeticError,
            IndexError,
            ValueError,
            RuntimeError,
            MemoryError,
        ) as exc:
            self.get_logger().error(f"Scan matching failed: {exc}")
            return
        if candidate is not None:
            self.initialize(candidate, automatic=True)

    def initialize(self, p, automatic=False):
        if self.search:
            self.search.reset()
        msg = PoseWithCovarianceStamped()
        stamp = PoseStamped()
        self.set_pose(stamp, p)
        msg.header = stamp.header
        msg.pose.pose = stamp.pose
        msg.pose.covariance[0] = msg.pose.covariance[7] = 0.0025 if automatic else 0.04
        msg.pose.covariance[35] = 0.0025 if automatic else 0.06
        self.reserve = Reserve()
        self.pose_ok = False
        self.verify_pose = None
        self.pending_initial = (msg, clock() + 8.0, 0.0, None)
        self.event(
            "Проверяю положение на карте" if automatic else "Ожидание локализации"
        )

    def odometry_source(self, msg):
        self.odom_source = msg.data
        if msg.data != "slip" or self.mode in ("idle", "manual") or self.last == ZERO:
            return
        # Slipping wheels alone do not invalidate the map. Stop before a
        # guarded retreat, never initiate a second reverse during a failed one.
        if self.reason(True) or self.mode == "recover" or self.last[0] < -.01:
            return self.stop("Пробуксовка. Проверьте колёса и путь")
        if self.last[0] > .01 and self.goal_handle and self.pose:
            return self.recover(clock(), self.last, "Пробуксовка", contact=True)
        if self.survey:
            return self.interrupt_survey(clock())
        if self.goal_handle and self.exploring:
            return self.recover(clock(), self.last, "Пробуксовка при повороте")
        self.stop("Пробуксовка. Проверьте колёса и путь")

    def odom(self, msg):
        if not self.fresh(msg.header.stamp, 0.3):
            return
        self.odom_pose = location(msg.pose.pose)
        self.speed = (msg.twist.twist.linear.x, msg.twist.twist.angular.z)
        self.odom_at = clock()

    def localization(self, msg):
        if self.mapping:
            return
        c = msg.pose.covariance
        reliable = max(c[0], c[7]) < 0.12 and c[35] < 0.15
        if self.pending_initial:
            initial, _, _, sent = self.pending_initial
            estimate = location(msg.pose.pose)
            if (
                sent is None
                or rclpy.time.Time.from_msg(msg.header.stamp).nanoseconds < sent
                or not reliable
                or not near(estimate, location(initial.pose.pose), 0.35, 0.35)
                or not self.search
                or self.search.locator.agreement(estimate, self.points) < 0.55
            ):
                return
            self.pending_initial = None
            self.verify_pose = estimate
            self.verify_until = clock() + 1.0
            self.guard = ScanGuard()
            self.bad_scans = 0
            return
        # An unsolicited pose from before a lift cannot authorize movement again.
        if self.pose_ok and not reliable:
            self.localization_lost("Локализация потеряна")

    def localization_lost(self, text):
        self.pose_ok = False
        self.verify_pose = None
        if self.search:
            self.search.reset()
        # Pause mapping or autonomous travel, but keep the operator in control.
        if self.mode == "manual":
            self.event(text)
        else:
            self.stop(text)

    def path(self, msg):
        if self.goal:
            self.plan = [location(p.pose)[:2] for p in msg.poses[::2]]

    def arc(self, msg):
        if (
            self.trip_start and self.goal_handle and msg.header.frame_id == "odom"
            and self.fresh(msg.header.stamp, 0.3)
        ):
            self.trip_start.observe(
                clock(), [(p.pose.position.x, p.pose.position.y) for p in msg.poses]
            )

    def velocity(self, msg):
        if self.goal_handle and self.goal:
            self.nav = (msg.linear.x, msg.angular.z)
            if self.nav != ZERO:
                self.trip_start = None
            self.nav_until = clock() + 0.24

    def map_update(self, msg):
        # Keep the original grid visible until a resumed graph has been verified.
        if self.draft and msg is not self.map_msg:
            return
        self.map_msg = msg
        g = msg.info
        self.floor = Floor(
            np.frombuffer(msg.data, dtype=np.int8).reshape(g.height, g.width),
            g.resolution,
            [g.origin.position.x, g.origin.position.y],
            self.items,
            self.avoid,
            self.contacts.polygons,
        )
        if self.mapping and self.guard.lost:
            self.pause_draft()
        if not self.mapping and self.search is None:
            self.search = Search(self.floor)
        self.revision += 1
        self.publish_map()

    def publish_map(self):
        msg = OccupancyGrid()
        msg.header = self.map_msg.header
        msg.info = self.map_msg.info
        msg.data.frombytes(self.floor.grid.tobytes())
        self.planning.publish(msg)

    def refresh_pose(self):
        self.pose = None
        try:
            t = self.tf.lookup_transform("map", "base_footprint", rclpy.time.Time())
            if not self.fresh(t.header.stamp, 0.5):
                return
            # The odom edge alone must not hide a stale global transform.
            global_tf = self.tf.lookup_transform("map", "odom", rclpy.time.Time())
            if (
                abs(
                    self.get_clock().now().nanoseconds
                    - rclpy.time.Time.from_msg(global_tf.header.stamp).nanoseconds
                )
                > 1e9
            ):
                return
            self.tf_stamp = rclpy.time.Time.from_msg(global_tf.header.stamp).nanoseconds
            p = t.transform.translation
            self.pose = [p.x, p.y, angle(t.transform.rotation)]
            if (
                self.verify_pose
                and clock() < self.verify_until
                and clock() - self.scan_at < 0.45
                and near(self.pose, self.verify_pose, 0.15, 0.12)
            ):
                self.verify_pose = None
                if self.search.locator.agreement(self.pose, self.points) >= 0.55:
                    self.search.reset()
                    if self.odom_pose:
                        self.guard.accept(self.points, self.odom_pose)
                    self.pose_ok = True
                    self.event("Положение на карте определено")
        except TransformException:
            pass

    def updating(self):
        try:
            fcntl.flock(self.update_lock, fcntl.LOCK_SH | fcntl.LOCK_NB)
        except BlockingIOError:
            return True
        fcntl.flock(self.update_lock, fcntl.LOCK_UN)
        return False

    def reason(self, auto):
        if self.updating():
            return "Обновление ESP32. Движение заблокировано"
        now = clock()
        if now - self.odom_at > 0.35:
            return "Нет свежей одометрии"
        if not self.fw:
            return "Нужна прошивка ESP32 v2 с watchdog"
        if now - self.power_at > 0.7:
            return "Нет данных питания"
        if self.voltage < 13.8:
            return "Низкое напряжение батареи"
        if self.draft and self.draft.stage:
            return "Проверяю позицию на черновике…"
        if not auto:
            return None
        if now - self.scan_at > 0.45 or len(self.points) < 40:
            return "Нет свежего скана LD19"
        if self.mapping and self.guard.lost:
            if self.draft and self.draft.error:
                return self.draft.error
            if self.draft and self.search.enabled and self.mode == "idle":
                if self.search.ambiguous:
                    return "Нет однозначного совпадения. Укажите позицию или дождитесь проверки"
                return f"Ищу позицию на черновике · {len(self.search.votes)} из 3. Укажите позицию или дождитесь проверки"
            return SLIP if self.guard.slipping else MOVED
        if not self.mapping and not self.pose_ok:
            if self.pending_initial or self.verify_pose:
                return "Проверяю положение на карте"
            if self.search and self.search.votes:
                return f"Сверяю положение по лидару · {len(self.search.votes)} из 3"
            if self.search and self.search.ambiguous:
                return "Продолжаю поиск. Освободите обзор лидара или укажите позицию"
            return "Ищу положение на карте"
        if not self.floor:
            return "Ожидание карты"
        if not self.pose:
            return POSE
        if not self.ready:
            return "Навигация запускается"
        return None

    def output(self, vw):
        msg = TwistStamped()
        msg.header.stamp = self.get_clock().now().to_msg()
        msg.twist.linear.x, msg.twist.angular.z = vw
        self.drive.publish(msg)
        self.last = vw

    def stop(self, text):
        self.output(ZERO)
        self.sequence += 1
        if self.draft and self.draft.stage:
            self.draft.cancel("Проверка отменена. Укажите позицию заново")
        self.pending_initial = self.verify_pose = None
        self.departure = self.manual_id = self.return_at = None
        self.survey = self.blocked_turn = None
        self.step = self.settling = None
        self.recovery = self.nav_result = self.trip_start = None
        self.after_pivot = None
        if self.avoid:
            self.avoid.clear()
            self.map_update(self.map_msg)
        if text != "На месте":
            self.reserve = Reserve()
        if self.goal_handle:
            self.goal_handle.cancel_goal_async()
        was_active = self.mode != "idle"
        self.goal_handle = self.goal = None
        self.plan = []
        self.mode = "idle"
        self.manual_until = self.nav_until = self.blocked_at = 0
        self.exploring = False
        self.progress = Progress()
        if was_active or text != "Стоп":
            self.event(text)

    def at_dock(self):
        return self.observation and self.observation["range_m"] < 0.27

    def fit_ready(self):
        return (
            self.search is not None
            and (not self.mapping or self.guard.lost)
            and self.mode == "idle"
            and self.speed == ZERO
            and self.last == ZERO
            and not self.updating()
            and clock() - self.odom_at < 0.35
            and clock() - self.scan_at < 0.45
        )

    def fit_preview(self, c, peer):
        if self.draft and self.draft.stage:
            raise ValueError("Идёт проверка позиции")
        if not self.fit_ready() or c.get("session") != self.map_session:
            raise ValueError(
                "Нужны неподвижный робот, свежий скан и сохранённая карта или черновик на паузе"
            )
        yaw = c.get("yaw")
        if yaw is not None and (
            type(yaw) not in (float, int)
            or not math.isfinite(yaw)
            or abs(yaw) > math.tau
        ):
            raise ValueError("Проверьте направление")
        hint = xy(c["p"]) + [yaw]
        if self.draft:
            self.search.disable()
        # Share the single background worker with global localization. Retain
        # only the latest pending hint, never a queue of obsolete gestures.
        if self.fit_job:
            old, client, *_ = self.fit_job
            old.cancel()
            self.fit_reply(client, {"error": "Положение уточняется заново"})
        job = self.search.worker.submit(
            self.search.locator.search, self.points.copy(), hint
        )
        self.fit_job = (job, peer, self.sequence, self.odom_pose, clock(), self.search)

    def fit_reply(self, peer, data):
        try:
            self.sock.sendto(json.dumps(data, allow_nan=False).encode(), peer)
        except OSError:
            pass

    def finish_fit(self):
        if not self.fit_job:
            return
        job, peer, seq, odom, since, search = self.fit_job
        if not job.done() and clock() - since < 4.0:
            return
        self.fit_job = None
        if (
            not job.done()
            or seq != self.sequence
            or search is not self.search
            or not self.fit_ready()
            or not near(odom, self.odom_pose, 0.015, 0.025)
        ):
            job.cancel()
            return self.fit_reply(
                peer, {"error": "Не удалось проверить позицию. Повторите выбор"}
            )
        try:
            pose = job.result()
            if pose and self.search.locator.agreement(pose, self.points) >= 0.55:
                return self.fit_reply(peer, {"pose": pose, "session": self.map_session})
        except (
            ValueError,
            RuntimeError,
            ArithmeticError,
            IndexError,
            MemoryError,
        ) as exc:
            self.get_logger().error(f"Scan preview failed: {exc}")
        self.fit_reply(
            peer, {"error": "Нет однозначного совпадения. Уточните точку и направление"}
        )

    def preview(self, c, peer):
        # Use the same planner as the navigation tree, without sending a drive
        # goal or blocking the executor that runs the watchdog and STOP.
        if self.mode != "idle":
            raise ValueError("Сначала остановите задание")
        error = self.reason(True)
        if error:
            raise ValueError(error)
        target = xy(c["p"])
        if not self.floor.valid(target):
            raise ValueError("Выберите свободное место дальше от стены")
        if not self.planner.server_is_ready():
            raise ValueError("Планировщик запускается")
        goal = ComputePathToPose.Goal()
        goal.planner_id = "Pivot" if not self.at_dock() and math.dist(self.pose[:2], target) < .035 else "GridBased"
        yaw = float(c.get("yaw", 0.))
        if not math.isfinite(yaw):
            raise ValueError("Проверьте направление")
        self.set_pose(goal.goal, target + [yaw])
        x, y, a = self.pose
        start = [x, y]
        if self.at_dock():
            # The first 20 cm are driven straight before Nav2 takes over.
            x += 0.20 * math.cos(a)
            y += 0.20 * math.sin(a)
        goal.use_start = True
        self.set_pose(goal.start, [x, y, a])
        seq = self.sequence

        def reply(data):
            try:
                self.sock.sendto(json.dumps(data, allow_nan=False).encode(), peer)
            except OSError:
                pass  # The preview may already have been superseded.

        def finished(future):
            result = None if future.exception() else future.result()
            if seq != self.sequence or self.mode != "idle" or self.reason(True):
                return reply({"error": "Положение робота изменилось"})
            if (
                not result
                or result.status != GoalStatus.STATUS_SUCCEEDED
                or not result.result.path.poses
            ):
                return reply({"error": "Нет маршрута до этой точки"})
            poses = result.result.path.poses
            path = [start] + [
                location(p.pose)[:2]
                for p in poses[:: max(1, math.ceil(len(poses) / 1200))]
            ]
            if path[-1] != location(poses[-1].pose)[:2]:
                path.append(location(poses[-1].pose)[:2])
            reply({"path": path})

        def accepted(future):
            handle = None if future.exception() else future.result()
            if not handle or not handle.accepted:
                return reply({"error": "Планировщик недоступен"})
            handle.get_result_async().add_done_callback(finished)

        self.planner.send_goal_async(goal).add_done_callback(accepted)

    def start_mission(self, target=None):
        # Only an explicit user mission can initiate a straight departure.
        # Nav2 cannot turn with the station touching the rear of the robot.
        if self.at_dock():
            self.departure = (clock(), self.odom_pose, target)
            self.mode = "depart"
            self.event("Выезд с дока")
        elif target:
            self.navigate(target)
            if math.dist(target[:2], self.pose[:2]) >= 0.30:
                self.trip_start = TripStart(clock(), self.odom_pose)
        else:
            self.mode = "explore"

    def navigate(self, p):
        if not self.floor.valid(p):
            raise ValueError("Выберите свободное место дальше от стены")
        self.sequence += 1
        seq = self.sequence
        self.nav_result = self.trip_start = None
        self.plan = []
        self.goal_at = clock()
        self.goal = p
        self.mode = "explore" if self.exploring else "navigate"
        goal = NavigateToPose.Goal()
        if math.dist(p[:2], self.pose[:2]) < .035:
            goal.behavior_tree = self.pivot_tree
        self.set_pose(goal.pose, p)
        future = self.client.send_goal_async(goal)
        future.add_done_callback(lambda f: self.accepted(seq, f))

    def accepted(self, seq, future):
        if future.exception():
            if seq == self.sequence:
                self.stop("Сбой Nav2")
            return
        h = future.result()
        if seq != self.sequence:
            if h.accepted:
                h.cancel_goal_async()
            return
        if not h.accepted:
            self.finish(False)
            return
        self.goal_handle = h
        self.nav_result = h.get_result_async()
        self.nav_result.add_done_callback(lambda f: self.result(seq, f))

    def result(self, seq, f):
        if seq != self.sequence:
            return
        status = None if f.cancelled() or f.exception() else f.result().status
        now = clock()
        # Humble reports ABORTED for many failures. Require a path, repeated
        # stationary controller projections and no accepted motion command.
        if (
            status == GoalStatus.STATUS_ABORTED and self.mode == "navigate"
            and self.trip_start and self.plan and self.odom_pose
            and self.trip_start.blocked(now, self.odom_pose)
            and not self.reason(True) and not self.at_dock()
        ):
            self.output(ZERO)
            # A lattice approach may start with a short forward arc even
            # when the destination is behind. Retain the actual U-turn bearing.
            direct = [self.goal[:2]]
            path = direct if abs(initial_turn(self.pose, direct)) >= math.radians(135) else self.plan
            self.recovery = Retreat(now, self.pose, self.goal, f, trip_path=path)
            self.goal_handle = self.goal = self.trip_start = None
            self.plan = []
            self.nav_until = self.blocked_at = 0
            self.progress = Progress()
            self.mode = "recover"
            self.event("Нет места для поворота. Проверяю путь сзади")
            return
        self.finish(status == GoalStatus.STATUS_SUCCEEDED)

    def finish(self, success):
        self.output(ZERO)
        self.goal_handle = None
        self.nav_until = self.blocked_at = 0
        self.progress = Progress()
        if self.after_pivot is not None:
            (target, heading), self.after_pivot = self.after_pivot, None
            if not success or self.reason(True) or not self.floor.valid(target):
                return self.stop("Не удалось развернуться для поездки")
            if heading is not None:
                # Finish the chosen rotation before allowing a forward arc.
                # A single >π rotation would let RPP choose the opposite side.
                if not self.pose or not self.floor.valid(self.pose) or not self.floor.allowed(self.pose):
                    return self.stop("Недостаточно места для завершения разворота")
                self.after_pivot = (target, None)
                self.navigate([*self.pose[:2], heading])
                return
            self.event("Продолжаю поездку к цели")
            self.navigate(target)
            return
        if not self.exploring:
            arrival = (
                "У дока. Подключите зарядку" if self.mode == "return" else "На месте"
            )
            self.stop(arrival if success else "Маршрут недоступен")
            return
        self.exploration.record(self.goal, success)
        self.goal = None
        self.plan = []
        self.next_goal = clock() + 1.6

    def recover(self, now, target, reason, *, contact=False, visible=False):
        if contact and target[0] > .01 and self.pose and self.map_msg:
            # Even an unsuccessful reverse or a STOP must not erase a
            # confirmed slip. Keep it out of the user's saved floor and SLAM.
            self.output(ZERO)
            self.contacts.add(now, self.pose)
            self.map_update(self.map_msg)
        if not (
            self.exploring and self.mode == "explore" and self.goal_handle and self.goal
        ):
            return self.stop(reason)
        self.output(ZERO)
        self.sequence += 1  # Ignore late plan completion after cancelling this goal.
        self.goal_handle.cancel_goal_async()
        self.goal_handle = None
        self.nav_until = self.blocked_at = 0
        self.plan = []
        self.progress = Progress()
        if target[0] <= 0.01:
            # Turning in place gives no reliable forward direction for a retreat.
            self.event("Разворот заблокирован. Выбираю другую точку")
            return self.finish(False)
        attempt = Retreat(now, self.pose, self.goal, self.nav_result,
                          contact=contact, visible=visible)
        if not self.exploration.allow_detour(attempt.patch):
            return self.stop("Не удалось объехать препятствие. Проверьте колёса и путь")
        if attempt.visible:
            self.exploration.record(self.goal, False)
            self.exploration.rescanned = True
            self.nav_result = None
        self.goal = None
        self.recovery = attempt
        self.mode = "recover"
        self.event(reason + (". Проверяю объезд" if attempt.visible else ". Проверяю путь сзади"))

    def escape_turn(self, now):
        if self.at_dock() or not blocked(self.points, .18, 0):
            return None
        return SurveyTurn.escape(
            now, self.odom_pose, self.floor, self.pose,
            self.floor.with_contacts(self.points, self.pose),
            self.exploration.maneuvers(self.pose, obstructed=True),
        )

    def begin_escape_turn(self, turn):
        self.exploration.repositions.append((tuple(self.pose[:2]), turn.direction))
        self.exploration.rescanned = True
        self.survey = turn
        self.progress = Progress()
        side = "влево" if turn.direction > 0 else "вправо"
        self.event(f"Поворачиваюсь {side} для объезда")

    def clear_start(self, now):
        """Check the first exit before Nav2 can pivot into a tight corner."""
        run = self.exploration
        if (run.arrived or run.rescanned or run.repositions or run.visited
                or self.goal_handle or self.nav_result or self.at_dock()
                or self.contacts.near(self.pose) or not self.floor.allowed(self.pose)
                or abs(self.speed[0]) > .015 or abs(self.speed[1]) > .06
                or not blocked(self.points, .18, 0)):
            return False
        turn = self.escape_turn(now)
        if turn:
            self.begin_escape_turn(turn)
            return True
        # No action has been sent yet. Require a clear, measured rear corridor
        # and a predicted exit, then check both again from live observations.
        attempt = Retreat(now, self.pose, None, None, visible=True)
        choices = run.maneuvers(self.pose, obstructed=True)
        if (not attempt.short_release(
                self.floor, self.pose, self.points, choices, self.release_status)
                or not run.allow_detour(attempt.patch)):
            return False
        run.rescanned = True
        self.recovery = attempt
        self.mode = "recover"
        self.begin_reverse(now)
        return True

    def begin_reverse(self, now):
        attempt = self.recovery
        attempt.start = tuple(self.odom_pose)
        attempt.start_scan = self.points.copy()
        attempt.since = now
        self.event(f"Отъезжаю назад на {attempt.release * 100:g} см")

    def retreat(self, now, dt):
        attempt = self.recovery
        if attempt.start is None:
            # Wait for Nav2 to yield control, a fresh scan and the wheels to settle.
            if now - attempt.since > 2.5:
                return self.stop("Не удалось подготовить безопасный откат")
            if (
                not attempt.result.done()
                or now - attempt.since < 0.35
                or self.scan_at <= attempt.since
                or abs(self.speed[0]) > 0.015
                or abs(self.speed[1]) > 0.06
            ):
                return
            if attempt.result.cancelled() or attempt.result.exception():
                return self.stop("Не удалось отменить маршрут")
            if attempt.visible and (not blocked(self.points, .18, 0) or self.escape_turn(now)):
                return self.detour(now, "Проверяю проход без отката")
            known = self.exploration.straight_back(self.pose) if attempt.contact else 0.
            ready = attempt.select_distance(known, self.reverse_status)
            if (not ready and attempt.visible and not self.contacts.near(self.pose)
                    and not self.at_dock() and self.reverse_status(attempt.distance) is False):
                ready = attempt.short_release(
                    self.floor, self.pose, self.points, self.exploration.maneuvers(self.pose),
                    self.release_status,
                )
            if not ready:
                if now - attempt.since < 0.85:
                    return  # Wait stopped for more rear returns.
                if attempt.trip_path is not None:
                    return self.stop("Поворот заблокирован. Безопасный откат невозможен")
                if attempt.contact:
                    return self.stop("Пробуксовка. Нет подтверждённого пути для безопасного отката")
                return self.detour(now, "Сзади нет места. Ищу объезд без отката")
            if (
                attempt.trip_path is not None
                and abs(initial_turn(self.pose, attempt.trip_path)) >= math.radians(135)
                and self.reverse_status(0.20)
            ):
                # A rearward goal needs room for both rear corners to sweep past.
                attempt.distance, attempt.release = 0.20, 0.18
            self.begin_reverse(now)
        try:
            remaining = attempt.remaining(now, self.odom_pose)
        except ValueError as exc:
            return self.stop(str(exc))
        travel_cm = 100 * (attempt.distance - remaining)
        cmd = limited(self.last, (-attempt.command_speed(remaining), 0.0), dt)
        clear = (self.release_status(remaining) if attempt.visible and attempt.release < .10
                 else self.reverse_status(remaining))
        if clear is False or blocked(self.points, *cmd):
            return self.stop("Путь сзади перекрыт. Откат остановлен")
        if clear is None:
            self.output(ZERO)
            if attempt.wait_scan is None:
                attempt.wait_scan = now
                attempt.progress = Progress()
                self.event("Жду полный обзор сзади")
            if now - attempt.wait_scan > 0.65:
                return self.stop("Недостаточно данных лидара сзади. Откат остановлен")
            return
        attempt.wait_scan = None
        if attempt.complete(remaining):
            self.get_logger().info(f"Откат по одометрии {travel_cm:.1f} см")
            return self.detour(now, "Проверяю откат" if attempt.trip_path is not None else "Ищу объезд")
        if attempt.progress.stalled(now, cmd, self.odom_pose, self.speed):
            return self.stop(
                f"Откат остановлен. Нет продвижения, пройдено {travel_cm:.1f} см"
            )
        self.output(cmd)

    def release_status(self, distance):
        if self.observation or self.avoid or self.contacts.near(self.pose):
            return False
        return self.reverse_status(distance, compact=True)

    def reverse_status(self, distance, *, compact=False):
        if (self.at_dock() or not self.floor.allowed(self.pose)
                or not self.floor.rear_free(self.pose, distance, compact=compact)):
            return False
        return self.rear_view.status(self.get_clock().now().nanoseconds * 1e-9, distance)

    def detour(self, now, text):
        self.output(ZERO)
        # A lateral lidar return is already located by Nav2. Projecting it
        # onto the centreline can close the only exit from the starting cell.
        if (self.recovery.trip_path is None and self.recovery.goal is not None
                and not self.recovery.contact and not self.recovery.visible):
            self.avoid.append(self.recovery.patch)
            self.map_update(self.map_msg)
        elif self.recovery.goal is None:
            # A planner failure does not locate a physical obstacle.
            self.exploration.wait_revision = self.revision
        self.mode = "detour"
        self.next_goal = now + 1.0  # Allow the 2 Hz global costmap to ingest the patch.
        self.event(text)

    def retry_frontier(self, now):
        if now < self.next_goal:
            return
        if abs(self.speed[0]) > 0.015 or abs(self.speed[1]) > 0.06:
            return self.stop("Колёса не остановились после отката")
        # No scan is expected if the rear was blocked and we skipped reverse.
        if self.recovery.start is not None and (
            self.scan_at < self.next_goal - 0.5
            or not self.recovery.scan_confirms_reverse(self.points)
        ):
            return self.stop("Лидар не подтвердил откат. Проверьте колёса и путь")
        moved = self.recovery.start is not None
        goal = self.recovery.goal
        trip_path = self.recovery.trip_path
        contact = self.recovery.contact
        visible = self.recovery.visible
        self.recovery = None
        if trip_path is not None:
            if not moved or not self.floor.valid(goal):
                return self.stop("После отката цель недоступна")
            direction = turnaround(self.points, self.pose, trip_path)
            if abs(initial_turn(self.pose, trip_path)) >= math.radians(135) and not direction:
                return self.stop("После отката всё ещё нет места для разворота")
            if direction:
                if not self.floor.valid(self.pose) or not self.floor.allowed(self.pose):
                    return self.stop("Недостаточно места для разворота на карте")
                # An intermediate heading makes Nav2 use the selected side even
                # when the other direction is a few degrees shorter.
                x, y, yaw = self.pose
                self.after_pivot = (goal, yaw + initial_turn(self.pose, trip_path))
                self.event("После отката поворачиваюсь " + ("влево" if direction > 0 else "вправо"))
                self.navigate([x, y, yaw + direction * math.pi / 2])
                return
            self.event("Откат подтверждён. Повторяю поездку")
            self.navigate(goal)  # Only start_mission arms the one permitted retry.
            return
        self.mode = "explore"
        if visible:
            if self.scan_at <= self.next_goal - .5:
                return self.stop("Нет свежего скана для объезда")
            turn = self.escape_turn(now)
            if turn:
                self.begin_escape_turn(turn)
            else:
                self.event("Выбираю другой маршрут")
            return
        if goal is None:
            if not moved:
                self.event("Сзади нет места. Выбираю другую цель")
            else:
                self.exploration.retry_failed(self.exploration.wait_revision)
                self.event("Откат подтверждён. Заново ищу маршрут")
            self.next_goal = now
            return
        if contact:
            # Try another frontier first. Keep the failed one eligible for a
            # later approach from the side after a new scan or alternate route.
            run = self.exploration
            run.record(goal, False)
            self.nav_result = None  # The cancelled goal no longer owns recovery.
            points = self.floor.with_contacts(self.points, self.pose)
            direction = Retreat.after_contact(points, run.maneuvers(self.pose))
            if direction is None or self.at_dock() or not self.floor.allowed(self.pose):
                return self.stop("Откат подтверждён. Недостаточно места для безопасного объезда")
            if direction:
                run.repositions.append((tuple(self.pose[:2]), direction))
                run.rescanned = True
                self.survey = SurveyTurn(now, self.odom_pose, direction)
                self.progress = Progress()
                self.event("Откат подтверждён. Поворачиваюсь для объезда")
                return
            self.event("Место пробуксовки отмечено. Ищу другой маршрут")
            return
        # Retry the same destination once with the temporary obstacle. Nav2
        # failure uses finish(False), which picks a different frontier.
        if (
            self.floor.valid(goal)
            and sum(math.dist(p, self.avoid[-1]) < 0.45 for p in self.avoid) == 1
        ):
            self.navigate(goal)
        else:
            self.exploration.record(goal, False)

        self.event("Продолжаю исследование")

    def backtrack(self):
        run = self.exploration
        refuge = run.refuge(self.floor, self.pose)
        if not refuge or self.at_dock():
            return False
        run.backtracks.append(refuge)
        run.returning = True
        self.event("Возвращаюсь к свободному участку пути")
        self.navigate(refuge)
        return True

    def reposition(self, now, blocked_turn=None):
        """Try distinct maneuvers after a Nav2 abort or interrupted survey."""
        run = self.exploration
        result = self.nav_result
        # A fresh draft may start in a pocket without any valid frontier.
        # Allow one forward clearance step even before the first Nav2 goal.
        startup = result is None and blocked_turn is None and not run.arrived and not run.repositions
        choices = [2] if startup else run.maneuvers(self.pose, blocked_turn)
        if (
            not choices or self.goal_handle or self.goal or self.at_dock()
            or not self.floor.allowed(self.pose)
            or abs(self.speed[0]) > 0.015 or abs(self.speed[1]) > 0.06
        ):
            return False
        if result is not None and (not result.done() or result.cancelled() or result.exception()
              or result.result().status != GoalStatus.STATUS_ABORTED):
            return False
        if (blocked_turn is None and not self.avoid and not self.contacts.near(self.pose)
                and not any(a == 2 and math.dist(q, self.pose[:2]) < .45
                                             for q, a in run.repositions)):
            preferred = 1
            if run.last_failure:
                x, y, a = self.pose
                dx, dy = run.last_failure[0] - x, run.last_failure[1] - y
                preferred = 1 if dy*math.cos(a) > dx*math.sin(a) else -1
            step = ClearanceStep.choose(now, self.odom_pose, self.floor, self.pose,
                                        self.points, preferred)
            if step:
                run.repositions.append((tuple(self.pose[:2]), 2))
                self.step = step
                self.output(ZERO)
                self.event("Освобождаю место для поворота")
                return True
        if result is None and blocked_turn is None:
            return False
        if result is not None and 0 in choices and self.reverse_status(Retreat.distance):
            action = 0
            self.recovery = Retreat(now, self.pose, None, result)
            self.mode = "recover"
            travel = run.straight_back(self.pose)
            if travel >= .16 and self.reverse_status(travel + .02):
                self.recovery.distance, self.recovery.release = travel + .02, travel
                self.event("Возвращаюсь по пройденному пути")
            else:
                self.event("Нет маршрута. Проверяю путь для отката")
        else:
            points = self.floor.with_contacts(self.points, self.pose)
            near_contact = self.contacts.near(self.pose)
            action = next((d for d in choices if d
                           and not blocked(points, 0, d * SurveyTurn.rate)
                           and (not near_contact or SurveyTurn.full_sweep(points, d))), None)
            if action is None:
                return False
            self.survey = SurveyTurn(now, self.odom_pose, action)
            run.rescanned = True
            run.retry_failed(self.revision)
            self.event("Пробую поворот в другую сторону" if blocked_turn else
                       "Поворачиваюсь для нового скана")
        run.repositions.append((tuple(self.pose[:2]), action))
        self.progress = Progress()
        return True

    def interrupt_survey(self, now):
        self.output(ZERO)
        self.blocked_turn = (now, self.survey.direction)
        self.survey = None
        self.blocked_at = 0
        self.progress = Progress()
        self.event("Поворот заблокирован. Проверяю другие манёвры")

    def follow_corridor(self):
        if (self.avoid or self.contacts.near(self.pose) or self.at_dock()
                or self.goal_handle or abs(self.speed[0]) > .015 or abs(self.speed[1]) > .06
                or blocked(self.points, .18, 0)):
            return False
        step = self.exploration.next_view(self.floor, self.pose, self.revision)
        if not step:
            return False
        self.event("Выбираю точку для следующего скана")
        self.navigate(step)
        return True

    def start_survey(self, now):
        # Only at startup, never retry a known obstruction or a recovery patch.
        if (
            self.exploration.rescanned
            or self.exploration.arrived
            or self.avoid
            or self.contacts.near(self.pose)
            or self.at_dock()
            or abs(self.speed[0]) > 0.015
            or abs(self.speed[1]) > 0.06
            or not self.floor.allowed(self.pose)
        ):
            return False
        x, y, yaw = self.pose
        preferred = -1 if self.floor.survey_goal((x, y, yaw - 0.50)) else 1
        self.survey = SurveyTurn.choose(now, self.odom_pose, self.points, preferred)
        if not self.survey:
            return False
        self.exploration.rescanned = True
        self.exploration.retry_failed(self.revision)
        self.progress = Progress()
        self.event("Осматриваюсь и заново ищу проход")
        return True

    def set_pose(self, stamped, p):
        stamped.header.frame_id = "map"
        stamped.header.stamp = self.get_clock().now().to_msg()
        pose = stamped.pose
        pose.position.x, pose.position.y = map(float, p[:2])
        pose.orientation.z, pose.orientation.w = math.sin(p[2] / 2), math.cos(p[2] / 2)

    def navigation_ready(self, now):
        # The action server is discoverable before its planner has been activated.
        if self.check and self.check.done():
            if not self.check.exception() and self.check.result().success:
                self.last_active = self.checked_at
            else:
                self.last_active = 0.0
            self.check = None
        if self.check and now - self.checked_at > 2:
            self.check.cancel()
            self.check = None
        if (
            self.check is None
            and now - self.checked_at > 0.8
            and self.nav_manager.service_is_ready()
        ):
            self.checked_at = now
            self.check = self.nav_manager.call_async(Trigger.Request())
        return now - self.last_active < 2.5 and self.client.server_is_ready()

    def send_initial(self, now):
        # The map may be available before DDS discovery of AMCL is complete.
        msg, until, retry, sent = self.pending_initial
        if self.mode != "idle" or now >= until:
            self.pending_initial = None
            self.event("AMCL не подтвердил положение. Укажите его ещё раз")
        elif now >= retry and self.init_pose.get_subscription_count() > 0:
            stamp = self.get_clock().now()
            msg.header.stamp = stamp.to_msg()
            self.init_pose.publish(msg)
            self.pending_initial = (msg, until, now + 1.5, sent or stamp.nanoseconds)

    def update_charge_led(self, now):
        if now < self.led_check:
            return
        self.led_check = now + 0.25
        stationary = (
            self.fw
            and self.mode == "idle"
            and self.last == ZERO
            and self.speed == ZERO
            and now - self.odom_at < 0.35
            and now - self.power_at < 0.7
            and now - self.scan_at < 0.45
        )
        was_on = self.dock_power.likely
        on = self.dock_power.update(now, self.observation, self.voltage, stationary)
        if self.pulse is not None and (on != was_on or (on and now >= self.led_renew)):
            self.led.publish(String(data=f"CHARGE_LED {int(on)}"))
            self.led_renew = now + 1.0

    def tick(self):
        now = clock()
        if (
            self.draft
            and self.draft.stage
            and (now > self.draft.deadline or not self.fit_ready())
        ):
            self.draft.cancel(
                "Проверка прервана. Убедитесь, что робот неподвижен, и повторите выбор"
            )
        self.update_charge_led(now)
        dt = now - self.last_tick
        self.last_tick = now
        if now >= self.recheck:
            self.refresh_pose()
            self.ready = self.navigation_ready(now)
            self.recheck = now + 0.10
        if self.pending_initial:
            self.send_initial(now)
        if self.reserve.target is not None:
            # Never resume after stale sensors, STOP, reset, or loss of localization.
            if self.reason(True) or dt > 0.3:
                return self.stop("Автовозврат отменён. Проверьте датчики")
            if self.reserve.due(now, self.voltage):
                p = self.reserve.target
                self.stop("Возврат к доку")
                if self.observation and self.observation["range_m"] < 0.3:
                    return self.stop("Робот уже у дока. Проверьте питание")
                self.mode = "return"
                self.return_at = (now + 1.0, p)
                return
        if self.mode == "idle":
            if self.contacts and self.contacts.expire(now):
                self.map_update(self.map_msg)
            return
        auto = self.mode != "manual"
        error = self.reason(auto)
        if error or dt > 0.3:
            return self.stop(error or "Задержка управления")
        if not auto:
            if now >= self.manual_until:
                return self.stop("Стоп")
            self.output(limited(self.last, self.manual, dt, manual=True))
            return
        if self.exploring and (self.departure or (self.mode == "explore" and self.goal_handle)):
            self.exploration.remember(self.pose)
        if self.step:
            try:
                target = self.step.command(now, self.odom_pose, self.floor, self.pose, self.points)
            except ValueError as exc:
                return self.stop(str(exc))
            if target == ZERO:
                self.output(ZERO)
                self.settling = now, self.step.direction
                self.step = None
                return
            return self.output(limited(self.last, target, dt))
        if self.settling:
            since, direction = self.settling
            self.output(ZERO)
            if now - since > 1.6:
                return self.stop("Нет подтверждения остановки после манёвра")
            if (self.scan_at <= since + .25 or abs(self.speed[0]) > .015
                    or abs(self.speed[1]) > .06):
                return
            self.settling = None
            self.survey = SurveyTurn.choose(now, self.odom_pose, self.points, direction)
            if self.survey:
                self.exploration.rescanned = True
                self.exploration.retry_failed(self.revision)
                self.event("Проверяю проход после смещения")
            else:
                self.event("Поворот всё ещё перекрыт. Ищу другой маршрут")
            return
        if self.mode == "recover":
            return self.retreat(now, dt)
        if self.mode == "detour":
            return self.retry_frontier(now)
        if self.return_at:
            when, p = self.return_at
            if now < when:
                return
            self.return_at = None
            if not self.floor.valid(p):
                return self.stop("Точка у дока недоступна")
            self.navigate(p)
            self.mode = "return"
            return
        if self.blocked_turn:
            since, direction = self.blocked_turn
            self.output(ZERO)
            if now - since > 1.8:
                return self.stop("Не нашёл безопасного манёвра для объезда")
            if now - since >= 0.4 and self.scan_at > since + 0.2:
                if self.reposition(now, direction):
                    self.blocked_turn = None
            return
        if self.departure:
            since, start, pending = self.departure
            travel = math.dist(start[:2], self.odom_pose[:2])
            if (
                now - since > (7 if travel >= .20 and self.exploring else 5)
                or abs(math.remainder(self.odom_pose[2] - start[2], math.tau)) > 0.15
            ):
                return self.stop("Не удалось выехать с дока")
            passing = (self.exploring and pending is None and not self.contacts.near(self.pose)
                       and passing_dock_support(travel, self.points, self.floor, self.pose))
            if travel >= 0.20 and not passing:
                self.output(ZERO)
                self.departure = None
                self.progress = Progress()
                if pending and blocked(self.points, 0, 0.3):
                    return self.stop("Нет места для разворота")
                if pending:
                    if not self.floor.valid(pending):
                        return self.stop("Маршрут недоступен")
                    self.navigate(pending)
                else:
                    self.mode = "explore"
                    self.next_goal = now + 1.0
                return
            # Keep going straight while a nearby support is in the corner sweep.
            target = (0.11 if passing else 0.15 if travel < 0.15 else 0.075, 0.0)
        elif self.survey:
            try:
                target = self.survey.command(now, self.odom_pose)
            except ValueError as error:
                return self.stop(str(error))
            if target == ZERO:
                self.output(ZERO)
                self.survey = None
                self.progress = Progress()
                self.next_goal = now + 1.6
                self.exploration.wait_revision = self.revision
                return
            if blocked(self.floor.with_contacts(self.points, self.pose), *target):
                return self.interrupt_survey(now)
        elif self.exploring and not self.goal:
            if now < self.next_goal:
                return
            run = self.exploration
            if run.wait_revision == self.revision:
                if now - self.next_goal > 4:
                    return self.stop("Карта не обновляется. Исследование приостановлено")
                return
            if self.clear_start(now):
                return
            p = self.floor.frontier(self.pose, run.visited)
            # A survey may have made real progress even if Nav2 could not
            # finish its final arc. Check the new view before turning back.
            if p is None and run.survey_starts and self.follow_corridor():
                return
            # A previously rejected edge can disappear once scanned from the side.
            # Require successful arrivals and check without temporary avoidance.
            if not p and run.arrived and (run.failures or run.pending_retry or self.contacts):
                if self.contacts:
                    run.pending_retry = True
                original = self.floor if not self.avoid and not self.contacts else Floor(
                    self.floor.raw, self.floor.r, self.floor.origin, self.items)
                if (original.valid(self.pose) and not original.frontier(self.pose, run.arrivals)
                        and not original.survey_goal(self.pose)):
                    run.failures = 0
                    run.pending_retry = False
                    run.revisited = list(run.deferred)
            if run.failures and (not p or run.failures >= 2):
                if self.start_survey(now) or self.reposition(now):
                    return
            if run.failures >= 3 and self.backtrack():
                return
            if run.failures >= 8:
                return self.stop("Не нашёл проезд после нескольких попыток. Черновик сохранён в памяти")
            if p is None:
                p = run.revisit(self.floor, self.pose)
                if p:
                    self.event("Повторно проверяю пропущенный проход")
            if p is None:
                first = run.empty_since is None
                status = run.empty(now, self.revision)
                if status is None:
                    if first:
                        self.event("Проверяю границы на обновлённой карте")
                    self.next_goal = now + 1.0
                    return
                if status == "stale":
                    return self.stop("Карта не обновляется. Исследование приостановлено")
                if status == "blocked":
                    if self.start_survey(now):
                        return
                    if self.reposition(now):
                        return
                    if self.backtrack():
                        return
                    if self.follow_corridor():
                        return
                    return self.stop(
                        "Не нашёл доступной цели. Отъедьте с пульта и продолжите исследование"
                    )
                self.stop("Доступные границы исследованы")
                try:
                    self.floor.save(DATA)
                except OSError:
                    self.event("Не удалось сохранить карту")
                return
            self.navigate(p)
            return
        else:
            if now - self.goal_at > 120:
                return self.stop("Истекло время поездки")
            target = self.nav if now < self.nav_until else ZERO
        if not all(map(math.isfinite, target)):
            return self.stop("Ошибка скорости")
        cmd = limited(self.last, target, dt)
        restricted = False
        if self.pose and self.floor:
            x, y, a = self.pose
            restricted = not self.floor.allowed(
                (x + cmd[0] * math.cos(a) * 0.6, y + cmd[0] * math.sin(a) * 0.6)
            )
        # Include low contacts even while a costmap update is in flight.
        # The joystick, scan matching and raw lidar checks remain independent.
        collision_points = self.floor.with_contacts(self.points, self.pose)
        if (
            restricted
            or blocked(collision_points, *cmd)
            or (self.blocked_at and blocked(collision_points, *target))
        ):
            self.output(ZERO)
            self.blocked_at = self.blocked_at or now
            if now - self.blocked_at > 2.5:
                if restricted:
                    return self.stop("Запретная зона")
                if (
                    self.departure and self.exploring
                    and can_end_departure(travel, self.points, self.observation)
                    and self.floor.allowed(self.pose)
                    and abs(self.speed[0]) <= 0.015 and abs(self.speed[1]) <= 0.06
                ):
                    self.departure = None
                    self.mode = "explore"
                    self.blocked_at = 0
                    self.progress = Progress()
                    self.exploration.wait_revision = self.revision
                    self.next_goal = now + 1.0
                    self.event("Отошёл от дока. Ищу путь вокруг препятствия")
                    return
                return self.recover(now, target, "Препятствие", visible=(
                    blocked(self.points, *cmd) or blocked(self.points, *target)
                ))
            return
        self.blocked_at = 0
        if self.progress.stalled(now, cmd, self.pose, self.speed):
            if self.survey:
                return self.interrupt_survey(now)
            self.get_logger().warning(
                f"Нет продвижения. Команда {cmd[0]:.3f} м/с, {cmd[1]:.3f} рад/с, "
                f"одометрия {self.speed[0]:.3f} м/с, {self.speed[1]:.3f} рад/с"
            )
            return self.recover(
                now,
                target,
                "Нет продвижения"
                if self.exploring and self.goal
                else "Нет продвижения. Проверьте колёса и ковёр",
                # A jam against a low crossbar can stop the encoders too.
                # Remember it only for a sustained forward approach, never
                # infer a frontal contact from a pivot or a stopped command.
                contact=bool(self.exploring and self.goal_handle and self.goal
                             and cmd[0] >= .03 and target[0] >= .03),
            )
        if cmd != ZERO or self.last != ZERO:
            self.output(cmd)

    def state(self):
        g = self.floor
        located = not self.guard.lost if self.mapping else self.pose_ok
        return {
            "mode": self.mode,
            "mapping": self.mapping,
            "map_session": self.map_session,
            "armed": self.reserve.target is not None,
            "saved": (DATA / "home.yaml").exists(),
            "fault": self.reason(True),
            "manual_fault": self.reason(False),
            "manual_limits": [MAX_LINEAR, MAX_TURN],
            "fw": self.fw,
            "slot": self.slot,
            "updating": self.updating(),
            "geometry": self.geometry,
            "draft_id": self.draft.id if self.draft else None,
            "resuming": bool(self.draft and self.draft.stage),
            "scan_mismatch": self.mapping and self.guard.lost,
            "locating": not self.mapping and not self.pose_ok,
            "pose": self.pose if located else None,
            "odom": self.odom_pose,
            "odom_source": self.odom_source,
            "goal": self.goal,
            "plan": self.plan,
            "avoid": self.avoid,
            "contacts": self.contacts.polygons,
            "speed": self.speed,
            "cmd": self.last,
            "voltage": self.voltage,
            "current": self.current,
            "dock": self.observation,
            "charging_likely": self.dock_power.likely,
            "charge_led": self.pulse if clock() - self.odom_at < 0.35 else None,
            "scan_age": round(clock() - self.scan_at, 2) if self.scan_at else None,
            "odom_age": round(clock() - self.odom_at, 2) if self.odom_at else None,
            "scan": self.points[:: 3 if located else 1].round(3).tolist(),
            "items": self.items,
            "events": self.events,
            "map": {
                "w": g.w,
                "h": g.h,
                "r": g.r,
                "origin": g.origin.tolist(),
                "revision": self.revision,
            }
            if g
            else None,
        }

    def command(self, c):
        op = c["op"]
        if op == "state":
            return self.state()
        if op == "stop":
            if self.draft:
                self.search.disable()
            self.stop("Стоп")
            return {}
        if op == "manual":
            if self.mode not in ("manual", "idle"):
                raise ValueError("Сначала остановите задание")
            # A stopped stream must never restart from queued joystick samples.
            if c.get("session") != self.manual_id:
                raise ValueError("Отпустите джойстик")
            v, w = xy(c["velocity"])
            if not (v or w) and c.get("release"):
                self.stop("Стоп")
                return {}
            error = self.reason(False)
            if error:
                raise ValueError(error)
            self.reserve = Reserve()
            if self.manual_id is None:
                self.pending_initial = self.verify_pose = None
                if self.search:
                    self.search.reset()
                self.manual_id = os.urandom(12).hex()
            self.mode = "manual"
            self.manual = (v, w)
            self.manual_until = clock() + 0.26
            return {"session": self.manual_id}
        if self.mode != "idle":
            raise ValueError("Сначала остановите задание")
        if op == "sample":
            if (
                self.reason(False)
                or clock() - self.scan_at > 0.45
                or not self.ticks
                or not self.geometry
                or self.reserve.target is not None
            ):
                raise ValueError(
                    "Нужны свежие данные ESP32 v2 и LD19 при выключенном автовозврате"
                )
            return {
                "ticks": self.ticks,
                "geometry": list(map(float, self.geometry.split(","))),
                "scan": self.points.tolist(),
            }
        if not self.floor:
            raise ValueError("Нет карты")
        if op == "reserve":
            self.reserve = Reserve()
            if c.get("armed") is True:
                if self.mapping or self.reason(True):
                    raise ValueError("Нужна локализация на сохранённой карте")
                homes = [i for i in self.items if i["kind"] == "home"]
                if len(homes) != 1 or not self.floor.valid(homes[0]["points"][0]):
                    raise ValueError("Отметьте один свободный подход к доку")
                self.reserve.target = homes[0]["points"][0] + [homes[0]["yaw"]]
                self.event("Автовозврат к точке перед доком включён")
            else:
                self.event("Автовозврат выключен")
            return {}
        if op == "destination":
            index = c["index"]
            if (
                type(index) is not int
                or not 0 <= index < len(self.items)
                or self.items[index]["kind"] != "room"
            ):
                raise ValueError("Выберите комнату")
            if not self.pose:
                raise ValueError(POSE)
            return {"p": self.floor.destination(self.items[index], self.pose)}
        if op == "save":
            if self.guard.lost:
                raise ValueError(MOVED)
            if not self.mapping:
                raise ValueError("Карта уже сохранена")
            self.floor.save(DATA)
            self.event("Карта сохранена")
        elif op == "edit":
            if len(c["items"]) > 120:
                raise ValueError("Слишком много объектов")
            items = [annotation(i) for i in c["items"]]
            if len(json.dumps(items)) > 35000:
                raise ValueError("Слишком сложная разметка")
            atomic(DATA / "items.json", json.dumps(items).encode())
            self.reserve = Reserve()
            self.items = items
            self.map_update(self.map_msg)
        elif op == "rooms":
            return {"rooms": self.floor.rooms()}
        elif op in ("go", "initial"):
            p = xy(c["p"]) + [float(c.get("yaw", 0.0))]
            if not math.isfinite(p[2]):
                raise ValueError("Неверный угол")
            if op == "initial":
                if self.speed != ZERO or self.last != ZERO:
                    raise ValueError("Сначала остановите робота")
                if clock() - self.scan_at > 0.45 or clock() - self.odom_at > 0.35:
                    raise ValueError("Ожидаю свежие данные лидара и одометрии")
                if self.mapping:
                    if (
                        not self.draft
                        or c.get("draft_id") != self.draft.id
                        or not self.fit_ready()
                    ):
                        raise ValueError("Черновик изменился. Повторите выбор позиции")
                    if self.search.locator.agreement(p, self.points) < 0.56:
                        raise ValueError(
                            "Скан плохо совпадает с черновиком. Выберите место, где видно больше знакомых стен"
                        )
                    self.search.disable()
                    self.draft.begin(p, self.odom_pose)
                    self.sequence += 1
                else:
                    if c.get("draft_id"):
                        raise ValueError("Черновик уже закрыт")
                    self.initialize(p)
            else:
                error = self.reason(True)
                if error:
                    raise ValueError(error)
                if not self.floor.valid(p):
                    raise ValueError("Выберите свободное место дальше от стены")
                self.event("Поездка начата")
                self.start_mission(p)
        elif op == "explore":
            if not self.mapping:
                raise ValueError("Загружена сохранённая карта")
            error = self.reason(True)
            if error:
                raise ValueError(error)
            self.exploration = Exploration()
            self.next_goal = 0
            self.exploring = True
            self.event("Исследование начато")
            self.start_mission()
        else:
            raise ValueError("Неизвестная команда")
        return {}

    def requests(self):
        self.finish_fit()
        for _ in range(6):
            try:
                msg, peer = self.sock.recvfrom(60000)
            except BlockingIOError:
                return
            try:
                c = json.loads(msg)
                if c["op"] != "stop" and abs(clock() - float(c["time"])) > 0.3:
                    raise ValueError("Запрос устарел")
                if c["op"] == "align":
                    self.fit_preview(c, peer)
                    continue
                if c["op"] == "preview":
                    self.preview(c, peer)
                    continue
                if c["op"] == "png":
                    reply = self.floor.png() if self.floor else b""
                else:
                    reply = json.dumps(
                        self.command(c), allow_nan=False, ensure_ascii=False
                    ).encode()
            except (
                TypeError,
                KeyError,
                ValueError,
                IndexError,
                AttributeError,
                OSError,
            ) as exc:
                reply = json.dumps({"error": str(exc)}).encode()
            try:
                self.sock.sendto(reply, peer)
            except OSError:
                pass


def main():
    rclpy.init()
    node = Home()
    try:
        rclpy.spin(node)
    finally:
        if rclpy.ok():
            node.stop("Остановка сервиса")
        if node.search:
            node.search.worker.shutdown(wait=False)
        node.sock.close()
        node.update_lock.close()
        node.destroy_node()
        rclpy.try_shutdown()
